//! Huffman encoder for the Zstandard literals section (RFC 8478 §4.2).
//!
//! Builds a length-limited canonical Huffman code from a byte-frequency
//! histogram, then encodes the tree description as a "weight" array
//! (direct nibble-packed — we do not emit FSE-compressed weight tables) and
//! one or four reverse-bitstream Huffman streams.
//!
//! The output layout matches the decoder side in [`crate::zstd::huffman`] and
//! [`crate::zstd::literals`]. Codes are canonical, MSB-first; the streams use
//! the same reverse layout as the FSE bitstream and share the
//! [`RevBitWriter`].
//!
//! Streams use:
//! - **1-stream** mode when `regen_size` fits in the 10-bit Size_Format=00 header (≤ 1023).
//! - **4-stream** mode otherwise. Three 16-bit little-endian Jump_Table words
//!   give the byte length of streams 1..=3; stream 4 fills the rest of the
//!   payload. Each stream encodes `ceil(regen_size / 4)` bytes except the
//!   fourth, which gets the remainder.

use alloc::vec::Vec;

use crate::zstd::encoder_bitwriter::RevBitWriter;
use crate::zstd::huffman::HUF_MAX_BITS;

/// Per-symbol code-length array. Index = byte value (0..256), value = bit
/// length of that symbol's Huffman code (`0` = symbol absent).
pub type HuffLengths = [u8; 256];

/// Encoder-side Huffman table: per-symbol (code, length). Codes are
/// canonical, MSB-first (same convention as the decoder's lookup).
pub struct HuffEncoder {
    /// `codes[sym]` is the canonical Huffman code (right-justified in `u16`)
    /// for length `lengths[sym]`. Undefined when `lengths[sym] == 0`.
    pub codes: [u16; 256],
    /// `lengths[sym]` is the code length in bits, or 0 if the symbol is absent.
    pub lengths: HuffLengths,
}

// ─── Length-limited Huffman code construction ─────────────────────────────

/// Build a length-limited Huffman tree from a 256-bin frequency histogram.
///
/// Returns the canonical per-symbol code lengths capped at
/// [`HUF_MAX_BITS`] (11). Returns `None` if fewer than 2 distinct symbols
/// appear in the histogram — that case is unsuitable for Huffman coding and
/// should be handled with an RLE or raw literal block by the caller.
///
/// The tree is built with the two-queue method over the symbols sorted by
/// frequency (leaves in one queue, merged nodes — created in nondecreasing
/// weight order — in the other), so it costs a sort and a linear pass. Codes
/// longer than the cap are then shortened on the per-length counts: each
/// step moves a leaf from the deepest level above the cap one level down,
/// pairing it with a leaf brought up from the cap level, which takes one
/// unit off the Kraft sum; the lengths are finally handed out by frequency.
pub fn build_huff_lengths(freq: &[u32; 256]) -> Option<HuffLengths> {
    // Present symbols by increasing frequency (ties by symbol, so the result
    // is deterministic).
    let mut syms = [0u8; 256];
    let mut n = 0usize;
    for (s, &f) in freq.iter().enumerate() {
        if f > 0 {
            syms[n] = s as u8;
            n += 1;
        }
    }
    if n < 2 {
        return None;
    }
    let syms = &mut syms[..n];
    syms.sort_unstable_by_key(|&s| (freq[s as usize], s));

    // Nodes 0..n are the leaves in that order, n..2n-1 the merged nodes.
    let mut weight = [0u64; 512];
    let mut parent = [0u16; 512];
    for (w, &s) in weight.iter_mut().zip(syms.iter()) {
        *w = u64::from(freq[s as usize]);
    }
    let (mut leaf, mut merged, mut next) = (0usize, n, n);
    for _ in 0..n - 1 {
        let mut pick = || {
            if leaf < n && (merged == next || weight[leaf] <= weight[merged]) {
                leaf += 1;
                leaf - 1
            } else {
                merged += 1;
                merged - 1
            }
        };
        let (a, b) = (pick(), pick());
        weight[next] = weight[a] + weight[b];
        parent[a] = next as u16;
        parent[b] = next as u16;
        next += 1;
    }
    // Depths, from the root (the last node) down: parents come after their
    // children.
    let root = 2 * n - 2;
    let mut depth = [0u8; 512];
    for i in (0..root).rev() {
        depth[i] = depth[parent[i] as usize].saturating_add(1);
    }

    // Leaves per length, everything past the cap counted at the cap.
    let max = HUF_MAX_BITS as usize;
    let mut count = [0u32; HUF_MAX_BITS as usize + 1];
    for &d in &depth[..n] {
        count[(d as usize).min(max)] += 1;
    }
    let mut kraft: u64 = (1..=max).map(|l| u64::from(count[l]) << (max - l)).sum();
    while kraft > 1 << max {
        let mut l = max - 1;
        while count[l] == 0 {
            l -= 1;
        }
        count[l] -= 1;
        count[l + 1] += 2;
        count[max] -= 1;
        kraft -= 1;
    }

    // The rarest symbols get the longest codes.
    let mut lengths: HuffLengths = [0u8; 256];
    let mut k = 0;
    for l in (1..=max).rev() {
        for _ in 0..count[l] {
            lengths[syms[k] as usize] = l as u8;
            k += 1;
        }
    }
    Some(lengths)
}

/// Build the canonical Huffman codes from per-symbol lengths.
///
/// Uses the same canonical ordering as the decoder (RFC 8478 §4.2.1.3):
/// longest codes get the lowest numeric values, within each length symbols
/// are assigned codes in ascending symbol-id order.
pub fn build_huff_encoder(lengths: &HuffLengths) -> HuffEncoder {
    let mut max_len = 0u8;
    for &l in lengths {
        if l > max_len {
            max_len = l;
        }
    }
    let mut counts = [0u32; (HUF_MAX_BITS as usize) + 1];
    for &l in lengths {
        if l > 0 {
            counts[l as usize] += 1;
        }
    }
    let mut next_code = [0u32; (HUF_MAX_BITS as usize) + 2];
    next_code[max_len as usize] = 0;
    for l in (1..max_len).rev() {
        next_code[l as usize] = (next_code[(l + 1) as usize] + counts[(l + 1) as usize]) >> 1;
    }

    // Within a length the codes go up with the symbol: one pass in symbol
    // order hands them out (each length counts on independently).
    let mut codes = [0u16; 256];
    for (code, &len) in codes.iter_mut().zip(lengths) {
        if len > 0 {
            let l = usize::from(len) % next_code.len();
            *code = next_code[l] as u16;
            next_code[l] += 1;
        }
    }
    HuffEncoder {
        codes,
        lengths: *lengths,
    }
}

// ─── Weight derivation and serialisation ──────────────────────────────────

/// Convert per-symbol code lengths to the spec's "weight" representation
/// (§4.2.1.3). For length L, weight = `max_num_bits + 1 - L`; absent symbols
/// → weight 0.
///
/// Returns the weight array **truncated** to exclude the last present symbol
/// (the decoder reconstructs that weight implicitly). Also returns
/// `max_num_bits`.
pub fn lengths_to_weights(lengths: &HuffLengths) -> (Vec<u8>, u8) {
    let mut max_len = 0u8;
    for &l in lengths {
        if l > max_len {
            max_len = l;
        }
    }
    let max_num_bits = max_len;
    let mut last_present: usize = 0;
    for (s, &l) in lengths.iter().enumerate() {
        if l > 0 {
            last_present = s;
        }
    }
    let mut weights = Vec::with_capacity(last_present);
    for &l in &lengths[0..last_present] {
        if l == 0 {
            weights.push(0);
        } else {
            weights.push(max_num_bits + 1 - l);
        }
    }
    (weights, max_num_bits)
}

/// Encode a Huffman tree description using direct nibble-packed weight
/// encoding (Header_Byte = 127 + num_symbols, then weights packed two per
/// byte, hi nibble first).
///
/// Returns the serialised bytes — always `1 + ceil(num_symbols / 2)` long.
pub fn encode_huff_tree_direct(weights: &[u8]) -> Vec<u8> {
    debug_assert!(
        weights.len() <= 128,
        "direct encoding limited to 128 weights (got {})",
        weights.len()
    );
    let n = weights.len();
    let mut out = Vec::with_capacity(1 + n.div_ceil(2));
    out.push(127 + n as u8);
    let mut i = 0;
    while i < n {
        let hi = weights[i] & 0x0F;
        let lo = if i + 1 < n { weights[i + 1] & 0x0F } else { 0 };
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

/// Encode a Huffman tree description using FSE-compressed weights
/// (Header_Byte < 128: the byte value is the FSE payload length in bytes).
///
/// This is needed when the literal alphabet spans more than 128 byte values
/// (e.g. UTF-8 text, whose multi-byte lead/continuation bytes push the
/// highest-indexed present symbol past 127) — the direct nibble encoding caps
/// at 128 weights, so without this path such blocks fall back to a
/// Raw_Literals_Block and get no entropy coding at all.
///
/// The payload layout matches the decoder in
/// `crate::huff0::huffman::decode_fse_weights`: an FSE table header
/// (accuracy_log ≤ 6, weight alphabet 0..=11) followed by two interleaved FSE
/// streams written backwards. Returns `None` if the weights can't be
/// FSE-coded smaller than (or the structure doesn't fit) — caller falls back.
pub fn encode_huff_tree_fse(weights: &[u8]) -> Option<Vec<u8>> {
    use crate::zstd::encoder_fse::{FseEncoder, build_normalised_counts, encode_fse_table_header};

    let n = weights.len();
    // Need at least 2 weights to run the 2-state interleaved encoder, and the
    // decoder also requires ≥ 2 symbols (it inits two states).
    if n < 2 {
        return None;
    }

    // Histogram of weight values (alphabet 0..=11).
    const WALPHA: usize = 12; // weights are 0..=HUF_MAX_BITS(11)
    let mut hist = [0u32; WALPHA];
    let mut max_w = 0usize;
    for &w in weights {
        let w = w as usize;
        if w >= WALPHA {
            return None;
        }
        hist[w] += 1;
        if w > max_w {
            max_w = w;
        }
    }
    let max_symbol = max_w; // highest present weight value

    // Choose accuracy_log: weights use a small alphabet, RFC caps at 6.
    // Pick the largest log (≤6) that still lets every present symbol get a
    // slot; smaller tables save header bytes but a log of 6 keeps the streams
    // tight, and the header is only a handful of bytes either way.
    let mut accuracy_log: u8 = 6;
    // accuracy_log must be ≥ 5 for the table-header encoder and large enough
    // to hold the distinct present symbols.
    let distinct = hist.iter().filter(|&&c| c > 0).count();
    while accuracy_log > 5 && (1u32 << accuracy_log) > (n as u32).max(distinct as u32) * 4 {
        accuracy_log -= 1;
    }
    if accuracy_log < 5 {
        accuracy_log = 5;
    }

    let counts = build_normalised_counts(&hist[..=max_symbol], n as u32, accuracy_log)?;
    let header = encode_fse_table_header(&counts, accuracy_log);
    let enc = FseEncoder::from_normalized(&counts, accuracy_log);

    // The decoder (`decode_fse_weights`) emits weights in index order, with
    // even indices owned by state 1 and odd indices by state 2:
    //   w0(s1) w1(s2) w2(s1) w3(s2) …
    // It initialises s1 then s2 (each reads accuracy_log bits at the very end
    // of the bitstream, so s1's init bits are read before s2's), then
    // alternately emits+advances each state in increasing index order, and
    // terminates by emitting the partner state's pending symbol.
    //
    // To replay `weights[0..n]` forward we run the two FSE state machines
    // backwards: seed each state's `init_state` with the HIGHEST-index symbol
    // it owns (the last symbol that state emits), then `encode_symbol` the
    // remaining symbols from the highest index down to 0, picking the owning
    // state by index parity. Each `encode_symbol(state, sym)` writes the bits
    // the decoder consumes to land on `sym` while advancing — so forward
    // decoding reproduces the original order.
    let last_even = (n - 1).is_multiple_of(2);
    let s1_high = if last_even { n - 1 } else { n - 2 };
    let s2_high = if last_even { n - 2 } else { n - 1 };
    let mut writer = RevBitWriter::new();
    let mut s1 = enc.init_state(weights[s1_high] as usize);
    let mut s2 = enc.init_state(weights[s2_high] as usize);
    let mut i1: isize = s1_high as isize - 2;
    let mut i2: isize = s2_high as isize - 2;
    loop {
        if i1 < 0 && i2 < 0 {
            break;
        }
        // Emit in strictly decreasing index order (the mirror of the decoder's
        // increasing reads).
        if i1 >= i2 {
            s1 = enc.encode_symbol(s1, weights[i1 as usize] as usize, &mut writer);
            i1 -= 2;
        } else {
            s2 = enc.encode_symbol(s2, weights[i2 as usize] as usize, &mut writer);
            i2 -= 2;
        }
    }
    // Final states: the decoder reads s1's init before s2's, and the reverse
    // writer's last-written bits are read first — so write s2 first, then s1.
    enc.write_final_state(s2, &mut writer);
    enc.write_final_state(s1, &mut writer);

    let bitstream = writer.finish();
    let mut payload = Vec::with_capacity(1 + header.len() + bitstream.len());
    let fse_len = header.len() + bitstream.len();
    if fse_len >= 128 {
        // Header_Byte must be < 128 (it IS the payload length). Too big to
        // address — bail (caller falls back to direct/raw).
        return None;
    }
    payload.push(fse_len as u8);
    payload.extend_from_slice(&header);
    payload.extend_from_slice(&bitstream);
    Some(payload)
}

// ─── Stream encoding ──────────────────────────────────────────────────────

/// Encode a slice of bytes as a single Huffman bitstream using `enc`, one
/// [`RevBitWriter`] call at a time: the reference [`append_huff_stream`] is
/// tested against.
///
/// Symbols are written in REVERSE order so the decoder (which reads from the
/// end via [`RevBitReader`](crate::huff0::bitreader::RevBitReader)) recovers
/// them in the original order.
#[cfg(test)]
pub fn encode_huff_stream(enc: &HuffEncoder, data: &[u8]) -> Vec<u8> {
    let mut codes = [0u32; 256];
    for (c, (&code, &len)) in codes.iter_mut().zip(enc.codes.iter().zip(&enc.lengths)) {
        *c = u32::from(code) | u32::from(len) << 16;
    }
    let mut writer = RevBitWriter::with_capacity(data.len() + 16);
    for &b in data.iter().rev() {
        let e = codes[b as usize];
        writer.write_bits(u64::from(e & 0xFFFF), e >> 16);
    }
    writer.finish()
}

/// Append the Huffman stream of `data` to `out` and return its length.
/// Symbols are written last to first, so the decoder (which reads from the
/// end via [`RevBitReader`](crate::huff0::bitreader::RevBitReader)) recovers
/// them in order.
///
/// The bits go straight into `out`, whose tail is first grown to the
/// longest the stream can be: four codes (at most 44 bits) are gathered
/// between two stores of the whole accumulator.
pub fn append_huff_stream(enc: &HuffEncoder, data: &[u8], out: &mut Vec<u8>) -> usize {
    let mut codes = [0u64; 256];
    for (c, (&code, &len)) in codes.iter_mut().zip(enc.codes.iter().zip(&enc.lengths)) {
        *c = u64::from(code) | u64::from(len) << 32;
    }
    let start = out.len();
    // At most 11 bits per symbol, the end marker, and room for the last
    // 8-byte store.
    out.resize(start + data.len() * 11 / 8 + 16, 0);
    let buf = &mut out[start..];
    let mut pos = 0usize;
    let mut acc = 0u64;
    let mut n_bits = 0u32;
    let put = |acc: &mut u64, n_bits: &mut u32, b: u8| {
        let e = codes[b as usize];
        *acc |= (e & 0xFFFF) << *n_bits;
        *n_bits += (e >> 32) as u32;
    };
    // Symbols go in last to first, so the decoder (reading backwards)
    // recovers them in order.
    let (head, chunks) = data.as_rchunks::<4>();
    for c in chunks.iter().rev() {
        put(&mut acc, &mut n_bits, c[3]);
        put(&mut acc, &mut n_bits, c[2]);
        put(&mut acc, &mut n_bits, c[1]);
        put(&mut acc, &mut n_bits, c[0]);
        buf[pos..pos + 8].copy_from_slice(&acc.to_le_bytes());
        let whole = n_bits >> 3;
        pos += whole as usize;
        acc >>= whole * 8;
        n_bits &= 7;
    }
    for &b in head.iter().rev() {
        put(&mut acc, &mut n_bits, b);
    }
    // The start marker: a single 1 bit above the last code.
    acc |= 1 << n_bits;
    n_bits += 1;
    buf[pos..pos + 8].copy_from_slice(&acc.to_le_bytes());
    pos += n_bits.div_ceil(8) as usize;
    out.truncate(start + pos);
    pos
}

/// Encode `data` as a 4-stream Huffman payload, returning
/// (stream1, stream2, stream3, stream4). Stream lengths in the resulting
/// payload are `(s1.len(), s2.len(), s3.len(), s4.len())`.
///
/// Streams 1..=3 each handle `ceil(data.len() / 4)` bytes; stream 4 handles
/// the remainder.
#[cfg(test)]
pub fn encode_huff_4streams(
    enc: &HuffEncoder,
    data: &[u8],
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let regen = data.len();
    let per = regen.div_ceil(4);
    let last = regen - 3 * per;
    let s1 = encode_huff_stream(enc, &data[0..per]);
    let s2 = encode_huff_stream(enc, &data[per..2 * per]);
    let s3 = encode_huff_stream(enc, &data[2 * per..3 * per]);
    let s4 = encode_huff_stream(enc, &data[3 * per..3 * per + last]);
    (s1, s2, s3, s4)
}

// ─── Helpers for the encoder pipeline ─────────────────────────────────────

/// Sum of `lengths[sym] * freq[sym]` — the raw bit count we'd emit, before
/// the tree-header overhead. Used to decide whether Huffman compression is a
/// net win over a Raw_Literals_Block.
pub fn predicted_bits(lengths: &HuffLengths, freq: &[u32; 256]) -> u64 {
    let mut total = 0u64;
    for s in 0..256 {
        if lengths[s] > 0 {
            total += (lengths[s] as u64) * (freq[s] as u64);
        }
    }
    total
}

/// Histogram bytes from `data` into a 256-bin frequency array.
///
/// Four interleaved tables, so runs of one byte value do not serialise on
/// a single counter.
pub fn histogram(data: &[u8]) -> [u32; 256] {
    let mut t = [[0u32; 256]; 4];
    let (chunks, rest) = data.as_chunks::<4>();
    for c in chunks {
        t[0][c[0] as usize] += 1;
        t[1][c[1] as usize] += 1;
        t[2][c[2] as usize] += 1;
        t[3][c[3] as usize] += 1;
    }
    for &b in rest {
        t[0][b as usize] += 1;
    }
    let mut freq = [0u32; 256];
    for (i, f) in freq.iter_mut().enumerate() {
        *f = t[0][i] + t[1][i] + t[2][i] + t[3][i];
    }
    freq
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zstd::bitreader::RevBitReader;
    use crate::zstd::huffman::decode_huffman_tree;

    fn round_trip_huff(freq: &[u32; 256]) -> (HuffEncoder, Vec<u8>) {
        let lengths = build_huff_lengths(freq).unwrap();
        // Verify Kraft equality.
        let mut max_len = 0u8;
        for &l in &lengths {
            if l > max_len {
                max_len = l;
            }
        }
        let mut kraft: u64 = 0;
        for &l in &lengths {
            if l > 0 {
                kraft += 1u64 << (max_len - l);
            }
        }
        assert_eq!(kraft, 1u64 << max_len, "Kraft not satisfied");
        let enc = build_huff_encoder(&lengths);
        let (weights, _max) = lengths_to_weights(&lengths);
        let tree_bytes = encode_huff_tree_direct(&weights);
        (enc, tree_bytes)
    }

    #[test]
    fn simple_huff_round_trip() {
        let mut freq = [0u32; 256];
        freq[b'a' as usize] = 10;
        freq[b'b' as usize] = 5;
        freq[b'c' as usize] = 3;
        freq[b'd' as usize] = 2;
        let (enc, tree_bytes) = round_trip_huff(&freq);
        let (dec_table, _consumed) = decode_huffman_tree(&tree_bytes).unwrap();
        // Encode some symbols, decode them back.
        let symbols: &[u8] = b"abcdabcdab";
        let stream = encode_huff_stream(&enc, symbols);
        let mut br = RevBitReader::new(&stream).unwrap();
        let mut decoded: Vec<u8> = Vec::new();
        for _ in 0..symbols.len() {
            decoded.push(dec_table.decode(&mut br).unwrap());
        }
        assert_eq!(decoded, symbols);
    }

    #[test]
    fn larger_alphabet_round_trip() {
        let text = b"the quick brown fox jumps over the lazy dog. the lazy dog sleeps.";
        let mut freq = [0u32; 256];
        for &b in text {
            freq[b as usize] += 1;
        }
        let (enc, tree_bytes) = round_trip_huff(&freq);
        let (dec_table, _consumed) = decode_huffman_tree(&tree_bytes).unwrap();
        let stream = encode_huff_stream(&enc, text);
        let mut br = RevBitReader::new(&stream).unwrap();
        let mut decoded: Vec<u8> = Vec::new();
        for _ in 0..text.len() {
            decoded.push(dec_table.decode(&mut br).unwrap());
        }
        assert_eq!(decoded, text);
    }

    #[test]
    fn four_stream_round_trip() {
        // Use a real-looking input large enough that 4-stream makes sense.
        let mut input: Vec<u8> = Vec::new();
        for _ in 0..32 {
            input.extend_from_slice(b"Lorem ipsum dolor sit amet, consectetur adipiscing elit. ");
        }
        let freq = histogram(&input);
        let lengths = build_huff_lengths(&freq).unwrap();
        let enc = build_huff_encoder(&lengths);
        let (weights, _) = lengths_to_weights(&lengths);
        let tree_bytes = encode_huff_tree_direct(&weights);
        let (dec_table, _) = decode_huffman_tree(&tree_bytes).unwrap();
        let (s1, s2, s3, s4) = encode_huff_4streams(&enc, &input);
        // Decode each stream.
        let regen = input.len();
        let per = regen.div_ceil(4);
        let last = regen - 3 * per;
        let mut out: Vec<u8> = Vec::new();
        for (stream_bytes, n) in [(s1, per), (s2, per), (s3, per), (s4, last)].into_iter() {
            let mut br = RevBitReader::new(&stream_bytes).unwrap();
            for _ in 0..n {
                out.push(dec_table.decode(&mut br).unwrap());
            }
        }
        assert_eq!(out, input);
    }

    #[test]
    fn fse_weights_round_trip() {
        use crate::zstd::huffman::decode_huffman_tree_weights_for_test;
        // Build a literal alphabet that spans > 128 byte values so the direct
        // nibble path would be rejected. UTF-8-ish: bytes scattered across the
        // 0..=200 range with skewed frequencies.
        let mut freq = [0u32; 256];
        for b in 0u32..200 {
            // Skewed: low bytes common, high bytes rare but present.
            freq[b as usize] = 200 - b + 1;
        }
        let lengths = build_huff_lengths(&freq).unwrap();
        let (weights, _max) = lengths_to_weights(&lengths);
        assert!(weights.len() > 128, "test needs > 128 weights");
        let payload = encode_huff_tree_fse(&weights).expect("fse weight encode");
        let decoded = decode_huffman_tree_weights_for_test(&payload).unwrap();
        assert_eq!(decoded, weights, "FSE weight round-trip mismatch");
    }

    #[test]
    fn fse_weights_round_trip_small_alphabet() {
        use crate::zstd::huffman::decode_huffman_tree_weights_for_test;
        // Even a modest alphabet should round-trip (when it has ≥ 2 weights).
        let text =
            b"the quick brown fox jumps over the lazy dog. pack my box with five dozen liquor jugs.";
        let mut freq = [0u32; 256];
        for &b in text {
            freq[b as usize] += 1;
        }
        let lengths = build_huff_lengths(&freq).unwrap();
        let (weights, _max) = lengths_to_weights(&lengths);
        if let Some(payload) = encode_huff_tree_fse(&weights) {
            let decoded = decode_huffman_tree_weights_for_test(&payload).unwrap();
            assert_eq!(decoded, weights);
        }
    }

    #[test]
    fn append_matches_bit_writer() {
        let mut s = 0x1234_5678u32;
        let mut data = Vec::new();
        for _ in 0..5000 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // Skewed, so code lengths vary.
            data.push(((s >> 24) as u8) & ((s >> 16) as u8));
        }
        let lengths = build_huff_lengths(&histogram(&data)).unwrap();
        let enc = build_huff_encoder(&lengths);
        for len in [1, 2, 3, 4, 5, 7, 8, 9, 100, 1023, 5000] {
            let part = &data[..len];
            let mut out = alloc::vec![0xAA; 3];
            let n = append_huff_stream(&enc, part, &mut out);
            assert_eq!(n, out.len() - 3);
            assert_eq!(&out[3..], &encode_huff_stream(&enc, part)[..], "len {len}");
        }
    }

    #[test]
    fn lengths_are_capped_and_complete() {
        // Fibonacci frequencies give the deepest possible tree: unlimited,
        // the rarest symbols would sit 39 levels down.
        let mut freq = [0u32; 256];
        let (mut a, mut b) = (1u32, 1u32);
        for f in freq.iter_mut().take(40) {
            *f = a;
            (a, b) = (b, a + b);
        }
        let lengths = build_huff_lengths(&freq).unwrap();
        let kraft: u64 = lengths
            .iter()
            .filter(|&&l| l > 0)
            .map(|&l| 1u64 << (11 - l))
            .sum();
        assert_eq!(kraft, 1 << 11);
        assert!(lengths.iter().all(|&l| l <= 11));
        assert!((0..40).all(|s| lengths[s] > 0));
        // More frequent symbols never get longer codes.
        assert!((1..40).all(|s| lengths[s] <= lengths[s - 1]));
    }

    #[test]
    fn two_symbols_get_one_bit_each() {
        let mut freq = [0u32; 256];
        freq[7] = 1000;
        freq[200] = 1;
        let lengths = build_huff_lengths(&freq).unwrap();
        assert_eq!((lengths[7], lengths[200]), (1, 1));
        assert_eq!(lengths.iter().filter(|&&l| l > 0).count(), 2);
    }
}
