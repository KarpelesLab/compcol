//! Huffman decoder for Zstandard literals (RFC 8478 §4.2).
//!
//! Zstd Huffman codes are canonical, MSB-first, indexed by a *weight* per
//! symbol. The weight array is decoded from a tree description (either direct
//! nibble-packed or FSE-compressed) and then the standard canonical-code
//! construction yields (length, code) for every literal byte symbol (0..256).
//!
//! Streams are read backward MSB-first via [`RevBitReader`]. A lookup table
//! sized to the maximum code length is built to decode one byte per call in
//! O(1) — index the table by the next `max_length` bits, read off the symbol
//! and its actual length.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;
use crate::huff0::bitreader::{BackBits, RevBitReader};
use crate::huff0::fse::FseState;

/// Maximum number of bits used by any single Huffman code (per RFC 8478 §4.2).
pub const HUF_MAX_BITS: u8 = 11;

/// Width of the lookup index: every table is laid out for [`HUF_MAX_BITS`]
/// bits whatever its own longest code, so the hot loops index it with a
/// constant shift and the index provably fits the fixed-size table.
const LOOKUP_BITS: u32 = HUF_MAX_BITS as u32;
/// Entries in a lookup table.
const LOOKUP_SIZE: usize = 1 << LOOKUP_BITS;
/// Shift taking the next [`LOOKUP_BITS`] bits from the top of a 64-bit word.
const LOOKUP_SHIFT: u32 = 64 - LOOKUP_BITS;
/// Symbols each stream decodes between two reloads in the fast loops: with at
/// most 7 bits used after a reload, 5 codes of up to 11 bits end at bit 62,
/// inside the 64-bit window.
const SYMS_PER_RELOAD: usize = 5;

/// Built Huffman table ready for streaming decode.
pub struct HuffTable {
    /// Longest code length of the table.
    pub max_bits: u8,
    /// Indexed by the next [`HUF_MAX_BITS`] bits of the stream (MSB-first):
    /// `code_length | symbol << 8`. The code is complete, so every entry is
    /// filled with a length in `1..=max_bits`.
    lookup: alloc::boxed::Box<[u16; LOOKUP_SIZE]>,
}

impl HuffTable {
    /// `(symbol, length)` of the entry at `index` (test hook).
    #[cfg(test)]
    fn entry(&self, index: usize) -> (u8, u8) {
        let e = self.lookup[index];
        ((e >> 8) as u8, e as u8)
    }

    /// Decode one symbol from `br`, consuming exactly its bit length.
    ///
    /// Fast path: peek the next 11 bits (without consuming), index the lookup
    /// table, then consume only the matched code's actual length.
    #[inline]
    pub fn decode(&self, br: &mut RevBitReader<'_>) -> Result<u8, Error> {
        let (raw, avail) = br.peek_bits(LOOKUP_BITS);
        if avail == 0 {
            return Err(Error::Corrupt);
        }
        let e = self.lookup[(raw as usize) & (LOOKUP_SIZE - 1)];
        let len = u32::from(e as u8);
        if len == 0 || len > avail {
            return Err(Error::Corrupt);
        }
        br.consume(len);
        Ok((e >> 8) as u8)
    }

    /// One symbol in a fast loop: the caller guarantees `b.used < 64` and
    /// that the code's bits are in the window.
    #[inline(always)]
    fn step_fast(&self, b: &mut BackBits<'_>) -> u8 {
        let e = self.lookup[(b.window.wrapping_shl(b.used) >> LOOKUP_SHIFT) as usize];
        b.used += u32::from(e as u8);
        (e >> 8) as u8
    }

    /// One symbol in [`Self::decode_4streams`]'s rounds.
    #[inline(always)]
    fn step_lane(&self, l: &mut Lane) -> u8 {
        let e = self.lookup[(l.bits >> LOOKUP_SHIFT) as usize];
        l.bits <<= e & 63;
        (e >> 8) as u8
    }

    /// One symbol anywhere in a stream: reloads first, and fails once the
    /// stream is overread.
    #[inline(always)]
    fn step_checked(&self, b: &mut BackBits<'_>) -> Result<u8, Error> {
        if !b.reload() {
            return Err(Error::Corrupt);
        }
        let e = self.lookup[(b.top() >> LOOKUP_SHIFT) as usize];
        b.used = b.used.saturating_add(u32::from(e as u8));
        Ok((e >> 8) as u8)
    }

    /// Decode exactly `out.len()` symbols from the single Huffman bitstream
    /// `data` into `out`.
    ///
    /// The stream must be well-formed (non-empty, start marker in its last
    /// byte) and hold exactly the bits of those symbols: bits left over after
    /// the last symbol are as much a corruption as running out early. This
    /// also covers a stream that carries no symbols at all, which must still
    /// be a bare start marker.
    pub fn decode_stream(&self, data: &[u8], out: &mut [u8]) -> Result<(), Error> {
        let mut b = BackBits::new(data)?;
        let (chunks, rest) = out.as_chunks_mut::<SYMS_PER_RELOAD>();
        for chunk in chunks {
            if b.pos < 8 {
                // Near the start of the stream: finish symbol by symbol.
                for o in chunk.iter_mut() {
                    *o = self.step_checked(&mut b)?;
                }
                continue;
            }
            b.reload_fast();
            for o in chunk.iter_mut() {
                *o = self.step_fast(&mut b);
            }
        }
        for o in rest {
            *o = self.step_checked(&mut b)?;
        }
        if !b.finished() {
            return Err(Error::Corrupt);
        }
        Ok(())
    }

    /// Decode a 4-stream Huffman payload: a jump table of three
    /// little-endian `u16` stream sizes, then four bitstreams, the first three
    /// regenerating `ceil(n / 4)` bytes each and the fourth the rest, where
    /// `n = out.len()`. Each stream must hold exactly its symbols (see
    /// [`Self::decode_stream`]).
    ///
    /// The four streams are independent, so they are decoded interleaved: a
    /// round reloads each and takes five symbols from each, which keeps four
    /// table lookups in flight instead of one.
    pub fn decode_4streams(&self, src: &[u8], out: &mut [u8]) -> Result<(), Error> {
        if src.len() < 6 {
            return Err(Error::Corrupt);
        }
        let l1 = usize::from(u16::from_le_bytes([src[0], src[1]]));
        let l2 = usize::from(u16::from_le_bytes([src[2], src[3]]));
        let l3 = usize::from(u16::from_le_bytes([src[4], src[5]]));
        let streams = &src[6..];
        if l1 + l2 + l3 > streams.len() {
            return Err(Error::Corrupt);
        }
        let (s1, rest) = streams.split_at(l1);
        let (s2, rest) = rest.split_at(l2);
        let (s3, s4) = rest.split_at(l3);

        let n = out.len();
        let per = n.div_ceil(4);
        let last = n.checked_sub(3 * per).ok_or(Error::Corrupt)?;
        let (o1, rest) = out.split_at_mut(per);
        let (o2, rest) = rest.split_at_mut(per);
        let (o3, o4) = rest.split_at_mut(per);

        let mut b1 = BackBits::new(s1)?;
        let mut b2 = BackBits::new(s2)?;
        let mut b3 = BackBits::new(s3)?;
        let mut b4 = BackBits::new(s4)?;

        // Interleaved rounds while every stream has a full window ahead and
        // every output has room for a round (the fourth is the shortest).
        let mut i = 0usize;
        if i + SYMS_PER_RELOAD <= last && b1.pos >= 8 && b2.pos >= 8 && b3.pos >= 8 && b4.pos >= 8 {
            let mut l = [
                Lane::new(&b1),
                Lane::new(&b2),
                Lane::new(&b3),
                Lane::new(&b4),
            ];
            loop {
                for (lane, b) in l.iter_mut().zip([&b1, &b2, &b3, &b4]) {
                    lane.reload(b.data);
                }
                let end = i + SYMS_PER_RELOAD;
                for (lane, o) in l.iter_mut().zip([
                    &mut o1[i..end],
                    &mut o2[i..end],
                    &mut o3[i..end],
                    &mut o4[i..end],
                ]) {
                    for x in o.iter_mut() {
                        *x = self.step_lane(lane);
                    }
                }
                i = end;
                if !(i + SYMS_PER_RELOAD <= last && l.iter().all(|lane| lane.pos >= 8)) {
                    break;
                }
            }
            for (lane, b) in l.iter().zip([&mut b1, &mut b2, &mut b3, &mut b4]) {
                lane.store(b);
            }
        }

        // Each stream finishes on its own.
        for (b, o) in [(b1, o1), (b2, o2), (b3, o3), (b4, o4)] {
            let mut b = b;
            for x in &mut o[i..] {
                *x = self.step_checked(&mut b)?;
            }
            if !b.finished() {
                return Err(Error::Corrupt);
            }
        }
        Ok(())
    }
}

/// A stream in [`HuffTable::decode_4streams`]'s rounds: the unread bits of
/// its window, MSB-aligned, followed by a marker bit and zeros. The marker
/// moves up with every bit read, so its position tells how many were read
/// without a counter to keep: with `used` bits of the window read, it is
/// bit `used - 1`. `used` is kept in `1..=8` after a reload, which leaves
/// room for a round of [`SYMS_PER_RELOAD`] codes of up to 11 bits.
struct Lane {
    /// Start of the window in the stream.
    pos: usize,
    bits: u64,
}

impl Lane {
    /// A lane from `b` (`b.used` in `1..=8`, as [`BackBits::new`] leaves it).
    fn new(b: &BackBits<'_>) -> Self {
        Self {
            pos: b.pos,
            bits: Self::mark(b.window, b.used),
        }
    }

    /// `window` with its first `used` bits (`1..=64`) read.
    #[inline(always)]
    fn mark(window: u64, used: u32) -> u64 {
        ((window << 1) | 1) << (used - 1)
    }

    /// Bits of the window read so far, `1..=64`.
    #[inline(always)]
    fn used(&self) -> u32 {
        self.bits.trailing_zeros() + 1
    }

    /// Slide the window down by whole bytes read, keeping at least one bit
    /// read. The caller keeps `pos >= 8`, so the window stays in `data`.
    #[inline(always)]
    fn reload(&mut self, data: &[u8]) {
        let used = self.used();
        let back = (used - 1) >> 3;
        self.pos -= back as usize;
        let mut w = [0u8; 8];
        w.copy_from_slice(&data[self.pos..self.pos + 8]);
        self.bits = Self::mark(u64::from_le_bytes(w), used - 8 * back);
    }

    /// Hand the stream's position back to `b`, whose window is the one at
    /// `self.pos`.
    fn store(&self, b: &mut BackBits<'_>) {
        let mut w = [0u8; 8];
        w.copy_from_slice(&b.data[self.pos..self.pos + 8]);
        b.pos = self.pos;
        b.window = u64::from_le_bytes(w);
        b.used = self.used();
    }
}

/// Build a `HuffTable` from per-symbol bit lengths using **zstd's canonical
/// code ordering** (RFC 8478 §4.2.1.3): longest codes get the lowest code
/// values. `lengths[sym]==0` means the symbol is not present.
fn table_from_lengths(lengths: &[u8]) -> Result<HuffTable, Error> {
    let mut max_bits = 0u8;
    for &l in lengths {
        if l > HUF_MAX_BITS {
            return Err(Error::Corrupt);
        }
        if l > max_bits {
            max_bits = l;
        }
    }
    if max_bits == 0 {
        return Err(Error::Corrupt);
    }
    let mut counts = [0u32; (HUF_MAX_BITS as usize) + 1];
    for &l in lengths {
        if l > 0 {
            counts[l as usize] += 1;
        }
    }
    // Verify Kraft equality (zstd Huffman codes are complete trees).
    let mut kraft: u64 = 0;
    for l in 1..=max_bits {
        kraft += (counts[l as usize] as u64) << (max_bits - l);
    }
    if kraft != (1u64 << max_bits) {
        return Err(Error::Corrupt);
    }

    // Zstd canonical Huffman: longest codes start at 0, then next-shorter-
    // length resumes after rounding the running code up by `(used+1) >> 1`.
    //
    // Compute `next_code[l]` = starting code value for length-`l` codes.
    // Walking from `l = max_bits` down to `l = 1`:
    //   next_code[max_bits] = 0
    //   next_code[l-1] = (next_code[l] + counts[l]) >> 1
    let mut next_code = [0u32; (HUF_MAX_BITS as usize) + 2];
    next_code[max_bits as usize] = 0;
    for l in (1..max_bits).rev() {
        next_code[l as usize] = (next_code[(l + 1) as usize] + counts[(l + 1) as usize]) >> 1;
    }
    // The recurrence above computes next_code[l] using next_code[l+1].
    // Iterating with `l in (1..max_bits).rev()` gives l = max_bits-1, ..., 1.
    // After this loop, next_code[1..=max_bits] are all populated.

    // Allocate the lookup table.
    let mut lookup = alloc::boxed::Box::new([0u16; LOOKUP_SIZE]);

    // Codes of one length go to the symbols in ascending order, so a single
    // ascending pass over the symbols hands out every length's codes in
    // turn.
    for (sym, &len) in lengths.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let code = next_code[len as usize];
        next_code[len as usize] += 1;
        // Place this code in the 11-bit-wide lookup table. The top
        // `len` bits of the index = `code`. Kraft equality above keeps
        // every code inside the table and fills all of it.
        let shift = LOOKUP_BITS - u32::from(len);
        let start = (code << shift) as usize;
        let count = 1usize << shift;
        let entry = u16::from(len) | (sym as u16) << 8;
        lookup
            .get_mut(start..start + count)
            .ok_or(Error::Corrupt)?
            .fill(entry);
    }

    Ok(HuffTable { max_bits, lookup })
}

/// Decode the Huffman tree description (RFC 8478 §4.2.1) from `data`.
///
/// Returns `(table, header_bytes_consumed)`.
///
/// `data[0]` is the `Header_Byte` describing how the weights themselves were
/// encoded:
///   - `0..=127`: FSE-compressed weights, header_byte = FSE_byte_count.
///   - `128..=255`: direct, nibble-packed (each weight is 4 bits). Number of
///     symbols described = header_byte - 127. Last weight is implicit.
pub fn decode_huffman_tree(data: &[u8]) -> Result<(HuffTable, usize), Error> {
    if data.is_empty() {
        return Err(Error::Corrupt);
    }
    let hb = data[0];
    let (weights, consumed) = if hb >= 128 {
        // Direct encoding: 4 bits per symbol, count = hb - 127.
        let count = (hb as usize) - 127;
        let bytes_needed = count.div_ceil(2);
        if data.len() < 1 + bytes_needed {
            return Err(Error::Corrupt);
        }
        let mut weights = Vec::with_capacity(count);
        for i in 0..count {
            let b = data[1 + i / 2];
            let nib = if i % 2 == 0 { b >> 4 } else { b & 0x0F };
            weights.push(nib);
        }
        (weights, 1 + bytes_needed)
    } else {
        // FSE-compressed weights. `hb` is the length in bytes of the FSE
        // payload that follows.
        let fse_payload_len = hb as usize;
        if data.len() < 1 + fse_payload_len {
            return Err(Error::Corrupt);
        }
        let fse_bytes = &data[1..1 + fse_payload_len];
        let weights = decode_fse_weights(fse_bytes)?;
        (weights, 1 + fse_payload_len)
    };

    // Reconstruct the canonical Huffman lengths from the weights.
    // Per §4.2.1.3: a weight of 0 means symbol absent; otherwise the symbol's
    // code length is (maxNumBits + 1 - weight), where maxNumBits is the
    // smallest integer s.t. sum(2^weight) <= 2^maxNumBits.
    //
    // Step 1: compute Σ 2^weight for weight > 0.
    let mut sum: u64 = 0;
    for &w in &weights {
        if w > 0 {
            sum += 1u64 << (w - 1);
        }
    }
    if sum == 0 {
        return Err(Error::Corrupt);
    }
    // RFC 8878 §4.2.1.3: the last present symbol's weight is implicit and
    // always non-zero. It is deduced by completing the sum to the next power
    // of two *strictly above* `sum`; that power gives Max_Number_of_Bits.
    // (If `sum` is itself a power of two, the tree is completed to `2 * sum`
    // and the implicit symbol takes half of it.)
    let max_num_bits = (64 - sum.leading_zeros()) as u8;
    if max_num_bits > HUF_MAX_BITS {
        return Err(Error::Corrupt);
    }
    let left_over = (1u64 << max_num_bits) - sum;
    // left_over is non-zero by construction and must be a power of two.
    if !left_over.is_power_of_two() {
        return Err(Error::Corrupt);
    }
    let last_weight = (left_over.trailing_zeros() as u8) + 1;
    let mut all_weights = weights.clone();
    all_weights.push(last_weight);

    // Convert weights → bit lengths.
    let mut lengths = vec![0u8; 256];
    for (sym, &w) in all_weights.iter().enumerate() {
        if sym >= 256 {
            return Err(Error::Corrupt);
        }
        if w > 0 {
            if w > max_num_bits {
                return Err(Error::Corrupt);
            }
            lengths[sym] = max_num_bits + 1 - w;
        }
    }
    let table = table_from_lengths(&lengths)?;
    Ok((table, consumed))
}

/// Test hook: decode the weights from a Huffman tree description.
pub(crate) fn decode_huffman_tree_weights_for_test(data: &[u8]) -> Result<Vec<u8>, Error> {
    if data.is_empty() {
        return Err(Error::Corrupt);
    }
    let hb = data[0];
    if hb >= 128 {
        let count = (hb as usize) - 127;
        let bytes_needed = count.div_ceil(2);
        if data.len() < 1 + bytes_needed {
            return Err(Error::Corrupt);
        }
        let mut weights = Vec::with_capacity(count);
        for i in 0..count {
            let b = data[1 + i / 2];
            let nib = if i % 2 == 0 { b >> 4 } else { b & 0x0F };
            weights.push(nib);
        }
        Ok(weights)
    } else {
        let fse_payload_len = hb as usize;
        if data.len() < 1 + fse_payload_len {
            return Err(Error::Corrupt);
        }
        decode_fse_weights(&data[1..1 + fse_payload_len])
    }
}

/// Decode the FSE-compressed weight array used when Header_Byte < 128.
///
/// Format (RFC 8478 §4.2.1.2): an FSE table header followed by two
/// interleaved FSE streams reading backwards from the end of the payload.
fn decode_fse_weights(payload: &[u8]) -> Result<Vec<u8>, Error> {
    // Weight alphabet size is fixed at 256; max weight value is HUF_MAX_BITS
    // (11), so max symbol is HUF_MAX_BITS.
    let max_accuracy_log = 6; // RFC §4.2.1.2 caps accuracy_log at 6 for weights
    let max_symbol: u16 = HUF_MAX_BITS as u16;
    let (table, header_bytes) =
        crate::huff0::fse::decode_fse_table(payload, max_accuracy_log, max_symbol)?;
    if header_bytes > payload.len() {
        return Err(Error::Corrupt);
    }
    let bitstream = &payload[header_bytes..];
    if bitstream.is_empty() {
        return Err(Error::Corrupt);
    }
    let mut br = RevBitReader::new(bitstream)?;

    // Initialise two interleaved states.
    let mut s1 = FseState::init(&table, &mut br)?;
    let mut s2 = FseState::init(&table, &mut br)?;

    let mut weights: Vec<u8> = Vec::new();

    // A Huffman weight array describes at most 255 explicit symbols (the 256th
    // — symbol 255 — is the implicit "last weight" closing the tree, computed
    // by the caller). A crafted FSE table whose reachable states all have
    // `num_bits == 0` (e.g. a single-symbol normalized distribution) consumes
    // no bits per advance, so the `br.remaining() < nb` checks below never
    // fire and the loop would push weights forever (hang / OOM). Bound the
    // accumulated weight count and reject once it would exceed the alphabet.
    const MAX_WEIGHTS: usize = 255;

    // Decode in the canonical interleaved FSE pattern:
    //   emit s1.symbol; advance s1 (read num_bits)
    //   emit s2.symbol; advance s2
    // If the advance would have read past the end of the stream we stop;
    // the *other* state's pending symbol is emitted as the final byte.
    loop {
        if weights.len() >= MAX_WEIGHTS {
            return Err(Error::Corrupt);
        }
        let w1 = s1.symbol(&table) as u8;
        weights.push(w1);
        let nb = table.entries[s1.state as usize].num_bits as usize;
        if br.remaining() < nb {
            // Cannot advance s1 — emit s2's pending and stop.
            let w2 = s2.symbol(&table) as u8;
            weights.push(w2);
            break;
        }
        s1.advance(&table, &mut br)?;

        if weights.len() >= MAX_WEIGHTS {
            return Err(Error::Corrupt);
        }
        let w2 = s2.symbol(&table) as u8;
        weights.push(w2);
        let nb = table.entries[s2.state as usize].num_bits as usize;
        if br.remaining() < nb {
            let w1f = s1.symbol(&table) as u8;
            weights.push(w1f);
            break;
        }
        s2.advance(&table, &mut br)?;
    }

    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_from_simple_lengths() {
        // 4 symbols, all length-2 → complete binary tree.
        let lengths = {
            let mut v = vec![0u8; 256];
            v[0] = 2;
            v[1] = 2;
            v[2] = 2;
            v[3] = 2;
            v
        };
        let t = table_from_lengths(&lengths).unwrap();
        assert_eq!(t.max_bits, 2);
        // Codes: sym0=00, sym1=01, sym2=10, sym3=11, each spanning 2^9
        // entries of the 11-bit index.
        assert_eq!(t.entry(0), (0, 2));
        assert_eq!(t.entry(1 << 9), (1, 2));
        assert_eq!(t.entry(2 << 9), (2, 2));
        assert_eq!(t.entry((3 << 9) + 511), (3, 2));
    }
}
