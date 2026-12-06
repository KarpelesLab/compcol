//! Standalone canonical (order-0) Huffman codec.
//!
//! Unlike `crate::huffman` — the internal, deflate-oriented canonical
//! table builder — this module is a complete, self-delimiting byte codec:
//! it builds a length-limited canonical Huffman code from the input's own
//! byte-frequency statistics, serialises that code into the stream, and
//! emits the Huffman-coded payload. Decoding needs *nothing* out of band:
//! the original length and the full code description travel inside the
//! stream. The codec is fully self-contained — it does not depend on the
//! deflate-gated `crate::huffman` internals.
//!
//! It is an order-0 model (each byte coded independently of its
//! neighbours), so it captures only the static symbol-frequency
//! redundancy of the input — text and other skewed-histogram data shrink;
//! already-compressed or uniform-random data does not. For LZ-style
//! redundancy use one of the dictionary codecs (`deflate`, `lz4`, …).
//!
//! # Stream framing
//!
//! All bits of the Huffman payload are packed **MSB-first** (the most-
//! significant bit of the first code occupies bit 7 of the first payload
//! byte) — the same bit order RFC 1951 uses *within* a code, applied here
//! to the whole stream so the codec is trivially byte-reproducible.
//!
//! ```text
//!   ┌────────────────────────────────────────────────────────────────┐
//!   │ original length            : LEB128 varint (unsigned)           │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ code-length table          : present only when length > 0       │
//!   │   256 entries, one per byte value, each a 4-bit nibble (0..=15), │
//!   │   RLE-compressed (see below). 0 = symbol absent.                 │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ Huffman-coded payload      : `original length` symbols, MSB-first│
//!   │   then zero-bit padding to the next byte boundary.               │
//!   └────────────────────────────────────────────────────────────────┘
//! ```
//!
//! For an **empty input** the stream is just the single varint byte `0x00`;
//! no table, no payload.
//!
//! The stream is exactly as long as its header says: the decoder rejects
//! (as [`Error::Corrupt`]) any bytes after the payload and any padding bit
//! that is not zero, so a stream cannot carry unauthenticated trailing data.
//!
//! ## Code-length table RLE
//!
//! The 256 code lengths (one nibble each, `0..=15`) are run-length encoded
//! with a tiny byte-oriented scheme — flexible enough to make the common
//! cases (long runs of "absent", repeated lengths) cheap, and never larger
//! than ~257 bytes in the worst case. Each command is one control byte:
//!
//! * `0x00..=0x0F` — a single literal length `n` (the low nibble).
//! * `0x10..=0xEF` — a **short run**: the high nibble `(c>>4)` (1..=14) is
//!   the length value, the low nibble `(c&0x0F)` plus 3 is the repeat count
//!   (so 3..=18 repeats of one length in a single byte). The high nibble is
//!   never 0 (that would collide with the literal commands), so zero runs
//!   use the dedicated `0xF2` command below.
//! * `0xF0` — a **long run of zeros**: the next byte `k` encodes
//!   `k + 19` consecutive absent symbols (19..=274). Used to skip large
//!   gaps in the alphabet compactly.
//! * `0xF1` — a **long run of a length**: next byte is the length value
//!   (1..=15), the byte after is `k`, meaning `k + 19` repeats (19..=274).
//! * `0xF2` — a **short run of zeros**: the next byte `k` (0..=15) encodes
//!   `k + 3` consecutive absent symbols (3..=18).
//!
//! The decoder consumes commands until exactly 256 lengths have been
//! produced; a table that over- or under-fills 256, contains a length
//! `> 15`, or whose lengths violate the Kraft inequality is rejected as
//! [`Error::Corrupt`].
//!
//! ## Single-symbol input
//!
//! When the input is one distinct byte repeated, that byte is assigned a
//! 1-bit code (the degenerate Huffman case). The payload is then one bit
//! per input byte, i.e. `ceil(len/8)` bytes — a ~8× shrink. That code is the
//! bit `0`, so the payload is all zero bytes, and the decoder requires
//! exactly that.

#![cfg_attr(docsrs, doc(cfg(feature = "huffman")))]

use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Algorithm, RawDecoder, RawEncoder, RawProgress};

/// Maximum Huffman code length, in bits. Matches the deflate cap so the
/// 4-bit nibble table encoding is always sufficient (a 256-symbol alphabet
/// fits comfortably under a 15-bit length limit).
const MAX_CODE_LEN: u8 = 15;

/// Zero-sized marker type implementing [`Algorithm`] for the standalone
/// canonical Huffman codec.
#[derive(Debug, Clone, Copy, Default)]
pub struct Huffman;

impl Algorithm for Huffman {
    const NAME: &'static str = "huffman";
    type Encoder = Encoder;
    type Decoder = Decoder;
    type EncoderConfig = ();
    type DecoderConfig = ();
    fn encoder_with(_: ()) -> Encoder {
        Encoder::new()
    }
    fn decoder_with(_: ()) -> Decoder {
        Decoder::new()
    }
}

// ─── LEB128 varint ────────────────────────────────────────────────────────

fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Read a LEB128 varint, returning the value and the number of bytes
/// consumed. Rejects overlong encodings (would shift past 64 bits) and
/// truncated input as [`Error::Corrupt`].
fn read_varint(buf: &[u8]) -> Result<(u64, usize), Error> {
    let mut v: u64 = 0;
    let mut shift = 0u32;
    for (i, &byte) in buf.iter().enumerate() {
        if shift >= 64 {
            return Err(Error::Corrupt);
        }
        v |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok((v, i + 1));
        }
        shift += 7;
    }
    Err(Error::Corrupt)
}

// ─── code-length table (de)serialisation ──────────────────────────────────

/// RLE-encode the 256-entry code-length array per the scheme documented at
/// the module level.
fn encode_lengths(lengths: &[u8; 256], out: &mut Vec<u8>) {
    let mut i = 0usize;
    while i < 256 {
        let val = lengths[i];
        // Count the run of identical values starting at `i`.
        let mut run = 1usize;
        while i + run < 256 && lengths[i + run] == val {
            run += 1;
        }
        i += run;

        if val == 0 {
            // Absent symbols: emit long-zero runs first, then a short tail.
            while run >= 19 {
                let k = (run - 19).min(255);
                out.push(0xF0);
                out.push(k as u8);
                run -= k + 19;
            }
            emit_short(out, 0, run);
        } else {
            while run >= 19 {
                let k = (run - 19).min(255);
                out.push(0xF1);
                out.push(val);
                out.push(k as u8);
                run -= k + 19;
            }
            emit_short(out, val, run);
        }
    }
}

/// Emit `count` (0..=18) repeats of `val` using literal / short-run commands.
fn emit_short(out: &mut Vec<u8>, val: u8, count: usize) {
    let mut left = count;
    while left > 0 {
        if left >= 3 {
            let n = left.min(18);
            if val == 0 {
                // Zero runs can't use the high-nibble form (would collide
                // with literal commands), so use the dedicated 0xF2 command.
                out.push(0xF2);
                out.push((n - 3) as u8);
                left -= n;
            } else if val <= 14 {
                // High nibble = length value (1..=14). Low nibble = count-3.
                out.push((val << 4) | ((n - 3) as u8));
                left -= n;
            } else {
                // val == 15: no short-run form (0xF* reserved), emit a literal.
                out.push(val); // 0x0F
                left -= 1;
            }
        } else {
            out.push(val); // literal 0x00..=0x0F
            left -= 1;
        }
    }
}

/// Decode the RLE code-length table into a fresh `[u8; 256]`, returning the
/// number of input bytes consumed. Rejects malformed tables as
/// [`Error::Corrupt`].
fn decode_lengths(buf: &[u8]) -> Result<([u8; 256], usize), Error> {
    let mut lengths = [0u8; 256];
    let mut pos = 0usize; // index into output (0..=256)
    let mut i = 0usize; // index into input

    while pos < 256 {
        let c = *buf.get(i).ok_or(Error::Corrupt)?;
        i += 1;
        match c {
            0x00..=0x0F => {
                lengths[pos] = c;
                pos += 1;
            }
            0xF0 => {
                let k = *buf.get(i).ok_or(Error::Corrupt)? as usize;
                i += 1;
                let count = k + 19;
                if pos + count > 256 {
                    return Err(Error::Corrupt);
                }
                // zeros: already zero-initialised; just advance.
                pos += count;
            }
            0xF1 => {
                let val = *buf.get(i).ok_or(Error::Corrupt)?;
                i += 1;
                let k = *buf.get(i).ok_or(Error::Corrupt)? as usize;
                i += 1;
                if val == 0 || val > MAX_CODE_LEN {
                    return Err(Error::Corrupt);
                }
                let count = k + 19;
                if pos + count > 256 {
                    return Err(Error::Corrupt);
                }
                for slot in &mut lengths[pos..pos + count] {
                    *slot = val;
                }
                pos += count;
            }
            0xF2 => {
                let k = *buf.get(i).ok_or(Error::Corrupt)? as usize;
                i += 1;
                let count = k + 3;
                if pos + count > 256 {
                    return Err(Error::Corrupt);
                }
                // zeros: already zero-initialised; just advance.
                pos += count;
            }
            // Short run: high nibble = value (1..=14), low nibble = count-3.
            _ => {
                let val = c >> 4;
                let count = (c & 0x0F) as usize + 3;
                // val is 1..=14 here by construction (0xF0/0xF1 handled above,
                // 0xFE/0xFF would give val==15 which the encoder never emits;
                // accept and let Kraft validation reject if inconsistent).
                if pos + count > 256 {
                    return Err(Error::Corrupt);
                }
                for slot in &mut lengths[pos..pos + count] {
                    *slot = val;
                }
                pos += count;
            }
        }
    }

    Ok((lengths, i))
}

// ─── length-limited canonical Huffman (self-contained package-merge) ──────

/// Compute optimal code lengths bounded by `max_length` for `freqs` via the
/// Larmore–Hirschberg package-merge algorithm. `out[i] == 0` iff
/// `freqs[i] == 0`; otherwise `1 ≤ out[i] ≤ max_length`. Single-symbol
/// alphabets get a 1-bit code (the degenerate case).
///
/// Self-contained reimplementation (so the `huffman` feature does not pull
/// in the deflate-gated `crate::huffman`).
fn length_limited_lengths(freqs: &[u32; 256], max_length: u8) -> [u8; 256] {
    let mut out = [0u8; 256];

    // Coins: (freq, symbol) for present symbols, ascending by frequency.
    let mut coins: Vec<(u32, u16)> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| if f > 0 { Some((f, i as u16)) } else { None })
        .collect();
    let n = coins.len();
    if n == 0 {
        return out;
    }
    if n == 1 {
        out[coins[0].1 as usize] = 1;
        return out;
    }
    coins.sort_by_key(|&(f, _)| f);

    // Pool of package-merge elements. A coin references a symbol; a pair
    // references two pool indices.
    #[derive(Clone, Copy)]
    enum Kind {
        Coin(u16),
        Pair(u32, u32),
    }
    struct Elem {
        cost: u64,
        kind: Kind,
    }
    let mut pool: Vec<Elem> = Vec::with_capacity(n * (max_length as usize) * 2 + 8);

    // Deepest level: one coin per symbol, ascending.
    let mut current: Vec<u32> = Vec::with_capacity(2 * n);
    for &(f, sym) in &coins {
        pool.push(Elem {
            cost: f as u64,
            kind: Kind::Coin(sym),
        });
        current.push((pool.len() - 1) as u32);
    }

    for _ in 1..max_length {
        // Pair consecutive entries into packages.
        let mut packages: Vec<u32> = Vec::with_capacity(current.len() / 2);
        let mut i = 0;
        while i + 1 < current.len() {
            let a = current[i];
            let b = current[i + 1];
            let cost = pool[a as usize].cost + pool[b as usize].cost;
            pool.push(Elem {
                cost,
                kind: Kind::Pair(a, b),
            });
            packages.push((pool.len() - 1) as u32);
            i += 2;
        }

        // Fresh coins for this level.
        let coin_start = pool.len();
        for &(f, sym) in &coins {
            pool.push(Elem {
                cost: f as u64,
                kind: Kind::Coin(sym),
            });
        }
        let fresh: Vec<u32> = (coin_start..pool.len()).map(|i| i as u32).collect();

        // Merge two cost-sorted lists.
        let mut merged: Vec<u32> = Vec::with_capacity(fresh.len() + packages.len());
        let (mut ci, mut pi) = (0usize, 0usize);
        while ci < fresh.len() && pi < packages.len() {
            if pool[fresh[ci] as usize].cost <= pool[packages[pi] as usize].cost {
                merged.push(fresh[ci]);
                ci += 1;
            } else {
                merged.push(packages[pi]);
                pi += 1;
            }
        }
        merged.extend_from_slice(&fresh[ci..]);
        merged.extend_from_slice(&packages[pi..]);
        current = merged;
    }

    // Take the 2n-2 smallest level-1 items; each Coin reached contributes
    // one bit to its symbol's length.
    let pick = 2 * n - 2;
    let mut stack: Vec<u32> = Vec::with_capacity(32);
    for &root in &current[..pick] {
        stack.clear();
        stack.push(root);
        while let Some(idx) = stack.pop() {
            match pool[idx as usize].kind {
                Kind::Coin(sym) => out[sym as usize] += 1,
                Kind::Pair(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
            }
        }
    }

    out
}

// ─── canonical code build (self-contained, MSB-first) ─────────────────────

/// Build the canonical MSB-first code value for each symbol from its code
/// length, per RFC 1951 §3.2.2. `codes[i]` is meaningful only when
/// `lengths[i] > 0`.
fn canonical_codes(lengths: &[u8; 256]) -> [u16; 256] {
    let mut count = [0u32; 16];
    for &len in lengths.iter() {
        if len > 0 {
            count[len as usize] += 1;
        }
    }
    let mut next_code = [0u32; 16];
    let mut code: u32 = 0;
    for bits in 1..=15usize {
        code = (code + count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut codes = [0u16; 256];
    for (i, &len) in lengths.iter().enumerate() {
        if len > 0 {
            codes[i] = next_code[len as usize] as u16;
            next_code[len as usize] += 1;
        }
    }
    codes
}

/// A canonical decode table: counts per length, the symbols in canonical
/// order, and the first code value at each length. Validates the Kraft
/// inequality at build time so [`decode_stream`] can trust the table.
struct CanonicalTable {
    counts: [u16; 16],
    first_code: [u32; 16],
    first_idx: [u16; 16],
    symbols: Vec<u16>,
    max_length: u8,
    /// The single symbol when the tree is degenerate (one 1-bit code).
    single: Option<u16>,
}

impl CanonicalTable {
    fn from_lengths(lengths: &[u8; 256]) -> Result<Self, Error> {
        let mut counts = [0u16; 16];
        let mut max_length = 0u8;
        let mut present = 0usize;
        for &len in lengths.iter() {
            if len > MAX_CODE_LEN {
                return Err(Error::Corrupt);
            }
            if len > 0 {
                counts[len as usize] += 1;
                present += 1;
                if len > max_length {
                    max_length = len;
                }
            }
        }

        if present == 0 {
            // No symbols: only valid for an empty stream, which never reaches
            // here (the encoder writes no table for empty input). Reject.
            return Err(Error::Corrupt);
        }

        // Degenerate single-symbol tree: exactly one symbol, 1-bit code.
        let single = if present == 1 {
            if counts[1] != 1 {
                return Err(Error::Corrupt);
            }
            let sym = lengths
                .iter()
                .position(|&l| l > 0)
                .expect("present == 1 guarantees one nonzero length") as u16;
            Some(sym)
        } else {
            None
        };

        // Kraft inequality: Σ counts[l] · 2^(15-l) compared against 2^15.
        // For a complete code (more than one symbol) we require equality so
        // the decoder can never encounter an undefined code; the encoder
        // always produces complete codes. The single-symbol 1-bit code is
        // the documented incomplete exception (kraft == 2^14).
        let mut kraft: u32 = 0;
        for l in 1..=15u32 {
            kraft += (counts[l as usize] as u32) << (15 - l);
        }
        if single.is_none() && kraft != (1 << 15) {
            return Err(Error::Corrupt);
        }

        let mut first_code = [0u32; 16];
        let mut first_idx = [0u16; 16];
        let mut code: u32 = 0;
        let mut idx: u16 = 0;
        for l in 1..=15usize {
            code <<= 1;
            first_code[l] = code;
            first_idx[l] = idx;
            code += counts[l] as u32;
            idx += counts[l];
        }

        let mut symbols = vec![0u16; present];
        let mut next = first_idx;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                symbols[next[len as usize] as usize] = sym as u16;
                next[len as usize] += 1;
            }
        }

        Ok(Self {
            counts,
            first_code,
            first_idx,
            symbols,
            max_length,
            single,
        })
    }
}

// ─── MSB-first bit writer / reader (self-contained) ───────────────────────

struct BitWriter {
    out: Vec<u8>,
    /// Pending bits, right-aligned; fewer than 32 between writes.
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    fn with_capacity(n: usize) -> Self {
        Self {
            out: Vec::with_capacity(n),
            acc: 0,
            nbits: 0,
        }
    }

    /// Write the low `len` bits of `code`, MSB-first.
    #[inline(always)]
    fn write(&mut self, code: u16, len: u8) {
        let len = len as u32;
        let code = code as u64 & ((1u64 << len) - 1);
        self.acc = (self.acc << len) | code;
        self.nbits += len;
        if self.nbits >= 32 {
            self.nbits -= 32;
            self.out
                .extend_from_slice(&((self.acc >> self.nbits) as u32).to_be_bytes());
        }
    }

    /// Flush any partial byte, padding with zero bits.
    fn finish(mut self) -> Vec<u8> {
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.out.push((self.acc >> self.nbits) as u8);
        }
        if self.nbits > 0 {
            self.out.push((self.acc << (8 - self.nbits)) as u8);
        }
        self.out
    }
}

// ─── core transforms ──────────────────────────────────────────────────────

/// Scale exact `u64` symbol counts down to the `u32` weights the code-length
/// construction works with.
///
/// Counts that already fit are returned unchanged, so the code built for any
/// input shorter than 4 GiB is exactly what it always was. Otherwise every
/// count is shifted right by the same amount — just enough for the largest to
/// fit — which preserves their relative order and (to within rounding) their
/// ratios. A nonzero count never scales to zero: a symbol that occurs in the
/// input must keep a code.
fn scale_freqs(counts: &[u64; 256]) -> [u32; 256] {
    let max = counts.iter().copied().max().unwrap_or(0);
    let shift = (u64::BITS - max.leading_zeros()).saturating_sub(u32::BITS);
    let mut out = [0u32; 256];
    for (slot, &count) in out.iter_mut().zip(counts.iter()) {
        if count != 0 {
            // `count >> shift` fits: `max >> shift` does, by choice of shift.
            *slot = ((count >> shift) as u32).max(1);
        }
    }
    out
}

/// Encode `input` into a complete self-delimiting Huffman stream.
fn encode_stream(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    write_varint(&mut out, input.len() as u64);

    if input.is_empty() {
        return out;
    }

    // Frequencies. Counted in `u64`: a `u32` counter wraps (or panics, with
    // overflow checks on) once a byte value occurs 2^32 times, and a count
    // that wraps to exactly 0 would drop the symbol from the code.
    let mut counts = [0u64; 256];
    for &b in input {
        counts[b as usize] += 1;
    }
    let freqs = scale_freqs(&counts);

    // Length-limited canonical lengths (single-symbol → 1-bit code).
    let lengths = length_limited_lengths(&freqs, MAX_CODE_LEN);
    encode_lengths(&lengths, &mut out);

    let codes = canonical_codes(&lengths);
    let bits: u64 = counts
        .iter()
        .zip(lengths.iter())
        .map(|(&c, &l)| c * l as u64)
        .sum();
    let mut bw = BitWriter::with_capacity(bits.div_ceil(8).min(usize::MAX as u64) as usize + 8);
    for &b in input {
        let s = b as usize;
        bw.write(codes[s], lengths[s]);
    }
    out.extend_from_slice(&bw.finish());
    out
}

/// Most output bytes [`decode_stream`] reserves before it has decoded
/// anything; beyond this the buffer grows with the output actually produced.
const MAX_PREALLOC: usize = 64 * 1024;

/// Convert a stream's declared output length to `usize`, rejecting one no
/// allocation on this target could hold (more than `isize::MAX` bytes).
///
/// On 64-bit targets the payload-size bound already rules such lengths out;
/// on 32-bit targets a few hundred MiB of input can legitimately declare
/// more than `isize::MAX` bytes, which would otherwise truncate in an `as`
/// cast or panic with `capacity overflow`. Such a stream is well-formed but
/// cannot be decoded here, hence [`Error::Unsupported`].
fn checked_output_len(declared: u64) -> Result<usize, Error> {
    match usize::try_from(declared) {
        Ok(n) if n <= isize::MAX as usize => Ok(n),
        _ => Err(Error::Unsupported),
    }
}

/// Decode a self-delimiting Huffman stream back into the original bytes,
/// refusing a stream that declares more than `output_limit` of them before
/// decoding anything.
fn decode_stream(input: &[u8], output_limit: u64) -> Result<Vec<u8>, Error> {
    let (orig_len, vlen) = read_varint(input)?;
    if orig_len > output_limit {
        return Err(Error::OutputLimitExceeded);
    }
    let mut rest = &input[vlen..];

    if orig_len == 0 {
        // An empty stream is the length varint and nothing else.
        if !rest.is_empty() {
            return Err(Error::Corrupt);
        }
        return Ok(Vec::new());
    }

    let (lengths, consumed) = decode_lengths(rest)?;
    rest = &rest[consumed..];

    let table = CanonicalTable::from_lengths(&lengths)?;
    // Every symbol costs at least one payload bit (the single-symbol case
    // too: the encoder writes `ceil(len/8)` payload bytes), so a declared
    // length beyond the payload's bit count is corrupt. Checked before
    // allocating so a hostile header can't demand a huge buffer (or trip
    // `capacity overflow`) from a few input bytes.
    if orig_len > (rest.len() as u64).saturating_mul(8) {
        return Err(Error::UnexpectedEnd);
    }

    // Degenerate single-symbol stream: every code is the one bit `0` (the
    // canonical code of a lone 1-bit symbol), so the payload is exactly
    // `ceil(len/8)` zero bytes — the symbols and the zero padding alike.
    // Anything else (stray bits, extra bytes) is not something the encoder
    // produces and is rejected rather than silently ignored.
    if let Some(sym) = table.single {
        if rest.len() as u64 != orig_len.div_ceil(8) || rest.iter().any(|&b| b != 0) {
            return Err(Error::Corrupt);
        }
        let mut out = Vec::new();
        out.resize(checked_output_len(orig_len)?, sym as u8);
        return Ok(out);
    }

    // The declared length is attacker-controlled and so far only known to be
    // at most 8× the payload: reserve a modest amount up front and let the
    // buffer grow as symbols are actually decoded.
    let orig_len = checked_output_len(orig_len)?;
    let mut out = Vec::with_capacity(orig_len.min(MAX_PREALLOC));

    let max = table.max_length as u32;

    // Build a single-level decode table indexed by the next `max` bits: each
    // canonical code of length `L` owns the `2^(max-L)` slots whose top `L`
    // bits equal the code, so one peek + lookup decodes a symbol in O(1)
    // instead of walking the code bit-by-bit. Each entry packs the code length
    // in the high byte and the symbol in the low byte, so a symbol lookup
    // touches a single `u16` (one cache line) rather than two parallel arrays.
    // A zero entry (`len == 0`) marks an index no complete code reaches (never
    // happens for a valid table).
    let tsize = 1usize << max;
    let mut dec_tbl = alloc::vec![0u16; tsize];
    for length in 1..=max as usize {
        let count = table.counts[length] as u32;
        if count == 0 {
            continue;
        }
        let first = table.first_code[length];
        let fidx = table.first_idx[length] as u32;
        let shift = max - length as u32;
        for j in 0..count {
            let sym = table.symbols[(fidx + j) as usize];
            let entry = ((length as u16) << 8) | sym;
            let base = ((first + j) as usize) << shift;
            for slot in &mut dec_tbl[base..base + (1usize << shift)] {
                *slot = entry;
            }
        }
    }

    // Decode with a left-aligned 64-bit bit accumulator refilled 8 bytes at a
    // time. `acc` holds `have` valid bits at the top (MSB-first); everything
    // below is zero, so a short tail reads as zero-padded — matching the old
    // per-symbol window assembly but without rebuilding it every symbol.
    let data = rest;
    let mut acc: u64 = 0;
    let mut have: u32 = 0;
    let mut pos = 0usize; // next byte in `data` to load
    let shift0 = 64 - max;

    // A second table over the next `fb` bits that resolves one or two whole
    // codes at once (entry: first symbol, second symbol, symbol count in
    // bits 16..18, bits used in bits 20..25; count 0 means the first code
    // is longer than `fb` bits).
    let fb = max.min(11);
    let mut pair_tbl = alloc::vec![0u32; 1usize << fb];
    for (i, slot) in pair_tbl.iter_mut().enumerate() {
        let i = i as u32;
        let lookup = |bits: u32| dec_tbl[(bits << (max - fb)) as usize];
        let e1 = lookup(i);
        let l1 = (e1 >> 8) as u32;
        if l1 == 0 || l1 > fb {
            continue;
        }
        let rest = (i << l1) & ((1 << fb) - 1);
        let e2 = lookup(rest);
        let l2 = (e2 >> 8) as u32;
        *slot = if l2 != 0 && l1 + l2 <= fb {
            (e1 & 0xff) as u32 | ((e2 & 0xff) as u32) << 8 | 2 << 16 | (l1 + l2) << 20
        } else {
            (e1 & 0xff) as u32 | 1 << 16 | l1 << 20
        };
    }
    let fshift = 64 - fb;
    // Pairs only pay when two codes often fit the `fb` bits: when the
    // payload averages at most six bits a symbol.
    let use_pairs = (data.len() as u64) * 8 <= orig_len as u64 * 6;

    // Bulk: while eight payload bytes remain, refill a word at a time; the
    // bits buffered are then all real (at least 56), enough for the two
    // lookups (at most 30 bits) after each refill, which therefore need no
    // truncation check.
    //
    // The symbols go into `out` at `o`, both bytes of a pair entry written
    // whatever its count, so `out` is kept zero-filled ahead of `o` (grown
    // as the output actually materialises) and cut back after.
    let mut o = 0usize;
    out.resize(out.capacity(), 0);
    while pos + 8 <= data.len() && orig_len - o >= 4 {
        if out.len() - o < 4 {
            // `out.len() < o + 4 <= orig_len` here.
            let grow = out.len().max(4).min(orig_len + 4 - out.len());
            out.resize(out.len() + grow, 0);
        }
        let w = u64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
        acc |= w >> have;
        let take = (63 - have) >> 3;
        pos += take as usize;
        have += take * 8;
        if !use_pairs {
            // Long codes on average: three single lookups (at most 45 bits).
            for _ in 0..3 {
                let entry = dec_tbl[(acc >> shift0) as usize];
                let len = (entry >> 8) as u32;
                if len == 0 {
                    return Err(Error::Corrupt);
                }
                out[o] = entry as u8;
                o += 1;
                acc <<= len;
                have -= len;
            }
            continue;
        }
        for _ in 0..2 {
            let e = pair_tbl[(acc >> fshift) as usize];
            let (n, used) = if e != 0 {
                out[o] = e as u8;
                out[o + 1] = (e >> 8) as u8;
                ((e >> 16 & 3) as usize, e >> 20)
            } else {
                let entry = dec_tbl[(acc >> shift0) as usize];
                let len = (entry >> 8) as u32;
                if len == 0 {
                    return Err(Error::Corrupt);
                }
                out[o] = entry as u8;
                (1, len)
            };
            o += n;
            acc <<= used;
            have -= used;
        }
    }
    out.truncate(o);
    // Bits below `have` may hold the next payload bytes (the next refill
    // would OR them in again); the tail below wants them clear.
    acc &= u64::MAX.checked_shl(64 - have).unwrap_or(0);

    while out.len() < orig_len {
        while have <= 56 && pos < data.len() {
            acc |= (data[pos] as u64) << (56 - have);
            have += 8;
            pos += 1;
        }
        let entry = dec_tbl[(acc >> shift0) as usize];
        let len = (entry >> 8) as u32;
        // A valid complete tree fills every slot, so `len == 0` only occurs on a
        // corrupt table; a code longer than the bits left means truncation.
        if len == 0 {
            return Err(Error::Corrupt);
        }
        // Bits remaining from the current cursor to the end of the stream.
        let remaining = have as usize + (data.len() - pos) * 8;
        if len as usize > remaining {
            return Err(Error::UnexpectedEnd);
        }
        out.push(entry as u8);
        acc <<= len;
        have -= len;
    }

    // The stream must end here: every payload byte loaded, and what is left
    // in the accumulator is only the final byte's padding — fewer than 8
    // bits, all zero (`acc` is zero below its `have` valid bits, so testing
    // the whole word tests exactly those). Trailing bytes or nonzero padding
    // are not something the encoder produces.
    if pos != data.len() || have >= 8 || acc != 0 {
        return Err(Error::Corrupt);
    }

    Ok(out)
}

// ─── encoder ──────────────────────────────────────────────────────────────

/// Streaming canonical-Huffman encoder.
///
/// Buffers all input (the code is built from whole-stream statistics, so
/// no byte can be emitted until the input ends), transforms at
/// `raw_finish`, then drains. Memory is
/// `O(input)`.
#[derive(Debug)]
pub struct Encoder {
    input: Vec<u8>,
    output: Vec<u8>,
    cursor: usize,
    finalized: bool,
}

impl Encoder {
    /// Construct a fresh encoder.
    pub const fn new() -> Self {
        Self {
            input: Vec::new(),
            output: Vec::new(),
            cursor: 0,
            finalized: false,
        }
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], _output: &mut [u8]) -> Result<RawProgress, Error> {
        self.input.extend_from_slice(input);
        Ok(RawProgress {
            consumed: input.len(),
            written: 0,
            done: false,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if !self.finalized {
            self.output = encode_stream(&self.input);
            self.finalized = true;
        }
        let remaining = self.output.len() - self.cursor;
        let take = remaining.min(output.len());
        output[..take].copy_from_slice(&self.output[self.cursor..self.cursor + take]);
        self.cursor += take;
        Ok(RawProgress {
            consumed: 0,
            written: take,
            done: self.cursor >= self.output.len(),
        })
    }

    fn raw_reset(&mut self) {
        self.input.clear();
        self.output.clear();
        self.cursor = 0;
        self.finalized = false;
    }
}

// ─── decoder ──────────────────────────────────────────────────────────────

/// Streaming canonical-Huffman decoder.
///
/// Buffers the whole compressed stream (the payload is a single MSB-first
/// bitstream that can't be resumed across `decode` calls without a
/// resumable bit-reader state machine), decodes once the stream ends, then
/// drains the decoded bytes. Output is bounded by the in-stream length
/// header, so a crafted small input cannot expand without limit.
///
/// With an output limit set
/// ([`Decoder::set_output_limit`](crate::Decoder::set_output_limit), which
/// [`LimitedDecoder`](crate::limit::LimitedDecoder) calls), a stream whose
/// length header declares more than the limit is refused with
/// [`Error::OutputLimitExceeded`] by the `decode` call that completes the
/// header varint, before the stream is buffered or anything is decoded.
#[derive(Debug)]
pub struct Decoder {
    input: Vec<u8>,
    output: Vec<u8>,
    cursor: usize,
    decoded: bool,
    /// Most bytes the caller will take; `u64::MAX` means no limit.
    /// Configuration: survives `reset`.
    output_limit: u64,
    /// The length varint has been looked at against `output_limit` (or is
    /// malformed, which `finish` reports).
    header_checked: bool,
    /// The stream declares more than `output_limit`; every call fails
    /// until `reset`.
    over_limit: bool,
}

impl Decoder {
    /// Construct a fresh decoder.
    pub const fn new() -> Self {
        Self {
            input: Vec::new(),
            output: Vec::new(),
            cursor: 0,
            decoded: false,
            output_limit: u64::MAX,
            header_checked: false,
            over_limit: false,
        }
    }

    /// Check the stream's declared length against the output limit as soon
    /// as the varint is complete, looking at the bytes already buffered
    /// followed by `incoming` (which is not buffered yet).
    fn check_header(&mut self, incoming: &[u8]) -> Result<(), Error> {
        if self.over_limit {
            return Err(Error::OutputLimitExceeded);
        }
        if self.header_checked || self.output_limit == u64::MAX {
            return Ok(());
        }
        // A u64 varint is at most 10 bytes; with 11 in hand a failure to
        // parse means it is malformed, not merely incomplete.
        let mut head = [0u8; 11];
        let mut n = 0;
        for &b in self.input.iter().chain(incoming).take(head.len()) {
            head[n] = b;
            n += 1;
        }
        match read_varint(&head[..n]) {
            Ok((declared, _)) => {
                if declared > self.output_limit {
                    self.over_limit = true;
                    return Err(Error::OutputLimitExceeded);
                }
                self.header_checked = true;
            }
            // Malformed: `finish` reports it, as it does without a limit.
            Err(_) if n == head.len() => self.header_checked = true,
            // Varint not complete yet: look again when more input arrives.
            Err(_) => {}
        }
        Ok(())
    }

    fn drain(&mut self, output: &mut [u8]) -> RawProgress {
        let remaining = self.output.len() - self.cursor;
        let take = remaining.min(output.len());
        output[..take].copy_from_slice(&self.output[self.cursor..self.cursor + take]);
        self.cursor += take;
        RawProgress {
            consumed: 0,
            written: take,
            done: self.cursor >= self.output.len(),
        }
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if !self.decoded {
            // Before buffering: a stream over the limit is not worth keeping.
            self.check_header(input)?;
            self.input.extend_from_slice(input);
            return Ok(RawProgress {
                consumed: input.len(),
                written: 0,
                done: false,
            });
        }
        Ok(self.drain(output))
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.over_limit {
            return Err(Error::OutputLimitExceeded);
        }
        if !self.decoded {
            self.output = decode_stream(&self.input, self.output_limit)?;
            self.decoded = true;
        }
        Ok(self.drain(output))
    }

    fn raw_reset(&mut self) {
        self.input.clear();
        self.output.clear();
        self.cursor = 0;
        self.decoded = false;
        // `output_limit` is configuration and is kept.
        self.header_checked = false;
        self.over_limit = false;
    }

    fn raw_set_output_limit(&mut self, max_output_bytes: u64) {
        self.output_limit = max_output_bytes;
        // Look at the header again under the new limit.
        self.header_checked = false;
    }
}

#[cfg(test)]
mod limit_tests;
#[cfg(test)]
mod tests;
