//! HPACK string Huffman coding — RFC 7541 §5.2, table from Appendix B.
//!
//! This is the "h2 huffman" primitive: a fixed canonical Huffman code over
//! 257 symbols (the 256 byte values plus a 30-bit EOS used only for
//! padding). Strings are coded MSB-first; the final byte is padded with the
//! most-significant bits of the EOS code (all `1`s).
//!
//! The codec wrapper [`Http2Huffman`] exposes this primitive through the
//! crate's uniform [`Encoder`](crate::Encoder) / [`Decoder`](crate::Decoder)
//! traits (encode = compress a byte string, decode = expand one). The full
//! HPACK header codec lives in the parent module.
//!
//! Clean-room: the code table is transcribed from RFC 7541 Appendix B.

extern crate alloc;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Algorithm, RawDecoder, RawEncoder, RawProgress};

/// Number of real symbols (byte values 0..=255); index 256 is EOS.
const EOS: u16 = 256;

/// `(code, bit_length)` for symbols 0..=256, transcribed from RFC 7541
/// Appendix B. Index = symbol; entry 256 is the EOS marker.
#[rustfmt::skip]
pub(crate) const CODES: [(u32, u8); 257] = [
    (0x1ff8, 13), (0x7fffd8, 23), (0xfffffe2, 28), (0xfffffe3, 28),
    (0xfffffe4, 28), (0xfffffe5, 28), (0xfffffe6, 28), (0xfffffe7, 28),
    (0xfffffe8, 28), (0xffffea, 24), (0x3ffffffc, 30), (0xfffffe9, 28),
    (0xfffffea, 28), (0x3ffffffd, 30), (0xfffffeb, 28), (0xfffffec, 28),
    (0xfffffed, 28), (0xfffffee, 28), (0xfffffef, 28), (0xffffff0, 28),
    (0xffffff1, 28), (0xffffff2, 28), (0x3ffffffe, 30), (0xffffff3, 28),
    (0xffffff4, 28), (0xffffff5, 28), (0xffffff6, 28), (0xffffff7, 28),
    (0xffffff8, 28), (0xffffff9, 28), (0xffffffa, 28), (0xffffffb, 28),
    (0x14, 6), (0x3f8, 10), (0x3f9, 10), (0xffa, 12),
    (0x1ff9, 13), (0x15, 6), (0xf8, 8), (0x7fa, 11),
    (0x3fa, 10), (0x3fb, 10), (0xf9, 8), (0x7fb, 11),
    (0xfa, 8), (0x16, 6), (0x17, 6), (0x18, 6),
    (0x0, 5), (0x1, 5), (0x2, 5), (0x19, 6),
    (0x1a, 6), (0x1b, 6), (0x1c, 6), (0x1d, 6),
    (0x1e, 6), (0x1f, 6), (0x5c, 7), (0xfb, 8),
    (0x7ffc, 15), (0x20, 6), (0xffb, 12), (0x3fc, 10),
    (0x1ffa, 13), (0x21, 6), (0x5d, 7), (0x5e, 7),
    (0x5f, 7), (0x60, 7), (0x61, 7), (0x62, 7),
    (0x63, 7), (0x64, 7), (0x65, 7), (0x66, 7),
    (0x67, 7), (0x68, 7), (0x69, 7), (0x6a, 7),
    (0x6b, 7), (0x6c, 7), (0x6d, 7), (0x6e, 7),
    (0x6f, 7), (0x70, 7), (0x71, 7), (0x72, 7),
    (0xfc, 8), (0x73, 7), (0xfd, 8), (0x1ffb, 13),
    (0x7fff0, 19), (0x1ffc, 13), (0x3ffc, 14), (0x22, 6),
    (0x7ffd, 15), (0x3, 5), (0x23, 6), (0x4, 5),
    (0x24, 6), (0x5, 5), (0x25, 6), (0x26, 6),
    (0x27, 6), (0x6, 5), (0x74, 7), (0x75, 7),
    (0x28, 6), (0x29, 6), (0x2a, 6), (0x7, 5),
    (0x2b, 6), (0x76, 7), (0x2c, 6), (0x8, 5),
    (0x9, 5), (0x2d, 6), (0x77, 7), (0x78, 7),
    (0x79, 7), (0x7a, 7), (0x7b, 7), (0x7ffe, 15),
    (0x7fc, 11), (0x3ffd, 14), (0x1ffd, 13), (0xffffffc, 28),
    (0xfffe6, 20), (0x3fffd2, 22), (0xfffe7, 20), (0xfffe8, 20),
    (0x3fffd3, 22), (0x3fffd4, 22), (0x3fffd5, 22), (0x7fffd9, 23),
    (0x3fffd6, 22), (0x7fffda, 23), (0x7fffdb, 23), (0x7fffdc, 23),
    (0x7fffdd, 23), (0x7fffde, 23), (0xffffeb, 24), (0x7fffdf, 23),
    (0xffffec, 24), (0xffffed, 24), (0x3fffd7, 22), (0x7fffe0, 23),
    (0xffffee, 24), (0x7fffe1, 23), (0x7fffe2, 23), (0x7fffe3, 23),
    (0x7fffe4, 23), (0x1fffdc, 21), (0x3fffd8, 22), (0x7fffe5, 23),
    (0x3fffd9, 22), (0x7fffe6, 23), (0x7fffe7, 23), (0xffffef, 24),
    (0x3fffda, 22), (0x1fffdd, 21), (0xfffe9, 20), (0x3fffdb, 22),
    (0x3fffdc, 22), (0x7fffe8, 23), (0x7fffe9, 23), (0x1fffde, 21),
    (0x7fffea, 23), (0x3fffdd, 22), (0x3fffde, 22), (0xfffff0, 24),
    (0x1fffdf, 21), (0x3fffdf, 22), (0x7fffeb, 23), (0x7fffec, 23),
    (0x1fffe0, 21), (0x1fffe1, 21), (0x3fffe0, 22), (0x1fffe2, 21),
    (0x7fffed, 23), (0x3fffe1, 22), (0x7fffee, 23), (0x7fffef, 23),
    (0xfffea, 20), (0x3fffe2, 22), (0x3fffe3, 22), (0x3fffe4, 22),
    (0x7ffff0, 23), (0x3fffe5, 22), (0x3fffe6, 22), (0x7ffff1, 23),
    (0x3ffffe0, 26), (0x3ffffe1, 26), (0xfffeb, 20), (0x7fff1, 19),
    (0x3fffe7, 22), (0x7ffff2, 23), (0x3fffe8, 22), (0x1ffffec, 25),
    (0x3ffffe2, 26), (0x3ffffe3, 26), (0x3ffffe4, 26), (0x7ffffde, 27),
    (0x7ffffdf, 27), (0x3ffffe5, 26), (0xfffff1, 24), (0x1ffffed, 25),
    (0x7fff2, 19), (0x1fffe3, 21), (0x3ffffe6, 26), (0x7ffffe0, 27),
    (0x7ffffe1, 27), (0x3ffffe7, 26), (0x7ffffe2, 27), (0xfffff2, 24),
    (0x1fffe4, 21), (0x1fffe5, 21), (0x3ffffe8, 26), (0x3ffffe9, 26),
    (0xffffffd, 28), (0x7ffffe3, 27), (0x7ffffe4, 27), (0x7ffffe5, 27),
    (0xfffec, 20), (0xfffff3, 24), (0xfffed, 20), (0x1fffe6, 21),
    (0x3fffe9, 22), (0x1fffe7, 21), (0x1fffe8, 21), (0x7ffff3, 23),
    (0x3fffea, 22), (0x3fffeb, 22), (0x1ffffee, 25), (0x1ffffef, 25),
    (0xfffff4, 24), (0xfffff5, 24), (0x3ffffea, 26), (0x7ffff4, 23),
    (0x3ffffeb, 26), (0x7ffffe6, 27), (0x3ffffec, 26), (0x3ffffed, 26),
    (0x7ffffe7, 27), (0x7ffffe8, 27), (0x7ffffe9, 27), (0x7ffffea, 27),
    (0x7ffffeb, 27), (0xffffffe, 28), (0x7ffffec, 27), (0x7ffffed, 27),
    (0x7ffffee, 27), (0x7ffffef, 27), (0x7fffff0, 27), (0x3ffffee, 26),
    (0x3fffffff, 30),
];

#[cfg(test)]
const MAX_LEN: usize = 30;

// ─── table-driven decoder ────────────────────────────────────────────────
//
// Every codeword but EOS is a run of `k` one bits, a zero, then at most
// five more bits (checked when the tables are built), so `k` and the five
// bits after the zero name the symbol: [`LONG`] maps them to the symbol and
// its length, whatever the length (5..=28). EOS is the only codeword of 30
// ones. On top of that, [`ROOT`] resolves the next 12 bits at once — one or
// two whole short codewords, which is what text is made of.
//
// Both tables are built by `const fn`s into `static`s (2 KiB and 16 KiB):
// decoding a string allocates and initialises nothing but its output, so a
// header block of thousands of tiny Huffman strings stays cheap. (An
// earlier byte-wide machine was ~1.5 MB and was rebuilt on every `decode`
// call: a cheap CPU-exhaustion vector.)
//
// Every RFC 7541 §5.2 rejection (EOS symbol, over-long padding, non-`1`
// padding) is kept, and the output is that of a bit-at-a-time walk of the
// code (see the reference decoder in the tests).

/// Bits after the run of ones and its terminating zero that [`LONG`] looks
/// at.
const LONG_BITS: u32 = 5;
/// Leading-ones counts that start a codeword other than EOS (whose 30 ones
/// are handled apart).
const LONG_RUNS: usize = 30;
/// [`LONG`] entry: symbol in bits 0..8, code length in bits 8..13.
static LONG: [[u16; 1 << LONG_BITS]; LONG_RUNS] = build_long();

const fn build_long() -> [[u16; 1 << LONG_BITS]; LONG_RUNS] {
    let mut t = [[0u16; 1 << LONG_BITS]; LONG_RUNS];
    let mut sym = 0usize;
    while sym < EOS as usize {
        let (code, len) = CODES[sym];
        let len = len as u32;
        // Left-align the codeword in 32 bits.
        let v = code << (32 - len);
        let k = v.leading_ones();
        assert!(k < LONG_RUNS as u32);
        let rest_len = len - k - 1;
        assert!(rest_len <= LONG_BITS);
        let rest = if rest_len == 0 {
            0
        } else {
            code & ((1 << rest_len) - 1)
        };
        let base = (rest << (LONG_BITS - rest_len)) as usize;
        let mut fill = 0usize;
        while fill < (1 << (LONG_BITS - rest_len)) {
            assert!(t[k as usize][base + fill] == 0);
            t[k as usize][base + fill] = sym as u16 | (len as u16) << 8;
            fill += 1;
        }
        sym += 1;
    }
    // The code is complete: every slot names a codeword (so no lookup ever
    // yields a zero length).
    let mut k = 0usize;
    while k < LONG_RUNS {
        let mut i = 0usize;
        while i < (1 << LONG_BITS) {
            assert!(t[k][i] >> 8 != 0);
            i += 1;
        }
        k += 1;
    }
    t
}

/// The symbol and code length of the codeword at the top of `v` (left
/// aligned), or `None` if `v` starts with 30 ones (EOS). Bits beyond the
/// codeword are ignored.
#[inline(always)]
fn long_lookup(v: u64) -> Option<(u8, u32)> {
    let k = v.leading_ones();
    if k >= LONG_RUNS as u32 {
        return None;
    }
    let idx = ((v << (k + 1)) >> (64 - LONG_BITS)) as usize;
    let e = LONG[k as usize][idx];
    Some((e as u8, (e >> 8) as u32))
}

/// Width of the [`ROOT`] index.
const ROOT_BITS: u32 = 12;
/// [`ROOT`] entry: first symbol in bits 0..8, second in 8..16, bits used
/// in 16..21, number of symbols (0..=2) in 24..26. Zero symbols: the first
/// codeword is longer than [`ROOT_BITS`].
static ROOT: [u32; 1 << ROOT_BITS] = build_root();

const fn build_root() -> [u32; 1 << ROOT_BITS] {
    let long = build_long();
    let mut t = [0u32; 1 << ROOT_BITS];
    let mut i = 0usize;
    while i < (1 << ROOT_BITS) {
        // The index's bits, left-aligned, zeros after them.
        let mut v = (i as u64) << (64 - ROOT_BITS);
        let mut used = 0u32;
        let mut n = 0u32;
        let mut syms = 0u32;
        while n < 2 {
            let k = v.leading_ones();
            if k >= ROOT_BITS - used {
                break;
            }
            let idx = ((v << (k + 1)) >> (64 - LONG_BITS)) as usize;
            let e = long[k as usize][idx];
            let len = (e >> 8) as u32;
            // A codeword within the known bits is read correctly: the zeros
            // padding the index change neither the run of ones nor the bits
            // after its zero that a codeword this short spans.
            if used + len > ROOT_BITS {
                break;
            }
            syms |= ((e & 0xff) as u32) << (8 * n);
            used += len;
            v <<= len;
            n += 1;
        }
        t[i] = syms | used << 16 | n << 24;
        i += 1;
    }
    t
}

/// Canonical decode tables reconstructed from [`CODES`], retained only for
/// the canonicality self-test (which also underpins the decode tables' correctness).
#[cfg(test)]
struct DecodeTable {
    /// `first_code[len]` = numeric value of the first codeword of length
    /// `len` (1..=30).
    first_code: [u32; MAX_LEN + 1],
    /// Symbols ordered by (length asc, code asc).
    symbols: Vec<u16>,
}

#[cfg(test)]
impl DecodeTable {
    fn build() -> Self {
        let mut count = [0u32; MAX_LEN + 1];
        for &(_, len) in CODES.iter() {
            count[len as usize] += 1;
        }
        // Symbols sorted by length then symbol number. For a canonical code
        // (which Appendix B is) that is also code-ascending order.
        let mut symbols: Vec<u16> = Vec::with_capacity(CODES.len());
        for len in 1..=MAX_LEN {
            for (sym, &(_, l)) in CODES.iter().enumerate() {
                if l as usize == len {
                    symbols.push(sym as u16);
                }
            }
        }
        let mut first_code = [0u32; MAX_LEN + 1];
        let mut code = 0u32;
        for len in 1..=MAX_LEN {
            first_code[len] = code;
            code = (code + count[len]) << 1;
        }
        DecodeTable {
            first_code,
            symbols,
        }
    }
}

/// Huffman-encode `data` (RFC 7541 §5.2): each byte's codeword MSB-first,
/// final byte padded with EOS-prefix `1` bits.
pub fn encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    // Pending bits, right-aligned in `acc`; fewer than 32 between symbols.
    let mut acc: u64 = 0;
    let mut nbits: u32 = 0;
    for &b in data {
        let (code, len) = CODES[b as usize];
        acc = (acc << len) | code as u64;
        nbits += len as u32;
        if nbits >= 32 {
            nbits -= 32;
            out.extend_from_slice(&((acc >> nbits) as u32).to_be_bytes());
        }
    }
    while nbits >= 8 {
        nbits -= 8;
        out.push((acc >> nbits) as u8);
    }
    if nbits > 0 {
        // Pad the low (8 - nbits) bits with 1s (the MSBs of EOS).
        let pad = 8 - nbits;
        let byte = ((acc << pad) | ((1u64 << pad) - 1)) as u8;
        out.push(byte);
    }
    out
}

/// Number of bytes [`encode`] would produce for `data`, without allocating.
/// Used by the HPACK encoder to choose Huffman vs raw per RFC 7541 §5.2.
pub fn encoded_len(data: &[u8]) -> usize {
    let bits: usize = data.iter().map(|&b| CODES[b as usize].1 as usize).sum();
    bits.div_ceil(8)
}

/// The bulk decoding loop of [`decode`] checks every this many codewords
/// longer than [`ROOT`] resolves whether to switch to [`decode_mixed`].
const MIX_LONGS: usize = 16;
/// [`decode_mixed`] checks every this many symbols whether to switch back.
const MIX_SYMS: usize = 64;

/// Whether `longs` long codewords among `syms` symbols are an even enough
/// mix (between 1/2 and 7/8) for [`decode_mixed`].
#[inline(always)]
fn mixed(longs: usize, syms: usize) -> bool {
    longs * 2 >= syms && longs * 8 <= syms * 7
}

/// The bulk loop of [`decode`] for stretches with an even mix of short and
/// long codewords (binary data), where branching on whether a codeword
/// fits [`ROOT`] mispredicts all the time: each step looks the codeword up
/// both ways and picks one without branching. Decodes the same codewords
/// as the branching loop; returns the updated `(acc, nbits, pos, o)` once
/// input runs low or the mix tilts.
#[inline(never)]
fn decode_mixed(
    data: &[u8],
    out: &mut [u8],
    mut acc: u64,
    mut nbits: u32,
    mut pos: usize,
    mut o: usize,
) -> Result<(u64, u32, usize, usize), Error> {
    let mut mark = o;
    let mut longs = 0usize;
    while pos + 8 <= data.len() {
        let w = u64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
        acc |= w >> nbits;
        let take = (63 - nbits) >> 3;
        pos += take as usize;
        nbits += take * 8;
        while nbits >= 30 {
            let e = ROOT[(acc >> (64 - ROOT_BITS)) as usize];
            let Some((lsym, llen)) = long_lookup(acc) else {
                // 30 ones, all of them input: the EOS symbol (no `ROOT`
                // entry resolves 12 ones).
                return Err(Error::Corrupt);
            };
            let n = e >> 24;
            let short = n != 0;
            let syms = if short { e } else { lsym as u32 };
            let used = if short { (e >> 16) & 0x1f } else { llen };
            out[o] = syms as u8;
            out[o + 1] = (syms >> 8) as u8;
            o += if short { n as usize } else { 1 };
            acc <<= used;
            nbits -= used;
            longs += usize::from(!short);
        }
        if o - mark >= MIX_SYMS {
            if !mixed(longs, o - mark) {
                break;
            }
            mark = o;
            longs = 0;
        }
    }
    Ok((acc, nbits, pos, o))
}

/// Huffman-decode `data`. Rejects (RFC 7541 §5.2): padding longer than 7
/// bits, padding not consisting of EOS-prefix `1`s, and any appearance of
/// the EOS symbol — all as [`Error::Corrupt`].
pub fn decode(data: &[u8]) -> Result<Vec<u8>, Error> {
    // At most one symbol per 5 bits (the shortest codeword), plus a slot so
    // a two-symbol table entry can always store both bytes.
    let cap = data.len() * 8 / 5 + 2;
    let mut out = alloc::vec![0u8; cap];
    let mut o = 0usize;
    // Bits not decoded yet, left-aligned in `acc`: `nbits` of them. Bits
    // below are zero or the stream's next bits, which a later refill ORs in
    // again.
    let mut acc: u64 = 0;
    let mut nbits: u32 = 0;
    let mut pos = 0usize;

    // Bulk: refill a word at a time while eight input bytes remain, and
    // decode while at least 30 bits (the longest codeword) are buffered.
    // Every `MIX_LONGS` codewords longer than [`ROOT`] resolves, check how
    // many symbols they came among: on an even mix, switch to
    // [`decode_mixed`] for a while.
    let mut mark = 0usize;
    let mut longs = 0usize;
    while pos + 8 <= data.len() {
        let w = u64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
        acc |= w >> nbits;
        let take = (63 - nbits) >> 3;
        pos += take as usize;
        nbits += take * 8;
        while nbits >= 30 {
            let e = ROOT[(acc >> (64 - ROOT_BITS)) as usize];
            let n = e >> 24;
            if n != 0 {
                let used = (e >> 16) & 0x1f;
                out[o] = e as u8;
                out[o + 1] = (e >> 8) as u8;
                o += n as usize;
                acc <<= used;
                nbits -= used;
            } else {
                let Some((sym, len)) = long_lookup(acc) else {
                    // 30 ones, all of them input: the EOS symbol.
                    return Err(Error::Corrupt);
                };
                out[o] = sym;
                o += 1;
                acc <<= len;
                nbits -= len;
                longs += 1;
                if longs == MIX_LONGS {
                    if mixed(longs, o - mark) {
                        (acc, nbits, pos, o) = decode_mixed(data, &mut out, acc, nbits, pos, o)?;
                    }
                    mark = o;
                    longs = 0;
                }
            }
        }
    }

    // Tail: the last bytes one at a time, one codeword per step, each taken
    // only if it lies wholly within the input. Bits past the end read as
    // `1`s, so a codeword that would need them is a prefix of the padding.
    loop {
        while nbits <= 56 && pos < data.len() {
            acc |= (data[pos] as u64) << (56 - nbits);
            pos += 1;
            nbits += 8;
        }
        if nbits == 0 {
            break;
        }
        let v = if pos == data.len() {
            acc | u64::MAX.checked_shr(nbits).unwrap_or(0)
        } else {
            acc
        };
        match long_lookup(v) {
            Some((sym, len)) if len <= nbits => {
                out[o] = sym;
                o += 1;
                acc <<= len;
                nbits -= len;
            }
            // 30 ones, all of them input: the EOS symbol.
            None if nbits >= 30 => return Err(Error::Corrupt),
            // The rest is shorter than the codeword it starts (with input
            // left, `nbits > 56` and any codeword fits): padding.
            _ => break,
        }
    }
    // What is left is padding: fewer than 8 bits, all of them `1`.
    if nbits >= 8 || (nbits > 0 && (!acc) >> (64 - nbits) != 0) {
        return Err(Error::Corrupt);
    }
    out.truncate(o);
    Ok(out)
}

// ─── codec wrapper (uniform Encoder/Decoder surface) ─────────────────────

/// HTTP/2 HPACK string Huffman coding ([RFC 7541] §5.2) as a standalone
/// compcol codec. `NAME = "h2-huffman"`.
///
/// Encoding compresses a byte string with the fixed HPACK code; decoding
/// expands one. There is no framing — the whole input is one Huffman string,
/// exactly as it appears inside an HPACK string literal.
///
/// [RFC 7541]: https://www.rfc-editor.org/rfc/rfc7541
#[derive(Debug, Clone, Copy, Default)]
pub struct Http2Huffman;

impl Algorithm for Http2Huffman {
    const NAME: &'static str = "h2-huffman";
    type Encoder = Encoder;
    type Decoder = Decoder;
    type EncoderConfig = ();
    type DecoderConfig = ();
    fn encoder_with(_: ()) -> Encoder {
        Encoder::default()
    }
    fn decoder_with(_: ()) -> Decoder {
        Decoder::default()
    }
}

/// Streaming wrapper that buffers the whole input, then Huffman-encodes it
/// in `finish` and drains the result. (The padding can't be emitted until
/// the input ends, so the transform is whole-buffer.)
#[derive(Debug, Default)]
pub struct Encoder {
    input: Vec<u8>,
    output: Vec<u8>,
    cursor: usize,
    done: bool,
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], _out: &mut [u8]) -> Result<RawProgress, Error> {
        self.input.extend_from_slice(input);
        Ok(RawProgress {
            consumed: input.len(),
            written: 0,
            done: false,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if !self.done {
            self.output = encode(&self.input);
            self.done = true;
        }
        Ok(drain(&self.output, &mut self.cursor, output))
    }

    fn raw_reset(&mut self) {
        self.input.clear();
        self.output.clear();
        self.cursor = 0;
        self.done = false;
    }
}

/// Streaming wrapper that buffers the whole input, then Huffman-decodes it
/// in `finish` and drains the result.
#[derive(Debug, Default)]
pub struct Decoder {
    input: Vec<u8>,
    output: Vec<u8>,
    cursor: usize,
    decoded: bool,
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if !self.decoded {
            self.input.extend_from_slice(input);
            return Ok(RawProgress {
                consumed: input.len(),
                written: 0,
                done: false,
            });
        }
        Ok(drain(&self.output, &mut self.cursor, output))
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if !self.decoded {
            self.output = decode(&self.input)?;
            self.decoded = true;
        }
        Ok(drain(&self.output, &mut self.cursor, output))
    }

    fn raw_reset(&mut self) {
        self.input.clear();
        self.output.clear();
        self.cursor = 0;
        self.decoded = false;
    }
}

fn drain(buf: &[u8], cursor: &mut usize, output: &mut [u8]) -> RawProgress {
    let remaining = buf.len() - *cursor;
    let take = remaining.min(output.len());
    output[..take].copy_from_slice(&buf[*cursor..*cursor + take]);
    *cursor += take;
    RawProgress {
        consumed: 0,
        written: take,
        done: *cursor >= buf.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_canonical_and_complete() {
        // Reconstructing codes from lengths must reproduce the table exactly,
        // which both validates the transcription and proves the code is
        // canonical (so the decoder's first_code math is correct).
        let table = DecodeTable::build();
        assert_eq!(table.symbols.len(), 257);
        let mut next = table.first_code;
        for &sym in &table.symbols {
            let (code, len) = CODES[sym as usize];
            let l = len as usize;
            assert_eq!(next[l], code, "symbol {sym} code mismatch");
            next[l] += 1;
        }
    }

    #[test]
    fn rfc_c4_string_vectors() {
        // RFC 7541 C.4.1: "www.example.com" → f1e3 c2e5 f23a 6ba0 ab90 f4ff
        let enc = encode(b"www.example.com");
        assert_eq!(
            enc,
            [
                0xf1, 0xe3, 0xc2, 0xe5, 0xf2, 0x3a, 0x6b, 0xa0, 0xab, 0x90, 0xf4, 0xff
            ]
        );
        assert_eq!(decode(&enc).unwrap(), b"www.example.com");

        // C.4.2: "no-cache" → a8eb 1064 9cbf
        let enc = encode(b"no-cache");
        assert_eq!(enc, [0xa8, 0xeb, 0x10, 0x64, 0x9c, 0xbf]);
        assert_eq!(decode(&enc).unwrap(), b"no-cache");

        // C.4.3: "custom-key" → 25a8 49e9 5ba9 7d7f
        assert_eq!(
            encode(b"custom-key"),
            [0x25, 0xa8, 0x49, 0xe9, 0x5b, 0xa9, 0x7d, 0x7f]
        );
        // C.4.3: "custom-value" → 25a8 49e9 5bb8 e8b4 bf
        assert_eq!(
            encode(b"custom-value"),
            [0x25, 0xa8, 0x49, 0xe9, 0x5b, 0xb8, 0xe8, 0xb4, 0xbf]
        );
    }

    #[test]
    fn round_trip_all_bytes_and_empty() {
        assert_eq!(encode(b""), b"");
        assert_eq!(decode(b"").unwrap(), b"");
        let all: Vec<u8> = (0..=255).collect();
        assert_eq!(decode(&encode(&all)).unwrap(), all);
    }

    #[test]
    fn eos_symbol_rejected() {
        // 30 one-bits = EOS code; as a full byte-aligned input it decodes to
        // the EOS symbol and must be rejected.
        let bytes = [0xffu8, 0xff, 0xff, 0xff, 0xc0]; // 30 ones + 10 pad ones
        // (40 bits: first 30 = EOS) → Corrupt
        assert!(matches!(decode(&bytes), Err(Error::Corrupt)));
    }

    #[test]
    fn bad_padding_rejected() {
        // "0" encodes as symbol 48 = 00000 (5 bits); pad with zeros instead of
        // ones → invalid padding.
        let bad = [0b0000_0000u8]; // 5-bit code 00000 then 000 padding
        assert!(matches!(decode(&bad), Err(Error::Corrupt)));
    }

    /// Slow reference decoder: canonical bit-at-a-time decoding straight from
    /// the RFC 7541 §5.2 rules, sharing nothing with the table-driven
    /// [`decode`] but the code table itself.
    fn decode_reference(table: &DecodeTable, data: &[u8]) -> Result<Vec<u8>, Error> {
        let mut count = [0u32; MAX_LEN + 1];
        for &(_, len) in CODES.iter() {
            count[len as usize] += 1;
        }
        let mut offset = [0u32; MAX_LEN + 1];
        for len in 1..=MAX_LEN {
            offset[len] = offset[len - 1] + count[len - 1];
        }

        let mut out = Vec::new();
        // The bits of the codeword in progress.
        let mut code = 0u32;
        let mut len = 0usize;
        let mut all_ones = true;
        for &byte in data {
            for i in (0..8).rev() {
                let bit = ((byte >> i) & 1) as u32;
                code = (code << 1) | bit;
                len += 1;
                all_ones &= bit == 1;
                assert!(len <= MAX_LEN, "prefix code must resolve within 30 bits");
                let rel = code.wrapping_sub(table.first_code[len]);
                if code >= table.first_code[len] && rel < count[len] {
                    let sym = table.symbols[(offset[len] + rel) as usize];
                    if sym == EOS {
                        return Err(Error::Corrupt);
                    }
                    out.push(sym as u8);
                    code = 0;
                    len = 0;
                    all_ones = true;
                }
            }
        }
        // Whatever is left is padding: fewer than 8 bits, all of them `1`.
        if len >= 8 || !all_ones {
            return Err(Error::Corrupt);
        }
        Ok(out)
    }

    /// Outcome of a decode, comparable across implementations.
    fn outcome(r: Result<Vec<u8>, Error>) -> Option<Vec<u8>> {
        match r {
            Ok(v) => Some(v),
            Err(Error::Corrupt) => None,
            Err(e) => panic!("unexpected error kind {e:?}"),
        }
    }

    /// Long inputs whose short/long codeword mix keeps changing, so the
    /// bulk loop switches in and out of [`decode_mixed`] at all sorts of
    /// points; with damage near the end too.
    #[test]
    fn mixed_stretches_match_reference() {
        let table = DecodeTable::build();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..40 {
            let mut plain = Vec::new();
            for _ in 0..12 {
                let n = (next() % 400) as usize;
                let kind = next() % 4;
                for _ in 0..n {
                    let r = next();
                    plain.push(match kind {
                        0 => (r >> 8) as u8,
                        1 => b"etaoin shrdlu"[(r % 13) as usize],
                        2 => 0,
                        _ if r % 2 == 0 => (r >> 8) as u8,
                        _ => b'e',
                    });
                }
            }
            let enc = encode(&plain);
            assert_eq!(decode(&enc).unwrap(), plain);
            let mut bad = enc.clone();
            for k in 1..=12.min(bad.len()) {
                let i = bad.len() - k;
                bad[i] ^= 1 << (next() % 8);
                assert_eq!(
                    outcome(decode(&bad)),
                    outcome(decode_reference(&table, &bad))
                );
                assert_eq!(
                    outcome(decode(&bad[..i])),
                    outcome(decode_reference(&table, &bad[..i]))
                );
            }
        }
    }

    #[test]
    fn table_decoder_matches_bitwise_reference() {
        let table = DecodeTable::build();
        let check = |data: &[u8]| {
            assert_eq!(
                outcome(decode(data)),
                outcome(decode_reference(&table, data)),
                "decoders disagree on {data:02x?}"
            );
        };

        // Every 0-, 1- and 2-byte input.
        check(&[]);
        for a in 0..=255u8 {
            check(&[a]);
            for b in 0..=255u8 {
                check(&[a, b]);
            }
        }

        // Runs of `1` bits around the padding limit and the 30-bit EOS code,
        // each with every possible final byte: valid 1..=7-bit padding,
        // over-long (>= 8 bit) padding, EOS in the stream, non-`1` padding.
        for ones in 0..=6usize {
            for last in 0..=255u8 {
                let mut v = alloc::vec![0xffu8; ones];
                v.push(last);
                check(&v);
                // The same tail after a real symbol.
                let mut w = encode(b"a-Z\x00\xff");
                w.pop();
                w.extend_from_slice(&v);
                check(&w);
            }
        }

        // Valid encodings of random strings, then the same with every value of
        // the final byte (flips padding bits / truncates the last symbol), a
        // dropped final byte, and an appended byte.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..300 {
            // Some long enough for the word-at-a-time bulk path.
            let n = if round % 3 == 0 {
                (next() % 300) as usize
            } else {
                (next() % 24) as usize
            };
            let plain: Vec<u8> = (0..n)
                .map(|_| {
                    let r = next();
                    // Mix common (short-code) and rare (long-code) symbols.
                    if round % 2 == 0 {
                        b"0123456789abcdefghij -/.:%=_"[(r % 28) as usize]
                    } else {
                        (r >> 8) as u8
                    }
                })
                .collect();
            let enc = encode(&plain);
            assert_eq!(decode(&enc).unwrap(), plain);
            assert_eq!(decode_reference(&table, &enc).unwrap(), plain);
            if let Some((&last, head)) = enc.split_last() {
                check(head);
                let mut v = enc.clone();
                for b in 0..=255u8 {
                    *v.last_mut().unwrap() = b;
                    check(&v);
                }
                *v.last_mut().unwrap() = last;
                for b in [0x00, 0x7f, 0x80, 0xfe, 0xff] {
                    v.push(b);
                    check(&v);
                    v.pop();
                }
            }
        }

        // Arbitrary bytes, biased towards 0xff so the long codes, EOS and the
        // all-ones padding paths are exercised.
        for i in 0..20_000 {
            let n = if i % 10 == 0 {
                (next() % 200) as usize
            } else {
                (next() % 40) as usize
            };
            let data: Vec<u8> = (0..n)
                .map(|_| {
                    let r = next();
                    if r % 3 == 0 { 0xff } else { (r >> 8) as u8 }
                })
                .collect();
            check(&data);
        }
    }
}
