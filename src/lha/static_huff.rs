//! Static-Huffman LHA methods: -lh4-/-lh5-/-lh6-/-lh7-.
//!
//! These share Okumura's public-domain ar002 block layout. Output is a
//! sequence of blocks; each block carries three canonical-Huffman tables
//! (a small "temp" table that codes the lengths of the main table, the
//! main literal/length table, and the position table) followed by the
//! Huffman-coded LZSS symbol stream.
//!
//! Clean-room implementation from the format description. Constants match
//! the documented method parameters; the per-method ring-buffer sizes and
//! offset-count bit widths follow the de-facto values used by real LHA
//! archives (see [`Params`]).
//!
//! ## Framing
//!
//! The raw method payload has no length field, so — like the other raw
//! method codecs in this crate ([`lzss`](crate::lzss),
//! [`xpress_huffman`](crate::xpress_huffman)) — we prepend a 4-byte
//! little-endian uncompressed length. The decoder stops once that many
//! bytes have been emitted, which makes the stream self-delimiting and
//! bounds output growth for decompression-bomb safety.

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;
use crate::lha::bits::{BitReader, BitState, BitWriter};
use crate::lha::huffman::{HuffTable, assign_lengths, lengths_to_codes};

// ─── format constants ──────────────────────────────────────────────────

/// Literal/length alphabet size: 256 literals + 254 length codes.
const NC: usize = 510;
/// Bits used to transmit the C-table symbol count.
const CBIT: u32 = 9;
/// Number of temp-table (code-length) codes.
const NT: usize = 19;
/// Bits used to transmit the temp-table symbol count.
const TBIT: u32 = 5;
/// Minimum match length.
const MIN_MATCH: usize = 3;
/// Maximum match length (so length codes span 0..=253).
const MAX_MATCH: usize = 256;
/// Fast-table width for the main/position decode tables.
const TABLE_BITS: u32 = 12;
/// Fast-table width for the small temp table.
const PT_TABLE_BITS: u32 = 8;
/// Index in the temp table after which a 2-bit "skip up to 3" field
/// appears (Okumura's special case `i == 3`).
const SPECIAL_INDEX: usize = 3;

/// Per-method parameters.
#[derive(Clone, Copy)]
pub struct Params {
    /// Ring-buffer size in bytes (power of two).
    pub ring_size: usize,
    /// Bits used to transmit the position-table symbol count.
    pub pbit: u32,
    /// Number of position codes (offset-bit-count alphabet size).
    pub np: usize,
}

impl Params {
    pub const fn for_method(name: &str) -> Params {
        // Values follow the de-facto LHA implementations (LHa for UNIX,
        // lhasa, 7-Zip): dictionary bits lh4 12 (4 KiB), lh5 13 (8 KiB),
        // lh6 15 (32 KiB), lh7 16 (64 KiB). `np` is the number of distinct
        // offset-bit-count symbols, `dicbit + 1` (lh4 shares lh5's 14).
        // An `np` larger than the reference lets the encoder emit position
        // symbols the other decoders don't have, so their position table
        // comes out incomplete ("Bad table" / "Data Error").
        match name.as_bytes() {
            b"lh4" => Params {
                ring_size: 1 << 12,
                pbit: 4,
                np: 14,
            },
            b"lh6" => Params {
                ring_size: 1 << 15,
                pbit: 5,
                np: 16,
            },
            b"lh7" => Params {
                ring_size: 1 << 16,
                pbit: 5,
                np: 17,
            },
            // lh5 (default).
            _ => Params {
                ring_size: 1 << 13,
                pbit: 4,
                np: 14,
            },
        }
    }
}

// ─── temp-table length read/write ───────────────────────────────────────

/// Decode a "length value": 3 bits, and if all-ones (7) keep reading 1
/// bits, incrementing, until a 0 bit. Caps growth to avoid runaway.
fn read_length_value(br: &mut BitReader<'_>) -> Result<u8, Error> {
    let mut n = br.get_bits(3);
    if n == 7 {
        // Each extra 1-bit adds one. The maximum legal code length is 16,
        // so cap and reject anything past that.
        loop {
            if br.get_bits(1) == 0 {
                break;
            }
            n += 1;
            if n > super::huffman::MAX_BITS {
                return Err(Error::InvalidHuffmanTree);
            }
        }
    }
    Ok(n as u8)
}

fn write_length_value(bw: &mut BitWriter, len: u8) {
    let l = len as u32;
    if l < 7 {
        bw.put_bits(3, l);
    } else {
        bw.put_bits(3, 7);
        let extra = l - 7;
        // `extra` ones followed by a zero.
        for _ in 0..extra {
            bw.put_bits(1, 1);
        }
        bw.put_bits(1, 0);
    }
}

/// Read the temp table (the table that codes C-table lengths).
fn read_temp_table(br: &mut BitReader<'_>) -> Result<HuffTable, Error> {
    let n = br.get_bits(TBIT) as usize;
    if n == 0 {
        let sym = br.get_bits(TBIT) as u16;
        // Single-symbol temp table (validated inside build_single).
        return HuffTable::build_single(NT, sym, PT_TABLE_BITS);
    }
    if n > NT {
        return Err(Error::Corrupt);
    }
    let mut lens = vec![0u8; NT];
    let mut i = 0usize;
    while i < n {
        lens[i] = read_length_value(br)?;
        i += 1;
        if i == SPECIAL_INDEX {
            // Skip a 2-bit count of zero-length entries.
            let skip = br.get_bits(2) as usize;
            for _ in 0..skip {
                if i >= NT {
                    return Err(Error::Corrupt);
                }
                lens[i] = 0;
                i += 1;
            }
        }
    }
    HuffTable::build(&lens, PT_TABLE_BITS)
}

fn write_temp_table(bw: &mut BitWriter, lens: &[u8]) {
    // Determine the count: highest index + 1 with non-zero, but the
    // format transmits the count of leading entries actually written.
    // We always write all NT entries' lengths (n == NT) to keep the
    // encoder simple and unambiguous.
    let n = NT;
    bw.put_bits(TBIT, n as u32);
    let mut i = 0usize;
    while i < n {
        write_length_value(bw, lens[i]);
        i += 1;
        if i == SPECIAL_INDEX {
            // We never use the skip optimisation: write 0.
            bw.put_bits(2, 0);
        }
    }
}

// ─── C-table (literal/length) length read/write ─────────────────────────

fn read_c_lengths(br: &mut BitReader<'_>, temp: &HuffTable) -> Result<Vec<u8>, Error> {
    let n = br.get_bits(CBIT) as usize;
    if n == 0 {
        let sym = br.get_bits(CBIT) as u16;
        if sym as usize >= NC {
            return Err(Error::InvalidHuffmanTree);
        }
        // Single-symbol C-table is represented by a length array that
        // HuffTable::build_single understands; here we return lengths
        // and let the caller build. Encode as a sentinel: all zeros but
        // record the single symbol by giving it length 0 — instead we
        // return a dedicated marker via Err? Simpler: produce a length
        // vec with the single symbol marked length 1-equivalent is
        // wrong. We special-case by returning a vec where only `sym`
        // is set to a reserved 0xFF, decoded by the caller.
        let mut lens = vec![0u8; NC];
        lens[sym as usize] = SINGLE_MARKER;
        return Ok(lens);
    }
    if n > NC {
        return Err(Error::Corrupt);
    }
    let mut lens = vec![0u8; NC];
    let mut i = 0usize;
    while i < n {
        let c = temp.decode(br)?;
        match c {
            0 => {
                // One zero-length entry.
                i += 1;
            }
            1 => {
                // Read 4 bits + 3 zero-length entries.
                let cnt = br.get_bits(4) as usize + 3;
                for _ in 0..cnt {
                    if i >= NC {
                        return Err(Error::Corrupt);
                    }
                    lens[i] = 0;
                    i += 1;
                }
            }
            2 => {
                // Read 9 bits + 20 zero-length entries.
                let cnt = br.get_bits(9) as usize + 20;
                for _ in 0..cnt {
                    if i >= NC {
                        return Err(Error::Corrupt);
                    }
                    lens[i] = 0;
                    i += 1;
                }
            }
            _ => {
                if (c as usize) < 2 {
                    return Err(Error::Corrupt);
                }
                lens[i] = (c - 2) as u8;
                if lens[i] as u32 > super::huffman::MAX_BITS {
                    return Err(Error::InvalidHuffmanTree);
                }
                i += 1;
            }
        }
        if i > NC {
            return Err(Error::Corrupt);
        }
    }
    Ok(lens)
}

/// Reserved length value used internally to flag the single-symbol C-table.
const SINGLE_MARKER: u8 = 0xFF;

/// Encode the C-table lengths using the temp table coding (symbols 0/1/2
/// plus `len+2`). Returns the temp-table frequency histogram needed to
/// build the temp table first; the caller builds the temp table, then we
/// re-encode for real.
fn c_lengths_to_temp_symbols(lens: &[u8]) -> Vec<TempSym> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let n = lens.len();
    while i < n {
        if lens[i] == 0 {
            // Count run of zeros.
            let mut run = 1usize;
            while i + run < n && lens[i + run] == 0 {
                run += 1;
            }
            // Encode runs: prefer the largest applicable code.
            let mut rem = run;
            while rem > 0 {
                if rem >= 20 {
                    let take = rem.min(20 + 511); // 9 bits max extra = 511
                    out.push(TempSym::Run2((take - 20) as u32));
                    rem -= take;
                } else if rem >= 3 {
                    let take = rem.min(3 + 15); // 4 bits max extra = 15
                    out.push(TempSym::Run1((take - 3) as u32));
                    rem -= take;
                } else {
                    out.push(TempSym::Zero);
                    rem -= 1;
                }
            }
            i += run;
        } else {
            out.push(TempSym::Len(lens[i]));
            i += 1;
        }
    }
    out
}

#[derive(Clone, Copy)]
enum TempSym {
    Zero,
    Run1(u32),
    Run2(u32),
    Len(u8),
}

impl TempSym {
    fn symbol(&self) -> usize {
        match self {
            TempSym::Zero => 0,
            TempSym::Run1(_) => 1,
            TempSym::Run2(_) => 2,
            TempSym::Len(l) => *l as usize + 2,
        }
    }
}

// ─── position-table length read/write ───────────────────────────────────

fn read_position_table(br: &mut BitReader<'_>, np: usize, pbit: u32) -> Result<HuffTable, Error> {
    let n = br.get_bits(pbit) as usize;
    if n == 0 {
        let sym = br.get_bits(pbit) as u16;
        if sym as usize >= np {
            return Err(Error::InvalidHuffmanTree);
        }
        return HuffTable::build_single(np, sym, TABLE_BITS);
    }
    if n > np {
        return Err(Error::Corrupt);
    }
    let mut lens = vec![0u8; np];
    let mut i = 0usize;
    while i < n {
        lens[i] = read_length_value(br)?;
        i += 1;
    }
    HuffTable::build(&lens, TABLE_BITS)
}

fn write_position_table(bw: &mut BitWriter, lens: &[u8], np: usize, pbit: u32) {
    let _ = np;
    let n = lens.len();
    bw.put_bits(pbit, n as u32);
    for &l in lens.iter().take(n) {
        write_length_value(bw, l);
    }
}

// ─── offset (position) symbol <-> value ──────────────────────────────────

/// Number of "extra" bits and the symbol for a given match offset
/// (0-based: offset 0 means distance 1). Symbol `s` means: if s<=1 the
/// offset is exactly `s`; otherwise read `s-1` extra bits and the offset
/// is `(1 << (s-1)) + extra`.
fn offset_to_symbol(offset: usize) -> (usize, u32, u32) {
    // offset here is the raw value used by copy_from_history
    // (start = pos - offset - 1), i.e. distance-1.
    if offset == 0 {
        return (0, 0, 0);
    }
    if offset == 1 {
        return (1, 0, 0);
    }
    // Find s such that (1 << (s-1)) <= offset < (1 << s).
    let mut s = 1usize;
    while (1usize << s) <= offset {
        s += 1;
    }
    // Now (1 << (s-1)) <= offset < (1 << s); symbol = s, extra bits = s-1.
    let extra_bits = (s - 1) as u32;
    let extra = (offset - (1usize << (s - 1))) as u32;
    (s, extra_bits, extra)
}

fn read_offset_code(br: &mut BitReader<'_>, table: &HuffTable) -> Result<usize, Error> {
    let sym = table.decode(br)? as usize;
    if sym == 0 {
        Ok(0)
    } else if sym == 1 {
        Ok(1)
    } else {
        let extra = br.get_bits((sym - 1) as u32) as usize;
        Ok((1usize << (sym - 1)) + extra)
    }
}

// ─── decoder ─────────────────────────────────────────────────────────────

/// Most input a block header reads: a 16-bit code count, the temp table,
/// up to 510 C-table lengths of at most 16 + 9 bits (1.6 KiB) and the
/// position table.
const HEADER_MARGIN: usize = 2048;

/// Most input one code reads: a C code, a position code and its extra
/// bits, 16 bits each.
const SYMBOL_MARGIN: usize = 16;

/// Resumable `lh4`/`lh5`/`lh6`/`lh7` decoder.
///
/// The input must be complete before decoding starts (the stream has no
/// end marker other than running out of bits at a block boundary), but the
/// *output* is produced incrementally into caller buffers: a block can
/// expand ~2.5 million-fold (65535 zero-bit codes of 256-byte matches), so
/// materialising it would let a few hundred input bytes allocate gigabytes
/// before the caller (or a [`LimitedDecoder`](crate::limit::LimitedDecoder))
/// sees a single byte.
///
/// `expected` is the uncompressed length if known out of band:
/// - `Some(n)`: stop after exactly `n` bytes (never reads trailing padding).
/// - `None`: stream-terminated — decode whole blocks until the input is
///   exhausted at a block boundary (the next 16-bit block header can't be
///   read).
pub(crate) struct StaticDecoder {
    params: Params,
    expected: Option<usize>,
    /// Bytes produced so far.
    produced: usize,
    ring: Vec<u8>,
    ring_pos: usize,
    /// Saved bit-reader position into the payload.
    bits: BitState,
    /// Codes still to decode in the current block (0 = read a block header).
    block_left: usize,
    /// Current block's C (literal/length) and position tables.
    tables: Option<(HuffTable, HuffTable)>,
    /// Bytes of the current match not yet emitted, and their ring source.
    copy_left: usize,
    copy_src: usize,
    done: bool,
}

impl core::fmt::Debug for StaticDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StaticDecoder")
            .field("expected", &self.expected)
            .field("produced", &self.produced)
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl StaticDecoder {
    pub(crate) fn new(params: Params, expected: Option<usize>) -> Self {
        Self {
            params,
            expected,
            produced: 0,
            ring: vec![b' '; params.ring_size],
            ring_pos: 0,
            bits: BitState::default(),
            block_left: 0,
            tables: None,
            copy_left: 0,
            copy_src: 0,
            done: expected == Some(0),
        }
    }

    /// True once the whole stream has been decoded and emitted.
    pub(crate) fn is_done(&self) -> bool {
        self.done
    }

    /// Decode the next bytes of `payload` into `out`. `payload` is the input
    /// buffered so far — the same buffer on every call, grown at its end,
    /// or shortened at its start after [`bits_mut`](Self::bits_mut) was
    /// told — and `input_done` says that no more will follow.
    ///
    /// Returns the byte count written. It is less than `out.len()` only
    /// once [`is_done`](Self::is_done), or (without `input_done`) when the
    /// next step could read past the buffered input: decoding never backs
    /// out of a step, so it waits until the most the step can read is
    /// there.
    pub(crate) fn decode(
        &mut self,
        payload: &[u8],
        out: &mut [u8],
        input_done: bool,
    ) -> Result<usize, Error> {
        let mut br = BitReader::resume(payload, self.bits);
        let r = self.run(&mut br, out, input_done);
        self.bits = br.save();
        r
    }

    /// The saved read position, for dropping consumed input.
    pub(crate) fn bits_mut(&mut self) -> &mut BitState {
        &mut self.bits
    }

    fn run(
        &mut self,
        br: &mut BitReader<'_>,
        out: &mut [u8],
        input_done: bool,
    ) -> Result<usize, Error> {
        let ring_size = self.params.ring_size;
        let mask = ring_size - 1;
        let mut w = 0usize;
        loop {
            if self.copy_left > 0 {
                let n = self.copy_left.min(out.len() - w);
                ring_copy(
                    &mut self.ring,
                    &mut self.ring_pos,
                    &mut self.copy_src,
                    &mut out[w..w + n],
                );
                w += n;
                self.produced += n;
                self.copy_left -= n;
                if self.copy_left > 0 {
                    return Ok(w);
                }
            }
            if self.done {
                return Ok(w);
            }
            if let Some(n) = self.expected
                && self.produced >= n
            {
                self.done = true;
                return Ok(w);
            }
            if w == out.len() {
                return Ok(w);
            }

            if self.block_left == 0 {
                // Start a new block.
                if !input_done && br.available_bytes() < HEADER_MARGIN {
                    return Ok(w);
                }
                let block_codes = br.get_bits(16) as usize;
                if br.overran() {
                    // Ran out of input at a block boundary. With a declared
                    // length that means the stream was truncated; without one
                    // it's the clean end of a stream-terminated payload.
                    return match self.expected {
                        Some(_) => Err(Error::UnexpectedEnd),
                        None => {
                            self.done = true;
                            Ok(w)
                        }
                    };
                }
                if block_codes == 0 {
                    // A zero-length block makes no progress; malformed.
                    return Err(Error::Corrupt);
                }
                let temp = read_temp_table(br)?;
                let c_lens = read_c_lengths(br, &temp)?;
                let c_table = build_c_table(&c_lens)?;
                let p_table = read_position_table(br, self.params.np, self.params.pbit)?;
                self.tables = Some((c_table, p_table));
                self.block_left = block_codes;
            }

            // Codes of the current block. Runs of literals stay in this
            // loop; anything that needs the checks above (a match to copy,
            // the end of the block, a full output, the declared length
            // reached) goes round the outer one.
            let (c_table, p_table) = self.tables.as_ref().ok_or(Error::Corrupt)?;
            let limit = self.expected.unwrap_or(usize::MAX);
            loop {
                if !input_done && br.available_bytes() < SYMBOL_MARGIN {
                    return Ok(w);
                }
                let code = c_table.decode(br)? as usize;
                if br.overran() {
                    return Err(Error::UnexpectedEnd);
                }
                self.block_left -= 1;
                if code < 256 {
                    // Literal.
                    out[w] = code as u8;
                    w += 1;
                    self.produced += 1;
                    self.ring[self.ring_pos] = code as u8;
                    self.ring_pos = (self.ring_pos + 1) & mask;
                    if self.block_left == 0 || w == out.len() || self.produced >= limit {
                        break;
                    }
                    continue;
                }
                let count = code - 256 + MIN_MATCH;
                if count > MAX_MATCH {
                    return Err(Error::Corrupt);
                }
                let offset = read_offset_code(br, p_table)?;
                if br.overran() {
                    return Err(Error::UnexpectedEnd);
                }
                if offset >= ring_size {
                    return Err(Error::InvalidDistance);
                }
                // Clamp the run to the declared output length; the copy
                // itself happens at the top of the outer loop.
                self.copy_left = count.min(limit.saturating_sub(self.produced));
                self.copy_src = (self.ring_pos + ring_size - offset - 1) & mask;
                break;
            }
        }
    }
}

/// Copy `out.len()` bytes of a match from the ring at `*src` to the ring at
/// `*pos` and to `out`, byte by byte in effect (a byte written may be read
/// again further on when the match overlaps itself), advancing both
/// positions. The ring size is a power of two.
fn ring_copy(ring: &mut [u8], pos: &mut usize, src: &mut usize, out: &mut [u8]) {
    let size = ring.len();
    let mut done = 0;
    while done < out.len() {
        let (p, s) = (*pos, *src);
        let span = (out.len() - done).min(size - p).min(size - s);
        let dst = &mut out[done..done + span];
        if span <= 32 {
            // Short: a byte loop beats library calls, and hands each byte
            // to `out` as it goes rather than reading fresh stores back.
            for (i, o) in dst.iter_mut().enumerate() {
                let b = ring[s + i];
                ring[p + i] = b;
                *o = b;
            }
        } else {
            if s >= p || s + span <= p {
                // The source lies ahead of the destination (a forward copy
                // reads each byte before overwriting it, as memmove does),
                // or the two do not overlap. (`s == p`, a copy of a byte
                // onto itself, falls here too.)
                ring.copy_within(s..s + span, p);
            } else if p - s == 1 {
                let b = ring[s];
                ring[p..p + span].fill(b);
            } else {
                // `[s, p + k)` repeats with period `p - s`: copy forward a
                // doubling span at a time.
                let period = p - s;
                let mut k = 0;
                while k < span {
                    let n = (period + k).min(span - k);
                    ring.copy_within(s..s + n, p + k);
                    k += n;
                }
            }
            dst.copy_from_slice(&ring[p..p + span]);
        }
        *pos = (p + span) & (size - 1);
        *src = (s + span) & (size - 1);
        done += span;
    }
}

/// Decode a complete `lh4`/`lh5`/`lh6`/`lh7` payload into a fresh `Vec<u8>`
/// (`expected`: `Some(n)` stops after exactly `n` bytes, `None` decodes
/// whole blocks until the input ends). Never panics on
/// crafted input; the output is only bounded by `expected`, so prefer the
/// streaming [`Decoder`](super::Decoder) for untrusted input.
pub fn decode_payload(
    payload: &[u8],
    expected: Option<usize>,
    params: Params,
) -> Result<Vec<u8>, Error> {
    let mut out: Vec<u8> = Vec::with_capacity(expected.unwrap_or(0).min(1 << 20));
    let mut dec = StaticDecoder::new(params, expected);
    let mut buf = vec![0u8; 64 * 1024];
    while !dec.is_done() {
        let n = dec.decode(payload, &mut buf, true)?;
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

/// Build the C-table, honouring the internal single-symbol marker.
fn build_c_table(c_lens: &[u8]) -> Result<HuffTable, Error> {
    // Detect the single-symbol marker produced by `read_c_lengths`.
    let mut single: Option<u16> = None;
    let mut any_normal = false;
    for (s, &l) in c_lens.iter().enumerate() {
        if l == SINGLE_MARKER {
            single = Some(s as u16);
        } else if l != 0 {
            any_normal = true;
        }
    }
    if let Some(sym) = single {
        if any_normal {
            return Err(Error::Corrupt);
        }
        return HuffTable::build_single(NC, sym, TABLE_BITS);
    }
    HuffTable::build(c_lens, TABLE_BITS)
}

// ─── encoder ─────────────────────────────────────────────────────────────

/// One LZSS token: a literal or a (length, offset) match.
enum Token {
    Lit(u8),
    Match { len: usize, offset: usize },
}

/// If exactly one symbol has a non-zero code length, return it. Such a
/// table must be transmitted in the count-0 form (the decoder then
/// consumes zero bits to "decode" that symbol).
fn single_symbol(lens: &[u8]) -> Option<usize> {
    let mut found = None;
    for (s, &l) in lens.iter().enumerate() {
        if l != 0 {
            if found.is_some() {
                return None;
            }
            found = Some(s);
        }
    }
    found
}

/// Encode `data` into an lh5/6/7 payload (no length header — the caller
/// prepends it), splitting the tokens into blocks of at most 65535. Uses a
/// greedy hash-chain match finder over the method's window.
pub fn encode_payload(data: &[u8], params: Params) -> Vec<u8> {
    let mut bw = BitWriter::new();
    if data.is_empty() {
        return bw.finish();
    }

    // The largest offset whose position symbol stays within the `np`
    // alphabet is `2^(np-1) - 1` (symbol `np-1` covers offsets
    // `2^(np-2)..2^(np-1)`). Cap match distance accordingly; this is the
    // method's effective dictionary size (e.g. lh5 np=14 → 8 KiB). The
    // decoder's ring buffer bounds it too: lh4 shares lh5's 14-symbol
    // position alphabet but only has a 4 KiB dictionary, so offsets must stay
    // below `ring_size`.
    let max_dist = ((1usize << (params.np - 1)) - 1).min(params.ring_size - 1);
    let tokens = lz_parse(data, max_dist);

    // The block header's code count is a 16-bit field, so a block holds at
    // most 65535 tokens; longer inputs are split into several blocks, each
    // with its own tables (the decoder reads blocks until the stream ends).
    for block in tokens.chunks(MAX_BLOCK_CODES) {
        write_block(&mut bw, block, params);
    }

    bw.finish()
}

/// Largest token count a block header's 16-bit code-count field can hold.
const MAX_BLOCK_CODES: usize = 0xFFFF;

/// Write one block (16-bit code count, tables, coded tokens) for `tokens`,
/// which must hold `1..=MAX_BLOCK_CODES` entries.
fn write_block(bw: &mut BitWriter, tokens: &[Token], params: Params) {
    debug_assert!(!tokens.is_empty() && tokens.len() <= MAX_BLOCK_CODES);
    // Build frequency histograms.
    let mut c_freq = vec![0u32; NC];
    let mut p_freq = vec![0u32; params.np];
    for t in tokens {
        match t {
            Token::Lit(b) => c_freq[*b as usize] += 1,
            Token::Match { len, offset } => {
                let code = 256 + (len - MIN_MATCH);
                c_freq[code] += 1;
                let (sym, _, _) = offset_to_symbol(*offset);
                p_freq[sym] += 1;
            }
        }
    }

    // Assign canonical code lengths.
    let c_lens = assign_lengths(&c_freq, super::huffman::MAX_BITS);
    let p_lens = assign_lengths(&p_freq, super::huffman::MAX_BITS);
    let c_codes = lengths_to_codes(&c_lens);
    let p_codes = lengths_to_codes(&p_lens);

    // Block header: 16-bit code count.
    bw.put_bits(16, tokens.len() as u32);

    // ── temp + C-table ──────────────────────────────────────────────
    // If the C-table has a single used symbol, the decoder consumes no
    // bits for it (count==0 form), so we must emit that form and NOT a
    // 1-bit code. Otherwise emit the temp table + run-length-coded
    // C-lengths.
    let c_single = single_symbol(&c_lens);
    if let Some(sym) = c_single {
        // Temp table is unused in this branch; emit an empty temp table
        // header (count 0, arbitrary single symbol 0) for symmetry — the
        // decoder still reads it before the C-table header.
        bw.put_bits(TBIT, 0);
        bw.put_bits(TBIT, 0);
        bw.put_bits(CBIT, 0);
        bw.put_bits(CBIT, sym as u32);
    } else {
        let temp_syms = c_lengths_to_temp_symbols(&c_lens);
        let mut t_freq = vec![0u32; NT];
        for ts in &temp_syms {
            t_freq[ts.symbol()] += 1;
        }
        let t_lens = assign_lengths(&t_freq, super::huffman::MAX_BITS);
        let t_codes = lengths_to_codes(&t_lens);
        write_temp_table(bw, &t_lens);
        bw.put_bits(CBIT, NC as u32);
        for ts in &temp_syms {
            let sym = ts.symbol();
            bw.put_bits(t_lens[sym] as u32, t_codes[sym]);
            match ts {
                TempSym::Zero | TempSym::Len(_) => {}
                TempSym::Run1(extra) => bw.put_bits(4, *extra),
                TempSym::Run2(extra) => bw.put_bits(9, *extra),
            }
        }
    }

    // ── position table ──────────────────────────────────────────────
    // A block without matches has no position symbols at all. Send that
    // as the count-0 single-symbol form too (what LHa itself writes): an
    // explicit all-zero length list is rejected by 7-Zip ("Data Error").
    let p_single = single_symbol(&p_lens).or_else(|| p_lens.iter().all(|&l| l == 0).then_some(0));
    if let Some(sym) = p_single {
        bw.put_bits(params.pbit, 0);
        bw.put_bits(params.pbit, sym as u32);
    } else {
        write_position_table(bw, &p_lens, params.np, params.pbit);
    }

    // ── coded token stream ──────────────────────────────────────────
    for t in tokens {
        match t {
            Token::Lit(b) => {
                let s = *b as usize;
                if c_single.is_none() {
                    bw.put_bits(c_lens[s] as u32, c_codes[s]);
                }
            }
            Token::Match { len, offset } => {
                let code = 256 + (len - MIN_MATCH);
                if c_single.is_none() {
                    bw.put_bits(c_lens[code] as u32, c_codes[code]);
                }
                let (sym, extra_bits, extra) = offset_to_symbol(*offset);
                if p_single.is_none() {
                    bw.put_bits(p_lens[sym] as u32, p_codes[sym]);
                }
                bw.put_bits(extra_bits, extra);
            }
        }
    }
}

/// Length of the common prefix of `a` and `b`, eight bytes at a time.
#[inline(always)]
fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut len = 0usize;
    for (ca, cb) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
        if diff != 0 {
            return len + (diff.trailing_zeros() / 8) as usize;
        }
        len += 8;
    }
    while len < n && a[len] == b[len] {
        len += 1;
    }
    len
}

/// Greedy LZSS parser with a hash-chain match finder. `window` is the
/// maximum back-distance.
fn lz_parse(data: &[u8], window: usize) -> Vec<Token> {
    let n = data.len();
    let mut tokens = Vec::new();

    // Hash chains keyed on 3-byte prefixes.
    const HASH_BITS: u32 = 16;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    // Positions are kept as `u32` (half the cache footprint) and turned
    // back into positions by their distance, `i - pos` mod 2^32, which is
    // exact for any candidate within the window. (Past 4 GiB of input a
    // stale entry could alias to an in-window distance; that only changes
    // which, still verified, match is picked.)
    const NONE: u32 = u32::MAX;
    let mut head = vec![NONE; HASH_SIZE];
    // `prev[pos & prev_mask]`: the previous position with the same hash.
    // A ring larger than the window: a position the walk can still reach
    // (within `window` of the current one) has not been overwritten yet.
    let prev_size = (window + 1)
        .next_power_of_two()
        .min(n.next_power_of_two().max(1));
    let prev_mask = prev_size - 1;
    let mut prev = vec![NONE; prev_size];

    let hash3 = |d: &[u8], i: usize| -> usize {
        let a = d[i] as usize;
        let b = d[i + 1] as usize;
        let c = d[i + 2] as usize;
        ((a << 10) ^ (b << 5) ^ c).wrapping_mul(2654435761) >> (32 - HASH_BITS) & (HASH_SIZE - 1)
    };

    let max_chain = 128usize;
    let mut i = 0usize;
    while i < n {
        let mut best_len = 0usize;
        let mut best_off = 0usize;
        if i + MIN_MATCH <= n {
            let h = hash3(data, i);
            let mut cand = head[h];
            let mut chain = 0usize;
            let max_match = MAX_MATCH.min(n - i);
            let cur = &data[i..i + max_match];
            while cand != NONE && chain < max_chain {
                let dist = (i as u32).wrapping_sub(cand) as usize;
                if dist == 0 || dist > window || dist > i {
                    break;
                }
                let c = i - dist;
                // Only a candidate that also matches at `best_len` can beat
                // the best so far (`best_len < max_match` here).
                if data[c + best_len] == cur[best_len] {
                    let l = common_prefix(&data[c..c + max_match], cur);
                    if l > best_len {
                        best_len = l;
                        best_off = dist - 1;
                        if l >= max_match {
                            break;
                        }
                    }
                }
                cand = prev[c & prev_mask];
                chain += 1;
            }
        }

        if best_len >= MIN_MATCH {
            tokens.push(Token::Match {
                len: best_len,
                offset: best_off,
            });
            // Insert positions covered by the match into the hash chains.
            let end = i + best_len;
            while i < end {
                if i + MIN_MATCH <= n {
                    let h = hash3(data, i);
                    prev[i & prev_mask] = head[h];
                    head[h] = i as u32;
                }
                i += 1;
            }
        } else {
            tokens.push(Token::Lit(data[i]));
            if i + MIN_MATCH <= n {
                let h = hash3(data, i);
                prev[i & prev_mask] = head[h];
                head[h] = i as u32;
            }
            i += 1;
        }
    }

    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse the first block's tables and return the position-table count
    /// field (`n` in Okumura's `read_pt_len`).
    fn first_block_p_count(payload: &[u8], params: Params) -> usize {
        let mut br = BitReader::new(payload);
        assert_ne!(br.get_bits(16), 0);
        let temp = read_temp_table(&mut br).unwrap();
        let c_lens = read_c_lengths(&mut br, &temp).unwrap();
        assert!(build_c_table(&c_lens).is_ok());
        br.get_bits(params.pbit) as usize
    }

    fn noise(n: usize, seed: u32) -> Vec<u8> {
        let mut rng = seed;
        (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
                (rng >> 16) as u8
            })
            .collect()
    }

    /// The reference implementations (LHa for UNIX, lhasa, 7-Zip) use
    /// dictionary bits 12/13/15/16 for lh4/5/6/7 and `np = dicbit + 1`
    /// position symbols (lh4 shares lh5's 14). lh6/lh7 used to be 64/128 KiB
    /// with np 17/18, so the encoder emitted position symbols LHa and 7-Zip
    /// don't have ("make_table(): Bad table" / "Data Error").
    #[test]
    fn method_params_match_reference_lha() {
        for (name, ring, np, pbit) in [
            ("lh4", 1 << 12, 14, 4),
            ("lh5", 1 << 13, 14, 4),
            ("lh6", 1 << 15, 16, 5),
            ("lh7", 1 << 16, 17, 5),
        ] {
            let p = Params::for_method(name);
            assert_eq!((p.ring_size, p.np, p.pbit), (ring, np, pbit), "{name}");
        }
        // A repeat 40000 bytes back (beyond lh6's 32 KiB, within lh7's
        // 64 KiB): the transmitted position table must stay within np.
        let data = noise(40_000, 3).repeat(2);
        for name in ["lh6", "lh7"] {
            let params = Params::for_method(name);
            let enc = encode_payload(&data, params);
            assert!(first_block_p_count(&enc, params) <= params.np, "{name}");
            assert_eq!(decode_payload(&enc, None, params).unwrap(), data);
        }
    }

    /// A block without matches must send its (unused) position table in the
    /// count-0 single-symbol form; an explicit all-zero length list is
    /// rejected by 7-Zip ("Data Error").
    #[test]
    fn match_free_block_uses_single_symbol_position_table() {
        for name in ["lh4", "lh5", "lh6", "lh7"] {
            let params = Params::for_method(name);
            for data in [&b"x"[..], b"ab", b"aaa", b"abcdefgh"] {
                let enc = encode_payload(data, params);
                assert_eq!(first_block_p_count(&enc, params), 0, "{name} {data:?}");
                assert_eq!(decode_payload(&enc, None, params).unwrap(), data);
            }
        }
    }
}
