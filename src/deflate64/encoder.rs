//! Streaming PKWARE deflate64 encoder.
//!
//! Structurally mirrors the RFC 1951 deflate encoder: 64 KiB sliding
//! window with LZ77 (hash-chain match finder, optional lazy matching)
//! feeding length-limited dynamic Huffman coding. Per block the cheapest
//! of stored / fixed / dynamic is selected.
//!
//! Compared to deflate the alphabet is widened: length code 285 now
//! addresses matches up to 65538 bytes via 16 extra bits, and the
//! distance alphabet uses the full 32 symbols so back-references span
//! the entire 64 KiB window.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::bits::{BitWriter, reverse_bits};
use crate::error::Error;
use crate::huffman::{canonical_codes_from_lengths, length_limited_huffman};
use crate::traits::{Flush, RawEncoder, RawProgress};

use super::lz77::{MatchFinder, NIL};
use super::tables::{
    CODE_LENGTH_ORDER, DIST_BASE, DIST_EXTRA, END_OF_BLOCK, FIXED_DIST_LENGTHS, FIXED_LIT_LENGTHS,
    LENGTH_BASE, LENGTH_EXTRA, MAX_MATCH, MIN_MATCH, NUM_DIST_SYMBOLS, NUM_LITLEN_SYMBOLS,
    WINDOW_SIZE,
};

/// Per-block compression target. With a 64 KiB window we let blocks grow
/// to 32 KiB of fresh input — twice deflate's target, in proportion with
/// the larger window.
const BLOCK_SIZE: usize = 32 * 1024;

/// Maximum window-buffer growth before sliding.
const WINDOW_MAX: usize = 2 * WINDOW_SIZE;

/// Tunables for the deflate64 encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderConfig {
    /// Compression level in `1..=9`.
    pub level: u8,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self { level: 6 }
    }
}

#[derive(Debug, Clone, Copy)]
struct LevelParams {
    max_chain: usize,
    nice_match: usize,
    good_match: usize,
    use_lazy: bool,
    /// Lazy parsing only: a match at least this long is committed without
    /// probing the next position (zlib's `max_lazy`).
    max_lazy: usize,
}

impl LevelParams {
    fn from_level(level: u8) -> Self {
        // Same shape as zlib's configuration_table — tuned for the
        // larger MAX_MATCH at the top end so high levels can chase
        // long deflate64-only matches.
        let level = level.clamp(1, 9);
        match level {
            1 => Self {
                max_chain: 4,
                nice_match: 8,
                good_match: 4,
                use_lazy: false,
                max_lazy: MAX_MATCH,
            },
            2 => Self {
                max_chain: 8,
                nice_match: 16,
                good_match: 5,
                use_lazy: false,
                max_lazy: MAX_MATCH,
            },
            3 => Self {
                max_chain: 32,
                nice_match: 32,
                good_match: 6,
                use_lazy: false,
                max_lazy: MAX_MATCH,
            },
            4 => Self {
                max_chain: 16,
                nice_match: 16,
                good_match: 4,
                use_lazy: true,
                max_lazy: MAX_MATCH,
            },
            5 => Self {
                max_chain: 32,
                nice_match: 32,
                good_match: 8,
                use_lazy: true,
                max_lazy: MAX_MATCH,
            },
            6 => Self {
                max_chain: 128,
                nice_match: 128,
                good_match: 8,
                use_lazy: true,
                max_lazy: 32,
            },
            7 => Self {
                max_chain: 256,
                nice_match: 258,
                good_match: 32,
                use_lazy: true,
                max_lazy: 32,
            },
            8 => Self {
                max_chain: 1024,
                nice_match: 1024,
                good_match: 32,
                use_lazy: true,
                max_lazy: MAX_MATCH,
            },
            // 9 (and clamp-from-above)
            _ => Self {
                max_chain: 4096,
                nice_match: 4096,
                good_match: 32,
                use_lazy: true,
                max_lazy: MAX_MATCH,
            },
        }
    }
}

// ─── precomputed fixed Huffman tables (const) ───────────────────────────

const FIXED_LIT_REV: [u32; 288] = compute_canonical_reversed::<288>(&FIXED_LIT_LENGTHS);
const FIXED_DIST_REV: [u32; 32] = compute_canonical_reversed::<32>(&FIXED_DIST_LENGTHS);

const fn compute_canonical_reversed<const N: usize>(lengths: &[u8; N]) -> [u32; N] {
    let mut count = [0u32; 16];
    let mut i = 0;
    while i < N {
        let l = lengths[i] as usize;
        if l > 0 {
            count[l] += 1;
        }
        i += 1;
    }
    let mut next_code = [0u32; 16];
    let mut code: u32 = 0;
    let mut bits = 1;
    while bits <= 15 {
        code = (code + count[bits - 1]) << 1;
        next_code[bits] = code;
        bits += 1;
    }
    let mut out = [0u32; N];
    let mut i = 0;
    while i < N {
        let len = lengths[i] as u32;
        if len > 0 {
            let c = next_code[len as usize];
            let mut v = c;
            let mut rev: u32 = 0;
            let mut j = 0;
            while j < len {
                rev = (rev << 1) | (v & 1);
                v >>= 1;
                j += 1;
            }
            out[i] = rev;
            next_code[len as usize] = c + 1;
        }
        i += 1;
    }
    out
}

/// `LENGTH_INDEX[length - 3]` for lengths 3..=258: the index into
/// `LENGTH_BASE` / `LENGTH_EXTRA` of the largest base not above the length
/// (codes 257..=284; code 285 is never chosen for these lengths).
static LENGTH_INDEX: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut len = 3u32;
    while len <= 258 {
        let mut c = 27usize;
        while c > 0 && LENGTH_BASE[c] > len {
            c -= 1;
        }
        t[(len - 3) as usize] = c as u8;
        len += 1;
    }
    t
};

/// Distance code of a distance `d` in 1..=65536: `DIST_INDEX[d - 1]` for
/// `d <= 256`, else `DIST_INDEX[256 + ((d - 1) >> 7)]` (codes 16 and up
/// span whole multiples of 128).
static DIST_INDEX: [u8; 768] = {
    let mut t = [0u8; 768];
    let mut i = 0usize;
    while i < 768 {
        // The smallest distance the slot stands for.
        let d = if i < 256 {
            i as u32 + 1
        } else {
            ((i as u32 - 256) << 7) + 1
        };
        let mut c = 31usize;
        while c > 0 && DIST_BASE[c] > d {
            c -= 1;
        }
        t[i] = c as u8;
        i += 1;
    }
    t
};

// ─── packed symbol stream ────────────────────────────────────────────────
//
// Each LZ77 symbol of the current block is one `u64`: a literal is its byte
// value (`< 256`); a match is `distance << 32 | length`, always `>= 1 << 32`
// since `distance >= 1`.

#[inline(always)]
fn sym_literal(byte: u8) -> u64 {
    u64::from(byte)
}

#[inline(always)]
fn sym_match(length: usize, distance: usize) -> u64 {
    ((distance as u64) << 32) | length as u64
}

/// Literal/length symbol of a match length in 3..=65538. Lengths 3..=258
/// map as in deflate, to codes 257..=284 (code 285 is not used for them:
/// it costs 16 extra bits against at most 5); longer ones take code 285,
/// base 3 plus 16 extra bits.
#[inline(always)]
fn length_symbol(length: usize) -> usize {
    if length <= 258 {
        257 + LENGTH_INDEX[(length - 3) & 0xFF] as usize
    } else {
        285
    }
}

/// Distance code of a distance in 1..=65536.
#[inline(always)]
fn dist_code(distance: usize) -> usize {
    let d = distance - 1;
    let i = if d < 256 { d } else { 256 + (d >> 7) };
    DIST_INDEX[i % 768] as usize
}

/// Appends LZ77 symbols to the block and tallies their Huffman
/// frequencies on the fly.
struct SymSink<'a> {
    syms: &'a mut Vec<u64>,
    lit_freq: &'a mut [u32; NUM_LITLEN_SYMBOLS],
    dist_freq: &'a mut [u32; NUM_DIST_SYMBOLS],
}

impl SymSink<'_> {
    #[inline(always)]
    fn literal(&mut self, byte: u8) {
        self.syms.push(sym_literal(byte));
        self.lit_freq[byte as usize] += 1;
    }

    #[inline(always)]
    fn matched(&mut self, length: usize, distance: usize) {
        self.syms.push(sym_match(length, distance));
        self.lit_freq[length_symbol(length)] += 1;
        self.dist_freq[dist_code(distance)] += 1;
    }
}

/// Extra bits the block's matches carry, from the code frequencies.
fn extra_bits_total(
    lit_freq: &[u32; NUM_LITLEN_SYMBOLS],
    dist_freq: &[u32; NUM_DIST_SYMBOLS],
) -> u64 {
    let mut bits = 0u64;
    for c in 0..29 {
        bits += u64::from(lit_freq[257 + c]) * u64::from(LENGTH_EXTRA[c]);
    }
    for c in 0..NUM_DIST_SYMBOLS {
        bits += u64::from(dist_freq[c]) * u64::from(DIST_EXTRA[c]);
    }
    bits
}

/// Write `syms` followed by end-of-block with the given canonical codes
/// (`*_rev` already bit-reversed for LSB-first output) and code lengths.
/// `payload_bits` is the exact size of what gets written (as computed from
/// the histograms), used to size the output up front.
#[allow(clippy::too_many_arguments)]
fn emit_symbols(
    syms: &[u64],
    lit_rev: &[u32],
    lit_len: &[u8],
    dist_rev: &[u32],
    dist_len: &[u8],
    payload_bits: u64,
    bw: &mut BitWriter,
    out: &mut Vec<u8>,
) {
    // Per-symbol packed `bits | nbits << 32` tables: literals carry their
    // code; lengths up to 258 carry code + extra bits pre-combined;
    // distances carry the code, the extra value being added per symbol.
    let mut lit_tbl = [0u64; 256];
    for (i, e) in lit_tbl.iter_mut().enumerate() {
        *e = u64::from(lit_rev[i]) | (u64::from(lit_len[i]) << 32);
    }
    let mut len_tbl = [0u64; 256];
    for (l, e) in len_tbl.iter_mut().enumerate() {
        let c = LENGTH_INDEX[l] as usize;
        let cl = u32::from(lit_len[257 + c]);
        let extra = (l + MIN_MATCH) as u32 - LENGTH_BASE[c];
        let bits = lit_rev[257 + c] | (extra << cl);
        *e = u64::from(bits) | (u64::from(cl + u32::from(LENGTH_EXTRA[c])) << 32);
    }
    let mut dist_tbl = [(0u64, 0u32, 0u32); NUM_DIST_SYMBOLS];
    for (c, e) in dist_tbl.iter_mut().enumerate() {
        *e = (
            u64::from(dist_rev[c]),
            u32::from(dist_len[c]),
            u32::from(dist_len[c]) + u32::from(DIST_EXTRA[c]),
        );
    }
    // Code 285: 16 extra bits for lengths 259..=65538.
    let long_code = u64::from(lit_rev[285]);
    let long_n = u32::from(lit_len[285]);

    // Branch-free writer over a pre-sized buffer: each step stores the whole
    // 64-bit accumulator, then advances by the whole bytes it held. The
    // accumulator never holds more than 7 + 49 bits.
    let start = out.len();
    out.resize(start + (payload_bits / 8) as usize + 16, 0);
    let buf = &mut out[start..];
    let mut pos = 0usize;
    let mut acc = bw.acc;
    let mut nbits = bw.nbits;
    {
        let mut put = |bits: u64, n: u32| {
            acc |= bits << nbits;
            nbits += n;
            buf[pos..pos + 8].copy_from_slice(&acc.to_le_bytes());
            let whole = nbits >> 3;
            pos += whole as usize;
            acc >>= whole << 3;
            nbits &= 7;
        };

        for &s in syms {
            if s < 256 {
                let e = lit_tbl[s as usize];
                put(e & 0xFFFF_FFFF, (e >> 32) as u32);
            } else {
                let l = (s & 0xFFFF_FFFF) as usize;
                let d = (s >> 32) as usize;
                let dc = dist_code(d);
                let (code, cl, dn) = dist_tbl[dc];
                let extra = (d as u64 - u64::from(DIST_BASE[dc])) << cl;
                if l <= 258 {
                    let e = len_tbl[(l - MIN_MATCH) & 0xFF];
                    let ln = (e >> 32) as u32;
                    put((e & 0xFFFF_FFFF) | ((code | extra) << ln), ln + dn);
                } else {
                    // Up to 31 + 29 bits: two writes.
                    put(long_code | ((l as u64 - 3) << long_n), long_n + 16);
                    put(code | extra, dn);
                }
            }
        }
        let eob = END_OF_BLOCK as usize;
        put(u64::from(lit_rev[eob]), u32::from(lit_len[eob]));
    }
    out.truncate(start + pos);
    bw.acc = acc;
    bw.nbits = nbits;
}

#[derive(Clone, Copy)]
struct ClSymbol {
    sym: u8,
    extra_value: u16,
    extra_bits: u8,
}

fn rle_encode_lengths_into(lengths: &[u8], out: &mut Vec<ClSymbol>) {
    out.clear();
    let mut i = 0usize;
    while i < lengths.len() {
        let cur = lengths[i];
        let mut run = 1usize;
        while i + run < lengths.len() && lengths[i + run] == cur {
            run += 1;
        }

        if cur == 0 {
            let mut left = run;
            while left > 0 {
                if left >= 11 {
                    let n = left.min(138);
                    out.push(ClSymbol {
                        sym: 18,
                        extra_value: (n - 11) as u16,
                        extra_bits: 7,
                    });
                    left -= n;
                } else if left >= 3 {
                    out.push(ClSymbol {
                        sym: 17,
                        extra_value: (left - 3) as u16,
                        extra_bits: 3,
                    });
                    left = 0;
                } else {
                    out.push(ClSymbol {
                        sym: 0,
                        extra_value: 0,
                        extra_bits: 0,
                    });
                    left -= 1;
                }
            }
        } else {
            out.push(ClSymbol {
                sym: cur,
                extra_value: 0,
                extra_bits: 0,
            });
            let mut left = run - 1;
            while left >= 3 {
                let n = left.min(6);
                out.push(ClSymbol {
                    sym: 16,
                    extra_value: (n - 3) as u16,
                    extra_bits: 2,
                });
                left -= n;
            }
            while left > 0 {
                out.push(ClSymbol {
                    sym: cur,
                    extra_value: 0,
                    extra_bits: 0,
                });
                left -= 1;
            }
        }

        i += run;
    }
}

#[inline]
fn huffman_cost_from_histogram(
    lit_freq: &[u32; NUM_LITLEN_SYMBOLS],
    dist_freq: &[u32; NUM_DIST_SYMBOLS],
    lit_lengths: &[u8],
    dist_lengths: &[u8],
) -> u64 {
    let mut bits: u64 = 0;
    for i in 0..NUM_LITLEN_SYMBOLS {
        bits += lit_freq[i] as u64 * lit_lengths[i] as u64;
    }
    for i in 0..NUM_DIST_SYMBOLS {
        bits += dist_freq[i] as u64 * dist_lengths[i] as u64;
    }
    bits
}

enum EncState {
    Accepting,
    Emitting,
    Done,
}

pub struct Encoder {
    window: Vec<u8>,
    cursor: usize,
    window_start_abs: u64,
    match_finder: Box<MatchFinder>,
    /// Pending symbols for the current block, packed (see `sym_match`).
    block_symbols: Vec<u64>,
    /// Index in `window` where the current block's bytes start; the block
    /// covers `window[block_start..cursor]`, which is what a stored
    /// encoding copies.
    block_start: usize,
    bit_writer: BitWriter,
    out_buffer: Vec<u8>,
    out_pos: usize,
    state: EncState,
    final_emitted: bool,
    mid_flush: bool,
    params: LevelParams,

    lit_freq: [u32; NUM_LITLEN_SYMBOLS],
    dist_freq: [u32; NUM_DIST_SYMBOLS],
    lit_lengths: [u8; NUM_LITLEN_SYMBOLS],
    dist_lengths: [u8; NUM_DIST_SYMBOLS],
    cl_lengths: [u8; 19],
    cl_freq: [u32; 19],
    rle_buf: Vec<ClSymbol>,
    combined_lengths: Vec<u8>,
    hlit_count: usize,
    hdist_count: usize,
    hclen_count: usize,
}

impl Encoder {
    pub fn new() -> Self {
        Self::with_config(EncoderConfig::default())
    }

    pub fn with_config(config: EncoderConfig) -> Self {
        Self {
            window: Vec::with_capacity(WINDOW_MAX),
            cursor: 0,
            window_start_abs: 0,
            match_finder: Box::new(MatchFinder::new()),
            block_symbols: Vec::new(),
            block_start: 0,
            bit_writer: BitWriter::new(),
            out_buffer: Vec::new(),
            out_pos: 0,
            state: EncState::Accepting,
            final_emitted: false,
            mid_flush: false,
            params: LevelParams::from_level(config.level),
            lit_freq: [0u32; NUM_LITLEN_SYMBOLS],
            dist_freq: [0u32; NUM_DIST_SYMBOLS],
            lit_lengths: [0u8; NUM_LITLEN_SYMBOLS],
            dist_lengths: [0u8; NUM_DIST_SYMBOLS],
            cl_lengths: [0u8; 19],
            cl_freq: [0u32; 19],
            rle_buf: Vec::new(),
            combined_lengths: Vec::new(),
            hlit_count: 0,
            hdist_count: 0,
            hclen_count: 0,
        }
    }

    fn drain(&mut self, output: &mut [u8], written: &mut usize) -> bool {
        let n = (self.out_buffer.len() - self.out_pos).min(output.len() - *written);
        output[*written..*written + n]
            .copy_from_slice(&self.out_buffer[self.out_pos..self.out_pos + n]);
        self.out_pos += n;
        *written += n;
        self.out_pos >= self.out_buffer.len()
    }

    fn maybe_slide(&mut self) {
        if self.cursor > WINDOW_SIZE {
            let drop = self.cursor - WINDOW_SIZE;
            self.window.drain(..drop);
            self.cursor -= drop;
            self.window_start_abs += drop as u64;
        }
    }

    /// Run LZ77 over `window[cursor..end]`, appending the result to
    /// `block_symbols` (and the frequency histograms). Advances `cursor`.
    /// Greedy parsing when `params.use_lazy` is false, zlib-style lazy
    /// matching otherwise.
    fn lz77_pass(&mut self, end: usize) {
        let p = self.params;
        let abs_base = self.window_start_abs;
        let window = &self.window[..];
        let wlen = window.len();
        let mf = &mut *self.match_finder;
        let mut sink = SymSink {
            syms: &mut self.block_symbols,
            lit_freq: &mut self.lit_freq,
            dist_freq: &mut self.dist_freq,
        };
        let mut pos = self.cursor;

        // Lazy-matching state: a match of `prev_len` bytes (0 = none)
        // starting at `pos - 1`, held back to see whether the match at
        // `pos` is strictly longer. Never set under greedy parsing.
        let mut prev_len = 0usize;
        let mut prev_dist = 0usize;

        while pos < end {
            let abs = (abs_base + pos as u64) as u32;
            // Splice `pos` into its hash chain; `cand` is the chain head.
            let cand = if pos + 3 <= wlen {
                mf.insert_at(window, pos, abs)
            } else {
                NIL
            };

            let mut cur_len = 0usize;
            let mut cur_dist = 0usize;
            // A chain head out of reach means the whole chain is, so the
            // search is skipped outright.
            if pos + MIN_MATCH <= end && MatchFinder::in_reach(abs, cand) {
                // Only a match strictly longer than the pending one helps;
                // a long-enough pending match quarters the chain budget.
                let chain = if prev_len > 0 && prev_len >= p.good_match {
                    p.max_chain / 4
                } else {
                    p.max_chain
                };
                (cur_len, cur_dist) =
                    mf.longest_from(window, pos, abs, cand, prev_len, chain, p.nice_match);
            }

            if prev_len > 0 {
                if cur_len > prev_len {
                    // Better match one byte later: the held-back position
                    // becomes a literal and `cur` is the new pending match.
                    sink.literal(window[pos - 1]);
                    prev_len = cur_len;
                    prev_dist = cur_dist;
                    pos += 1;
                } else {
                    // Commit the pending match (it started at `pos - 1`;
                    // `pos - 1` and `pos` are already in the chains).
                    sink.matched(prev_len, prev_dist);
                    let match_end = pos - 1 + prev_len;
                    mf.insert_range(window, pos + 1, match_end, abs_base);
                    pos = match_end;
                    prev_len = 0;
                }
            } else if cur_len > 0 {
                if p.use_lazy && cur_len < p.max_lazy {
                    // Hold it back and probe the next position.
                    prev_len = cur_len;
                    prev_dist = cur_dist;
                    pos += 1;
                } else {
                    sink.matched(cur_len, cur_dist);
                    let match_end = pos + cur_len;
                    mf.insert_range(window, pos + 1, match_end, abs_base);
                    pos = match_end;
                }
            } else {
                sink.literal(window[pos]);
                pos += 1;
            }
        }

        // Flush pending at end-of-block.
        if prev_len > 0 {
            // Commit the held-back match even though we ran out of
            // lookahead. Positions up to `pos - 1` are in the chains.
            sink.matched(prev_len, prev_dist);
            let match_end = pos - 1 + prev_len;
            mf.insert_range(window, pos, match_end, abs_base);
            pos = match_end;
        }

        self.cursor = pos;
    }

    fn build_dynamic(&mut self, extra_bits_total: u64) -> (u64, u64) {
        let lit_lengths_vec = length_limited_huffman(&self.lit_freq, 15);
        let dist_lengths_vec = length_limited_huffman(&self.dist_freq, 15);

        debug_assert_eq!(lit_lengths_vec.len(), NUM_LITLEN_SYMBOLS);
        debug_assert_eq!(dist_lengths_vec.len(), NUM_DIST_SYMBOLS);
        self.lit_lengths.copy_from_slice(&lit_lengths_vec);
        self.dist_lengths.copy_from_slice(&dist_lengths_vec);

        let mut hlit_count = NUM_LITLEN_SYMBOLS;
        while hlit_count > 257 && self.lit_lengths[hlit_count - 1] == 0 {
            hlit_count -= 1;
        }
        let mut hdist_count = NUM_DIST_SYMBOLS;
        while hdist_count > 1 && self.dist_lengths[hdist_count - 1] == 0 {
            hdist_count -= 1;
        }
        self.hlit_count = hlit_count;
        self.hdist_count = hdist_count;

        self.combined_lengths.clear();
        self.combined_lengths
            .extend_from_slice(&self.lit_lengths[..hlit_count]);
        self.combined_lengths
            .extend_from_slice(&self.dist_lengths[..hdist_count]);
        rle_encode_lengths_into(&self.combined_lengths, &mut self.rle_buf);

        self.cl_freq = [0u32; 19];
        for s in &self.rle_buf {
            self.cl_freq[s.sym as usize] += 1;
        }
        let cl_lengths_vec = length_limited_huffman(&self.cl_freq, 7);
        debug_assert_eq!(cl_lengths_vec.len(), 19);
        self.cl_lengths.copy_from_slice(&cl_lengths_vec);

        let mut hclen_count = 19usize;
        while hclen_count > 4 && self.cl_lengths[CODE_LENGTH_ORDER[hclen_count - 1]] == 0 {
            hclen_count -= 1;
        }
        self.hclen_count = hclen_count;

        let mut header_bits: u64 = 3 + 5 + 5 + 4 + 3 * hclen_count as u64;
        for s in &self.rle_buf {
            header_bits += self.cl_lengths[s.sym as usize] as u64 + s.extra_bits as u64;
        }

        let payload_bits = huffman_cost_from_histogram(
            &self.lit_freq,
            &self.dist_freq,
            &self.lit_lengths,
            &self.dist_lengths,
        ) + extra_bits_total;

        (header_bits, payload_bits)
    }

    fn fixed_cost_bits(&self, extra_bits_total: u64) -> u64 {
        let payload_bits = huffman_cost_from_histogram(
            &self.lit_freq,
            &self.dist_freq,
            &FIXED_LIT_LENGTHS[..NUM_LITLEN_SYMBOLS],
            &FIXED_DIST_LENGTHS[..NUM_DIST_SYMBOLS],
        ) + extra_bits_total;
        3 + payload_bits
    }

    /// Stored encoding requires the block fit in u16. Deflate64 blocks
    /// can be larger than that (BLOCK_SIZE = 32 KiB still fits, but a
    /// single match of 65538 bytes could push the block above 64 KiB);
    /// callers must check the precondition.
    fn stored_cost_bits(&self) -> u64 {
        let pending = self.bit_writer.pending_bits() as u64;
        let after_header = (pending + 3) & 7;
        let pad = (8 - after_header) & 7;
        3 + pad + 32 + ((self.cursor - self.block_start) as u64) * 8
    }

    fn emit_fixed_block(&mut self, bfinal: bool, payload_bits: u64) {
        let bw = &mut self.bit_writer;
        let out = &mut self.out_buffer;

        bw.write(if bfinal { 1 } else { 0 }, 1, out);
        bw.write(1, 2, out);

        emit_symbols(
            &self.block_symbols,
            &FIXED_LIT_REV,
            &FIXED_LIT_LENGTHS,
            &FIXED_DIST_REV,
            &FIXED_DIST_LENGTHS,
            payload_bits,
            bw,
            out,
        );

        if bfinal {
            bw.align(out);
        }
    }

    fn emit_sync_marker(&mut self) {
        let bw = &mut self.bit_writer;
        let out = &mut self.out_buffer;
        bw.write(0, 1, out);
        bw.write(0, 2, out);
        bw.align(out);
        out.push(0x00);
        out.push(0x00);
        out.push(0xFF);
        out.push(0xFF);
    }

    fn emit_stored_block(&mut self, bfinal: bool) {
        let bw = &mut self.bit_writer;
        let out = &mut self.out_buffer;

        bw.write(if bfinal { 1 } else { 0 }, 1, out);
        bw.write(0, 2, out);
        bw.align(out);

        let block = &self.window[self.block_start..self.cursor];
        let len = block.len() as u16;
        let nlen = !len;
        out.push((len & 0xff) as u8);
        out.push((len >> 8) as u8);
        out.push((nlen & 0xff) as u8);
        out.push((nlen >> 8) as u8);
        out.extend_from_slice(block);
        let _ = bfinal;
    }

    fn emit_dynamic_block(&mut self, bfinal: bool, payload_bits: u64) {
        let hlit_count = self.hlit_count;
        let hdist_count = self.hdist_count;
        let hclen_count = self.hclen_count;
        let hlit = (hlit_count - 257) as u8;
        let hdist = (hdist_count - 1) as u8;
        let hclen = (hclen_count - 4) as u8;

        let lit_codes = canonical_codes_from_lengths(&self.lit_lengths);
        let dist_codes = canonical_codes_from_lengths(&self.dist_lengths);
        let cl_codes = canonical_codes_from_lengths(&self.cl_lengths);

        let mut lit_rev = [0u32; NUM_LITLEN_SYMBOLS];
        for i in 0..hlit_count {
            let l = self.lit_lengths[i] as u32;
            if l > 0 {
                lit_rev[i] = reverse_bits(lit_codes[i] as u32, l);
            }
        }
        let mut dist_rev = [0u32; NUM_DIST_SYMBOLS];
        for i in 0..hdist_count {
            let l = self.dist_lengths[i] as u32;
            if l > 0 {
                dist_rev[i] = reverse_bits(dist_codes[i] as u32, l);
            }
        }
        let mut cl_rev = [0u32; 19];
        for i in 0..19 {
            let l = self.cl_lengths[i] as u32;
            if l > 0 {
                cl_rev[i] = reverse_bits(cl_codes[i] as u32, l);
            }
        }

        let bw = &mut self.bit_writer;
        let out = &mut self.out_buffer;

        bw.write(if bfinal { 1 } else { 0 }, 1, out);
        bw.write(2, 2, out);

        bw.write(hlit as u32, 5, out);
        bw.write(hdist as u32, 5, out);
        bw.write(hclen as u32, 4, out);

        for &idx in CODE_LENGTH_ORDER.iter().take(hclen_count) {
            let len = self.cl_lengths[idx];
            bw.write(len as u32, 3, out);
        }

        for s in &self.rle_buf {
            let si = s.sym as usize;
            bw.write(cl_rev[si], self.cl_lengths[si] as u32, out);
            if s.extra_bits > 0 {
                bw.write(s.extra_value as u32, s.extra_bits as u32, out);
            }
        }

        emit_symbols(
            &self.block_symbols,
            &lit_rev,
            &self.lit_lengths,
            &dist_rev,
            &self.dist_lengths,
            payload_bits,
            bw,
            out,
        );

        if bfinal {
            bw.align(out);
        }
    }

    fn compress_and_emit_block(&mut self, end_rel: usize, bfinal: bool) {
        self.block_symbols.clear();
        self.block_start = self.cursor;
        self.lit_freq.fill(0);
        self.dist_freq.fill(0);

        self.lz77_pass(end_rel);

        self.lit_freq[END_OF_BLOCK as usize] += 1;
        let extra_bits_total = extra_bits_total(&self.lit_freq, &self.dist_freq);

        let (dyn_header_bits, dyn_payload_bits) = self.build_dynamic(extra_bits_total);
        let dynamic_total = dyn_header_bits + dyn_payload_bits;

        let fixed_total = self.fixed_cost_bits(extra_bits_total);

        let stored_total = if self.cursor - self.block_start <= u16::MAX as usize {
            self.stored_cost_bits()
        } else {
            u64::MAX
        };

        if stored_total <= dynamic_total && stored_total <= fixed_total {
            self.emit_stored_block(bfinal);
        } else if fixed_total <= dynamic_total {
            self.emit_fixed_block(bfinal, fixed_total - 3);
        } else {
            self.emit_dynamic_block(bfinal, dyn_payload_bits);
        }

        self.maybe_slide();
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if matches!(self.state, EncState::Done) || self.final_emitted {
            return Err(Error::Corrupt);
        }
        let mut consumed = 0usize;
        let mut written = 0usize;

        loop {
            if matches!(self.state, EncState::Emitting) {
                if self.drain(output, &mut written) {
                    self.out_buffer.clear();
                    self.out_pos = 0;
                    self.state = EncState::Accepting;
                } else {
                    break;
                }
            }

            if matches!(self.state, EncState::Accepting) {
                let space = WINDOW_MAX.saturating_sub(self.window.len());
                let to_copy = (input.len() - consumed).min(space);
                self.window
                    .extend_from_slice(&input[consumed..consumed + to_copy]);
                consumed += to_copy;
                if to_copy > 0 {
                    // New input after a flush that was cut short (its
                    // marker is out by now, or this state would not be
                    // `Accepting`): the next flush is a new one, and owes
                    // a block for this input and a marker of its own.
                    self.mid_flush = false;
                }

                let lookahead = self.window.len() - self.cursor;
                if lookahead >= BLOCK_SIZE {
                    let end_rel = self.cursor + BLOCK_SIZE;
                    self.compress_and_emit_block(end_rel, false);
                    self.state = EncState::Emitting;
                } else if to_copy == 0 {
                    break;
                }
            }
        }

        Ok(RawProgress {
            consumed,
            written,
            done: false,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut written = 0usize;
        if matches!(self.state, EncState::Done) {
            return Ok(RawProgress {
                consumed: 0,
                written: 0,
                done: true,
            });
        }

        loop {
            if matches!(self.state, EncState::Emitting) {
                if self.drain(output, &mut written) {
                    self.out_buffer.clear();
                    self.out_pos = 0;
                    if self.final_emitted {
                        self.state = EncState::Done;
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: true,
                        });
                    }
                    self.state = EncState::Accepting;
                } else {
                    break;
                }
            }

            if matches!(self.state, EncState::Accepting) {
                let remaining = self.window.len() - self.cursor;
                if remaining >= BLOCK_SIZE {
                    let end_rel = self.cursor + BLOCK_SIZE;
                    self.compress_and_emit_block(end_rel, false);
                    self.state = EncState::Emitting;
                } else {
                    let end_rel = self.window.len();
                    self.compress_and_emit_block(end_rel, true);
                    self.final_emitted = true;
                    self.state = EncState::Emitting;
                }
            }
        }

        Ok(RawProgress {
            consumed: 0,
            written,
            done: false,
        })
    }

    fn raw_reset(&mut self) {
        self.window.clear();
        self.cursor = 0;
        self.window_start_abs = 0;
        self.match_finder.reset();
        self.block_symbols.clear();
        self.block_start = 0;
        self.bit_writer = BitWriter::new();
        self.out_buffer.clear();
        self.out_pos = 0;
        self.state = EncState::Accepting;
        self.final_emitted = false;
        self.mid_flush = false;
    }

    fn raw_flush(&mut self, output: &mut [u8], mode: Flush) -> Result<RawProgress, Error> {
        if matches!(self.state, EncState::Done) || self.final_emitted {
            return Err(Error::Corrupt);
        }

        let mut written = 0usize;

        loop {
            if matches!(self.state, EncState::Emitting) {
                if self.drain(output, &mut written) {
                    self.out_buffer.clear();
                    self.out_pos = 0;
                    self.state = EncState::Accepting;
                    if self.mid_flush {
                        self.mid_flush = false;
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: true,
                        });
                    }
                } else {
                    return Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: false,
                    });
                }
            }

            if self.mid_flush {
                // The marker of a flush that was cut short went out through
                // `encode` calls, which took no input since: nothing is
                // owed, that flush is complete.
                self.mid_flush = false;
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: true,
                });
            }
            let remaining = self.window.len() - self.cursor;
            if remaining > 0 {
                let end_rel = self.window.len();
                self.compress_and_emit_block(end_rel, false);
            }
            self.emit_sync_marker();
            if matches!(mode, Flush::Full) {
                self.match_finder.reset();
            }
            self.mid_flush = true;
            self.state = EncState::Emitting;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lookup tables give what a walk down the base tables gives.
    #[test]
    fn code_tables_match_base_walk() {
        for length in 3..=258u32 {
            let mut c = 27usize;
            while c > 0 && LENGTH_BASE[c] > length {
                c -= 1;
            }
            assert_eq!(length_symbol(length as usize), c + 257, "length {length}");
        }
        for distance in 1..=65536u32 {
            let mut c = 31usize;
            while c > 0 && DIST_BASE[c] > distance {
                c -= 1;
            }
            assert_eq!(dist_code(distance as usize), c, "distance {distance}");
        }
    }
}
