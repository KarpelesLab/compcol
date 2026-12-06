//! Adaptive order-0 binary range coder — a standalone entropy codec.
//!
//! Most range/arithmetic coders in this crate are buried inside larger
//! container codecs (LZMA, zstd, arsenic). This module exposes a clean,
//! self-contained one: a carry-less binary range coder driving an
//! order-0 adaptive bit-tree model over bytes. It is the literal-coder
//! core of LZMA, stripped of the LZ layer and any context — useful as a
//! building block, a teaching reference, and a quick entropy stage for
//! skewed byte streams.
//!
//! ## The coder
//!
//! A LZMA-style **binary range coder**: a 32-bit `range` and a 32-bit
//! `low` accumulator (kept in a 64-bit field on the encoder so carries
//! propagate cleanly). Each coded bit narrows `range` by a probability
//! split; whenever `range` drops below `2^24` the coder renormalizes by
//! shifting out one byte and scaling `range` up by 256. The encoder
//! handles carry propagation with the classic cache / cache-size /
//! pending-`0xFF` scheme so a late carry ripples through any run of
//! `0xFF` bytes already staged. The decoder mirrors the renormalization
//! exactly, so encoder and decoder are exact inverses.
//!
//! ## The model
//!
//! Order-0, context-free. Each byte is coded as 8 binary decisions
//! walking a 255-node probability tree (indices `1..=255`, the classic
//! "bit-tree" shape): start at node 1, and for each of the 8 bits
//! (most-significant first) code the bit against `probs[node]`, then
//! descend to `node*2 + bit`. After 8 bits `node` holds `256 + byte`,
//! confirming the walk visited a distinct node per prefix.
//!
//! Probabilities are 11-bit adaptive counters (`kProb = 2048`, the
//! midpoint, is the initial value). After coding a bit they adapt by the
//! standard LZMA rule with a move-shift of 5:
//!
//! * bit 0: `prob += (2048 - prob) >> 5`
//! * bit 1: `prob -= prob >> 5`
//!
//! Both encoder and decoder run the identical update, so their models
//! stay in lock-step without transmitting any model data.
//!
//! ## Byte layout
//!
//! ```text
//! ┌────────────────────────┬───────────────────────────────┐
//! │ u64 length (LE)        │ range-coded payload           │
//! │ 8 bytes                │ variable                      │
//! └────────────────────────┴───────────────────────────────┘
//! ```
//!
//! * **Bytes 0..8** — the original (decoded) length as a little-endian
//!   `u64`. The decoder reads this first so it knows exactly how many
//!   bytes to emit; the payload itself carries no end marker.
//! * **Bytes 8..** — the range-coder output. The encoder flushes 5
//!   trailing bytes at end-of-stream (one cache byte + four to drain
//!   `low`), so a non-empty payload is always ≥ 5 bytes. An empty input
//!   produces just the 8-byte header and no payload.
//!
//! Because the model adapts from a uniform start, the first few bytes of
//! any stream cost close to 8 bits each; the win comes once the counters
//! have skewed. On 64 KiB of zeros the payload collapses by well over
//! 40x; on English text it lands well under 8 bits/byte; on
//! incompressible input it is at most a few bytes larger than the
//! original plus the 8-byte header — round-tripping is always lossless.
//!
//! ## Errors
//!
//! The decoder never panics on malformed input. A header shorter than 8
//! bytes, or a declared length the payload cannot satisfy, yields
//! [`Error::UnexpectedEnd`]; a length so large it could not have been
//! produced by this coder yields [`Error::Corrupt`].
//!
//! ## Memory
//!
//! Both directions buffer their whole *input* (the encoder needs the length
//! for the header; the decoder cannot tell where the stream ends before
//! `finish`). The decoder does not buffer its output: `finish` decodes
//! straight into the caller's buffer, a buffer-full at a time, so the
//! declared length never sizes an allocation and a stream truncated
//! relative to it is reported only once decoding reaches the missing part
//! (the bytes before it are produced first).

#![cfg_attr(docsrs, doc(cfg(feature = "rangecoder")))]

extern crate alloc;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Algorithm, RawDecoder, RawEncoder, RawProgress};

/// Number of probability counters in the bit-tree: indices `1..=255` are
/// used (index 0 is dead), one per internal node of the 8-level tree.
const TREE_NODES: usize = 256;
/// Initial (and midpoint) probability for an 11-bit counter: kProb/2 = 1024.
const PROB_INIT: u16 = 1 << 10;
/// Total probability scale exponent (kProb = 2048). Splits use the top
/// 11 bits of range.
const PROB_BITS: u32 = 11;
/// Adaptation move-shift.
const MOVE_BITS: u32 = 5;
/// Renormalization threshold: keep `range >= 2^24`.
const TOP: u32 = 1 << 24;

/// Bytes coded per run; each run's bit coding is picked from the previous
/// run's compression ratio.
const RUN: usize = 4096;

/// Whether the run after one that turned `bytes` input bytes into `coded`
/// payload bytes should code its bits by mask-select rather than by branch.
///
/// The model's bits are only as predictable as the data is compressible:
/// past about 7 bits per byte they are close to coin flips, a branch on each
/// mispredicts about half the time, and computing both outcomes is much
/// cheaper. On compressible data the branches predict well and beat the
/// longer dependency chain of the select. Either way the coded bits are the
/// same; this only picks the faster code path.
#[inline]
fn select_bits(bytes: usize, coded: usize) -> bool {
    coded.saturating_mul(8) > bytes.saturating_mul(7)
}

/// Zero-sized marker type implementing [`Algorithm`] for the range coder.
#[derive(Debug, Clone, Copy, Default)]
pub struct RangeCoder;

impl Algorithm for RangeCoder {
    const NAME: &'static str = "range";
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

// ─── adaptive bit-tree model ──────────────────────────────────────────────

/// The order-0 model: a flat array of 11-bit probability counters indexed
/// by bit-tree node. Shared (by identical construction + update) between
/// encoder and decoder.
#[derive(Debug, Clone)]
struct Model {
    probs: [u16; TREE_NODES],
}

impl Model {
    fn new() -> Self {
        Self {
            probs: [PROB_INIT; TREE_NODES],
        }
    }
}

// The probability counter update (`adapt`) is inlined directly into the
// `encode_bytes` / `decode_bytes` hot loops:
//
// * bit 0: `prob += (2048 - prob) >> MOVE_BITS`
// * bit 1: `prob -= prob >> MOVE_BITS`
//
// Both directions run the identical update so the models stay in lock-step.

// ─── encoder ──────────────────────────────────────────────────────────────

/// Streaming adaptive order-0 range encoder.
///
/// Buffers the entire input (the framing needs the original length up front
/// for the header, and the range coder produces output only at flush), then
/// emits the framed stream on [`finish`](crate::Encoder::finish). This is
/// the same buffer-then-transform shape used by the block codecs in this
/// crate.
#[derive(Debug)]
pub struct Encoder {
    input: Vec<u8>,
    /// Encoded stream (header + payload), produced lazily on first finish.
    out: Vec<u8>,
    head: usize,
    finished: bool,
}

impl Encoder {
    /// Construct a fresh encoder.
    pub fn new() -> Self {
        Self {
            input: Vec::new(),
            out: Vec::new(),
            head: 0,
            finished: false,
        }
    }

    /// Range-encode `self.input` into `self.out` (header + payload).
    fn encode_all(&mut self) {
        self.out.clear();
        self.out
            .extend_from_slice(&(self.input.len() as u64).to_le_bytes());

        if self.input.is_empty() {
            return;
        }

        let mut rc = RangeEncoder::new();
        let mut model = Model::new();
        // Take the input out so we can borrow `self.out` mutably while
        // reading the bytes; swap a placeholder in to avoid cloning.
        let input = core::mem::take(&mut self.input);
        // A range-coded payload is never larger than the input by more than a
        // few flush bytes; reserve up front so the per-byte `push`es in the
        // renormalization loop don't re-check capacity / reallocate.
        self.out.reserve(input.len() + 16);
        rc.encode_bytes(&mut self.out, &mut model.probs, &input);
        rc.flush(&mut self.out);
        self.input = input;
    }

    fn drain(&mut self, output: &mut [u8]) -> usize {
        let avail = self.out.len() - self.head;
        let n = avail.min(output.len());
        output[..n].copy_from_slice(&self.out[self.head..self.head + n]);
        self.head += n;
        n
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], _output: &mut [u8]) -> Result<RawProgress, Error> {
        // Pure buffering — no output until finish.
        self.input.extend_from_slice(input);
        Ok(RawProgress {
            consumed: input.len(),
            written: 0,
            done: false,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if !self.finished {
            self.encode_all();
            self.finished = true;
        }
        let written = self.drain(output);
        let done = self.head >= self.out.len();
        Ok(RawProgress {
            consumed: 0,
            written,
            done,
        })
    }

    fn raw_reset(&mut self) {
        self.input.clear();
        self.out.clear();
        self.head = 0;
        self.finished = false;
    }
}

/// The carry-handling binary range encoder.
struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
}

impl RangeEncoder {
    fn new() -> Self {
        // cache_size starts at 1: the first shift_low produces a leading
        // cache byte that is always 0 (LZMA's well-known leading zero),
        // which the decoder reads and discards on init.
        Self {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            cache_size: 1,
        }
    }

    /// Encode every byte of `input` as an 8-bit bit-tree walk against the
    /// shared `probs` model, a [`RUN`]-byte run at a time, picking each run's
    /// bit coding from how well the previous run compressed (see
    /// [`select_bits`]).
    fn encode_bytes(&mut self, out: &mut Vec<u8>, probs: &mut [u16; TREE_NODES], input: &[u8]) {
        let mut select = false;
        for run in input.chunks(RUN) {
            let before = out.len();
            if select {
                self.encode_run::<true>(out, probs, run);
            } else {
                self.encode_run::<false>(out, probs, run);
            }
            select = select_bits(run.len(), out.len() - before);
        }
    }

    /// Encode `input`, branching on each bit (`SELECT == false`) or
    /// computing both outcomes and selecting by mask (`SELECT == true`).
    /// Hoists `range`/`low` into locals so they live in registers across the
    /// inner loop and indexes `probs` with `node & 0xFF` (the walk only reads
    /// nodes `1..=255`, so the mask is a no-op that lets the compiler drop
    /// the bounds check on the fixed 256-entry array).
    #[inline]
    fn encode_run<const SELECT: bool>(
        &mut self,
        out: &mut Vec<u8>,
        probs: &mut [u16; TREE_NODES],
        input: &[u8],
    ) {
        let mut range = self.range;
        let mut low = self.low;
        for &byte in input {
            let mut node = 1usize;
            // MSB-first: unrolled over the 8 bits of `byte`.
            let mut b = byte;
            for _ in 0..8 {
                let bit = (b >> 7) as u32; // top bit
                b <<= 1;
                let slot = node & (TREE_NODES - 1);
                let p = probs[slot];
                let bound = (range >> PROB_BITS) * (p as u32);
                if SELECT {
                    let up = p + (((1u16 << PROB_BITS) - p) >> MOVE_BITS);
                    let down = p - (p >> MOVE_BITS);
                    let mask = bit.wrapping_neg();
                    low += (bound & mask) as u64;
                    range = (bound & !mask) | (range.wrapping_sub(bound) & mask);
                    probs[slot] = (up & !mask as u16) | (down & mask as u16);
                } else if bit == 0 {
                    range = bound;
                    probs[slot] = p + (((1u16 << PROB_BITS) - p) >> MOVE_BITS);
                } else {
                    low += bound as u64;
                    range -= bound;
                    probs[slot] = p - (p >> MOVE_BITS);
                }
                node = (node << 1) | (bit as usize);
                while range < TOP {
                    range <<= 8;
                    self.shift_low(out, &mut low);
                }
            }
        }
        self.range = range;
        self.low = low;
    }

    /// Renormalize one byte out of the `low` accumulator. `low` is passed by
    /// reference so the encode loop can keep it in a register rather than
    /// bouncing through `self` on every renormalization.
    #[inline]
    fn shift_low(&mut self, out: &mut Vec<u8>, low: &mut u64) {
        // If the top byte of low is not 0xFF (or a carry is pending),
        // flush the cached byte plus any staged 0xFF run, adjusted by the
        // carry bit (low >> 32).
        if *low < 0xFF00_0000 || *low > 0xFFFF_FFFF {
            let carry = (*low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = (*low >> 24) as u8;
        }
        self.cache_size += 1;
        *low = (*low << 8) & 0xFFFF_FFFF;
    }

    fn flush(&mut self, out: &mut Vec<u8>) {
        // Drain the 32-bit low accumulator: 5 shift_low calls move every
        // byte (plus the cache) out to the stream.
        let mut low = self.low;
        for _ in 0..5 {
            self.shift_low(out, &mut low);
        }
        self.low = low;
    }
}

// ─── decoder ──────────────────────────────────────────────────────────────

/// Streaming adaptive order-0 range decoder.
///
/// Buffers the entire compressed stream during
/// [`decode`](crate::Decoder::decode), then decodes it on
/// [`finish`](crate::Decoder::finish) straight into the caller's output
/// buffer, as much as fits per call. The decoded data is never held in
/// memory, so the length declared in the header costs nothing until the
/// caller actually asks for the bytes, and a caller that stops early (an
/// output limit, say) bounds the work done. Truncated or malformed input is
/// reported as an [`Error`] — the decoder never panics.
#[derive(Debug)]
pub struct Decoder {
    input: Vec<u8>,
    /// Decoding state, set up by the first `finish` call.
    state: Option<DecodeState>,
}

/// Where the decoder is in the payload (`Decoder::input[8..]`).
#[derive(Debug)]
struct DecodeState {
    rc: RangeDecoder,
    model: Model,
    /// Bytes still to produce. Kept as `u64`: the output is streamed, so it
    /// may exceed the address space on 32-bit targets.
    remaining: u64,
}

impl Decoder {
    /// Construct a fresh decoder.
    pub fn new() -> Self {
        Self {
            input: Vec::new(),
            state: None,
        }
    }

    /// Parse the header and prime the range decoder. Allocates nothing.
    fn start(&self) -> Result<DecodeState, Error> {
        if self.input.len() < 8 {
            // A valid stream always carries the 8-byte length header.
            // An empty stream (0 bytes) is also too short — there is no
            // unambiguous "empty" encoding without the header.
            return Err(Error::UnexpectedEnd);
        }
        let mut len_bytes = [0u8; 8];
        len_bytes.copy_from_slice(&self.input[..8]);
        let out_len = u64::from_le_bytes(len_bytes);
        let payload = &self.input[8..];

        if out_len == 0 {
            // Header says zero bytes — payload must be empty.
            if !payload.is_empty() {
                return Err(Error::Corrupt);
            }
            return Ok(DecodeState {
                rc: RangeDecoder::idle(),
                model: Model::new(),
                remaining: 0,
            });
        }

        // Guard against an absurd declared length that no real payload of
        // this size could produce (corruption guard). Each output byte
        // needs at least ~1 bit; allow generous slack (256x) before
        // rejecting, since low-entropy data compresses hugely. This is only
        // a sanity check: nothing is allocated from `out_len`.
        let max_plausible = (payload.len() as u64)
            .saturating_mul(256)
            .saturating_add(1024);
        if out_len > max_plausible {
            return Err(Error::Corrupt);
        }

        Ok(DecodeState {
            rc: RangeDecoder::new(payload)?,
            model: Model::new(),
            remaining: out_len,
        })
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], _output: &mut [u8]) -> Result<RawProgress, Error> {
        // Pure buffering — output is produced on finish.
        self.input.extend_from_slice(input);
        Ok(RawProgress {
            consumed: input.len(),
            written: 0,
            done: false,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.state.is_none() {
            self.state = Some(self.start()?);
        }
        let Some(state) = self.state.as_mut() else {
            return Err(Error::Corrupt);
        };
        let n = usize::try_from(state.remaining)
            .unwrap_or(usize::MAX)
            .min(output.len());
        if n > 0 {
            state
                .rc
                .decode_bytes(&self.input[8..], &mut state.model.probs, &mut output[..n])?;
            state.remaining -= n as u64;
        }
        Ok(RawProgress {
            consumed: 0,
            written: n,
            done: state.remaining == 0,
        })
    }

    fn raw_reset(&mut self) {
        self.input.clear();
        self.state = None;
    }
}

/// The binary range decoder, mirror of [`RangeEncoder`]. It does not hold
/// the payload: every call is handed the same payload slice, so the state
/// can live in the [`Decoder`] between `finish` calls.
#[derive(Debug)]
struct RangeDecoder {
    pos: usize,
    range: u32,
    code: u32,
    /// Set once a renormalization tried to read past the end of the
    /// payload. A correct, complete stream never sets this; a stream
    /// truncated relative to its declared length does.
    overran: bool,
}

impl RangeDecoder {
    /// A decoder for an empty stream: never asked to decode anything.
    fn idle() -> Self {
        Self {
            pos: 0,
            range: 0xFFFF_FFFF,
            code: 0,
            overran: false,
        }
    }

    fn new(payload: &[u8]) -> Result<Self, Error> {
        // The encoder's first shift_low emits a leading 0x00 cache byte;
        // the decoder reads (and ignores) it, then primes `code` with the
        // next 4 bytes. So a non-empty payload is always at least 5 bytes.
        if payload.len() < 5 {
            return Err(Error::UnexpectedEnd);
        }
        // First byte is the leading zero — skip it.
        Ok(Self {
            pos: 5,
            range: 0xFFFF_FFFF,
            code: u32::from_be_bytes([payload[1], payload[2], payload[3], payload[4]]),
            overran: false,
        })
    }

    /// Decode `out.len()` bytes into `out`, each an 8-bit bit-tree walk
    /// against `probs`, a [`RUN`]-byte run at a time, picking each run's bit
    /// decoding from how well the previous run was compressed (see
    /// [`select_bits`]).
    ///
    /// Past-end reads return 0 and flag `overran`; bounds are always
    /// respected. A correct, complete stream never over-reads (the encoder's
    /// 5 flush bytes cover every renormalization the decoder performs). The
    /// flag is consulted once per byte, so a stream truncated relative to
    /// its declared length is reported as [`Error::UnexpectedEnd`] as soon
    /// as the first short byte is decoded — and again on any later call.
    fn decode_bytes(
        &mut self,
        payload: &[u8],
        probs: &mut [u16; TREE_NODES],
        out: &mut [u8],
    ) -> Result<(), Error> {
        let mut select = false;
        for run in out.chunks_mut(RUN) {
            let before = self.pos;
            if select {
                self.decode_run::<true>(payload, probs, run)?;
            } else {
                self.decode_run::<false>(payload, probs, run)?;
            }
            select = select_bits(run.len(), self.pos - before);
        }
        Ok(())
    }

    /// Decode `out`, branching on each bit or selecting by mask, as
    /// [`RangeEncoder::encode_run`] encodes it. Hoists `range`/`code`/`pos`
    /// into locals so they stay in registers across the inner loop.
    #[inline]
    fn decode_run<const SELECT: bool>(
        &mut self,
        payload: &[u8],
        probs: &mut [u16; TREE_NODES],
        out: &mut [u8],
    ) -> Result<(), Error> {
        if self.overran {
            return Err(Error::UnexpectedEnd);
        }
        let mut range = self.range;
        let mut code = self.code;
        let mut pos = self.pos;
        let mut result = Ok(());
        for o in out.iter_mut() {
            let mut node = 1usize;
            for _ in 0..8 {
                let slot = node & (TREE_NODES - 1);
                let p = probs[slot];
                let bound = (range >> PROB_BITS) * (p as u32);
                let bit = if SELECT {
                    let up = p + (((1u16 << PROB_BITS) - p) >> MOVE_BITS);
                    let down = p - (p >> MOVE_BITS);
                    let bit = (code >= bound) as u32;
                    let mask = bit.wrapping_neg();
                    code = code.wrapping_sub(bound & mask);
                    range = (bound & !mask) | (range.wrapping_sub(bound) & mask);
                    probs[slot] = (up & !mask as u16) | (down & mask as u16);
                    bit as usize
                } else if code < bound {
                    range = bound;
                    probs[slot] = p + (((1u16 << PROB_BITS) - p) >> MOVE_BITS);
                    0
                } else {
                    code -= bound;
                    range -= bound;
                    probs[slot] = p - (p >> MOVE_BITS);
                    1
                };
                node = (node << 1) | bit;
                while range < TOP {
                    range <<= 8;
                    let b = match payload.get(pos) {
                        Some(&b) => {
                            pos += 1;
                            b
                        }
                        None => {
                            self.overran = true;
                            0
                        }
                    };
                    code = (code << 8) | b as u32;
                }
            }
            if self.overran {
                result = Err(Error::UnexpectedEnd);
                break;
            }
            *o = (node & 0xFF) as u8;
        }
        self.range = range;
        self.code = code;
        self.pos = pos;
        result
    }
}

#[cfg(test)]
mod tests;
