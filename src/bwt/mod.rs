//! Burrows–Wheeler Transform (BWT) — a standalone, reversible block codec.
//!
//! The BWT is a *permutation* of the input, not a compressor: its output is
//! exactly as long as its input (plus a small per-block header). What it buys
//! you is **local clustering** — runs of bytes that share a following context
//! end up adjacent, which makes the output far more compressible by a
//! downstream entropy stage (move-to-front + RLE + Huffman, as in bzip2). It
//! is shipped here as a first-class codec alongside the other transform-only
//! filters in this crate (`delta`, `bcj`).
//!
//! The crate also computes a BWT *inside* the bzip2 pipeline, which
//! shares this module's rotation sort (`sais.rs`) but must otherwise
//! reproduce libbzip2's exact tie-breaking; this codec stands on its own.

//! ## Framing — block stream
//!
//! The input is split into fixed-size blocks (the last block may be shorter).
//! Each block is emitted as:
//!
//! ```text
//! ┌────────────┬───────────────┬─────────────────────────────────┐
//! │ len  u32LE │ primary u32LE │  L (BWT last column), len bytes  │
//! └────────────┴───────────────┴─────────────────────────────────┘
//! ```
//!
//! * `len` — number of bytes in this block (`1..=block_size`). A `len` of 0 is
//!   never emitted; empty input produces zero blocks (an empty stream).
//! * `primary` — the row index, in the sorted rotation matrix, of the row that
//!   is the original block (the BWT "primary index"). Must be `< len`.
//! * `L` — the last column of the sorted rotation matrix: `len` bytes.
//!
//! The stream is **self-delimiting**: the decoder reads blocks back-to-back
//! until the input is exhausted. There is no overall header or trailer, so the
//! codec composes cleanly in front of an entropy coder.
//!
//! ## Forward transform
//!
//! For each block we sort its cyclic rotations with a suffix sort: the
//! block is rotated to its lexicographically least rotation, whose suffix
//! order (a proper prefix first) is the rotation order when the block is
//! primitive, and suffix-sorted with **SA-IS** (Suffix Array by Induced
//! Sorting; Nong, Zhang & Chan, 2009) in linear time. On all but very
//! repetitive data the LMS suffixes are first sorted directly (radix
//! pass, 8-byte chunk comparisons, rank doubling for long ties) on a
//! bounded work budget, leaving only the final induction. A periodic block
//! `U^k` is handled by sorting the rotations of `U` and listing the `k`
//! equal copies of each by ascending offset, so the emitted
//! `(L, primary)` pair is identical to that of a stable cyclic-rotation
//! sort. From the sorted rotation order `sa` (where `sa[r]` is the
//! starting offset of the rotation ranked `r`) the BWT last column is
//! `L[r] = block[(sa[r] + n - 1) mod n]`, and the primary index is the
//! rank of the rotation that starts at offset 0.
//!
//! ## Inverse transform
//!
//! Standard LF-mapping reconstruction: counting-sort the last column to get
//! each symbol's starting offset in the first column, build the `next` vector
//! that links each row to its predecessor in the original order, then walk
//! `len` steps from the primary index, emitting one byte per step. Blocks
//! of 4 KiB or more run twelve independent LF chains from arbitrary rows
//! (for the memory parallelism) and stitch the pieces together from the
//! primary row's; shorter ones walk from both ends at once (the LF mapping
//! backwards and its inverse forwards).
//!
//! ## Edge cases
//!
//! Empty input → zero blocks. One-byte block → `primary = 0`, `L = [b]`.
//! All-equal bytes and highly repetitive blocks are handled by the stable
//! rank-based sort. The decoder rejects a `primary >= len`, a `len` of zero,
//! or a truncated block with [`Error::Corrupt`] / [`Error::UnexpectedEnd`] and
//! never panics.
//!
//! ## Licensing
//!
//! Clean-room from the published BWT algorithm description (Burrows & Wheeler,
//! 1994) and the published SA-IS suffix-array construction (Nong, Zhang &
//! Chan, 2009). No code was copied from any third-party source.

#![cfg_attr(docsrs, doc(cfg(feature = "bwt")))]

extern crate alloc;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Algorithm, RawDecoder, RawEncoder, RawProgress};

mod lanes;
mod sais;
mod transform;

#[cfg(test)]
mod limit_tests;
#[cfg(test)]
mod tests;

/// Default block size: 256 KiB. Large enough to give the transform good
/// context for typical text/binary inputs, small enough that the `u32`
/// length/primary fields and the `O(n log n)` sort stay comfortable.
pub const DEFAULT_BLOCK_SIZE: usize = 256 * 1024;

/// Minimum permitted block size. A block must hold at least one byte.
pub const MIN_BLOCK_SIZE: usize = 1;

/// Maximum permitted block size. Bounded so the per-block `u32` length and
/// primary-index fields cannot overflow, with margin to spare.
pub const MAX_BLOCK_SIZE: usize = 64 * 1024 * 1024;

/// Zero-sized marker type implementing [`Algorithm`] for the BWT codec.
#[derive(Debug, Clone, Copy, Default)]
pub struct Bwt;

/// Encoder configuration: the block size in bytes.
///
/// `#[non_exhaustive]`: construct via [`EncoderConfig::default`] and the
/// `with_*` builders rather than a struct literal, so new tuning knobs can be
/// added later without breaking downstream code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncoderConfig {
    /// Block size in bytes. Clamped to `MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE` at
    /// encoder construction time. Default is [`DEFAULT_BLOCK_SIZE`].
    pub block_size: usize,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            block_size: DEFAULT_BLOCK_SIZE,
        }
    }
}

impl EncoderConfig {
    /// Default configuration (256 KiB blocks).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the block size in bytes (clamped to
    /// `MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE` at encoder build time).
    #[must_use]
    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self
    }
}

impl Algorithm for Bwt {
    const NAME: &'static str = "bwt";
    type Encoder = Encoder;
    type Decoder = Decoder;
    type EncoderConfig = EncoderConfig;
    type DecoderConfig = ();

    fn encoder_with(cfg: EncoderConfig) -> Encoder {
        Encoder::new(cfg.block_size)
    }
    fn decoder_with(_: ()) -> Decoder {
        Decoder::new()
    }
}

// ─── encoder ─────────────────────────────────────────────────────────────

/// Streaming BWT encoder.
///
/// Buffers all input, then on `finish` splits it into blocks and emits the
/// block stream described in the [module docs](crate::bwt). The whole input is
/// buffered because the transform operates on complete blocks; memory cost is
/// `O(input)`.
#[derive(Debug)]
pub struct Encoder {
    block_size: usize,
    input: Vec<u8>,
    /// Offset in `input` of the next block to transform.
    next_block: usize,
    /// One encoded block that did not fit the caller's buffer, being
    /// drained from `out_cursor`.
    pending: Vec<u8>,
    out_cursor: usize,
    /// Working memory of the transform, kept from block to block.
    bufs: transform::ForwardBufs,
}

impl Encoder {
    /// Construct an encoder with the given block size (clamped to
    /// `MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE`).
    pub fn new(block_size: usize) -> Self {
        Self {
            block_size: block_size.clamp(MIN_BLOCK_SIZE, MAX_BLOCK_SIZE),
            input: Vec::new(),
            next_block: 0,
            pending: Vec::new(),
            out_cursor: 0,
            bufs: transform::ForwardBufs::default(),
        }
    }

    /// Copy what is left of `pending` into `output`; returns how much.
    fn drain(&mut self, output: &mut [u8]) -> usize {
        let rest = &self.pending[self.out_cursor..];
        let take = rest.len().min(output.len());
        output[..take].copy_from_slice(&rest[..take]);
        self.out_cursor += take;
        take
    }
}

/// Encode `block` (non-empty, at most `MAX_BLOCK_SIZE` bytes) into `out`,
/// exactly `8 + block.len()` bytes: the header, then the last column.
fn encode_block(block: &[u8], bufs: &mut transform::ForwardBufs, out: &mut [u8]) {
    let (header, column) = out.split_at_mut(8);
    let primary = transform::forward(block, bufs, column);
    header[..4].copy_from_slice(&(block.len() as u32).to_le_bytes());
    header[4..].copy_from_slice(&(primary as u32).to_le_bytes());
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
        let mut written = self.drain(output);
        // Blocks are transformed one at a time, each straight into
        // `output` when it fits there, or else into `pending`.
        while self.out_cursor == self.pending.len() && self.next_block < self.input.len() {
            let start = self.next_block;
            let end = start + self.block_size.min(self.input.len() - start);
            // `block` is never empty: `start < input.len()`.
            let block = &self.input[start..end];
            self.next_block = end;
            let size = 8 + block.len();
            let room = &mut output[written..];
            if room.len() >= size {
                encode_block(block, &mut self.bufs, &mut room[..size]);
                written += size;
            } else {
                self.pending.clear();
                self.pending.resize(size, 0);
                encode_block(block, &mut self.bufs, &mut self.pending);
                self.out_cursor = 0;
                written += self.drain(&mut output[written..]);
            }
        }
        Ok(RawProgress {
            consumed: 0,
            written,
            done: self.out_cursor == self.pending.len() && self.next_block >= self.input.len(),
        })
    }

    fn raw_reset(&mut self) {
        self.input.clear();
        self.next_block = 0;
        self.pending.clear();
        self.out_cursor = 0;
    }
}

// ─── decoder ─────────────────────────────────────────────────────────────

/// Streaming BWT decoder (inverse of [`Encoder`]).
///
/// Buffers the whole encoded stream, then decodes every block in one pass on
/// `finish` and drains the reconstructed bytes into the caller's output across
/// calls. Output size per block is bounded by that block's declared `len`, so
/// a crafted small input cannot expand without limit.
///
/// With an output limit set
/// ([`Decoder::set_output_limit`](crate::Decoder::set_output_limit), which
/// [`LimitedDecoder`](crate::limit::LimitedDecoder) calls), the block
/// headers are followed as the input arrives and the stream is refused with
/// [`Error::OutputLimitExceeded`] by the `decode` call that delivers the
/// `len` field of the block taking the running total past the limit —
/// before that block is buffered, and before any block is inverted.
#[derive(Debug)]
pub struct Decoder {
    input: Vec<u8>,
    output: Vec<u8>,
    out_cursor: usize,
    decoded: bool,
    /// Most bytes the caller will take; `u64::MAX` means no limit.
    /// Configuration: survives `reset`.
    output_limit: u64,
    /// Stream offset of the next block header the limit scan has not read
    /// yet (`u64`: on a 32-bit target a header may point past `usize`).
    scan_next: u64,
    /// Sum of the `len` fields the limit scan has read so far.
    scan_total: u64,
    /// The scan met a header `finish` will reject as corrupt; nothing after
    /// it can be trusted to be a header.
    scan_stopped: bool,
    /// The stream declares more than `output_limit`; every call fails
    /// until `reset`.
    over_limit: bool,
    /// Working memory of the inverse transform, kept from block to block.
    bufs: transform::InverseBufs,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// Construct a fresh decoder.
    pub fn new() -> Self {
        Self {
            input: Vec::new(),
            output: Vec::new(),
            out_cursor: 0,
            decoded: false,
            output_limit: u64::MAX,
            scan_next: 0,
            scan_total: 0,
            scan_stopped: false,
            over_limit: false,
            bufs: transform::InverseBufs::default(),
        }
    }

    /// Follow the block headers through the bytes already buffered plus
    /// `incoming` (which is not buffered yet), and fail as soon as the
    /// declared block lengths add up to more than the output limit.
    ///
    /// The transform is a permutation, so a block's `len` field *is* its
    /// decoded size; only the 4 `len` bytes of each header are read, and
    /// the block bodies are skipped over by offset.
    fn scan_headers(&mut self, incoming: &[u8]) -> Result<(), Error> {
        if self.over_limit {
            return Err(Error::OutputLimitExceeded);
        }
        if self.output_limit == u64::MAX || self.scan_stopped {
            return Ok(());
        }
        let buffered = self.input.len();
        let available = buffered as u64 + incoming.len() as u64;
        while self.scan_next + 4 <= available {
            // `scan_next + 4 <= available`, so these indices fit `usize`.
            let at = self.scan_next as usize;
            let mut field = [0u8; 4];
            for (k, b) in field.iter_mut().enumerate() {
                let i = at + k;
                *b = if i < buffered {
                    self.input[i]
                } else {
                    incoming[i - buffered]
                };
            }
            let len = u32::from_le_bytes(field);
            if len == 0 {
                // Corrupt; `finish` reports it, as it does without a limit.
                self.scan_stopped = true;
                break;
            }
            self.scan_total += u64::from(len);
            if self.scan_total > self.output_limit {
                self.over_limit = true;
                return Err(Error::OutputLimitExceeded);
            }
            self.scan_next += 8 + u64::from(len);
        }
        Ok(())
    }

    /// Decode the buffered block stream into `self.output`. Idempotent.
    fn decode_all(&mut self) -> Result<(), Error> {
        if self.over_limit {
            return Err(Error::OutputLimitExceeded);
        }
        if self.decoded {
            return Ok(());
        }
        let buf = &self.input[..];
        let mut pos = 0usize;
        // Bytes the blocks before this one decode to (the scan in `decode`
        // normally refuses first; this covers a limit set after buffering).
        let mut total = 0u64;
        // The blocks decode to at most the buffered size (each is its
        // header plus as many bytes as it decodes to), bounded by the
        // output limit: one allocation instead of repeated growth.
        let cap = (buf.len() as u64).min(self.output_limit);
        self.output.reserve(usize::try_from(cap).unwrap_or(0));
        while pos < buf.len() {
            // Each block header is 8 bytes: len (u32-LE) + primary (u32-LE).
            if buf.len() - pos < 8 {
                return Err(Error::UnexpectedEnd);
            }
            let len =
                u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
            let primary =
                u32::from_le_bytes([buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]])
                    as usize;
            pos += 8;

            // A zero-length block is never emitted by the encoder.
            if len == 0 {
                return Err(Error::Corrupt);
            }
            // Refuse the block that crosses the output limit before
            // building it (same order of checks as `scan_headers`).
            total += len as u64;
            if total > self.output_limit {
                self.over_limit = true;
                return Err(Error::OutputLimitExceeded);
            }
            // A primary index must address a real row.
            if primary >= len {
                return Err(Error::Corrupt);
            }
            // The last column must be fully present.
            if buf.len() - pos < len {
                return Err(Error::UnexpectedEnd);
            }
            let last_col = &buf[pos..pos + len];
            pos += len;

            transform::inverse(last_col, primary, &mut self.output, &mut self.bufs)?;
        }
        self.decoded = true;
        Ok(())
    }

    fn drain(&mut self, output: &mut [u8]) -> RawProgress {
        let remaining = self.output.len() - self.out_cursor;
        let take = remaining.min(output.len());
        output[..take].copy_from_slice(&self.output[self.out_cursor..self.out_cursor + take]);
        self.out_cursor += take;
        RawProgress {
            consumed: 0,
            written: take,
            done: self.out_cursor >= self.output.len(),
        }
    }
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if !self.decoded {
            // Before buffering: a stream over the limit is not worth keeping.
            self.scan_headers(input)?;
            self.input.extend_from_slice(input);
            return Ok(RawProgress {
                consumed: input.len(),
                written: 0,
                done: false,
            });
        }
        let p = self.drain(output);
        Ok(RawProgress {
            consumed: 0,
            written: p.written,
            done: p.done,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        self.decode_all()?;
        Ok(self.drain(output))
    }

    fn raw_reset(&mut self) {
        self.input.clear();
        self.output.clear();
        self.out_cursor = 0;
        self.decoded = false;
        // `output_limit` is configuration and is kept.
        self.scan_next = 0;
        self.scan_total = 0;
        self.scan_stopped = false;
        self.over_limit = false;
    }

    fn raw_set_output_limit(&mut self, max_output_bytes: u64) {
        self.output_limit = max_output_bytes;
        // Follow the headers again, from the start, under the new limit.
        self.scan_next = 0;
        self.scan_total = 0;
        self.scan_stopped = false;
    }
}
