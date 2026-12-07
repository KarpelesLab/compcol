//! Streaming RAR5 LZ77+Huffman decoder.
//!
//! ## Wire format
//!
//! Compressed input is a series of *blocks*. Every block starts with a
//! two-byte header:
//!
//! ```text
//! byte 0: block_flags
//!   bits 0..2  : codec_byte — valid bit count of the *final* compressed
//!                byte, minus 1. (i.e. the bitstream ends after
//!                `codec_byte + 1` bits of the last data byte.)
//!   bits 3..5  : byte_count — the block_size field below is
//!                `byte_count + 1` bytes long (1, 2 or 3 bytes).
//!   bit  6     : last_block — set on the final block of the stream.
//!   bit  7     : table_present — set when the block carries a fresh set
//!                of Huffman tables (otherwise the previous block's tables
//!                are reused).
//! byte 1: block_cksum — 0x5A ^ block_flags ^ size_b0 ^ size_b1 ^ size_b2
//! bytes 2..2+(byte_count+1): block_size (little-endian), number of
//!   compressed-data bytes that follow.
//! bytes 2+(byte_count+1) ..: the compressed bitstream proper.
//! ```
//!
//! The bitstream uses big-endian bit order (most-significant bit of each
//! byte first). When `table_present` is set, the very first bits of the
//! block carry a *pre-code* — 20 lengths in 4-bit nibbles (with an escape
//! sequence for runs of zeros) — followed by the canonical lengths of the
//! five main Huffman tables (sizes 306, 64, 16, 44) packed via the
//! pre-code's RLE.
//!
//! ## Calling convention
//!
//! Construct with [`Decoder::with_unpack_size`], specifying the expected
//! uncompressed byte count. Feed compressed input through [`raw_decode`](crate::traits::RawDecoder::raw_decode); the
//! decoder buffers internally and emits the uncompressed bytes through
//! `output`. When the unpack-size has been emitted the decoder transitions
//! to a Done state.
//!
//! Window size is supplied via [`Decoder::with_window_size`] — the RAR5
//! container header carries it; for stand-alone fuzz / integration use a
//! 1 MiB default is reasonable.
//!
//! ## Limitations
//!
//! The decoder does **not** parse the RAR5 archive container. Callers that
//! need to extract files from a `.rar` are expected to peel off the
//! container framing themselves (header blocks, file headers, multi-volume
//! continuations, etc.) and hand the inner compressed-data run to this
//! decoder.
//!
//! When the run is a **solid group** (several files sharing one LZ
//! stream), the container should also register each member's starting
//! offset via [`Decoder::add_file_boundary`] so the x86 filters can
//! compute file-relative addresses, as unrar does.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{RawDecoder, RawProgress};

use super::bits::BitBuf;
use super::filters::{Filter, FilterKind};
use super::huffman::Huffman;

// Huffman alphabet sizes per the RAR5 algorithm.
pub(crate) const HUFF_BC: usize = 20;
pub(crate) const HUFF_NC: usize = 306;
pub(crate) const HUFF_DC: usize = 64;
pub(crate) const HUFF_LDC: usize = 16;
pub(crate) const HUFF_RC: usize = 44;
pub(crate) const HUFF_TABLE_SIZE: usize = HUFF_NC + HUFF_DC + HUFF_LDC + HUFF_RC;

const MIN_WINDOW_SIZE: usize = 0x20000; // 128 KiB
const MAX_WINDOW_SIZE: usize = 0x4000_0000; // 1 GiB
const DEFAULT_WINDOW_SIZE: usize = 0x10_0000; // 1 MiB
/// Smallest step the window grows by (see `Decoder::window`).
const WINDOW_MIN_GROWTH: usize = 64 * 1024;

/// Most output one decode step produces before pausing to let the caller
/// drain it.
const READY_HIGH_WATER: usize = 1 << 20;

/// Least output a decode step aims for, however little room the caller has
/// left, so tiny output buffers don't pay the per-step overhead per byte.
const MIN_STEP: usize = 32 * 1024;

/// Longest match the length codes can express: base 2 + (7 << 9) + 511
/// extra, plus the distance bonus of up to 3.
const MAX_MATCH_LEN: u32 = 4100;

/// Cap on filters scheduled but not yet applied, matching unrar's
/// `MAX_UNPACK_FILTERS` and the RAR3 decoder's bound. Real archives keep a
/// handful pending; without a cap a stream of bare filter descriptors grows
/// the queue (and the work spent maintaining it) without producing output.
const MAX_PENDING_FILTERS: usize = 8192;

/// Streaming RAR5 LZ77+Huffman decoder. See module docs for framing.
pub struct Decoder {
    state: State,
    poisoned: bool,
    /// Bytes of a block header split across `raw_decode` calls: the first
    /// `hdr_len` of `hdr`. Block bodies go straight from the caller's input
    /// into `bits`, so this is the only input the decoder keeps aside.
    hdr: [u8; 5],
    hdr_len: usize,
    unpack_total: u64,
    /// The unpack size the decoder was constructed with (`u64::MAX` when
    /// unknown). `unpack_total` is overwritten with the real size once an
    /// unsized stream's last block is seen; `reset` restores it from here.
    declared_unpack: u64,
    window_size: usize,
    /// Cached `window_size - 1`. `window_size` is always a power of two
    /// so wrap-around is a single AND.
    window_mask: usize,
    /// LZ77 sliding window: a ring of `window_size` bytes, indexed via
    /// `window_mask`, that starts out all zeros (a match may reach before
    /// the start of the stream and copies zeros from there). Only a prefix
    /// is materialised: the Vec grows (zero-filled) ahead of the write
    /// position, so a small stream in a large window neither allocates
    /// nor clears all of it, and a reset only has to forget what was
    /// written. Bytes at or past `window.len()` are zeros never written;
    /// the ring only wraps once the Vec has reached `window_size`.
    window: Vec<u8>,
    window_pos: usize,
    /// 4-deep distance LRU. Entry 0 is the most recent.
    dist_cache: [u32; 4],
    /// Last decoded match length, for the "repeat last match" main code.
    last_len: u32,
    /// Cached tables across blocks (RAR5 lets a block opt out of carrying
    /// new tables).
    tables: Option<Box<Tables>>,
    /// The current block's bytes and bit cursor (meaningful in
    /// `State::InBlock`).
    bits: BitBuf,
    /// Output bytes emitted to the window but not yet passed on: the last
    /// `win_pending` bytes before `window_pos`. They are copied straight
    /// from the window to the caller when no filter covers them, or staged
    /// into `ready` (filtered where a filter covers them). Kept below half
    /// the window plus one match (see `flush_at`), so they are never
    /// overwritten before they are passed on.
    win_pending: usize,
    /// Absolute offset (in the unpacked stream) of the first of the
    /// `win_pending` bytes: everything before it is in `ready` or already
    /// delivered. Used to identify which pending filters fire when.
    pending_start: u64,
    /// `win_pending` level at which decoding stops to pass window bytes on
    /// (see [`Decoder::flush_ready_through_filters`]).
    flush_at: usize,
    /// Pending filters waiting on their target byte range to be produced.
    /// Kept sorted by `start` (equal starts in arrival order) — see
    /// [`Decoder::schedule_filter`] — and bounded by `MAX_PENDING_FILTERS`.
    pending_filters: VecDeque<Filter>,
    /// Output we've finalised (filters applied if applicable) and that is
    /// ready to flow to the caller: `ready[ready_head..]`, emitted from the
    /// front. Precedes the `win_pending` bytes in stream order.
    ready: Vec<u8>,
    ready_head: usize,
    /// Working space for a Delta filter whose source wraps the window.
    scratch: Vec<u8>,
    /// Sorted starting offsets (in the unpacked stream) of the files a
    /// solid group concatenates, registered via
    /// [`Decoder::add_file_boundary`]. Position-dependent filters (x86)
    /// compute their addresses relative to the containing file, matching
    /// unrar/libarchive. An implicit boundary at 0 always exists.
    file_boundaries: Vec<u64>,
}

#[derive(Debug)]
struct Tables {
    nc: Huffman,  // main code, 306 symbols
    dc: Huffman,  // distance code, 64 symbols
    ldc: Huffman, // low-distance code, 16 symbols
    rc: Huffman,  // repeat-distance / length code, 44 symbols
}

enum State {
    /// Awaiting the next block header.
    BlockHeader,
    /// Collecting a block's body into `Decoder::bits`: `remaining` bytes
    /// are still to come.
    BlockBody {
        remaining: usize,
        last_block: bool,
        table_present: bool,
    },
    /// Inside a block. The block has been fully buffered into
    /// `Decoder::bits`.
    InBlock { last_block: bool },
    /// Stream finished — we've emitted `unpack_total` bytes.
    Done,
}

impl Decoder {
    /// Construct a decoder with a default 1 MiB window and no declared
    /// unpack size. The decoder will continue producing output until it
    /// sees a block with the `last_block` flag set.
    pub fn new() -> Self {
        Self::with_unpack_size_and_window(u64::MAX, DEFAULT_WINDOW_SIZE)
    }

    /// Construct a decoder declaring the total uncompressed byte count.
    /// The decoder stops once it has emitted exactly `n` bytes, even if
    /// more compressed input is available.
    pub fn with_unpack_size(n: u64) -> Self {
        Self::with_unpack_size_and_window(n, DEFAULT_WINDOW_SIZE)
    }

    /// Construct a decoder with an explicit window size (must be a power
    /// of two in `MIN_WINDOW_SIZE..=MAX_WINDOW_SIZE`).
    pub fn with_window_size(window_size: usize) -> Self {
        Self::with_unpack_size_and_window(u64::MAX, window_size)
    }

    /// Combined constructor with both an unpack size and an explicit
    /// window size.
    pub fn with_unpack_size_and_window(unpack: u64, window_size: usize) -> Self {
        let ws = window_size
            .clamp(MIN_WINDOW_SIZE, MAX_WINDOW_SIZE)
            .next_power_of_two();
        debug_assert!(ws.is_power_of_two());
        Self {
            state: State::BlockHeader,
            poisoned: false,
            hdr: [0; 5],
            hdr_len: 0,
            unpack_total: unpack,
            declared_unpack: unpack,
            window_size: ws,
            window_mask: ws - 1,
            window: Vec::new(),
            window_pos: 0,
            dist_cache: [0; 4],
            last_len: 0,
            tables: None,
            bits: BitBuf::new(),
            win_pending: 0,
            pending_start: 0,
            flush_at: ws / 2,
            pending_filters: VecDeque::new(),
            ready: Vec::new(),
            ready_head: 0,
            scratch: Vec::new(),
            file_boundaries: Vec::new(),
        }
    }

    /// Declare that a new file starts at absolute unpacked-stream offset
    /// `pos` — needed when this decoder runs over a **solid group** (one
    /// continuous LZ stream concatenating several files).
    ///
    /// The x86 E8/E8E9 filters rewrite call targets relative to the start
    /// of the *containing file*, not the solid stream (unrar resets its
    /// position base per extracted file; libarchive tracks the same value
    /// as `solid_offset`). A container driving a solid group should
    /// register each member's starting offset (the cumulative unpacked
    /// sizes of the members before it) before decoding; boundaries may be
    /// registered ahead of time and in any order. Without registrations
    /// every filter is file-relative to offset 0, which is correct for the
    /// single-file (non-solid) case.
    ///
    /// Unlike the unpack size, boundaries describe one particular stream:
    /// [`reset`](crate::Decoder::reset) clears them, so re-register them
    /// before decoding the next solid group.
    pub fn add_file_boundary(&mut self, pos: u64) {
        if let Err(idx) = self.file_boundaries.binary_search(&pos) {
            self.file_boundaries.insert(idx, pos);
        }
    }

    /// Starting offset of the file containing unpacked-stream position
    /// `pos` (0 when no boundary at or before `pos` is registered).
    fn file_start_for(&self, pos: u64) -> u64 {
        match self.file_boundaries.binary_search(&pos) {
            Ok(_) => pos,
            Err(0) => 0,
            Err(idx) => self.file_boundaries[idx - 1],
        }
    }

    fn poison(&mut self, e: Error) -> Error {
        self.poisoned = true;
        e
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        // Input is taken one block at a time, straight into the bit
        // reader (RAR5 block sizes are self-described in the header, and
        // decoding needs random access to the bytes of a block); input past
        // the current block is left to the caller until it is needed.
        let mut consumed = 0usize;
        let mut written = 0usize;

        loop {
            // Drain whatever's ready into the caller's output.
            written += self.deliver(&mut output[written..]);
            if self.pending_start == self.unpack_total
                && self.win_pending == 0
                && self.ready_head == self.ready.len()
            {
                self.state = State::Done;
            }
            if matches!(self.state, State::Done) {
                // Terminal: report completion so the bridge yields StreamEnd.
                // This returns before the "accept more bytes" block below, so
                // reporting `false` left a container that passes trailing
                // bytes (the next header) getting OutputFull with nothing
                // consumed and nothing written — an unbreakable caller loop.
                return Ok(RawProgress {
                    consumed,
                    written,
                    done: true,
                });
            }
            if written == output.len() && self.has_deliverable() {
                return Ok(RawProgress {
                    consumed,
                    written,
                    done: false,
                });
            }

            // Try to make progress, decoding about as much as the caller
            // still has room for.
            let progressed = match self.step(&input[consumed..], output.len() - written) {
                Ok((n, p)) => {
                    consumed += n;
                    p
                }
                Err(e) => return Err(self.poison(e)),
            };
            if !progressed {
                // A block that can go no further while input remains has
                // reached the unpack size with a filter still short of its
                // range: nothing more can come out, and what follows is
                // surplus. Take it, so a caller loop always sees progress.
                if matches!(self.state, State::InBlock { .. }) {
                    consumed = input.len();
                }
                return Ok(RawProgress {
                    consumed,
                    written,
                    done: false,
                });
            }
        }
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        // Drain, resuming any block decoding that paused at
        // READY_HIGH_WATER; this also marks the stream Done when complete.
        let written = self.raw_decode(&[], output)?.written;
        match &self.state {
            State::Done => Ok(RawProgress {
                consumed: 0,
                written,
                done: true,
            }),
            State::BlockHeader if self.hdr_len == 0 && self.unpack_total == 0 => {
                self.state = State::Done;
                Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: true,
                })
            }
            _ => {
                if written == 0 && !self.has_deliverable() {
                    Err(self.poison(Error::UnexpectedEnd))
                } else {
                    Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: false,
                    })
                }
            }
        }
    }

    fn raw_reset(&mut self) {
        self.state = State::BlockHeader;
        self.poisoned = false;
        self.hdr_len = 0;
        // An unsized decoder learns its total from the first stream's last
        // block; carrying that over would silently truncate the next stream.
        self.unpack_total = self.declared_unpack;
        // Back to all zeros: what was written is dropped, and regrowing
        // zero-fills only as far as the next stream writes.
        self.window.clear();
        self.window_pos = 0;
        self.dist_cache = [0; 4];
        self.last_len = 0;
        self.tables = None;
        self.win_pending = 0;
        self.pending_start = 0;
        self.flush_at = self.window_size / 2;
        self.pending_filters.clear();
        self.ready.clear();
        self.ready_head = 0;
        // A reset starts an unrelated stream: stale solid-group boundaries
        // would skew every later x86 filter's position base.
        self.file_boundaries.clear();
    }
}

impl Decoder {
    /// Single attempt to advance the state machine, taking what it needs
    /// from `input`. Returns the bytes of `input` consumed and whether we
    /// made progress (consumed input, produced output, or transitioned
    /// state).
    ///
    /// `room` is how much the caller can still take; block decoding stops
    /// after roughly that much output (within `MIN_STEP..=READY_HIGH_WATER`).
    fn step(&mut self, input: &[u8], room: usize) -> Result<(usize, bool), Error> {
        match &mut self.state {
            State::Done => Ok((0, false)),
            State::BlockHeader => {
                // block_flags + cksum + a 1..=3 byte size field, collected
                // in `hdr` when it arrives split across calls.
                let Some(&flags) = self.hdr[..self.hdr_len].first().or(input.first()) else {
                    return Ok((0, false));
                };
                let byte_count = ((flags >> 3) & 7) as usize;
                if byte_count > 2 {
                    return Err(Error::Corrupt);
                }
                let header_len = 2 + byte_count + 1;
                let take = (header_len - self.hdr_len).min(input.len());
                self.hdr[self.hdr_len..self.hdr_len + take].copy_from_slice(&input[..take]);
                self.hdr_len += take;
                if self.hdr_len < header_len {
                    return Ok((take, take > 0));
                }
                self.hdr_len = 0;
                let bit_size = (flags & 7) + 1; // valid bits in last byte
                let last_block = (flags & 0x40) != 0;
                let table_present = (flags & 0x80) != 0;
                let cksum_byte = self.hdr[1];
                let mut size_bytes = [0u8; 3];
                size_bytes[..=byte_count].copy_from_slice(&self.hdr[2..header_len]);
                let computed_cksum = 0x5A ^ flags ^ size_bytes[0] ^ size_bytes[1] ^ size_bytes[2];
                if computed_cksum != cksum_byte {
                    return Err(Error::BadHeader);
                }
                let block_size =
                    u32::from_le_bytes([size_bytes[0], size_bytes[1], size_bytes[2], 0]) as usize;
                if block_size == 0 {
                    return Err(Error::Corrupt);
                }
                // Reserve only for what has arrived: the size field alone
                // must not make the decoder allocate.
                self.bits
                    .begin(block_size.min(input.len() - take), bit_size);
                self.state = State::BlockBody {
                    remaining: block_size,
                    last_block,
                    table_present,
                };
                Ok((take, true))
            }
            State::BlockBody {
                remaining,
                last_block,
                table_present,
            } => {
                let take = (*remaining).min(input.len());
                if take == 0 {
                    return Ok((0, false));
                }
                self.bits.push(&input[..take]);
                *remaining -= take;
                if *remaining > 0 {
                    return Ok((take, true));
                }
                let (last_block, table_present) = (*last_block, *table_present);
                self.bits.end_fill();
                if table_present {
                    let mut bits = core::mem::take(&mut self.bits);
                    let tables = self.read_tables(&mut bits);
                    self.bits = bits;
                    self.tables = Some(Box::new(tables?));
                }
                if self.tables.is_none() {
                    // First block must carry tables.
                    return Err(Error::Corrupt);
                }
                self.state = State::InBlock { last_block };
                Ok((take, true))
            }
            State::InBlock { last_block } => {
                let last_block = *last_block;
                // Yield once about `room` bytes of new output are waiting
                // for the caller (they then go straight from the window to
                // it), and never decode more than READY_HIGH_WATER at once.
                // A block can expand to gigabytes (one bit per multi-KiB
                // match), so decoding it whole before returning would buffer
                // all of it here — beyond the reach of an output cap like
                // `LimitedDecoder`. The block's bit position is kept in
                // `self.bits`, so the next call resumes where this stops.
                let stop_at = self
                    .cur_out_pos()
                    .saturating_add(room.clamp(MIN_STEP, READY_HIGH_WATER) as u64);
                let mut bits = core::mem::take(&mut self.bits);
                let res = self.decode_in_block(&mut bits, stop_at);
                self.bits = bits;
                let made_progress = res?;
                if self.bits.at_end() {
                    self.state = State::BlockHeader;
                    if last_block && self.unpack_total == u64::MAX {
                        // Mark the stream as terminated; any extra input is
                        // surplus.
                        self.unpack_total = self.cur_out_pos();
                    }
                    // Apply filters completed by finishing the block.
                    self.flush_ready_through_filters(false)?;
                    return Ok((0, true));
                }
                Ok((0, made_progress))
            }
        }
    }

    /// Decode commands from the current block until the block ends, the
    /// unpack-size cap is reached or the output reaches stream offset
    /// `stop_at`. Returns true if any forward progress was made.
    fn decode_in_block(&mut self, bits: &mut BitBuf, stop_at: u64) -> Result<bool, Error> {
        let mut progressed = false;
        loop {
            if self.win_pending >= self.flush_at {
                // Pass window bytes on: apply a filter that just became
                // complete, and once half the window is pending, stage it
                // all out so the window can't overwrite it.
                let full = self.win_pending >= self.window_size / 2;
                self.flush_ready_through_filters(full)?;
            }
            if bits.at_end() {
                return Ok(progressed);
            }
            let pos = self.cur_out_pos();
            if pos >= self.unpack_total {
                self.flush_ready_through_filters(false)?;
                return Ok(progressed);
            }
            if pos >= stop_at {
                return Ok(true);
            }
            let t = self.tables.as_ref().ok_or(Error::Corrupt)?;
            let num = t.nc.decode(bits)?;
            progressed = true;
            match num {
                0..=255 => {
                    self.emit_literal(num as u8);
                }
                256 => {
                    // Filter descriptor.
                    let filter = read_filter(bits, self.window_size, self.cur_out_pos())?;
                    self.schedule_filter(filter)?;
                }
                257 => {
                    // Repeat the *previous* match — last_len from dist_cache[0].
                    if self.last_len == 0 {
                        return Err(Error::Corrupt);
                    }
                    let dist = self.dist_cache[0];
                    self.emit_match(self.last_len, dist)?;
                }
                258..=261 => {
                    let idx = (num - 258) as usize;
                    let dist = self.dist_cache[idx];
                    // Touch: move dist to front.
                    for j in (1..=idx).rev() {
                        self.dist_cache[j] = self.dist_cache[j - 1];
                    }
                    self.dist_cache[0] = dist;
                    let len_sym = t.rc.decode(bits)?;
                    let length = decode_length(bits, len_sym)?;
                    self.emit_match(length, dist)?;
                }
                262..=305 => {
                    let len_sym = (num - 262) as u32;
                    let length = decode_length(bits, len_sym as u16)?;
                    // New distance.
                    let dist_slot = t.dc.decode(bits)?;
                    let dist = decode_distance(bits, dist_slot, &t.ldc)?;
                    // Length is adjusted by distance per RAR5 spec.
                    let adj_len = adjust_length(length, dist);
                    self.dist_cache[3] = self.dist_cache[2];
                    self.dist_cache[2] = self.dist_cache[1];
                    self.dist_cache[1] = self.dist_cache[0];
                    self.dist_cache[0] = dist;
                    self.emit_match(adj_len, dist)?;
                }
                _ => return Err(Error::Corrupt),
            }
        }
    }

    #[inline]
    fn emit_literal(&mut self, b: u8) {
        if self.window_pos >= self.window.len() {
            self.grow_window(self.window_pos + 1);
        }
        self.window[self.window_pos] = b;
        self.window_pos = (self.window_pos + 1) & self.window_mask;
        self.win_pending += 1;
    }

    /// Materialise at least `need` bytes of the window (capped at the ring
    /// size), at least doubling it so the zero-fill stays proportional to
    /// the output.
    #[cold]
    #[inline(never)]
    fn grow_window(&mut self, need: usize) {
        let len = need
            .max(self.window.len().saturating_mul(2))
            .max(WINDOW_MIN_GROWTH)
            .min(self.window_size);
        if len > self.window.len() {
            self.window.resize(len, 0);
        }
    }

    fn emit_match(&mut self, length: u32, dist: u32) -> Result<(), Error> {
        if dist == 0 || dist as usize > self.window_size {
            return Err(Error::InvalidDistance);
        }
        // The length codes top out at MAX_MATCH_LEN; the bound is what keeps
        // a match from overwriting window bytes not yet passed on.
        if !(2..=MAX_MATCH_LEN).contains(&length) {
            return Err(Error::Corrupt);
        }
        let ws = self.window_size;
        let wmask = self.window_mask;
        let off = dist as usize;
        // Clamp the run to the declared unpack total (the old loop broke per
        // byte once it was reached — produce exactly the same byte count).
        let remaining = self.unpack_total.saturating_sub(self.cur_out_pos());
        let length_n = (length as u64).min(remaining) as usize;
        if self.window.len() < ws {
            // Not wrapped yet: everything written is in front of
            // `window_pos`. A match from there needs the window up to the
            // end of its copy; one reaching before the start of the stream
            // reads the unwritten tail of the ring, so materialise all of it.
            let need = if off > self.window_pos {
                ws
            } else {
                self.window_pos + length_n
            };
            if need > self.window.len() {
                self.grow_window(need);
            }
        }
        let mut src = (self.window_pos + ws - off) & wmask;

        if off == 1 {
            // Distance-1 run: one repeated byte, read before any window
            // write (src is behind window_pos). Fill the window in
            // wrap-capped segments.
            let b = self.window[src];
            let mut done = 0usize;
            while done < length_n {
                let run = (length_n - done).min(ws - self.window_pos);
                let sp = self.window_pos;
                self.window[sp..sp + run].fill(b);
                self.window_pos = (self.window_pos + run) & wmask;
                done += run;
            }
        } else if off >= length_n {
            // Non-overlapping: copy in contiguous window segments.
            let mut done = 0usize;
            while done < length_n {
                let run = (length_n - done).min(ws - src).min(ws - self.window_pos);
                let sp = self.window_pos;
                // off >= length_n >= run and the run is capped to avoid a ring
                // wrap, so source and destination never overlap: bulk-copy the
                // disjoint window segment, matching the per-byte writes exactly.
                self.window.copy_within(src..src + run, sp);
                src = (src + run) & wmask;
                self.window_pos = (self.window_pos + run) & wmask;
                done += run;
            }
        } else if src < self.window_pos && self.window_pos + length_n <= ws {
            // Overlapping match clear of the ring's end: the bytes from
            // `src` repeat with period `off`, so copy forward a doubling
            // span at a time, each from bytes already final.
            let start = self.window_pos;
            let mut done = 0usize;
            while done < length_n {
                let k = (off + done).min(length_n - done);
                self.window.copy_within(src..src + k, start + done);
                done += k;
            }
            self.window_pos = (start + length_n) & wmask;
        } else {
            // Overlapping match across the ring's end: each written byte
            // feeds a later read.
            for _ in 0..length_n {
                self.window[self.window_pos] = self.window[src];
                src = (src + 1) & wmask;
                self.window_pos = (self.window_pos + 1) & wmask;
            }
        }
        self.win_pending += length_n;
        self.last_len = length;
        Ok(())
    }

    /// Current absolute offset of the next byte we *would* emit.
    #[inline]
    fn cur_out_pos(&self) -> u64 {
        self.pending_start + self.win_pending as u64
    }

    /// The oldest `n` (at most `win_pending`) window bytes not yet passed
    /// on, in stream order, as two pieces (the second is non-empty only
    /// when they wrap the ring).
    fn pending_slices(&self, n: usize) -> (&[u8], &[u8]) {
        ring_tail(&self.window, self.window_pos, self.win_pending, n)
    }

    /// How many of the pending window bytes may go to the caller as they
    /// are: those before the next pending filter's start.
    fn passable_pending(&self) -> usize {
        match self.pending_filters.front() {
            None => self.win_pending,
            Some(f) => {
                let gap = f.start.saturating_sub(self.pending_start);
                gap.min(self.win_pending as u64) as usize
            }
        }
    }

    /// Whether any output can be handed to the caller right now.
    fn has_deliverable(&self) -> bool {
        self.ready_head < self.ready.len() || self.passable_pending() > 0
    }

    /// Copy as much finished output as fits into `out`: first what is
    /// staged in `ready`, then (once that is empty) unfiltered bytes
    /// straight from the window. Returns the byte count written.
    fn deliver(&mut self, out: &mut [u8]) -> usize {
        let live = &self.ready[self.ready_head..];
        let n = live.len().min(out.len());
        out[..n].copy_from_slice(&live[..n]);
        self.ready_head += n;
        if self.ready_head < self.ready.len() {
            return n;
        }
        self.ready.clear();
        self.ready_head = 0;
        let m = self.passable_pending().min(out.len() - n);
        if m > 0 {
            let (a, b) = self.pending_slices(m);
            out[n..n + a.len()].copy_from_slice(a);
            out[n + a.len()..n + m].copy_from_slice(b);
            self.pending_start += m as u64;
            self.win_pending -= m;
        }
        n + m
    }

    /// Make room in `ready` for `n` more bytes, first discarding the
    /// already-delivered head once it outweighs the live part (so the
    /// shifting stays amortised O(1) per byte).
    fn ready_reserve(&mut self, n: usize) {
        if self.ready_head > 0 && self.ready_head >= self.ready.len() - self.ready_head {
            self.ready.drain(..self.ready_head);
            self.ready_head = 0;
        }
        self.ready.reserve(n);
    }

    /// Move the oldest `n` (at most `win_pending`) pending window bytes to
    /// `ready` unchanged.
    fn stage_to_ready(&mut self, n: usize) {
        let n = n.min(self.win_pending);
        if n == 0 {
            return;
        }
        self.ready_reserve(n);
        let (a, b) = ring_tail(&self.window, self.window_pos, self.win_pending, n);
        self.ready.extend_from_slice(a);
        self.ready.extend_from_slice(b);
        self.pending_start += n as u64;
        self.win_pending -= n;
    }

    /// Queue a freshly parsed filter, keeping `pending_filters` sorted by
    /// start. A filter goes after every queued filter with the same start,
    /// which is exactly the order a stable sort by start would give — so
    /// the flush never has to sort, and a stalled head filter no longer
    /// makes every later symbol pay for re-sorting the whole queue.
    fn schedule_filter(&mut self, filter: Filter) -> Result<(), Error> {
        // Starts almost always arrive in increasing order: append directly.
        let idx = match self.pending_filters.back() {
            Some(last) if last.start > filter.start => self
                .pending_filters
                .partition_point(|f| f.start <= filter.start),
            _ => self.pending_filters.len(),
        };
        self.pending_filters.insert(idx, filter);
        if self.pending_filters.len() > MAX_PENDING_FILTERS {
            // Same policy as the RAR3 decoder: drain the windows that are
            // already complete; a stream still over the cap is hostile or
            // malformed.
            self.flush_ready_through_filters(false)?;
            if self.pending_filters.len() > MAX_PENDING_FILTERS {
                return Err(Error::Corrupt);
            }
        }
        Ok(())
    }

    /// Apply every pending filter whose whole range has been produced,
    /// staging its range (and the unfiltered bytes before it) from the
    /// window into `ready`. With `full`, also stage every other pending
    /// window byte that can go (all of them unless a filter is still
    /// waiting for its range), freeing the window for more output. Filters
    /// not yet fully covered stay in `pending_filters`.
    ///
    /// Afterwards `flush_at` is the `win_pending` level at which this has
    /// to run again: the waiting head filter's length when its range starts
    /// right at the pending bytes, else half the window. Either way it is
    /// at most half the window (filter lengths are capped there), so with
    /// one match of slack the pending bytes never reach the write position.
    fn flush_ready_through_filters(&mut self, full: bool) -> Result<(), Error> {
        // `pending_filters` is kept sorted by start (`schedule_filter`), so
        // the front is always the next filter to serve.
        loop {
            let Some(f) = self.pending_filters.front().copied() else {
                if full {
                    self.stage_to_ready(self.win_pending);
                }
                break;
            };
            if f.start < self.pending_start {
                // The filter starts inside bytes already passed on (it
                // overlaps an earlier filter's region). unrar skips such a
                // filter — its start lies behind the written border — so
                // drop it too. Leaving it at the head of the queue stalled
                // all further output.
                self.pending_filters.pop_front();
                continue;
            }
            let length = f.length as usize;
            let lead = f.start - self.pending_start;
            let covered = lead
                .checked_add(length as u64)
                .is_some_and(|end| end <= self.win_pending as u64);
            if !covered {
                if full {
                    // Bytes ahead of the filter can go; its range has to
                    // wait in the window.
                    self.stage_to_ready(lead.min(self.win_pending as u64) as usize);
                }
                break;
            }
            // lead + length <= win_pending, so both fit in usize.
            self.stage_to_ready(lead as usize);
            // Propagate filter failures instead of silently emitting the
            // raw, unfiltered bytes. An unsupported or corrupt filter would
            // otherwise yield wrong output with no error.
            //
            // The transform's position base is relative to the *containing
            // file*, not the solid stream (see `add_file_boundary`);
            // identical to `f.start` in the single-file case.
            let file_rel = Filter {
                start: f.start - self.file_start_for(f.start),
                ..f
            };
            self.ready_reserve(length);
            let at = self.ready.len();
            self.ready.resize(at + length, 0);
            let src = ring_tail(&self.window, self.window_pos, self.win_pending, length);
            super::filters::apply_into(&file_rel, src, &mut self.ready[at..], &mut self.scratch)?;
            self.pending_start += length as u64;
            self.win_pending -= length;
            self.pending_filters.pop_front();
        }
        self.flush_at = match self.pending_filters.front() {
            Some(f) if f.start == self.pending_start => f.length as usize,
            _ => self.window_size / 2,
        };
        Ok(())
    }

    /// Read the five Huffman tables (BC pre-code + NC + DC + LDC + RC) at
    /// the start of a `table_present` block.
    fn read_tables(&mut self, bits: &mut BitBuf) -> Result<Tables, Error> {
        // Phase A: 20 nibbles for the bit-length pre-code, with an escape.
        let mut bc_lens = [0u8; HUFF_BC];
        let mut i = 0;
        while i < HUFF_BC {
            let n = bits.read(4)? as u8;
            if n < 15 {
                bc_lens[i] = n;
                i += 1;
            } else {
                // Escape: read another nibble.
                let m = bits.read(4)? as u8;
                if m == 0 {
                    bc_lens[i] = 15;
                    i += 1;
                } else {
                    let run = (m as usize) + 2;
                    let end = (i + run).min(HUFF_BC);
                    while i < end {
                        bc_lens[i] = 0;
                        i += 1;
                    }
                }
            }
        }
        let bc = Huffman::from_lengths(&bc_lens)?;
        if bc.is_empty() {
            return Err(Error::InvalidHuffmanTree);
        }

        // Phase B: decode HUFF_TABLE_SIZE entries using `bc`, with the RLE
        // codes 16..=19.
        let mut table = vec![0u8; HUFF_TABLE_SIZE];
        let mut idx = 0;
        while idx < HUFF_TABLE_SIZE {
            let sym = bc.decode(bits)?;
            match sym {
                0..=15 => {
                    table[idx] = sym as u8;
                    idx += 1;
                }
                16 => {
                    // Repeat previous code (idx-1) for (read 3 bits) + 3 times.
                    if idx == 0 {
                        return Err(Error::Corrupt);
                    }
                    let n = bits.read(3)? as usize + 3;
                    let prev = table[idx - 1];
                    let end = (idx + n).min(HUFF_TABLE_SIZE);
                    while idx < end {
                        table[idx] = prev;
                        idx += 1;
                    }
                }
                17 => {
                    if idx == 0 {
                        return Err(Error::Corrupt);
                    }
                    let n = bits.read(7)? as usize + 11;
                    let prev = table[idx - 1];
                    let end = (idx + n).min(HUFF_TABLE_SIZE);
                    while idx < end {
                        table[idx] = prev;
                        idx += 1;
                    }
                }
                18 => {
                    let n = bits.read(3)? as usize + 3;
                    let end = (idx + n).min(HUFF_TABLE_SIZE);
                    while idx < end {
                        table[idx] = 0;
                        idx += 1;
                    }
                }
                _ => {
                    // 19 or higher: run of zeros (variable size).
                    let n = bits.read(7)? as usize + 11;
                    let end = (idx + n).min(HUFF_TABLE_SIZE);
                    while idx < end {
                        table[idx] = 0;
                        idx += 1;
                    }
                }
            }
        }

        let nc = Huffman::from_lengths(&table[0..HUFF_NC])?;
        let dc = Huffman::from_lengths(&table[HUFF_NC..HUFF_NC + HUFF_DC])?;
        let ldc = Huffman::from_lengths(&table[HUFF_NC + HUFF_DC..HUFF_NC + HUFF_DC + HUFF_LDC])?;
        let rc = Huffman::from_lengths(&table[HUFF_NC + HUFF_DC + HUFF_LDC..HUFF_TABLE_SIZE])?;
        if nc.is_empty() {
            return Err(Error::InvalidHuffmanTree);
        }
        Ok(Tables { nc, dc, ldc, rc })
    }
}

/// The oldest `n` (at most `back`) of the `back` bytes written to the ring
/// `window` just before position `pos`, in order, as two pieces (the second
/// non-empty only when they wrap). `window` is either the whole ring or,
/// before it first wraps, a prefix holding everything written (`back <=
/// pos`), so the ring size is `window.len()` whenever wrapping matters.
fn ring_tail(window: &[u8], pos: usize, back: usize, n: usize) -> (&[u8], &[u8]) {
    let n = n.min(back);
    let start = if back <= pos {
        pos - back
    } else {
        window.len() - (back - pos)
    };
    let first = n.min(window.len() - start);
    (&window[start..start + first], &window[..n - first])
}

/// Decode an RAR5 length value from the bitstream given a length symbol
/// `code` (the value read out of either the main code minus 262, or the
/// length-code table RC). Returns the *unadjusted* length.
fn decode_length(bits: &mut BitBuf, code: u16) -> Result<u32, Error> {
    let mut length: u32 = 2;
    let lbits: u32;
    if code < 8 {
        lbits = 0;
        length += code as u32;
    } else {
        lbits = (code as u32 / 4) - 1;
        length += (4 | (code as u32 & 3)) << lbits;
    }
    if lbits > 0 {
        length += bits.read(lbits)?;
    }
    Ok(length)
}

/// Distance adjustment: per RAR5, larger distances imply a "small length
/// bonus" because they're statistically used for longer copies.
fn adjust_length(length: u32, dist: u32) -> u32 {
    let mut len = length;
    if dist > 0x100 {
        len += 1;
    }
    if dist > 0x2000 {
        len += 1;
    }
    if dist > 0x40000 {
        len += 1;
    }
    len
}

/// Decode a distance given the distance slot. For slots with extra bits
/// >= 4, the lower 4 bits come from the low-distance Huffman table `ldc`.
fn decode_distance(bits: &mut BitBuf, dist_slot: u16, ldc: &Huffman) -> Result<u32, Error> {
    // `dist_slot` is decoded from the DC Huffman table, which has exactly
    // HUFF_DC (64) symbols, so it is in 0..=63. Guard against an
    // out-of-contract value: with slots > 63, `dbits` would exceed 30 and
    // the shifts below could overflow. This keeps the function within the
    // RAR5 distance-slot range.
    if dist_slot as usize >= HUFF_DC {
        return Err(Error::Corrupt);
    }
    // Accumulate in u64. For slot 63 the base is 0xC0000001 and the
    // attacker-supplied high/low bits can push the running total past
    // u32::MAX (e.g. 0xC0000001 + 0x3FFFFFF0 + 0xF == 0x1_0000_0000),
    // which would overflow a u32 — a debug-build panic and a release-build
    // wrap. Working in u64 keeps every intermediate exact; we bound-check
    // before narrowing back to the u32 that `emit_match` consumes.
    let mut dist: u64;
    let dbits: u32;
    if dist_slot < 4 {
        dbits = 0;
        dist = 1 + dist_slot as u64;
    } else {
        dbits = (dist_slot as u32 / 2) - 1;
        dist = 1 + ((2 | (dist_slot as u64 & 1)) << dbits);
    }
    if dbits > 0 {
        if dbits >= 4 {
            // `high_extra = dbits - 4` can be as large as 26 for slot 63,
            // which exceeds BitBuf::read's documented 1..=16-bit limit (it
            // debug-asserts n <= 16). Read it in <=16-bit chunks so debug
            // builds don't panic and the value is assembled MSB-first
            // exactly as a single wide read would have produced it.
            let high_extra = dbits - 4;
            if high_extra > 0 {
                let mut high: u32 = 0;
                let mut remaining = high_extra;
                while remaining > 0 {
                    let chunk = remaining.min(16);
                    let part = bits.read(chunk)?;
                    high = (high << chunk) | part;
                    remaining -= chunk;
                }
                dist += (high as u64) << 4;
            }
            let low = ldc.decode(bits)? as u64;
            dist += low;
        } else {
            let extra = bits.read(dbits)? as u64;
            dist += extra;
        }
    }
    // A distance above u32::MAX cannot be a valid back-reference (the window
    // is at most 4 GiB and `emit_match` works in u32), so reject it here
    // before the narrowing cast rather than letting it wrap. `emit_match`
    // applies the precise `> window_size` bound on the in-range value.
    if dist > u32::MAX as u64 {
        return Err(Error::InvalidDistance);
    }
    Ok(dist as u32)
}

/// Read a filter descriptor immediately after the main code emits 256.
/// `cur_pos` is the absolute offset in the unpacked stream of the next
/// byte the decoder *would* emit.
fn read_filter(bits: &mut BitBuf, window_size: usize, cur_pos: u64) -> Result<Filter, Error> {
    let block_start = read_filter_uint(bits)?;
    let block_length = read_filter_uint(bits)?;
    if !(4..=0x40_0000).contains(&block_length) {
        return Err(Error::Corrupt);
    }
    if block_length as usize > window_size / 2 {
        return Err(Error::Corrupt);
    }
    let ftype_raw = bits.read(3)?;
    let kind = match ftype_raw {
        1 => FilterKind::X86Call,
        2 => FilterKind::X86CallJmp,
        0 => {
            let channels = bits.read(5)? as u8 + 1;
            FilterKind::Delta { channels }
        }
        3 => FilterKind::Arm,
        _ => return Err(Error::Unsupported),
    };
    // `cur_pos` is a u64 stream offset; refuse the (unreachable in practice)
    // wrap rather than scheduling a filter at a bogus position.
    let start = cur_pos
        .checked_add(block_start as u64)
        .ok_or(Error::Corrupt)?;
    Ok(Filter {
        start,
        length: block_length,
        kind,
    })
}

/// Parse an RAR5 "filter uint" — 2 bits encode the byte count `n`, then
/// `n + 1` 8-bit values combine little-endian.
fn read_filter_uint(bits: &mut BitBuf) -> Result<u32, Error> {
    let bc = bits.read(2)?;
    let mut v: u32 = 0;
    for i in 0..=bc {
        let b = bits.read(8)?;
        v |= b << (i * 8);
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn queued(d: &Decoder) -> Vec<u8> {
        let (a, b) = d.pending_slices(d.win_pending);
        [a, b].concat()
    }

    /// Filter ranges that wrap the window ring (and output passed on in
    /// odd-sized pieces, both straight from the window and staged) come out
    /// exactly as the transforms applied to a flat copy of the stream.
    #[test]
    fn filters_over_the_ring_wrap_match_a_flat_buffer() {
        let ws = 0x20000;
        let total = 3 * ws + 12345;
        let mut s = 0x9E37_79B9u32;
        let raw: Vec<u8> = (0..total)
            .map(|i| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Plenty of x86 call opcodes.
                if i % 7 == 0 { 0xE8 } else { (s >> 24) as u8 }
            })
            .collect();
        // (start, length, kind): straddling each ring wrap, back to back,
        // and one at the very end.
        let filters = [
            (ws as u64 - 100, 1000u32, FilterKind::Delta { channels: 3 }),
            (ws as u64 + 900, 4000, FilterKind::X86CallJmp),
            (
                2 * ws as u64 - 7,
                (ws / 2) as u32,
                FilterKind::Delta { channels: 1 },
            ),
            (3 * ws as u64 - 50, 60, FilterKind::X86Call),
            (total as u64 - 40, 40, FilterKind::Delta { channels: 12 }),
        ];
        let mut want = raw.clone();
        for &(start, length, kind) in &filters {
            let f = Filter {
                start,
                length,
                kind,
            };
            let lo = start as usize;
            super::super::filters::apply(&f, &mut want[lo..lo + length as usize]).unwrap();
        }

        for chunk in [1usize, 777, 4096, 1 << 20] {
            let mut d = Decoder::with_unpack_size_and_window(total as u64, ws);
            for &(start, length, kind) in &filters {
                d.schedule_filter(Filter {
                    start,
                    length,
                    kind,
                })
                .unwrap();
            }
            let mut got = Vec::new();
            let mut buf = vec![0u8; chunk];
            for &b in &raw {
                if d.win_pending >= d.flush_at {
                    let full = d.win_pending >= ws / 2;
                    d.flush_ready_through_filters(full).unwrap();
                }
                d.emit_literal(b);
                if d.win_pending.is_multiple_of(1000) {
                    let n = d.deliver(&mut buf);
                    got.extend_from_slice(&buf[..n]);
                }
            }
            d.flush_ready_through_filters(false).unwrap();
            loop {
                let n = d.deliver(&mut buf);
                if n == 0 {
                    break;
                }
                got.extend_from_slice(&buf[..n]);
            }
            assert_eq!(got.len(), want.len(), "chunk {chunk}");
            assert!(got == want, "chunk {chunk}: output differs");
        }
    }

    /// The window is materialised lazily, but reads as an all-zero ring:
    /// a match reaching before the start of the stream copies zeros, and a
    /// reset forgets everything written.
    #[test]
    fn window_reads_zeros_before_first_write_and_grows_lazily() {
        let ws = 4 << 20;
        let mut d = Decoder::with_window_size(ws);
        assert!(d.window.is_empty());
        d.emit_literal(7);
        for i in 0..200_000u32 {
            d.emit_literal(i as u8 | 1);
        }
        // Overlapping, from inside the stream.
        d.emit_match(5, 3).unwrap();
        assert!(d.window.len() < ws);
        let back = d.window_pos + 10;
        d.emit_match(12, back as u32).unwrap();
        let q = queued(&d);
        let n = q.len();
        assert_eq!(q[n - 12..n - 2], [0; 10]);
        assert_eq!(q[n - 2..], [7, 1]);
        assert_eq!(d.window.len(), ws);

        d.raw_reset();
        assert!(d.window.is_empty());
        d.emit_literal(7);
        d.emit_match(4, 3).unwrap();
        d.emit_match(5, 2).unwrap();
        // 7, then 0 0 7 0 (two zeros before the start), then 0 7 0 0 7
        // (period 2, from the bytes just written).
        assert_eq!(queued(&d), [7, 0, 0, 7, 0, 7, 0, 7, 0, 7]);
    }

    #[test]
    fn length_decoding_small_codes() {
        // For code < 8, length = 2 + code with no extra bits.
        let mut br = BitBuf::new();
        br.reset(&[0; 4], 8);
        assert_eq!(decode_length(&mut br, 0).unwrap(), 2);
        assert_eq!(decode_length(&mut br, 7).unwrap(), 9);
    }

    #[test]
    fn length_decoding_large_codes_consume_extra_bits() {
        // For code = 8, lbits = 1, base = 2 + (4 << 1) = 10. Reading a
        // single 1-bit adds 1 to give 11.
        let mut br = BitBuf::new();
        // bit 0 = 1, rest don't matter.
        br.reset(&[0b1000_0000], 8);
        assert_eq!(decode_length(&mut br, 8).unwrap(), 11);
    }

    #[test]
    fn distance_adjustment_rules() {
        assert_eq!(adjust_length(3, 0x10), 3);
        assert_eq!(adjust_length(3, 0x101), 4);
        assert_eq!(adjust_length(3, 0x2001), 5);
        assert_eq!(adjust_length(3, 0x4_0001), 6);
    }

    /// Regression: slot 63 with maximal attacker-supplied extra/low bits used
    /// to overflow the u32 distance accumulator. base = 0xC0000001, the 26
    /// high bits add 0x3FFFFFF0 (→ 0xFFFFFFF1), and the LDC low (15) would
    /// push it to 0x1_0000_0000 — an `attempt to add with overflow` panic in
    /// the dev profile (overflow-checks on) and a silent wrap in release.
    /// The fix accumulates in u64 and rejects distances above u32::MAX with
    /// `InvalidDistance` before narrowing. This test panics if unfixed.
    #[test]
    fn slot_63_max_bits_does_not_overflow() {
        // Complete 16-symbol LDC code, every symbol length 4. Canonical
        // assignment gives symbol 15 the all-ones code 0b1111, so an
        // all-ones bitstream decodes the low nibble to 15 (the maximum).
        let ldc = Huffman::from_lengths(&[4u8; HUFF_LDC]).unwrap();
        let mut br = BitBuf::new();
        // 26 high bits + 4 LDC bits = 30 bits; supply 8 bytes of 1s so the
        // 16-bit peeks never run dry.
        br.reset(&[0xFF; 8], 8);
        // Must return an error rather than panicking or wrapping.
        assert_eq!(
            decode_distance(&mut br, 63, &ldc),
            Err(Error::InvalidDistance)
        );
    }
}
