//! RAR 3.x LZ77+Huffman decoder.
//!
//! ## Calling convention
//!
//! RAR3 streams are not self-delimiting: the archive container records the
//! uncompressed size separately, and the compressed payload itself has no
//! end-of-stream marker that the decoder can rely on without overrunning the
//! requested size. Callers therefore construct the decoder with
//! [`Decoder::with_unpack_size`] and feed the raw compressed bytes that
//! immediately follow the RAR file header — see the module-level
//! `//!` block for details. [`Decoder::new`] is provided as a default that
//! decodes up to `u64::MAX` bytes (suitable for tests where the caller
//! independently tracks output length).
//!
//! ## Streaming and memory
//!
//! The decoder works incrementally at both ends. `decode` decodes the
//! member as its compressed bytes arrive and drops them once decoded: it
//! takes input only when the next symbol needs it — 128 KiB at a time at
//! most, however much the caller offers, so `consumed` can be less than
//! the input given — and holds a few hundred KiB of compressed data at
//! most. Decoding never backs out of a symbol; instead each step waits
//! until the most it could read is buffered (16 bytes for an LZ symbol,
//! about 16 KiB for a PPMd symbol, whose range coder reads ahead, the
//! whole of a filter declaration), so the last stretch of a member is
//! decoded once `finish` has declared the input complete.
//!
//! A `decode` call with an **empty** output buffer has no room for a
//! result: it decodes nothing and queues all of its input. Feeding a whole
//! member that way and draining it with `finish` therefore still works,
//! and reports a bad stream from `finish` — but it holds the whole member
//! in memory.
//!
//! The output is produced as the caller drains it: a call returns as soon
//! as it has bytes to hand out, and decoding resumes at the next symbol on
//! the next call — in LZ and PPMd blocks alike (a PPMd block's range coder
//! is saved between calls).
//!
//! Decoded bytes are released one dictionary behind the decoding position
//! — the lag the reference decoder has between unpacking into its 4 MiB
//! window and writing it out, which is also when in-band filters run — and
//! never past the start of a filter window that is not complete yet. The
//! output held inside the decoder is therefore bounded by the dictionary
//! plus one filter window (about 4.3 MiB), whatever the unpacked size.
//! Members smaller than the dictionary are released when they end, so an
//! error in such a member is reported before any of its output.
//!
//! Once the member has produced its declared size, `decode` reports the
//! end of the stream and takes no more input. (A solid member also reads
//! its end-of-member marker first, which may need `finish`.)
//!
//! Set an output limit ([`set_output_limit`](crate::Decoder::set_output_limit),
//! or wrap the decoder in a [`LimitedDecoder`](crate::limit::LimitedDecoder))
//! when the input is untrusted: with a limit the decoder — in LZ and PPMd
//! blocks alike — fails with `Error::OutputLimitExceeded` instead of
//! producing more than the limit.
//!
//! ## What's supported
//!
//! - The **LZ77 + Huffman path** used by the vast majority of RAR3
//!   archives: all five Huffman codes (precode, main, offset, low-offset,
//!   length), the 4-deep rolling-offset buffer, short offsets (codes 263
//!   through 270), the full match-length / offset machinery, and the
//!   keep-table flag (successive blocks reusing the previous code lengths).
//! - **In-band standard filters** (main symbol 257, or escape code 3 in a
//!   PPMd block): Delta and x86 E8/E8E9 declarations are recognized by
//!   their bytecode fingerprint and run natively over their declared
//!   output windows — see `super::filters` for the recognition scheme and
//!   provenance.
//! - **PPMd-II variant H blocks** (bit-0 of the block header): the full
//!   PPMII model in [`crate::ppmd`] driven by the RAR range decoder, with
//!   the RAR escape layer (literals, LZ matches, filters, end-of-data) on
//!   top — see [`run_ppmd`]. Mid-stream switches between LZ and PPMd (the
//!   `start-new-table` paths in both domains) are followed, including PPMd
//!   continuation headers that reuse the live model.
//! - **Solid groups** ([`Decoder::with_solid`] +
//!   [`Decoder::begin_solid_member`]): the LZ window, code tables, offset
//!   history, filter programs and PPMd model persist across members. Each
//!   member's payload is decoded as its own byte-aligned stream, with the
//!   end-of-member markers consumed through the shared state (a PPMd
//!   member's marker updates the model, exactly as the encoder's did).
//! - The standalone E8/E9 post-pass filter when enabled via
//!   [`Decoder::with_e8_filter`].
//!
//! ## What's refused
//!
//! - **Cross-member range-coder state**: a PPMd block whose range coder
//!   would have to straddle a solid member boundary (a member ending
//!   without an end-of-data marker mid-PPMd, or a new PPMd block starting
//!   exactly at the boundary via an inline table announcement). rar 6.24
//!   always ends PPMd members with a marker and starts PPMd blocks with a
//!   header in the member that uses them, so these arise only in crafted
//!   streams; they fail with `Error::Unsupported`.
//! - **Filter declarations carrying any other VM program** (custom
//!   bytecode, or legacy standard programs no current archiver emits —
//!   Itanium, RGB, the audio predictor). These fail with
//!   `Error::Unsupported` rather than interpreting RarVM bytecode.
//! - **Dictionary sizes** other than the default 4 MiB for the LZ path.
//!   Streams compressed with smaller dictionaries decode correctly with the
//!   larger window — the larger window doesn't change semantics.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{RawDecoder, RawProgress};

use super::bits::BitReader;
use super::filters::{
    PendingFilter, StdProgram, apply_e8_filter_from, apply_pending, recognize_program,
};
use super::huffman::Huffman;
use super::tables::{
    DICT_DEFAULT_SIZE, HUFF_TABLE_SIZE, LENGTH_BASE, LENGTH_EXTRA_BITS, LENGTH_SIZE,
    LOW_OFFSET_SIZE, MAIN_SIZE, OFFSET_BASE, OFFSET_EXTRA_BITS, OFFSET_SIZE, PRECODE_SIZE,
    SHORT_BASE, SHORT_EXTRA_BITS,
};
use crate::ppmd::{Ppmd7, RangeDec, RangeDecState, RangeMode};

/// Streaming RAR 3.x decoder. See module docs for the calling convention.
pub struct Decoder {
    state: State,
    /// Caller-declared maximum unpacked size. The decoder stops emitting
    /// once this is reached. The default is `u64::MAX`.
    unpack_size: u64,
    /// Apply the standalone E8/E9 filter over the member's output (after
    /// any in-band filters)?
    e8_enabled: bool,
    e8_translate_e9: bool,
    /// Set on any irrecoverable error.
    poisoned: bool,
    /// Solid-group mode: end-of-member markers are consumed (through the
    /// PPMd model where applicable) and the decode context persists across
    /// [`Decoder::begin_solid_member`] calls.
    solid: bool,
    /// The decode context: window, code tables, offset history, filter
    /// programs, PPMd model, and the current member's input and undelivered
    /// output. Created when a member begins; dropped once a stream has
    /// drained unless `solid`.
    ctx: Option<Box<RunCtx>>,
    /// `finish` has been called for the current member: its input is
    /// complete.
    finishing: bool,
    /// Advisory output limit (see `raw_set_output_limit`); `u64::MAX` when
    /// unset. Configuration: survives `reset`.
    output_limit: u64,
    /// Output produced by the members completed since the last reset, so
    /// the limit covers a solid group as a whole.
    produced_before: u64,
    /// Largest PPMd model a block header may ask for, in bytes (see
    /// [`Decoder::with_max_ppmd_memory`]). Configuration: survives `reset`.
    max_ppmd_memory: usize,
}

enum State {
    /// No input seen yet for the current member.
    Idle,
    /// The member is being decoded and its output drained, a piece per
    /// call.
    Decoding,
    /// Stream is fully decoded and output drained.
    Done,
}

impl Decoder {
    /// Construct a decoder with no explicit unpacked-size cap. The decoder
    /// will produce as much output as the compressed stream encodes.
    ///
    /// Most callers should prefer [`Decoder::with_unpack_size`] so the
    /// decoder knows when to stop — RAR3 streams do not carry their
    /// uncompressed length in-band.
    pub fn new() -> Self {
        Self {
            state: State::Idle,
            unpack_size: u64::MAX,
            e8_enabled: false,
            e8_translate_e9: false,
            poisoned: false,
            solid: false,
            ctx: None,
            finishing: false,
            output_limit: u64::MAX,
            produced_before: 0,
            max_ppmd_memory: crate::ppmd::MAX_MEMORY,
        }
    }

    /// Cap the PPMd model a stream may make the decoder allocate.
    ///
    /// A PPMd block header names the size of its model arena (1..=256 MiB,
    /// one byte of the stream) and the decoder allocates and zero-fills it
    /// whole, whatever the size of the data behind it. With a cap, a header
    /// asking for more than `max_memory` bytes fails with
    /// [`Error::Unsupported`] before anything is allocated — the same
    /// contract as [`ppmd::DecoderConfig::with_max_memory`](crate::ppmd::DecoderConfig::with_max_memory).
    /// The default is [`ppmd::MAX_MEMORY`](crate::ppmd::MAX_MEMORY)
    /// (256 MiB), which accepts every header.
    ///
    /// A stream can only be decoded with the model size it was encoded
    /// for, so the cap decides which streams are accepted, not how well
    /// they decode: `rar a -m5` text archives typically ask for a few dozen
    /// MiB. Streams without PPMd blocks are unaffected. At most one model
    /// is alive at a time (a block that starts a new one frees the old one
    /// first), so this is also the peak.
    ///
    /// ```
    /// use compcol::rar3::Decoder;
    /// use compcol::{Decoder as _, Error};
    ///
    /// // A PPMd block header asking for a 256 MiB model.
    /// let mut dec = Decoder::with_unpack_size(1).with_max_ppmd_memory(16 << 20);
    /// let mut out = [0u8; 1];
    /// let res = dec
    ///     .decode(&[0xA5, 0xFF, 0, 0, 0, 0], &mut out)
    ///     .and_then(|_| dec.finish(&mut out));
    /// assert_eq!(res.err(), Some(Error::Unsupported));
    /// ```
    pub fn with_max_ppmd_memory(mut self, max_memory: usize) -> Self {
        self.max_ppmd_memory = max_memory;
        self
    }

    /// Construct a decoder that will produce at most `n` uncompressed bytes.
    pub fn with_unpack_size(n: u64) -> Self {
        let mut d = Self::new();
        d.unpack_size = n;
        d
    }

    /// Enable the standalone E8 (and optionally E9) filter as a post-pass.
    pub fn with_e8_filter(mut self, translate_e9: bool) -> Self {
        self.e8_enabled = true;
        self.e8_translate_e9 = translate_e9;
        self
    }

    /// Enable solid-group mode. In a RAR3 **solid** archive the members of
    /// a solid group share one compression history: the LZ window, code
    /// tables, offset history, declared filter programs and any live PPMd
    /// model all persist from one member to the next, while each member's
    /// compressed payload is its own byte-aligned stream. Decode the first
    /// member as usual, then call [`Decoder::begin_solid_member`] before
    /// feeding each subsequent member.
    ///
    /// Solid mode also makes truncation a hard error: a member whose stream
    /// ends before its declared unpacked size poisons the whole group (the
    /// shared history would desync every later member), where the default
    /// mode returns the short output and leaves the verdict to the caller.
    pub fn with_solid(mut self) -> Self {
        self.solid = true;
        self
    }

    /// Prepare to decode the next member of a solid group: keeps the shared
    /// compression history and expects `unpack_size` uncompressed bytes from
    /// the next member's compressed payload (fed via `decode`/`finish` as
    /// usual). Only valid on a [`Decoder::with_solid`] decoder whose current
    /// member has fully drained.
    pub fn begin_solid_member(&mut self, unpack_size: u64) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        if !self.solid || !matches!(self.state, State::Done) {
            return Err(Error::Unsupported);
        }
        self.unpack_size = unpack_size;
        self.state = State::Idle;
        self.finishing = false;
        Ok(())
    }

    /// Decoded bytes currently held inside the decoder: output that is
    /// waiting to be drained, or that cannot be released yet (it is less
    /// than a dictionary behind the decoding position, or inside a filter
    /// window that is still incomplete). Exposed so tests can check that
    /// this stays bounded while a large stream is drained through a small
    /// buffer.
    #[doc(hidden)]
    pub fn buffered_output(&self) -> usize {
        self.ctx.as_deref().map_or(0, |ctx| ctx.out.len())
    }

    /// Compressed bytes currently held inside the decoder (testing aid:
    /// shows the input is not accumulated while the caller drains).
    #[doc(hidden)]
    pub fn buffered_input(&self) -> usize {
        self.ctx.as_deref().map_or(0, |ctx| ctx.bits.buffered_len())
    }

    fn poison<T>(&mut self, e: Error) -> Result<T, Error> {
        self.poisoned = true;
        Err(e)
    }

    /// Begin the current member on its first `decode` or `finish`.
    fn start_member(&mut self) {
        if !matches!(self.state, State::Idle) {
            return;
        }
        if self.unpack_size == 0 {
            self.state = State::Done;
            return;
        }
        let limit = self.output_limit.saturating_sub(self.produced_before);
        let e8 = self.e8_enabled.then_some(self.e8_translate_e9);
        let ctx = self.ctx.get_or_insert_with(|| Box::new(RunCtx::new()));
        ctx.max_ppmd_memory = self.max_ppmd_memory;
        ctx.begin_member(self.unpack_size, limit, e8);
        self.state = State::Decoding;
    }

    /// Hand out decoded bytes, decoding more of the member when none are
    /// waiting and taking bytes from `input` when decoding needs them.
    /// Returns the bytes taken from `input` and written to `output`; moves
    /// to `Done` once the member is finished and fully drained.
    ///
    /// Decoding only ever runs with nothing waiting and nothing yet copied
    /// to `output` in this call: if it were to fail after bytes had been
    /// copied out, the error would swallow them, and how many would depend
    /// on the size of `output`.
    ///
    /// Input is taken only when the next symbol cannot be decoded from what
    /// is buffered, and then [`FEED_CHUNK`] bytes at most, so the decoder
    /// holds a bounded amount of compressed data however much the caller
    /// offers. The one exception is a `decode` call with an empty
    /// `output`: it has no room for a result, so it decodes nothing and
    /// queues all of `input` — which keeps the "queue everything, then
    /// drain with `finish`" calling convention working, errors surfacing
    /// from `finish` included.
    fn step(&mut self, input: &[u8], output: &mut [u8]) -> Result<(usize, usize), Error> {
        let solid = self.solid;
        let mut consumed = 0usize;
        let mut written = 0usize;
        while matches!(self.state, State::Decoding) {
            let ctx = self.ctx.as_deref_mut().ok_or(Error::Corrupt)?;
            if output.is_empty() && !ctx.input_done {
                ctx.feed(input);
                return Ok((input.len(), 0));
            }
            if ctx.has_ready() {
                written = ctx.drain_into(output);
            }
            if ctx.has_ready() {
                break;
            }
            if ctx.member_finished() {
                self.produced_before = self.produced_before.saturating_add(ctx.produced());
                if solid {
                    ctx.end_member();
                } else {
                    // A one-shot stream has no further use for the 4 MiB
                    // window.
                    self.ctx = None;
                }
                self.state = State::Done;
                break;
            }
            if written > 0 {
                break;
            }
            if ctx.pump(solid)? {
                // The next symbol needs input that is not buffered yet.
                if consumed == input.len() {
                    break;
                }
                let n = (input.len() - consumed).min(FEED_CHUNK);
                ctx.feed(&input[consumed..consumed + n]);
                consumed += n;
            }
        }
        Ok((consumed, written))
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
        self.start_member();
        // Once `finish` has declared the input complete, `decode` only
        // drains.
        let input = if self.finishing { &[][..] } else { input };
        let (consumed, written) = match self.step(input, output) {
            Ok(p) => p,
            Err(e) => return self.poison(e),
        };
        Ok(RawProgress {
            consumed,
            written,
            // Whatever follows a finished member (padding, the next archive
            // header) is not ours to consume.
            done: matches!(self.state, State::Done),
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        self.start_member();
        self.finishing = true;
        if let Some(ctx) = self.ctx.as_deref_mut() {
            ctx.input_done = true;
        }
        let (_, written) = match self.step(&[], output) {
            Ok(p) => p,
            Err(e) => return self.poison(e),
        };
        Ok(RawProgress {
            consumed: 0,
            written,
            done: matches!(self.state, State::Done),
        })
    }

    fn raw_reset(&mut self) {
        self.state = State::Idle;
        self.finishing = false;
        self.poisoned = false;
        // A reset starts a fresh stream: any solid history is gone.
        self.ctx = None;
        self.produced_before = 0;
        // unpack_size, solid, the filter flags, the output limit and the
        // PPMd memory cap are configuration; preserved across reset to
        // match the LZX/Quantum conventions.
    }

    /// With a limit set, a stream that decodes to more than
    /// `max_output_bytes` (in total — across the members of a solid group)
    /// fails with [`Error::OutputLimitExceeded`] at the symbol that would
    /// cross it, before those bytes are produced.
    fn raw_set_output_limit(&mut self, max_output_bytes: u64) {
        self.output_limit = max_output_bytes;
    }
}

// ─── Internal decode pipeline ─────────────────────────────────────────────

/// How far output release lags behind decoding: decoded bytes are handed
/// out (and the filters over them run) once this many are held. It is the
/// reference decoder's own lag — unrar unpacks into its 4 MiB window and
/// writes it out when the window is within 260 bytes of lapping the write
/// position — and keeping it preserves the reference's answer to "which
/// filters has a mid-stream reset declaration come too late to cancel?"
/// for every member that fits in one dictionary.
const RELEASE_LAG: u64 = DICT_DEFAULT_SIZE as u64 - 260;

/// When a release pass leaves bytes held behind an incomplete filter
/// window, look again after this much more output rather than a whole
/// [`RELEASE_LAG`] later.
const RELEASE_RETRY_STRIDE: u64 = 64 << 10;

/// Upper bound on the decoded bytes still held right after a release pass
/// (asserted in debug builds). Every pending filter was declared less than
/// `DICT_DEFAULT_SIZE + FILTER_MAX_BLOCK` bytes ago — an older one has a
/// complete window, as has everything declared before it, so the pass
/// applied it — and a window never starts before its declaration.
const HELD_AFTER_RELEASE_MAX: u64 = DICT_DEFAULT_SIZE as u64 + FILTER_MAX_BLOCK as u64;

/// Total bytes in-band filters may process, as a multiple of the output
/// decoded so far. A real encoder filters each region of a file once (the
/// reference decoder can chain filters, but only over an identical block),
/// and of the standard programs only three run here, so honest streams
/// stay at or below 1x; a stream that stacks thousands of windows on the
/// same bytes to buy a full-window pass per few input bytes is refused as
/// corrupt once it crosses this.
const FILTER_WORK_FACTOR: u64 = 4;

/// Most compressed bytes taken from the caller in one go when decoding runs
/// short of input.
const FEED_CHUNK: usize = 128 << 10;

/// Input compaction threshold: the consumed prefix of the input buffer is
/// dropped once it is at least this long and at least half the buffer, so
/// the copying stays linear in the input.
const INPUT_COMPACT_MIN: usize = 4096;

// Decoding never backs out of a symbol. While more input may still arrive,
// each decoding step therefore waits until the most it could read is
// buffered; once `finish` has declared the input complete the steps run
// unconditionally and a stream that stops short is handled as before.

/// Most input an LZ block header reads: 20 precode lengths of up to 8 bits
/// and up to 404 code lengths of at most 15 + 7 bits come to about 1.2 KiB;
/// a PPMd block header is 3 bytes.
const HEADER_MARGIN: usize = 2048;

/// Most input one LZ symbol reads, the bits of an end-of-block marker
/// included: 15 + 5 length bits, 15 + 18 offset bits and a 15-bit low
/// offset code, under 9 bytes. A filter declaration is longer and waits for
/// its own length (see [`expand`]).
const LZ_SYMBOL_MARGIN: usize = 16;

/// Smallest step the window grows by (see `RunCtx::window`).
const WINDOW_MIN_GROWTH: usize = 64 * 1024;

/// Most input one PPMd symbol reads: the first decision plus one per
/// escape — each escape moves to a context with strictly more symbols, of
/// which there are at most 256 — and the range coder gives up after 64
/// normalisation bytes per decision (4 while it is healthy).
const PPMD_SYMBOL_MARGIN: usize = 258 * 64;

/// How a run of symbol decoding ended.
enum Segment {
    /// The next symbol needs more input than is buffered, and more may
    /// still arrive.
    NeedInput,
    /// Decoded output is waiting for the caller; decoding resumes at the
    /// next symbol once it has been drained.
    Paused,
    /// The member is complete (declared size produced and, in solid mode,
    /// the end-of-member marker consumed).
    MemberEnd,
    /// An in-band "new code tables follow" boundary mid-member: parse a
    /// block header and continue decoding this member.
    NewTable,
    /// "New code tables follow" arrived exactly at the member's declared
    /// size: the tables land in this member's tail bytes and the *next*
    /// member continues under them without a header of its own.
    NewTableThenEnd,
}

/// Which decoding mode the current block uses. Persists across solid
/// members: a member may continue a block the previous member started.
#[derive(Clone, Copy)]
enum BlockKind {
    Lz,
    Ppm,
}

/// Where decoding of the current member stands between `pump` calls.
#[derive(Clone, Copy)]
enum Phase {
    /// A block header is next in the bit stream.
    Header,
    /// Symbols of the current block (LZ or PPMd) are next.
    Symbols,
    /// A block header is next, in the tail of a member whose declared size
    /// has been produced: its tables are for the *next* member of the solid
    /// group, and this member ends once they are read.
    TailHeader,
    /// The member is complete; only draining remains.
    Finished,
}

struct RunCtx {
    /// The member's compressed input: what has arrived and is not consumed
    /// yet (the consumed prefix is dropped as decoding moves on).
    bits: BitReader,
    /// No more input will arrive for this member (`finish` was called).
    input_done: bool,
    /// Main symbol 257 has been read and its filter declaration has not.
    decl_pending: bool,
    /// Test hook, see [`PpmdGate`]: model symbols a `run_ppmd` call may
    /// decode before it reports the input as short.
    #[cfg(test)]
    ppmd_symbol_budget: Option<u32>,
    lengths: Vec<u8>,
    main: Option<Box<Huffman>>,
    offset: Option<Box<Huffman>>,
    low_offset: Option<Box<Huffman>>,
    length: Option<Box<Huffman>>,
    /// 4-deep rolling offset history; index 0 is the most recent.
    old_offsets: [u32; 4],
    /// Most-recently-used (offset, length) pair, used by main symbol 258.
    last_offset: u32,
    last_length: u32,
    /// Last low-offset value, plus a repeat counter for the LowOffset
    /// "16" symbol.
    last_low_offset: u32,
    num_low_offset_repeats: u32,
    /// Decoded output of the current member not yet handed to the caller:
    /// `out[0]` is the byte at member offset `out_base`. The first
    /// `ready_len` bytes are final (of which `drained` are already
    /// delivered and await compaction); the first `final_len` have had
    /// their in-band filters applied; the rest is still held back.
    out: Vec<u8>,
    out_base: u64,
    final_len: usize,
    ready_len: usize,
    drained: usize,
    /// Member offset at which the next release pass runs.
    next_release_at: u64,
    /// Member offset the output may not grow past (the caller's output
    /// limit, less what earlier members produced).
    out_limit: u64,
    /// Bytes in-band filters have processed in this member.
    filter_work: u64,
    /// The standalone E8 pass: `Some(translate_e9)` when enabled.
    e8: Option<bool>,
    /// Decoding progress of the current member.
    phase: Phase,
    /// Sliding window — kept in sync with `out` for back-reference lookups.
    /// A ring of `wmask + 1` bytes (DICT_DEFAULT_SIZE) that starts out all
    /// zeros, as in unrar: a match may reach before the start of the
    /// stream and copies zeros from there. Only a prefix is materialised:
    /// the Vec grows (zero-filled) ahead of the write position, so a small
    /// stream neither allocates nor clears the whole dictionary. Bytes at
    /// or past `window.len()` are zeros never written, and the ring only
    /// wraps once the Vec has reached its full size.
    window: Vec<u8>,
    /// Ring size minus one. The ring size is always a power of two so
    /// wrap-around is a single AND.
    wmask: usize,
    window_pos: usize,
    unpack_size: u64,
    /// RarVM program slots declared so far (recognized standard programs
    /// only) with the per-slot remembered block length — a declaration may
    /// omit the length and reuse the slot's previous one.
    programs: Vec<ProgramSlot>,
    /// Slot used by the most recent declaration; a declaration without an
    /// explicit slot field reuses it.
    last_filter_slot: usize,
    /// Scheduled filter instances, in declaration order. Applied (and
    /// popped from the front) as soon as their windows are fully decoded —
    /// see [`RunCtx::flush_completed_filters`].
    pending_filters: VecDeque<PendingFilter>,
    /// Reusable copy of a Delta filter's source bytes (the transform reads
    /// them while it rewrites its window).
    filter_scratch: Vec<u8>,
    /// The live PPMd model, if any block has created one. Persists across
    /// blocks and solid members: a later PPMd block header without the
    /// reset flag reuses it (with a freshly initialised range coder).
    ppmd: Option<Box<PpmdBlock>>,
    /// The range coder of the PPMd block being decoded, saved when
    /// [`run_ppmd`] paused to let the caller drain. `None` when the block's
    /// coder has yet to be primed from the bytes after its header. Never
    /// outlives its block or its member: the coder reads this member's
    /// payload only.
    ppmd_coder: Option<RangeDecState>,
    /// Largest PPMd model a block header may ask for, in bytes.
    max_ppmd_memory: usize,
    /// Decoding mode of the current block (LZ+Huffman or PPMd).
    block: BlockKind,
    /// Whether valid LZ code tables are in effect, i.e. whether the next
    /// member of a solid group starts decoding symbols directly instead of
    /// parsing a block header first. Cleared by PPMd block headers (a
    /// member after a PPMd block always re-reads a header) and by an
    /// end-of-member marker announcing new tables.
    tables_read: bool,
}

/// A live PPMd model plus the RAR escape layer's current escape byte.
struct PpmdBlock {
    model: Ppmd7,
    /// The RAR-layer escape byte (a decoded symbol equal to this introduces
    /// a control code rather than a literal). Persists across blocks and
    /// members; updated by headers carrying an explicit escape byte.
    escape: u8,
    /// The symbols of the escape sequence being decoded, the escape byte
    /// first: a sequence the buffered input ended in the middle of resumes
    /// from here once more arrives. Empty between sequences.
    seq: Vec<u8>,
}

/// A declared filter program plus its per-slot remembered block length.
#[derive(Debug, Clone, Copy)]
struct ProgramSlot {
    program: StdProgram,
    last_block_length: u32,
}

impl RunCtx {
    fn new() -> Self {
        RunCtx {
            bits: BitReader::new(),
            input_done: false,
            decl_pending: false,
            #[cfg(test)]
            ppmd_symbol_budget: None,
            // The length table survives across blocks (and solid members):
            // a successive block can signal "keep table" with a single
            // header bit and delta-code against what was most recently
            // decoded.
            lengths: vec![0u8; HUFF_TABLE_SIZE],
            main: None,
            offset: None,
            low_offset: None,
            length: None,
            old_offsets: [1u32, 1, 1, 1],
            last_offset: 0,
            last_length: 0,
            last_low_offset: 0,
            num_low_offset_repeats: 0,
            out: Vec::new(),
            out_base: 0,
            final_len: 0,
            ready_len: 0,
            drained: 0,
            next_release_at: RELEASE_LAG,
            out_limit: u64::MAX,
            filter_work: 0,
            e8: None,
            phase: Phase::Finished,
            window: Vec::new(),
            wmask: {
                debug_assert!(DICT_DEFAULT_SIZE.is_power_of_two());
                DICT_DEFAULT_SIZE - 1
            },
            window_pos: 0,
            unpack_size: 0,
            programs: Vec::new(),
            last_filter_slot: 0,
            pending_filters: VecDeque::new(),
            filter_scratch: Vec::new(),
            ppmd: None,
            ppmd_coder: None,
            max_ppmd_memory: crate::ppmd::MAX_MEMORY,
            block: BlockKind::Lz,
            tables_read: false,
        }
    }

    /// Set up for one member's compressed payload against the (possibly
    /// carried-over) context.
    fn begin_member(&mut self, unpack_size: u64, out_limit: u64, e8: Option<bool>) {
        // Each member's payload is its own byte-aligned stream (the
        // container resets the bit input at every member boundary), so the
        // reader is rebuilt even when the rest of the context carries over.
        self.bits = BitReader::new();
        self.input_done = false;
        self.decl_pending = false;
        if let Some(pb) = self.ppmd.as_deref_mut() {
            pb.seq.clear();
        }
        self.out.clear();
        // Avoid grow-and-copy reallocations up to what the decoder holds in
        // steady state; a smaller member reserves just its declared size
        // (`u64::MAX` means unknown — reserve nothing rather than
        // speculate).
        if unpack_size != u64::MAX {
            self.out
                .reserve(unpack_size.min(RELEASE_LAG + RELEASE_RETRY_STRIDE) as usize);
        }
        self.out_base = 0;
        self.final_len = 0;
        self.ready_len = 0;
        self.drained = 0;
        self.next_release_at = RELEASE_LAG;
        self.out_limit = out_limit;
        self.filter_work = 0;
        self.e8 = e8;
        self.unpack_size = unpack_size;
        // Filter *programs* persist across solid members, but scheduled
        // filter instances never span a member boundary.
        self.pending_filters.clear();
        // Nor does a range coder: it read the previous member's payload.
        self.ppmd_coder = None;
        // A fresh stream — or a previous member that announced new tables —
        // starts with a block header; otherwise symbol decoding continues
        // directly under the carried-over tables.
        self.phase = if self.tables_read {
            Phase::Symbols
        } else {
            Phase::Header
        };
    }

    /// Queue compressed bytes of the current member.
    fn feed(&mut self, bytes: &[u8]) {
        if self.member_finished() {
            // Whatever follows the member's last symbol is not decoded.
            return;
        }
        self.compact_input();
        self.bits.feed_slice(bytes);
    }

    /// Drop the input decoding has moved past, once that is worth the copy.
    fn compact_input(&mut self) {
        // Inside a PPMd block the range coder reads the input, ahead of
        // where the bit reader stopped after the block header.
        let pos = match &self.ppmd_coder {
            Some(coder) => coder.pos().min(self.bits.buffered_len()),
            None => self.bits.consumed_bytes(),
        };
        if pos < INPUT_COMPACT_MIN || pos < self.bits.buffered_len() / 2 {
            return;
        }
        if let Some(coder) = &mut self.ppmd_coder {
            // Nothing reads the bit reader until the block ends, and it is
            // repositioned then.
            self.bits.seek_byte(pos);
            coder.rebase(pos);
        }
        self.bits.discard_consumed(pos);
    }

    /// Drop the finished member's buffers; the shared history stays.
    fn end_member(&mut self) {
        self.bits = BitReader::new();
        self.out = Vec::new();
        self.out_base = 0;
        self.final_len = 0;
        self.ready_len = 0;
        self.drained = 0;
    }

    /// Member offset of the next byte to be decoded.
    #[inline]
    fn produced(&self) -> u64 {
        self.out_base + self.out.len() as u64
    }

    /// Final bytes are waiting for the caller.
    fn has_ready(&self) -> bool {
        self.drained < self.ready_len
    }

    fn member_finished(&self) -> bool {
        matches!(self.phase, Phase::Finished)
    }

    /// Copy final bytes into the caller's `output`. Returns bytes written.
    fn drain_into(&mut self, output: &mut [u8]) -> usize {
        let n = (self.ready_len - self.drained).min(output.len());
        output[..n].copy_from_slice(&self.out[self.drained..self.drained + n]);
        self.drained += n;
        n
    }

    /// Drop the delivered prefix of `out`.
    fn compact(&mut self) {
        if self.drained > 0 {
            self.out.drain(..self.drained);
            self.out_base += self.drained as u64;
            self.final_len -= self.drained;
            self.ready_len -= self.drained;
            self.drained = 0;
        }
    }

    /// Decode until final bytes are waiting for the caller, the member is
    /// finished, or the next step needs input that has not arrived — the
    /// only case that returns `true`. Only called with nothing waiting, so
    /// the delivered prefix can be dropped first.
    ///
    /// LZ and PPMd blocks alike stop at the release pass that made bytes
    /// final, which is what keeps `out` bounded (see
    /// [`HELD_AFTER_RELEASE_MAX`]).
    fn pump(&mut self, solid: bool) -> Result<bool, Error> {
        self.compact();
        loop {
            if self.has_ready() {
                return Ok(false);
            }
            match self.phase {
                Phase::Finished => return Ok(false),
                Phase::Header | Phase::TailHeader => {
                    if !self.input_done && self.bits.available_bytes() < HEADER_MARGIN {
                        return Ok(true);
                    }
                    parse_block_header(self)?;
                    if matches!(self.phase, Phase::Header) {
                        self.phase = Phase::Symbols;
                    } else {
                        if matches!(self.block, BlockKind::Ppm) {
                            // A PPMd block starting exactly at the member
                            // boundary would prime its range coder from
                            // this member's tail bytes and keep pulling
                            // from the next member's payload — cross-member
                            // coder state we don't support (rar 6.24 starts
                            // such blocks with a header in the next member
                            // instead).
                            return Err(Error::Unsupported);
                        }
                        self.finish_member(solid)?;
                    }
                }
                Phase::Symbols => {
                    let seg = match self.block {
                        BlockKind::Lz => expand(self, solid)?,
                        BlockKind::Ppm => run_ppmd(self, solid)?,
                    };
                    match seg {
                        Segment::Paused => return Ok(false),
                        Segment::NeedInput => return Ok(true),
                        Segment::MemberEnd => self.finish_member(solid)?,
                        Segment::NewTable => self.phase = Phase::Header,
                        Segment::NewTableThenEnd => self.phase = Phase::TailHeader,
                    }
                }
            }
        }
    }

    /// The member's symbols are exhausted: make the rest of its output
    /// final.
    fn finish_member(&mut self, solid: bool) -> Result<(), Error> {
        if solid && self.produced() < self.unpack_size {
            // A short member desyncs the shared history for every member
            // after it; fail the group rather than hand back silently-short
            // output.
            return Err(Error::UnexpectedEnd);
        }
        self.release(true)?;
        self.phase = Phase::Finished;
        // The compressed payload is no longer needed.
        self.bits = BitReader::new();
        Ok(())
    }

    /// A release pass: run the filters whose windows are complete, then
    /// make final every byte in front of the earliest window still pending
    /// (all of them at the end of the member).
    ///
    /// Passes happen at stream positions that depend only on the stream —
    /// never on how the caller sizes its buffers — so the output, and the
    /// point at which a malformed stream fails, are the same for every
    /// chunking.
    fn release(&mut self, at_end: bool) -> Result<(), Error> {
        self.flush_completed_filters()?;
        let produced = self.produced();
        let bound = if at_end {
            // A filter still pending here declared a window the stream
            // never finished producing — a truncated or malformed stream.
            // unrar in that situation writes the raw bytes and relies on
            // the container CRC to flag the file; this crate's policy is to
            // surface the error instead of returning pre-filter bytes as a
            // success.
            if !self.pending_filters.is_empty() {
                return Err(Error::Corrupt);
            }
            produced
        } else {
            self.pending_filters
                .iter()
                .map(|f| f.start)
                .min()
                .map_or(produced, |start| start.min(produced))
        };
        // A window never starts before the position it was declared at, so
        // the bound only moves forward.
        debug_assert!(bound >= self.out_base + self.final_len as u64);
        debug_assert!(at_end || produced - bound <= HELD_AFTER_RELEASE_MAX);
        self.final_len = self.final_len.max((bound - self.out_base) as usize);
        self.ready_len = match self.e8 {
            None => self.final_len,
            Some(translate_e9) => {
                let scanned = apply_e8_filter_from(
                    &mut self.out[..self.final_len],
                    self.out_base,
                    self.ready_len,
                    translate_e9,
                );
                // The trailing bytes of the member have too little after
                // them to be a call site.
                if at_end { self.final_len } else { scanned }
            }
        };
        self.next_release_at = (self.out_base + self.final_len as u64 + RELEASE_LAG)
            .max(produced + RELEASE_RETRY_STRIDE);
        Ok(())
    }

    #[inline]
    fn emit_literal(&mut self, b: u8) -> Result<(), Error> {
        if self.produced() >= self.out_limit {
            return Err(Error::OutputLimitExceeded);
        }
        self.out.push(b);
        if self.window_pos >= self.window.len() {
            self.grow_window(self.window_pos + 1);
        }
        self.window[self.window_pos] = b;
        self.window_pos = (self.window_pos + 1) & self.wmask;
        Ok(())
    }

    /// Materialise at least `need` bytes of the window (capped at the ring
    /// size), at least doubling it so the zero-fill stays proportional to
    /// the output.
    #[cold]
    #[inline(never)]
    fn grow_window(&mut self, need: usize) {
        let ring = self.wmask + 1;
        let len = need
            .max(self.window.len().saturating_mul(2))
            .max(WINDOW_MIN_GROWTH)
            .min(ring);
        if len > self.window.len() {
            self.window.resize(len, 0);
        }
    }

    fn emit_match(&mut self, offset: u32, length: u32) -> Result<(), Error> {
        if offset == 0 {
            return Err(Error::InvalidDistance);
        }
        // Copy `length` bytes from `offset` behind the window head.
        let wlen = self.wmask + 1;
        let wmask = self.wmask;
        let off = offset as usize;
        if off > wlen {
            return Err(Error::InvalidDistance);
        }
        // Clamp the run to the declared unpack size (the old loop broke per
        // byte once `out` reached it — produce exactly the same byte count).
        let produced = self.produced();
        let length = (length as u64).min(self.unpack_size.saturating_sub(produced));
        if length > self.out_limit.saturating_sub(produced) {
            // Refuse before copying: the match would cross the caller's
            // output limit.
            return Err(Error::OutputLimitExceeded);
        }
        let length = length as usize;
        if self.window.len() < wlen {
            // Not wrapped yet: everything written is in front of
            // `window_pos`. A match from there needs the window up to the
            // end of its copy; one reaching before the start of the stream
            // reads the unwritten tail of the ring, so materialise all of it.
            let need = if off > self.window_pos {
                wlen
            } else {
                self.window_pos + length
            };
            if need > self.window.len() {
                self.grow_window(need);
            }
        }
        let mut src = (self.window_pos + wlen - off) & wmask;
        self.out.reserve(length);

        if off == 1 {
            // Distance-1 run: one repeated byte, read once before any
            // window write (src is behind window_pos). Bulk-fill both the
            // output and the window in wrap-capped segments.
            let b = self.window[src];
            self.out.resize(self.out.len() + length, b);
            let mut done = 0usize;
            while done < length {
                let run = (length - done).min(wlen - self.window_pos);
                let sp = self.window_pos;
                self.window[sp..sp + run].fill(b);
                self.window_pos = (self.window_pos + run) & wmask;
                done += run;
            }
        } else if off >= length {
            // Non-overlapping: src and dst regions are disjoint (or dst
            // precedes src in the ring, where a forward copy is still
            // exact). `off >= length >= run` and the run is capped against
            // ring wrap on both cursors, so the bulk copies match the
            // per-byte writes exactly — same transformation as the rar2/
            // rar5 match-copy vectorization (#115).
            let mut done = 0usize;
            while done < length {
                let run = (length - done).min(wlen - src).min(wlen - self.window_pos);
                let sp = self.window_pos;
                self.out.extend_from_slice(&self.window[src..src + run]);
                self.window.copy_within(src..src + run, sp);
                src = (src + run) & wmask;
                self.window_pos = (self.window_pos + run) & wmask;
                done += run;
            }
        } else if src < self.window_pos && self.window_pos + length <= wlen {
            // Overlapping match clear of the ring's end: the bytes from
            // `src` repeat with period `off`, so copy forward a doubling
            // span at a time, each from bytes already final.
            let start = self.window_pos;
            let mut done = 0usize;
            while done < length {
                let k = (off + done).min(length - done);
                self.window.copy_within(src..src + k, start + done);
                done += k;
            }
            self.out
                .extend_from_slice(&self.window[start..start + length]);
            self.window_pos = (start + length) & wmask;
        } else {
            // Overlapping match: each written byte feeds a later read.
            for _ in 0..length {
                let b = self.window[src];
                self.out.push(b);
                self.window[self.window_pos] = b;
                src = (src + 1) & wmask;
                self.window_pos = (self.window_pos + 1) & wmask;
            }
        }
        Ok(())
    }

    fn done(&self) -> bool {
        self.produced() >= self.unpack_size
    }

    /// Apply and drop every filter at the *front* of the pending queue
    /// whose window `[start, start + length)` is fully decoded.
    ///
    /// Only a prefix is flushed: a filter behind one whose window is still
    /// incomplete stays queued even if its own window is complete, so
    /// overlapping windows (filter chains) always apply in declaration
    /// order — the same order unrar's stack executes them. LZ
    /// back-references read the (unfiltered) window, not `out`, and bytes
    /// at or past a pending window's start are never released, so applying
    /// a filter any time after its window completes gives the same bytes.
    ///
    /// The bytes filtered are charged against the member's filter-work
    /// budget ([`FILTER_WORK_FACTOR`]).
    fn flush_completed_filters(&mut self) -> Result<(), Error> {
        let produced = self.produced();
        while let Some(&f) = self.pending_filters.front() {
            let end = f.start + f.length as u64;
            if end > produced {
                break;
            }
            self.filter_work += f.length as u64;
            if self.filter_work > produced.saturating_mul(FILTER_WORK_FACTOR) {
                return Err(Error::Corrupt);
            }
            let lo = (f.start - self.out_base) as usize;
            let hi = (end - self.out_base) as usize;
            apply_pending(&f, &mut self.out[lo..hi], &mut self.filter_scratch)?;
            self.pending_filters.pop_front();
        }
        Ok(())
    }
}

/// Cap on concurrently scheduled filters, matching unrar's
/// `MAX_UNPACK_FILTERS` (8192). Without a cap, a stream of tiny reused
/// declarations could grow the pending queue without bound.
const MAX_PENDING_FILTERS: usize = 8192;

// ─── Block header parsing ────────────────────────────────────────────────

fn parse_block_header(ctx: &mut RunCtx) -> Result<(), Error> {
    // RAR3 byte-aligns the bitstream before reading every block header,
    // including the very first one (where alignment is a no-op since we
    // start on a byte boundary).
    ctx.bits.byte_align();
    // 1 bit: PPMd-block flag.
    let is_ppmd = ctx.bits.read_bits(1)?;
    if is_ppmd != 0 {
        // PPMd block header: 7 flag bits, then (per flags) a memory byte
        // and an escape byte.
        //   flag 0x20: model reset — read 8-bit mem → suballocator =
        //              (mem+1)<<20, and order = (flags & 0x1F) + 1 (values
        //              > 16 expand as 16 + (order-16)*3). Without 0x20 the
        //              block *continues* the live model from an earlier
        //              block or solid member (fresh range coder, same
        //              statistics); there must be one.
        //   flag 0x40: read 8-bit escape/InitEsc seed (else escape = 2 on
        //              reset; unchanged on continuation).
        let flags = ctx.bits.read_bits(7)?;
        if flags & 0x20 != 0 {
            let mem_mb = ctx.bits.read_bits(8)?;
            let mem_size = (mem_mb + 1).saturating_mul(1 << 20);
            let mut max_order = (flags & 0x1F) + 1;
            if max_order > 16 {
                max_order = 16 + (max_order - 16) * 3;
            }
            if max_order < 2 {
                return Err(Error::Corrupt);
            }
            let (escape, init_esc) = if flags & 0x40 != 0 {
                let e = ctx.bits.read_bits(8)? as u8;
                (e, Some(e))
            } else {
                (2u8, None)
            };
            // The header alone decides how much gets allocated: refuse a
            // model over the caller's cap before allocating it.
            if mem_size as u64 > ctx.max_ppmd_memory as u64 {
                return Err(Error::Unsupported);
            }
            // Free the model this one replaces first, so two arenas (up to
            // 256 MiB each) are never alive at once.
            ctx.ppmd = None;
            let mut model = Ppmd7::new(mem_size)?;
            model.init(max_order);
            if let Some(e) = init_esc {
                model.set_init_esc(e as u32);
            }
            ctx.ppmd = Some(Box::new(PpmdBlock {
                model,
                escape,
                seq: Vec::new(),
            }));
        } else {
            let ppmd = ctx.ppmd.as_deref_mut().ok_or(Error::Corrupt)?;
            if flags & 0x40 != 0 {
                // An explicit escape byte updates the escape layer; the
                // live model's InitEsc is a model-creation parameter and
                // stays as-is.
                ppmd.escape = ctx.bits.read_bits(8)? as u8;
            }
            // The order bits are informational on a continuation — the
            // live model keeps the order it was built with.
        }
        ctx.bits.byte_align();
        ctx.block = BlockKind::Ppm;
        // Every PPMd block header starts a fresh range coder, primed from
        // the bytes that follow it.
        ctx.ppmd_coder = None;
        // A PPMd block never leaves LZ tables in effect: after a PPMd
        // member, the next member always starts with its own header.
        ctx.tables_read = false;
        return Ok(());
    }
    ctx.block = BlockKind::Lz;
    // The low-distance repeat state belongs to the table set of the block
    // that established it. A new LZ block header starts a new table domain,
    // so carrying `last_low_offset` (and any outstanding repeat count) into
    // it feeds the wrong addend into this block's first low-distance match
    // and silently corrupts the output from that point on.
    //
    // This deliberately happens *before* the keep-table flag is read, so it
    // applies to keep-table blocks too — a block that reuses the previous
    // code lengths still starts a fresh low-distance run. unrar and
    // libarchive both clear it exactly here (libarchive's `parse_codes`:
    // "Low-distance repeat state belongs to the current LZ table and must
    // not be reused after starting a new table").
    ctx.last_low_offset = 0;
    ctx.num_low_offset_repeats = 0;
    // 1 bit: keep-table flag. 0 ⇒ reset the persistent length table.
    let keep_table = ctx.bits.read_bits(1)? != 0;
    if !keep_table {
        for slot in ctx.lengths.iter_mut() {
            *slot = 0;
        }
    }

    // Read 20 precode lengths, 4 bits each, with the 0xF run-of-zeros
    // escape: a value of 0xF is followed by another 4-bit field whose
    // value plus 2 is the run of subsequent zeros to emit. A value of 0
    // after 0xF means "this entry is just 15".
    let mut precode = [0u8; PRECODE_SIZE];
    let mut i = 0usize;
    while i < PRECODE_SIZE {
        let v = ctx.bits.read_bits(4)? as u8;
        if v == 0x0F {
            let runcount = ctx.bits.read_bits(4)? as u8;
            if runcount == 0 {
                precode[i] = 0x0F;
                i += 1;
            } else {
                let n = (runcount as usize) + 2;
                let mut k = 0;
                while k < n && i < PRECODE_SIZE {
                    precode[i] = 0;
                    i += 1;
                    k += 1;
                }
            }
        } else {
            precode[i] = v;
            i += 1;
        }
    }

    let pre_tree = Huffman::from_lengths(&precode)?;

    // Decode the HUFF_TABLE_SIZE-length code-length array using the precode.
    let mut idx = 0usize;
    while idx < HUFF_TABLE_SIZE {
        let sym = pre_tree.decode(&mut ctx.bits)?;
        if sym < 16 {
            // Incremental: add to existing value mod 16.
            ctx.lengths[idx] = ((ctx.lengths[idx] as u16 + sym) & 0xF) as u8;
            idx += 1;
        } else if sym == 16 {
            if idx == 0 {
                return Err(Error::Corrupt);
            }
            let n = (ctx.bits.read_bits(3)? as usize) + 3;
            let prev = ctx.lengths[idx - 1];
            for _ in 0..n {
                if idx >= HUFF_TABLE_SIZE {
                    break;
                }
                ctx.lengths[idx] = prev;
                idx += 1;
            }
        } else if sym == 17 {
            if idx == 0 {
                return Err(Error::Corrupt);
            }
            let n = (ctx.bits.read_bits(7)? as usize) + 11;
            let prev = ctx.lengths[idx - 1];
            for _ in 0..n {
                if idx >= HUFF_TABLE_SIZE {
                    break;
                }
                ctx.lengths[idx] = prev;
                idx += 1;
            }
        } else if sym == 18 {
            let n = (ctx.bits.read_bits(3)? as usize) + 3;
            for _ in 0..n {
                if idx >= HUFF_TABLE_SIZE {
                    break;
                }
                ctx.lengths[idx] = 0;
                idx += 1;
            }
        } else if sym == 19 {
            let n = (ctx.bits.read_bits(7)? as usize) + 11;
            for _ in 0..n {
                if idx >= HUFF_TABLE_SIZE {
                    break;
                }
                ctx.lengths[idx] = 0;
                idx += 1;
            }
        } else {
            return Err(Error::Corrupt);
        }
    }

    // Build the four data-Huffman codes.
    ctx.main = Some(Box::new(Huffman::from_lengths(&ctx.lengths[..MAIN_SIZE])?));
    ctx.offset = Some(Box::new(Huffman::from_lengths(
        &ctx.lengths[MAIN_SIZE..MAIN_SIZE + OFFSET_SIZE],
    )?));
    ctx.low_offset = Some(Box::new(Huffman::from_lengths(
        &ctx.lengths[MAIN_SIZE + OFFSET_SIZE..MAIN_SIZE + OFFSET_SIZE + LOW_OFFSET_SIZE],
    )?));
    ctx.length = Some(Box::new(Huffman::from_lengths(
        &ctx.lengths[MAIN_SIZE + OFFSET_SIZE + LOW_OFFSET_SIZE
            ..MAIN_SIZE + OFFSET_SIZE + LOW_OFFSET_SIZE + LENGTH_SIZE],
    )?));
    ctx.tables_read = true;
    Ok(())
}

// ─── Expansion ───────────────────────────────────────────────────────────

fn expand(ctx: &mut RunCtx, solid: bool) -> Result<Segment, Error> {
    loop {
        if ctx.decl_pending {
            // A filter declaration (after main symbol 257): a flags byte,
            // up to two length bytes, then the payload they announce. Wait
            // for all of it — up to 64 KiB — before reading any.
            if !ctx.input_done {
                let avail = ctx.bits.available_bytes();
                if avail < 4 {
                    return Ok(Segment::NeedInput);
                }
                let head = ctx.bits.peek(24)?;
                let payload = match head >> 16 & 0x07 {
                    6 => (head >> 8 & 0xFF) + 7,
                    7 => head & 0xFFFF,
                    n => n + 1,
                };
                if avail < payload as usize + 4 {
                    return Ok(Segment::NeedInput);
                }
            }
            read_filter_declaration(ctx)?;
            ctx.decl_pending = false;
            continue;
        }
        if ctx.done() {
            if solid {
                if !ctx.input_done && ctx.bits.available_bytes() < LZ_SYMBOL_MARGIN {
                    return Ok(Segment::NeedInput);
                }
                return read_member_end_lz(ctx);
            }
            return Ok(Segment::MemberEnd);
        }
        if ctx.produced() >= ctx.next_release_at {
            ctx.release(false)?;
            if ctx.has_ready() {
                // Let the caller drain before decoding further; every
                // symbol is decoded whole, so the bit reader, tables and
                // offset history are exactly where the next call resumes.
                return Ok(Segment::Paused);
            }
        }

        if !ctx.input_done && ctx.bits.available_bytes() < LZ_SYMBOL_MARGIN {
            return Ok(Segment::NeedInput);
        }

        // Decode the next main-tree symbol.
        let main_tree = ctx.main.as_ref().ok_or(Error::InvalidHuffmanTree)?;
        let sym = match main_tree.decode(&mut ctx.bits) {
            Ok(s) => s,
            Err(Error::UnexpectedEnd) => {
                if solid {
                    // A short member desyncs the group: a hard error
                    // rather than short output.
                    return Err(Error::UnexpectedEnd);
                }
                // Stream ran out before we've reached unpack_size. The
                // caller's count of output bytes is authoritative.
                return Ok(Segment::MemberEnd);
            }
            Err(e) => return Err(e),
        };

        if sym < 256 {
            ctx.emit_literal(sym as u8)?;
            continue;
        }

        match sym {
            256 => {
                // End-of-block marker. One bit: set ⇒ new code tables
                // follow immediately (the caller parses a block header —
                // which may also switch this member to PPMd — and decoding
                // continues). Clear ⇒ this member's data ends here; a
                // second bit then announces whether the *next* member of a
                // solid group starts with its own table header or keeps
                // decoding under the current tables. (Framing per the
                // libarchive/unarr RAR readers' descriptions, validated
                // against the solid corpus.)
                let new_table = ctx.bits.read_bits(1)? != 0;
                if new_table {
                    return Ok(Segment::NewTable);
                }
                if solid {
                    let next_has_header = ctx.bits.read_bits(1)? != 0;
                    ctx.tables_read = !next_has_header;
                }
                // For a one-shot stream any further bytes belong to a
                // separate stream; the second marker bit is irrelevant.
                return Ok(Segment::MemberEnd);
            }
            257 => {
                // Filter declaration: a standard-program instance gets
                // scheduled over a window of upcoming output; anything we
                // can't run natively fails the stream (inside the parser).
                // Read at the top of the loop, once it has all arrived.
                ctx.decl_pending = true;
            }
            258 => {
                // Repeat last (offset, length).
                if ctx.last_length == 0 {
                    return Err(Error::Corrupt);
                }
                let (o, l) = (ctx.last_offset, ctx.last_length);
                ctx.emit_match(o, l)?;
            }
            259..=262 => {
                let idx = (sym - 259) as usize;
                let offs = ctx.old_offsets[idx];
                // Length comes from the length tree.
                let length_tree = ctx.length.as_ref().ok_or(Error::InvalidHuffmanTree)?;
                let lensym = length_tree.decode(&mut ctx.bits)? as usize;
                if lensym >= LENGTH_BASE.len() {
                    return Err(Error::Corrupt);
                }
                let lbase = LENGTH_BASE[lensym] as u32 + 2;
                let lbits = LENGTH_EXTRA_BITS[lensym] as u32;
                let extra = if lbits > 0 {
                    ctx.bits.read_bits(lbits)?
                } else {
                    0
                };
                let length = lbase + extra;

                // Promote `offs` to the front of the rolling buffer.
                promote_offset(ctx, idx, offs);

                ctx.last_offset = offs;
                ctx.last_length = length;
                ctx.emit_match(offs, length)?;
            }
            263..=270 => {
                let idx = (sym - 263) as usize;
                let sbase = SHORT_BASE[idx];
                let sbits = SHORT_EXTRA_BITS[idx] as u32;
                let extra = if sbits > 0 {
                    ctx.bits.read_bits(sbits)?
                } else {
                    0
                };
                let offs = sbase + extra + 1;
                let length: u32 = 2;
                // Rotate the offset history.
                ctx.old_offsets[3] = ctx.old_offsets[2];
                ctx.old_offsets[2] = ctx.old_offsets[1];
                ctx.old_offsets[1] = ctx.old_offsets[0];
                ctx.old_offsets[0] = offs;
                ctx.last_offset = offs;
                ctx.last_length = length;
                ctx.emit_match(offs, length)?;
            }
            271..=298 => {
                let idx = (sym - 271) as usize;
                if idx >= LENGTH_BASE.len() {
                    return Err(Error::Corrupt);
                }
                let lbase = LENGTH_BASE[idx] as u32 + 3;
                let lbits = LENGTH_EXTRA_BITS[idx] as u32;
                let lextra = if lbits > 0 {
                    ctx.bits.read_bits(lbits)?
                } else {
                    0
                };
                let mut length = lbase + lextra;

                // Read an offset code.
                let offset_tree = ctx.offset.as_ref().ok_or(Error::InvalidHuffmanTree)?;
                let osym = offset_tree.decode(&mut ctx.bits)? as usize;
                if osym >= OFFSET_BASE.len() {
                    return Err(Error::Corrupt);
                }
                let mut offs = OFFSET_BASE[osym] + 1;
                let obits = OFFSET_EXTRA_BITS[osym] as u32;

                if osym > 9 {
                    // Large offset: read (obits - 4) high bits raw, then
                    // 4 low bits from the LowOffset tree.
                    if obits > 4 {
                        let high = ctx.bits.read_bits(obits - 4)?;
                        offs = offs.wrapping_add(high << 4);
                    }
                    if ctx.num_low_offset_repeats > 0 {
                        ctx.num_low_offset_repeats -= 1;
                        offs = offs.wrapping_add(ctx.last_low_offset);
                    } else {
                        let low_tree = ctx.low_offset.as_ref().ok_or(Error::InvalidHuffmanTree)?;
                        let lowsym = low_tree.decode(&mut ctx.bits)?;
                        if lowsym == 16 {
                            ctx.num_low_offset_repeats = 15;
                            offs = offs.wrapping_add(ctx.last_low_offset);
                        } else {
                            offs = offs.wrapping_add(lowsym as u32);
                            ctx.last_low_offset = lowsym as u32;
                        }
                    }
                } else if obits > 0 {
                    let extra = ctx.bits.read_bits(obits)?;
                    offs = offs.wrapping_add(extra);
                }

                if offs >= 0x4_0000 {
                    length += 1;
                }
                if offs >= 0x2000 {
                    length += 1;
                }

                ctx.old_offsets[3] = ctx.old_offsets[2];
                ctx.old_offsets[2] = ctx.old_offsets[1];
                ctx.old_offsets[1] = ctx.old_offsets[0];
                ctx.old_offsets[0] = offs;
                ctx.last_offset = offs;
                ctx.last_length = length;
                ctx.emit_match(offs, length)?;
            }
            _ => return Err(Error::Corrupt),
        }
    }
}

/// In solid mode, consume the end-of-member marker once the member's
/// declared size has been produced, so `tables_read` reflects what the
/// next member's stream expects. A well-formed member ends with the 256
/// marker; a stream that simply stops (no marker) leaves the tables in
/// effect, and anything else is data beyond the declared size, which we
/// leave unread (the next member's payload is a fresh stream regardless).
fn read_member_end_lz(ctx: &mut RunCtx) -> Result<Segment, Error> {
    let main_tree = ctx.main.as_ref().ok_or(Error::InvalidHuffmanTree)?;
    let sym = match main_tree.decode(&mut ctx.bits) {
        Ok(s) => s,
        Err(Error::UnexpectedEnd) => return Ok(Segment::MemberEnd),
        Err(e) => return Err(e),
    };
    if sym != 256 {
        return Ok(Segment::MemberEnd);
    }
    if ctx.bits.read_bits(1)? != 0 {
        // New tables land in this member's tail; the next member continues
        // symbol decoding under them directly.
        return Ok(Segment::NewTableThenEnd);
    }
    let next_has_header = ctx.bits.read_bits(1)? != 0;
    ctx.tables_read = !next_has_header;
    Ok(Segment::MemberEnd)
}

// ─── PPMd-II variant H block ─────────────────────────────────────────────

/// Drive a RAR PPMd block: the range-coded payload (starting at the bit
/// reader's current byte position) feeds the live [`Ppmd7`] model through
/// the RAR range decoder. Decoded byte symbols are literals unless they
/// equal the escape byte, which introduces a control code (end-of-data, an
/// LZ match, a filter declaration, a new table, or a literal-escape).
/// Matches copy through the same sliding window as the LZ path so they
/// interleave seamlessly.
///
/// Like [`expand`], this returns [`Segment::Paused`] as soon as a release
/// pass has made bytes final, and [`Segment::NeedInput`] when the next
/// symbol could read past the buffered input. The model lives in the
/// context; the range coder borrows the input, so it is rebuilt on every
/// call — primed from the payload on the block's first call, restored from
/// `RunCtx::ppmd_coder` after either of those returns. On any other return
/// the block is over and the bit reader is repositioned to the byte where
/// the range-coded data ended.
fn run_ppmd(ctx: &mut RunCtx, solid: bool) -> Result<Segment, Error> {
    let saved = ctx.ppmd_coder.take();
    if saved.is_none() {
        ctx.bits.byte_align();
        if !ctx.input_done && ctx.bits.available_bytes() < PPMD_SYMBOL_MARGIN {
            return Ok(Segment::NeedInput);
        }
    }
    let payload_start = ctx.bits.consumed_bytes();
    // The range decoder reads the same bytes the bit reader owns: borrow
    // them (and the model) out of the context so the emit helpers can take
    // the context mutably alongside; both are put back on every path.
    let input = ctx.bits.take_buf();
    let result = if saved.is_none() && payload_start > input.len() {
        Err(Error::UnexpectedEnd)
    } else {
        match ctx.ppmd.take() {
            None => Err(Error::Corrupt),
            Some(mut pb) => {
                let coder = match saved {
                    Some(state) => Ok(RangeDec::resume(RangeMode::Rar, &input, state)),
                    None => RangeDec::init(RangeMode::Rar, &input, payload_start).map(|r| r.0),
                };
                let r = coder.and_then(|mut rc| {
                    let seg = run_ppmd_inner(ctx, &mut rc, &mut pb, solid)?;
                    Ok((seg, rc.save(), rc.pos()))
                });
                ctx.ppmd = Some(pb);
                r
            }
        }
    };
    ctx.bits.restore_buf(input);
    let (seg, coder, end_pos) = result?;
    if matches!(seg, Segment::Paused | Segment::NeedInput) {
        // The bit reader stays where the block's header left it; nothing
        // reads it until the block ends.
        ctx.ppmd_coder = Some(coder);
    } else {
        ctx.bits.seek_byte(end_pos);
    }
    Ok(seg)
}

/// Decides whether the next PPMd symbol may be decoded from the input
/// buffered so far.
struct PpmdGate {
    /// No more input will arrive: decode whatever is there.
    input_done: bool,
    /// Test hook: report the input as short once this many more symbols
    /// have been decoded, to stop a run at any chosen symbol.
    #[cfg(test)]
    budget: Option<u32>,
}

impl PpmdGate {
    fn new(ctx: &RunCtx) -> Self {
        PpmdGate {
            input_done: ctx.input_done,
            #[cfg(test)]
            budget: ctx.ppmd_symbol_budget,
        }
    }

    /// The next symbol could read past the buffered input.
    #[inline]
    fn short(&mut self, rc: &RangeDec) -> bool {
        #[cfg(test)]
        if let Some(left) = &mut self.budget {
            if *left == 0 {
                return true;
            }
            *left -= 1;
        }
        !self.input_done && rc.available() < PPMD_SYMBOL_MARGIN
    }
}

/// Decode one PPMd symbol, failing closed on range-coder errors and on
/// payload overrun (a truncated payload makes the coder read fabricated
/// zero bytes). `Ok(None)` — with nothing decoded — when the symbol could
/// read past the buffered input and more may still arrive.
fn ppmd_symbol(m: &mut Ppmd7, rc: &mut RangeDec, gate: &mut PpmdGate) -> Result<Option<u8>, Error> {
    if gate.short(rc) {
        return Ok(None);
    }
    let s = m.decode_symbol(rc)?;
    if rc.err() {
        return Err(Error::Corrupt);
    }
    if rc.overran() {
        return Err(Error::UnexpectedEnd);
    }
    Ok(Some(s))
}

/// Decode symbols into `seq` until it holds `n`. `Ok(false)` when the
/// buffered input ran out first; `seq` keeps what was decoded.
fn ppmd_fill(
    seq: &mut Vec<u8>,
    n: usize,
    m: &mut Ppmd7,
    rc: &mut RangeDec,
    gate: &mut PpmdGate,
) -> Result<bool, Error> {
    while seq.len() < n {
        match ppmd_symbol(m, rc, gate)? {
            Some(b) => seq.push(b),
            None => return Ok(false),
        }
    }
    Ok(true)
}

/// The symbol loop of a PPMd block. Every return leaves `rc` between two
/// model symbols, so the caller can save it; a return in the middle of an
/// escape sequence ([`Segment::NeedInput`] only) leaves the symbols decoded
/// so far in `pb.seq`, and the next call picks the sequence up there.
fn run_ppmd_inner(
    ctx: &mut RunCtx,
    rc: &mut RangeDec,
    pb: &mut PpmdBlock,
    solid: bool,
) -> Result<Segment, Error> {
    let mut gate = PpmdGate::new(ctx);
    loop {
        // No output is produced inside an escape sequence, so `at_end` is
        // the same when a sequence resumes as when it started.
        let at_end = ctx.done();
        if pb.seq.is_empty() {
            if at_end && !solid {
                return Ok(Segment::MemberEnd);
            }
            if !at_end && ctx.produced() >= ctx.next_release_at {
                // Same release points as the LZ path, so filters run (and
                // the pending queue drains) at the same stream positions.
                ctx.release(false)?;
                if ctx.has_ready() {
                    // Let the caller drain before decoding further. The
                    // coder sits between two symbols; the caller saves it,
                    // and the model and escape byte stay in the context.
                    return Ok(Segment::Paused);
                }
            }
            let s = match ppmd_symbol(&mut pb.model, rc, &mut gate) {
                Ok(Some(s)) => s,
                Ok(None) => return Ok(Segment::NeedInput),
                // At the end of a solid member the encoder coded an end
                // marker through the model (see below). If the payload is
                // exhausted right here instead, the member boundary splits
                // a still-running range coder across payloads —
                // cross-member coder state we don't support (rar 6.24 ends
                // PPMd members with an explicit marker).
                Err(Error::UnexpectedEnd) if at_end => return Err(Error::Unsupported),
                Err(e) => return Err(e),
            };
            if s != pb.escape {
                if at_end {
                    return Err(Error::Corrupt);
                }
                ctx.emit_literal(s)?;
                continue;
            }
            pb.seq.push(s);
        }
        // An escape sequence: the escape byte, then a control code.
        if !ppmd_fill(&mut pb.seq, 2, &mut pb.model, rc, &mut gate)? {
            return Ok(Segment::NeedInput);
        }
        let code = pb.seq[1];
        if at_end {
            // The end marker of a solid member, decoded through the model
            // like any other symbol or the shared statistics desync from
            // the encoder's for every later member.
            pb.seq.clear();
            return match code {
                2 => Ok(Segment::MemberEnd),
                0 => Ok(Segment::NewTableThenEnd),
                _ => Err(Error::Corrupt),
            };
        }
        match code {
            0 => {
                // start-new-table: a fresh block header follows in the bit
                // domain at the coder's byte position (it may keep PPMd
                // with or without a model reset, or switch back to LZ).
                pb.seq.clear();
                return Ok(Segment::NewTable);
            }
            2 => {
                // End of PPMd data before the declared size: short member.
                // Solid mode turns this into an error in `finish_member`.
                pb.seq.clear();
                return Ok(Segment::MemberEnd);
            }
            3 => {
                // A filter declaration carried in the PPMd stream: the same
                // wire layout as main symbol 257, with every byte decoded
                // through the model.
                if !read_filter_declaration_ppmd(ctx, pb, rc, &mut gate)? {
                    return Ok(Segment::NeedInput);
                }
            }
            4 => {
                // 24-bit distance from three symbols (big-endian), then a
                // length symbol. Distance +2, length +32.
                if !ppmd_fill(&mut pb.seq, 6, &mut pb.model, rc, &mut gate)? {
                    return Ok(Segment::NeedInput);
                }
                let dist = (pb.seq[2] as u32) << 16 | (pb.seq[3] as u32) << 8 | pb.seq[4] as u32;
                let len = pb.seq[5] as u32;
                pb.seq.clear();
                ctx.emit_match(dist + 2, len + 32)?;
            }
            5 => {
                // Distance-1 run: length symbol, length +4.
                if !ppmd_fill(&mut pb.seq, 3, &mut pb.model, rc, &mut gate)? {
                    return Ok(Segment::NeedInput);
                }
                let len = pb.seq[2] as u32;
                pb.seq.clear();
                ctx.emit_match(1, len + 4)?;
            }
            _ => {
                // Any other control code encodes a literal equal to the
                // escape byte (the control symbol is consumed and dropped).
                pb.seq.clear();
                ctx.emit_literal(pb.escape)?;
            }
        }
    }
}

/// Parse a filter declaration whose bytes arrive as PPMd symbols (escape
/// code 3): an 8-bit flags byte, a 1/2/3-byte length field, then `length`
/// payload bytes forming the same self-contained declaration payload the
/// bit-domain parser (main symbol 257) reads. The symbols collect in
/// `pb.seq` behind the escape byte and the code; `Ok(false)` when the
/// buffered input ran out before the declaration was complete.
fn read_filter_declaration_ppmd(
    ctx: &mut RunCtx,
    pb: &mut PpmdBlock,
    rc: &mut RangeDec,
    gate: &mut PpmdGate,
) -> Result<bool, Error> {
    let (seq, model) = (&mut pb.seq, &mut pb.model);
    let Some(head) = collect_declaration_ppmd(seq, |seq, n| ppmd_fill(seq, n, model, rc, gate))?
    else {
        return Ok(false);
    };
    let flags = seq[2] as u32;
    let mut db = BitReader::new();
    db.feed_slice(&seq[head..]);
    seq.clear();
    parse_declaration_payload(ctx, flags, &mut db).map_err(|e| match e {
        Error::UnexpectedEnd => Error::Corrupt,
        other => other,
    })?;
    Ok(true)
}

/// Collect the symbols of a PPMd-carried filter declaration in `seq`,
/// which already holds the escape byte and the code: `seq[2]` is the flags
/// byte and the payload starts at the returned offset. `fill(seq, n)`
/// decodes symbols until `seq` holds `n`, or returns `Ok(false)` when it
/// cannot yet; this then returns `Ok(None)` and is called again with the
/// same `seq` once more input has arrived.
fn collect_declaration_ppmd(
    seq: &mut Vec<u8>,
    mut fill: impl FnMut(&mut Vec<u8>, usize) -> Result<bool, Error>,
) -> Result<Option<usize>, Error> {
    if !fill(seq, 3)? {
        return Ok(None);
    }
    let flags = seq[2] as u32;
    let mut head = 3usize;
    let mut decl_len = (flags & 0x07) + 1;
    if decl_len == 7 {
        head = 4;
        if !fill(seq, head)? {
            return Ok(None);
        }
        decl_len = seq[3] as u32 + 7;
    } else if decl_len == 8 {
        head = 5;
        if !fill(seq, head)? {
            return Ok(None);
        }
        decl_len = (seq[3] as u32) << 8 | seq[4] as u32;
    }
    if decl_len == 0 {
        return Err(Error::Corrupt);
    }
    if !fill(seq, head + decl_len as usize)? {
        return Ok(None);
    }
    Ok(Some(head))
}

// ─── In-band filter declarations (main symbol 257) ──────────────────────

/// Upper bound on a filter's block length: the RarVM memory the standard
/// programs operate in (0x40000 bytes — modern unrar lets a block use all
/// of it). Delta needs separate source and destination halves, so its
/// windows are capped at half that. Real encoders stay far below both caps
/// and split large regions into several filter blocks. Beyond the cap
/// UnRAR 7.23 skips the transform and emits the raw bytes with success;
/// this crate fails closed instead (same policy as unfinished windows).
const FILTER_MAX_BLOCK: u32 = 0x40000;
const FILTER_MAX_BLOCK_DELTA: u32 = 0x20000;

/// Read a RarVM variable-length number: a 2-bit tag selects a 4-, 8-
/// (with a sign-extension-style escape for values below 16), 16- or 32-bit
/// payload.
fn read_vm_number(bits: &mut BitReader) -> Result<u32, Error> {
    Ok(match bits.read_bits(2)? {
        0 => bits.read_bits(4)?,
        1 => {
            let v = bits.read_bits(8)?;
            if v >= 16 {
                v
            } else {
                0xFFFF_FF00 | (v << 4) | bits.read_bits(4)?
            }
        }
        2 => bits.read_bits(16)?,
        _ => bits.read_bits(32)?,
    })
}

/// Parse the declaration that follows main symbol 257 and schedule the
/// filter it describes.
///
/// Wire layout (validated bit-exact against rar 6.24 archives; see the
/// module docs in `filters.rs` for provenance): an 8-bit flags byte and a
/// 1/2/3-byte length field are read from the main bitstream, then `length`
/// payload bytes (8 bits each, unaligned). The payload forms its own
/// MSB-first bit domain containing, in order:
///
/// 1. flags bit 7: a program-slot number (RarVM number; 0 resets all
///    declared programs and selects slot 0, n>0 selects slot n-1). Absent →
///    reuse the most recent slot.
/// 2. Window start relative to the current output position (RarVM number;
///    flags bit 6 adds 258).
/// 3. flags bit 5: explicit window length (RarVM number). Absent → the
///    slot's remembered length.
/// 4. flags bit 4: a 7-bit register mask followed by a RarVM number per set
///    bit (registers r0..r6; Delta receives its channel count in r0).
/// 5. For a first-use slot: bytecode as a RarVM number length plus that
///    many bytes, the first being an XOR checksum of the rest.
/// 6. flags bit 3: trailing global data — not needed by any standard
///    program, ignored here.
fn read_filter_declaration(ctx: &mut RunCtx) -> Result<(), Error> {
    let flags = ctx.bits.read_bits(8)?;
    let mut decl_len = (flags & 0x07) + 1;
    if decl_len == 7 {
        decl_len = ctx.bits.read_bits(8)? + 7;
    } else if decl_len == 8 {
        decl_len = ctx.bits.read_bits(16)?;
    }
    if decl_len == 0 {
        return Err(Error::Corrupt);
    }
    let mut payload = vec![0u8; decl_len as usize];
    for b in payload.iter_mut() {
        *b = ctx.bits.read_bits(8)? as u8;
    }
    // The payload is its own bit domain; running out of payload bits means
    // the declaration is malformed, not that the caller should feed more
    // input, so map UnexpectedEnd to Corrupt.
    let mut db = BitReader::new();
    db.feed_slice(&payload);
    parse_declaration_payload(ctx, flags, &mut db).map_err(|e| match e {
        Error::UnexpectedEnd => Error::Corrupt,
        other => other,
    })
}

fn parse_declaration_payload(
    ctx: &mut RunCtx,
    flags: u32,
    db: &mut BitReader,
) -> Result<(), Error> {
    let slot = if flags & 0x80 != 0 {
        let v = read_vm_number(db)?;
        if v == 0 {
            // Full reset (unrar's InitFilters30): cancel every scheduled
            // filter — *including* ones whose windows are complete but not
            // yet applied. unrar executes filters only when it flushes
            // decoded output, which lags decoding by up to a window, so a
            // reset discards them and their windows stay raw bytes. (For
            // multi-window outputs the reference may have flushed — and
            // applied — earlier filters before the reset; real encoders
            // only reset at stream start, so that corner stays unmodeled.)
            ctx.pending_filters.clear();
            ctx.programs.clear();
            0
        } else {
            (v - 1) as usize
        }
    } else {
        ctx.last_filter_slot
    };
    // A slot may reference an existing program or append exactly one new
    // one; skipping ahead is malformed.
    if slot > ctx.programs.len() {
        return Err(Error::Corrupt);
    }
    ctx.last_filter_slot = slot;

    let mut start = read_vm_number(db)? as u64;
    if flags & 0x40 != 0 {
        start += 258;
    }
    if start >= DICT_DEFAULT_SIZE as u64 {
        // The reference decoder addresses a filter block inside its window
        // (`(start + position) & window_mask`), so a block a whole
        // dictionary or more ahead cannot be expressed and no encoder
        // declares one. Taking the offset at face value would let a single
        // declaration pin every later filter — and all the output behind
        // them — for up to 4 GiB.
        return Err(Error::Corrupt);
    }
    let start = ctx.produced() + start;

    let explicit_length = if flags & 0x20 != 0 {
        Some(read_vm_number(db)?)
    } else {
        None
    };

    // Registers r0..r6. Only r0 matters to the standard transforms (Delta's
    // channel count), but all present values must be consumed to stay in
    // sync with the fields that follow.
    let mut r0 = 0u32;
    if flags & 0x10 != 0 {
        let mask = db.read_bits(7)?;
        for r in 0..7 {
            if mask & (1 << r) != 0 {
                let v = read_vm_number(db)?;
                if r == 0 {
                    r0 = v;
                }
            }
        }
    }

    if slot == ctx.programs.len() {
        // First use of this slot: bytecode follows.
        let code_len = read_vm_number(db)?;
        if code_len == 0 || code_len >= 0x1_0000 {
            return Err(Error::Corrupt);
        }
        let mut code = vec![0u8; code_len as usize];
        for b in code.iter_mut() {
            *b = db.read_bits(8)? as u8;
        }
        // The first bytecode byte is an XOR checksum of the rest.
        let checksum = code[1..].iter().fold(0u8, |acc, &b| acc ^ b);
        if checksum != code[0] {
            return Err(Error::Corrupt);
        }
        let program = recognize_program(&code).ok_or(Error::Unsupported)?;
        ctx.programs.push(ProgramSlot {
            program,
            last_block_length: 0,
        });
    }
    // (flags bit 3: global data would follow here; no standard program
    // reads it, so it stays unparsed — the payload is self-contained.)

    let length = explicit_length.unwrap_or(ctx.programs[slot].last_block_length);
    ctx.programs[slot].last_block_length = length;
    if length == 0 {
        // A zero-length window is a no-op declaration.
        return Ok(());
    }
    let program = ctx.programs[slot].program;
    let cap = if program == StdProgram::Delta {
        FILTER_MAX_BLOCK_DELTA
    } else {
        FILTER_MAX_BLOCK
    };
    if length > cap {
        return Err(Error::Corrupt);
    }
    ctx.pending_filters.push_back(PendingFilter {
        start,
        length,
        program,
        channels: r0,
    });
    if ctx.pending_filters.len() > MAX_PENDING_FILTERS {
        // Match unrar's cap on concurrently scheduled filters: try to
        // drain completed windows first; a stream that still exceeds the
        // cap is hostile or malformed.
        ctx.flush_completed_filters()?;
        if ctx.pending_filters.len() > MAX_PENDING_FILTERS {
            return Err(Error::Corrupt);
        }
    }
    Ok(())
}

/// Promote the offset at `idx` (in the rolling buffer) to position 0,
/// shifting everything above it down. Used by symbols 259..=262.
fn promote_offset(ctx: &mut RunCtx, idx: usize, offs: u32) {
    // Shift indices 0..idx by one slot down, then store `offs` at 0.
    let mut i = idx;
    while i > 0 {
        ctx.old_offsets[i] = ctx.old_offsets[i - 1];
        i -= 1;
    }
    ctx.old_offsets[0] = offs;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rar3::filters::apply_e8_filter;
    use crate::traits::Decoder as _;
    extern crate std;
    use std::vec;

    /// MSB-first bit writer used to hand-build declaration payloads.
    struct BitWriter {
        bytes: std::vec::Vec<u8>,
        nbits: u32,
    }
    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: std::vec::Vec::new(),
                nbits: 0,
            }
        }
        fn push(&mut self, value: u32, n: u32) {
            for i in (0..n).rev() {
                let bit = ((value >> i) & 1) as u8;
                if self.nbits.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                let last = self.bytes.len() - 1;
                self.bytes[last] |= bit << (7 - (self.nbits % 8));
                self.nbits += 1;
            }
        }
        /// Push a value in RarVM variable-number encoding (shortest form).
        fn push_vm_number(&mut self, v: u32) {
            if v < 16 {
                self.push(0, 2);
                self.push(v, 4);
            } else if v < 256 {
                self.push(1, 2);
                self.push(v, 8);
            } else if v < 0x1_0000 {
                self.push(2, 2);
                self.push(v, 16);
            } else {
                self.push(3, 2);
                self.push(v, 32);
            }
        }
    }

    /// The window is materialised lazily, but reads as the all-zero ring
    /// unrar starts from: a match reaching before the start of the stream
    /// copies zeros, however far back it reaches.
    #[test]
    fn window_reads_zeros_before_first_write_and_grows_lazily() {
        let mut ctx = RunCtx::new();
        ctx.begin_member(1 << 20, u64::MAX, None);
        assert!(ctx.window.is_empty());
        ctx.emit_literal(7).unwrap();
        for i in 0..200_000u32 {
            ctx.emit_literal(i as u8 | 1).unwrap();
        }
        ctx.emit_match(200_001, 3).unwrap();
        assert!(ctx.window.len() < DICT_DEFAULT_SIZE);
        let back = ctx.window_pos + 10;
        ctx.emit_match(back as u32, 12).unwrap();
        let n = ctx.out.len();
        assert_eq!(ctx.out[n - 15..n - 12], [7, 1, 1]);
        assert_eq!(ctx.out[n - 12..n - 2], [0; 10]);
        assert_eq!(ctx.out[n - 2..], [7, 1]);
        assert_eq!(ctx.window.len(), DICT_DEFAULT_SIZE);

        // Two bytes before the start, then the literal, then the match's
        // own first byte.
        let mut ctx = RunCtx::new();
        ctx.begin_member(1 << 20, u64::MAX, None);
        ctx.emit_literal(7).unwrap();
        ctx.emit_match(3, 4).unwrap();
        assert_eq!(ctx.out, [7, 0, 0, 7, 0]);
    }

    fn test_ctx() -> RunCtx {
        RunCtx {
            bits: BitReader::new(),
            input_done: true,
            decl_pending: false,
            ppmd_symbol_budget: None,
            lengths: vec![],
            main: None,
            offset: None,
            low_offset: None,
            length: None,
            old_offsets: [1, 1, 1, 1],
            last_offset: 0,
            last_length: 0,
            last_low_offset: 0,
            num_low_offset_repeats: 0,
            out: vec![],
            out_base: 0,
            final_len: 0,
            ready_len: 0,
            drained: 0,
            next_release_at: RELEASE_LAG,
            out_limit: u64::MAX,
            filter_work: 0,
            e8: None,
            phase: Phase::Symbols,
            window: vec![0u8; 16],
            wmask: 15,
            window_pos: 0,
            unpack_size: 0,
            programs: vec![],
            last_filter_slot: 0,
            pending_filters: VecDeque::new(),
            filter_scratch: Vec::new(),
            ppmd: None,
            ppmd_coder: None,
            max_ppmd_memory: crate::ppmd::MAX_MEMORY,
            block: BlockKind::Lz,
            tables_read: false,
        }
    }

    #[test]
    fn vm_number_all_tag_widths() {
        let mut w = BitWriter::new();
        w.push_vm_number(9); // tag 0, 4-bit
        w.push_vm_number(200); // tag 1, 8-bit (>= 16)
        w.push_vm_number(0x1234); // tag 2, 16-bit
        w.push_vm_number(0x0102_0304); // tag 3, 32-bit
        // tag 1 with an 8-bit value below 16: extends to 0xFFFFFF00-form.
        w.push(1, 2);
        w.push(5, 8);
        w.push(0xA, 4);
        let mut r = BitReader::new();
        r.feed_slice(&w.bytes);
        assert_eq!(read_vm_number(&mut r).unwrap(), 9);
        assert_eq!(read_vm_number(&mut r).unwrap(), 200);
        assert_eq!(read_vm_number(&mut r).unwrap(), 0x1234);
        assert_eq!(read_vm_number(&mut r).unwrap(), 0x0102_0304);
        assert_eq!(read_vm_number(&mut r).unwrap(), 0xFFFF_FF5A);
    }

    /// Build the payload of a declaration introducing a fresh program.
    /// `code` must carry a valid XOR checksum byte already.
    fn new_program_payload(block_start: u32, block_len: u32, code: &[u8]) -> std::vec::Vec<u8> {
        let mut w = BitWriter::new();
        w.push_vm_number(0); // slot field: reset-all + slot 0
        w.push_vm_number(block_start);
        w.push_vm_number(block_len);
        w.push_vm_number(code.len() as u32);
        for &b in code {
            w.push(b as u32, 8);
        }
        w.bytes
    }

    /// Wrap arbitrary bytecode with its XOR checksum byte.
    fn with_checksum(body: &[u8]) -> std::vec::Vec<u8> {
        let mut code = std::vec::Vec::with_capacity(body.len() + 1);
        code.push(body.iter().fold(0u8, |a, &b| a ^ b));
        code.extend_from_slice(body);
        code
    }

    /// The 29-byte standard Delta program as WinRAR emits it, lifted from
    /// `tests/fixtures/rar3/filter_delta_gradient_bmp.bin` (rar 6.24
    /// archive of gradient.bmp). CRC-32 0x0E06077D; byte 0 is the XOR
    /// checksum of the rest.
    const DELTA_PROG: [u8; 29] = [
        0x2F, 0x01, 0x9A, 0x41, 0x80, 0xEC, 0x27, 0x48, 0x2F, 0x09, 0x76, 0x6D, 0xD3, 0xEA, 0x41,
        0x5B, 0x59, 0x44, 0xE8, 0x17, 0x5C, 0xE1, 0x6C, 0x91, 0x4C, 0x4E, 0x3F, 0x77, 0x00,
    ];

    fn incomplete_filter(start: u64) -> PendingFilter {
        PendingFilter {
            start,
            length: 100,
            program: StdProgram::Delta,
            channels: 1,
        }
    }

    #[test]
    fn delta_program_is_recognized() {
        assert_eq!(recognize_program(&DELTA_PROG), Some(StdProgram::Delta));
    }

    /// A reset declaration (slot field 0) cancels every scheduled filter —
    /// including completed-but-unapplied windows. unrar's InitFilters30
    /// discards its whole filter stack (execution happens at output-flush
    /// time, which lags decoding), so those windows stay raw bytes; a
    /// canceled filter must never rewrite output.
    #[test]
    fn reset_cancels_all_pending_without_applying() {
        let mut ctx = test_ctx();
        ctx.out = vec![1, 0, 0, 0, 9, 9, 9, 9];
        ctx.programs.push(ProgramSlot {
            program: StdProgram::Delta,
            last_block_length: 4,
        });
        // A completed-but-unapplied window plus an incomplete one.
        ctx.pending_filters.push_back(PendingFilter {
            start: 0,
            length: 4,
            program: StdProgram::Delta,
            channels: 1,
        });
        ctx.pending_filters.push_back(incomplete_filter(4));

        // Payload: slot reset, block_start 0, explicit length 4, r0 = 1
        // channel, then the (new, post-reset) Delta program bytecode.
        let mut w = BitWriter::new();
        w.push_vm_number(0);
        w.push_vm_number(0);
        w.push_vm_number(4);
        w.push(0x01, 7); // register mask: r0 only
        w.push_vm_number(1);
        w.push_vm_number(DELTA_PROG.len() as u32);
        for &b in &DELTA_PROG {
            w.push(b as u32, 8);
        }
        let mut db = BitReader::new();
        db.feed_slice(&w.bytes);
        parse_declaration_payload(&mut ctx, 0xB0, &mut db).unwrap();

        // Nothing ran: both prior filters were canceled outright.
        assert_eq!(ctx.out, vec![1, 0, 0, 0, 9, 9, 9, 9]);
        // Only the fresh declaration (window at out position 8) is
        // scheduled against the fresh slot table.
        assert_eq!(ctx.pending_filters.len(), 1);
        assert_eq!(ctx.pending_filters[0].start, 8);
        assert_eq!(ctx.programs.len(), 1);
    }

    /// The pending queue is capped (unrar's MAX_UNPACK_FILTERS): once no
    /// completed window can be drained, further declarations are corrupt.
    #[test]
    fn pending_filter_cap_is_enforced() {
        let mut ctx = test_ctx();
        ctx.programs.push(ProgramSlot {
            program: StdProgram::Delta,
            last_block_length: 5,
        });
        for _ in 0..MAX_PENDING_FILTERS {
            ctx.pending_filters.push_back(incomplete_filter(1_000_000));
        }
        // Reuse-slot declaration: block_start only, remembered length.
        let mut w = BitWriter::new();
        w.push_vm_number(0);
        let mut db = BitReader::new();
        db.feed_slice(&w.bytes);
        assert_eq!(
            parse_declaration_payload(&mut ctx, 0x00, &mut db),
            Err(Error::Corrupt)
        );
    }

    /// A declaration without an explicit length (flags bit 5 clear) reuses
    /// the slot's remembered length from the previous declaration.
    #[test]
    fn slot_reuse_inherits_remembered_length() {
        let mut ctx = test_ctx();
        // First declaration: fresh Delta program, explicit length 4.
        let mut w = BitWriter::new();
        w.push_vm_number(0);
        w.push_vm_number(0);
        w.push_vm_number(4);
        w.push(0x01, 7);
        w.push_vm_number(1);
        w.push_vm_number(DELTA_PROG.len() as u32);
        for &b in &DELTA_PROG {
            w.push(b as u32, 8);
        }
        let mut db = BitReader::new();
        db.feed_slice(&w.bytes);
        parse_declaration_payload(&mut ctx, 0xB0, &mut db).unwrap();

        // Second declaration: no slot field, no explicit length — inherits
        // slot 0's remembered length; window 16 bytes further out.
        let mut w = BitWriter::new();
        w.push_vm_number(16);
        let mut db = BitReader::new();
        db.feed_slice(&w.bytes);
        parse_declaration_payload(&mut ctx, 0x00, &mut db).unwrap();

        assert_eq!(ctx.pending_filters.len(), 2);
        assert_eq!(ctx.pending_filters[1].start, 16);
        assert_eq!(ctx.pending_filters[1].length, 4);
    }

    /// Only a *prefix* of completed windows may flush: a completed filter
    /// queued behind an incomplete one must wait so that overlapping
    /// windows always apply in declaration order.
    #[test]
    fn flush_is_prefix_ordered() {
        let mut ctx = test_ctx();
        ctx.out = vec![7; 8];
        ctx.pending_filters.push_back(incomplete_filter(4));
        ctx.pending_filters.push_back(PendingFilter {
            start: 0,
            length: 4,
            program: StdProgram::Delta,
            channels: 1,
        });
        ctx.flush_completed_filters().unwrap();
        assert_eq!(ctx.pending_filters.len(), 2, "nothing may flush");
        assert_eq!(ctx.out, vec![7; 8], "output must be untouched");
    }

    #[test]
    fn unknown_program_is_unsupported() {
        // Valid declaration framing around bytecode we don't recognize
        // (flags: slot present + explicit length = 0xA0).
        let code = with_checksum(&[0x12, 0x34, 0x56, 0x78]);
        let payload = new_program_payload(0, 64, &code);
        let mut ctx = test_ctx();
        let mut db = BitReader::new();
        db.feed_slice(&payload);
        assert_eq!(
            parse_declaration_payload(&mut ctx, 0xA0, &mut db),
            Err(Error::Unsupported)
        );
    }

    #[test]
    fn bad_bytecode_checksum_is_corrupt() {
        let mut code = with_checksum(&[0x12, 0x34]);
        code[0] ^= 0xFF; // break the checksum
        let payload = new_program_payload(0, 64, &code);
        let mut ctx = test_ctx();
        let mut db = BitReader::new();
        db.feed_slice(&payload);
        assert_eq!(
            parse_declaration_payload(&mut ctx, 0xA0, &mut db),
            Err(Error::Corrupt)
        );
    }

    #[test]
    fn slot_skipping_ahead_is_corrupt() {
        // Slot field 3 => slot index 2 with no programs declared.
        let mut w = BitWriter::new();
        w.push_vm_number(3);
        let mut ctx = test_ctx();
        let mut db = BitReader::new();
        db.feed_slice(&w.bytes);
        assert_eq!(
            parse_declaration_payload(&mut ctx, 0x80, &mut db),
            Err(Error::Corrupt)
        );
    }

    #[test]
    fn truncated_main_stream_mid_declaration_is_unexpected_end() {
        // flags byte 0x86 declares (6&7)+1 = 7 → an extra 8-bit length
        // field must follow, but the stream ends first.
        let mut ctx = test_ctx();
        ctx.bits.feed_slice(&[0x86]);
        assert!(matches!(
            read_filter_declaration(&mut ctx),
            Err(Error::UnexpectedEnd)
        ));
    }

    #[test]
    fn payload_bits_running_out_is_corrupt() {
        // flags 0xA0, decl_len 1, payload [0xFF]: the slot field's 2-bit
        // tag reads 0b11 → a 32-bit number that the 1-byte payload can't
        // hold. Inside the payload's own bit domain that's a malformed
        // declaration, so the wrapper maps it to Corrupt.
        let mut ctx = test_ctx();
        ctx.bits.feed_slice(&[0xA0, 0xFF]);
        assert_eq!(read_filter_declaration(&mut ctx), Err(Error::Corrupt));
    }

    #[test]
    fn unpack_size_zero_is_immediate_done() {
        let mut dec = Decoder::with_unpack_size(0);
        let mut out = [0u8; 8];
        let (p, status) = dec.finish(&mut out).unwrap();
        assert_eq!(p.written, 0);
        assert!(matches!(status, crate::Status::StreamEnd));
    }

    /// A window starting a whole dictionary ahead (or more) is refused at
    /// the declaration; one byte less is scheduled.
    #[test]
    fn filter_start_a_dictionary_ahead_is_corrupt() {
        for (offset, ok) in [
            (DICT_DEFAULT_SIZE as u32 - 1, true),
            (DICT_DEFAULT_SIZE as u32, false),
            (u32::MAX, false),
        ] {
            let mut ctx = test_ctx();
            ctx.programs.push(ProgramSlot {
                program: StdProgram::Delta,
                last_block_length: 8,
            });
            let mut w = BitWriter::new();
            w.push_vm_number(offset);
            let mut db = BitReader::new();
            db.feed_slice(&w.bytes);
            let got = parse_declaration_payload(&mut ctx, 0x00, &mut db);
            if ok {
                got.unwrap();
                assert_eq!(ctx.pending_filters[0].start, offset as u64);
            } else {
                assert_eq!(got, Err(Error::Corrupt));
                assert!(ctx.pending_filters.is_empty());
            }
        }
        // The +258 flag counts towards the offset.
        let mut ctx = test_ctx();
        ctx.programs.push(ProgramSlot {
            program: StdProgram::Delta,
            last_block_length: 8,
        });
        let mut w = BitWriter::new();
        w.push_vm_number(DICT_DEFAULT_SIZE as u32 - 258);
        let mut db = BitReader::new();
        db.feed_slice(&w.bytes);
        assert_eq!(
            parse_declaration_payload(&mut ctx, 0x40, &mut db),
            Err(Error::Corrupt)
        );
    }

    /// Filter work is budgeted against the output produced: the window can
    /// be filtered `FILTER_WORK_FACTOR` times over, and the next pass is
    /// refused before it runs.
    #[test]
    fn filter_work_is_bounded_by_output() {
        let mut ctx = test_ctx();
        ctx.out = vec![1; 100];
        let stacked = PendingFilter {
            start: 0,
            length: 100,
            program: StdProgram::Delta,
            channels: 1,
        };
        for _ in 0..FILTER_WORK_FACTOR {
            ctx.pending_filters.push_back(stacked);
        }
        ctx.flush_completed_filters().unwrap();
        assert!(ctx.pending_filters.is_empty());
        let before = ctx.out.clone();
        ctx.pending_filters.push_back(stacked);
        assert_eq!(ctx.flush_completed_filters(), Err(Error::Corrupt));
        assert_eq!(ctx.out, before, "the refused pass must not run");
    }

    /// A release pass makes final only the bytes in front of the earliest
    /// pending window — even when that window belongs to a filter queued
    /// behind an incomplete one — and draining plus compaction keep the
    /// member offsets of what is left.
    #[test]
    fn release_stops_at_earliest_pending_window() {
        let mut ctx = test_ctx();
        ctx.out = (0..200u8).collect();
        // Front of the queue: incomplete, starting at 150. Behind it: a
        // complete window at 60..70 that must wait its turn.
        ctx.pending_filters.push_back(incomplete_filter(150));
        ctx.pending_filters.push_back(PendingFilter {
            start: 60,
            length: 10,
            program: StdProgram::Delta,
            channels: 1,
        });
        ctx.release(false).unwrap();
        assert_eq!(ctx.pending_filters.len(), 2);
        assert_eq!((ctx.final_len, ctx.ready_len), (60, 60));

        let mut buf = [0u8; 40];
        assert_eq!(ctx.drain_into(&mut buf), 40);
        assert_eq!(buf[39], 39);
        ctx.compact();
        assert_eq!((ctx.out_base, ctx.out.len(), ctx.ready_len), (40, 160, 20));
        assert_eq!(ctx.produced(), 200);

        // The front window completes: both filters run, in order, over the
        // right bytes of the compacted buffer, and everything is released.
        ctx.out.extend(core::iter::repeat_n(0u8, 50));
        let mut want = ctx.out.clone();
        crate::rar_filters::delta_decode(1, &mut want[110..210]);
        crate::rar_filters::delta_decode(1, &mut want[20..30]);
        ctx.release(false).unwrap();
        assert!(ctx.pending_filters.is_empty());
        assert_eq!(ctx.out, want);
        assert_eq!(ctx.ready_len, 210);

        // At the end of the member an unfinished window is an error.
        ctx.pending_filters.push_back(incomplete_filter(300));
        assert_eq!(ctx.release(true), Err(Error::Corrupt));
    }

    /// The standalone E8 pass keeps back the bytes that may still turn out
    /// to be part of a call site until more output (or the member's end)
    /// settles them.
    #[test]
    fn release_holds_back_unsettled_e8_tail() {
        let mut ctx = test_ctx();
        ctx.e8 = Some(false);
        ctx.out = vec![0x90, 0x90, 0xE8, 0x40, 0x00];
        ctx.release(false).unwrap();
        // Nothing from four bytes before the end on is settled yet: the
        // opcode at index 2 has only two bytes after it so far.
        assert_eq!((ctx.final_len, ctx.ready_len), (5, 1));
        ctx.out.extend_from_slice(&[0x00, 0x00, 0x90]);
        ctx.release(true).unwrap();
        assert_eq!(ctx.ready_len, 8);
        let mut want = [0x90, 0x90, 0xE8, 0x40, 0x00, 0x00, 0x00, 0x90];
        apply_e8_filter(&mut want, 0, false);
        assert_eq!(ctx.out, want);
    }

    // ─── Pausing inside PPMd blocks ──────────────────────────────────────

    const PPMD_NOTES: &[u8] = include_bytes!("../../tests/fixtures/rar3/ppmd_notes.bin");
    const PPMD_PROSE: &[u8] = include_bytes!("../../tests/fixtures/rar3/solid_ppmd_prose.bin");

    /// What [`decode_group_pausing`] saw.
    struct Paused {
        /// Each member's delivered bytes.
        members: Vec<Vec<u8>>,
        err: Option<Error>,
        /// `pump` calls that returned with a PPMd block suspended.
        ppmd_pauses: usize,
        /// `pump` calls that returned for more input.
        input_stops: usize,
        /// ... of which in the middle of a PPMd escape sequence.
        mid_sequence_stops: usize,
    }

    /// Decode a solid group through the context, bringing the next release
    /// pass — and with it the next pause — forward to `every` bytes after
    /// each resumption. The real fixtures are far smaller than the
    /// dictionary and would otherwise never pause.
    fn decode_group_pausing(group: &[(&[u8], u64)], every: u64) -> Paused {
        decode_group_stopping(group, every, None)
    }

    /// Like [`decode_group_pausing`], and with `budget` set every
    /// `run_ppmd` call also stops for input after that many model symbols
    /// — in the middle of escape sequences too.
    fn decode_group_stopping(group: &[(&[u8], u64)], every: u64, budget: Option<u32>) -> Paused {
        let mut ctx = RunCtx::new();
        ctx.ppmd_symbol_budget = budget;
        let mut seen = Paused {
            members: Vec::new(),
            err: None,
            ppmd_pauses: 0,
            input_stops: 0,
            mid_sequence_stops: 0,
        };
        let mut buf = [0u8; 61];
        for &(payload, unpack_size) in group {
            ctx.begin_member(unpack_size, u64::MAX, None);
            ctx.feed(payload);
            ctx.input_done = true;
            let mut out = Vec::new();
            loop {
                if !ctx.has_ready() && !ctx.member_finished() {
                    ctx.next_release_at = ctx
                        .next_release_at
                        .min(ctx.produced().saturating_add(every));
                    let short = match ctx.pump(true) {
                        Ok(short) => short,
                        Err(e) => {
                            seen.members.push(out);
                            seen.err = Some(e);
                            return seen;
                        }
                    };
                    assert!(!short || budget.is_some(), "all input was fed");
                    if short {
                        seen.input_stops += 1;
                        if ctx.ppmd.as_ref().is_some_and(|pb| !pb.seq.is_empty()) {
                            seen.mid_sequence_stops += 1;
                        }
                    } else if ctx.ppmd_coder.is_some() {
                        assert!(matches!(ctx.phase, Phase::Symbols));
                        assert!(matches!(ctx.block, BlockKind::Ppm));
                        seen.ppmd_pauses += 1;
                    }
                }
                let n = ctx.drain_into(&mut buf);
                out.extend_from_slice(&buf[..n]);
                if !ctx.has_ready() && ctx.member_finished() {
                    break;
                }
            }
            assert!(ctx.ppmd_coder.is_none(), "a coder outlived its member");
            ctx.end_member();
            seen.members.push(out);
        }
        seen
    }

    /// A PPMd block suspended and resumed at every symbol of the escape
    /// layer — between literals, around the match escapes rar codes
    /// notes.txt with, and in a block that continues the previous member's
    /// model — decodes exactly what an uninterrupted run does. (`tests/rar3.rs`
    /// checks the uninterrupted run against the archives' CRCs.)
    #[test]
    fn ppmd_block_resumes_at_every_symbol() {
        let group: &[(&[u8], u64)] = &[(PPMD_NOTES, 20001), (PPMD_PROSE, 236737)];
        let straight = decode_group_pausing(group, u64::MAX);
        assert_eq!(straight.err, None);
        assert_eq!(straight.ppmd_pauses, 0);
        assert_eq!(straight.members[0].len(), 20001);
        assert_eq!(straight.members[1].len(), 236737);
        for every in [1, 7, 4099] {
            let paused = decode_group_pausing(group, every);
            assert_eq!(paused.err, None, "every {every}");
            assert!(
                paused.members == straight.members,
                "output differs when pausing every {every} bytes"
            );
            // Pauses come at symbol boundaries, so a match can overshoot
            // `every`; they are still at least this frequent.
            let total = 20001 + 236737;
            assert!(
                paused.ppmd_pauses as u64 >= total / (every + 300),
                "every {every}: only {} pauses",
                paused.ppmd_pauses
            );
        }
    }

    /// A PPMd block that runs out of buffered input after every symbol or
    /// two — between literals and inside escape sequences alike — picks up
    /// where it stopped: the output is that of an uninterrupted run.
    #[test]
    fn ppmd_block_resumes_after_running_out_of_input() {
        let group: &[(&[u8], u64)] = &[(PPMD_NOTES, 20001), (PPMD_PROSE, 236737)];
        let straight = decode_group_pausing(group, u64::MAX);
        assert_eq!(straight.err, None);
        for (budget, every) in [(1, u64::MAX), (2, u64::MAX), (3, 4099), (5, 1)] {
            let stopped = decode_group_stopping(group, every, Some(budget));
            assert_eq!(stopped.err, None, "budget {budget}");
            assert!(
                stopped.members == straight.members,
                "output differs when stopping every {budget} symbols"
            );
            // With a release pass after every byte as well, few calls live
            // long enough to use their budget up; a six-symbol match
            // escape still does.
            let floor = if every == u64::MAX { 1000 } else { 1 };
            assert!(stopped.input_stops >= floor, "budget {budget}");
            assert!(
                stopped.mid_sequence_stops > 0,
                "budget {budget}: never stopped inside an escape sequence"
            );
        }
    }

    /// A filter declaration carried in a PPMd block is collected symbol by
    /// symbol, and the input can run out after any of them. However the
    /// symbols are doled out — one per attempt, a few, or all at once — the
    /// same declaration comes out, for each of the three length encodings,
    /// and it schedules the same filter.
    #[test]
    fn ppmd_filter_declaration_resumes_at_every_symbol() {
        // Slot reset, window at +0 of 4 bytes, r0 = 1 channel, the Delta
        // program — as in `reset_cancels_all_pending_without_applying`.
        let mut w = BitWriter::new();
        w.push_vm_number(0);
        w.push_vm_number(0);
        w.push_vm_number(4);
        w.push(0x01, 7);
        w.push_vm_number(1);
        w.push_vm_number(DELTA_PROG.len() as u32);
        for &b in &DELTA_PROG {
            w.push(b as u32, 8);
        }
        let flags = 0xB0u8;
        // The same payload under each length encoding: 3 bits (a 5-byte
        // stand-in: the real payload is longer than 6), one byte, two bytes.
        let short = [0x11u8, 0x22, 0x33, 0x44, 0x55];
        let cases: [(std::vec::Vec<u8>, &[u8], usize); 3] = [
            (vec![flags | 4], &short, 3),
            (vec![flags | 6, (w.bytes.len() - 7) as u8], &w.bytes, 4),
            (
                vec![flags | 7, (w.bytes.len() >> 8) as u8, w.bytes.len() as u8],
                &w.bytes,
                5,
            ),
        ];
        for (header, payload, want_head) in cases {
            let mut symbols = vec![0xC8u8, 3]; // escape byte, code 3
            symbols.extend_from_slice(&header);
            symbols.extend_from_slice(payload);
            for step in [1usize, 2, 7, usize::MAX] {
                // The escape byte and the code are in `seq` by the time the
                // declaration reader runs.
                let mut seq = symbols[..2].to_vec();
                let mut attempts = 0;
                let head = loop {
                    attempts += 1;
                    // Each attempt may decode `step` symbols before the
                    // input runs short.
                    let mut budget = step;
                    let got = collect_declaration_ppmd(&mut seq, |seq, n| {
                        while seq.len() < n {
                            if budget == 0 {
                                return Ok(false);
                            }
                            budget -= 1;
                            seq.push(symbols[seq.len()]);
                        }
                        Ok(true)
                    })
                    .unwrap();
                    if let Some(head) = got {
                        break head;
                    }
                    assert!(attempts <= symbols.len(), "no progress");
                };
                assert_eq!(head, want_head, "step {step}");
                assert_eq!(seq, symbols, "step {step}");
                assert_eq!(&seq[head..], payload, "step {step}");
                if step == 1 {
                    assert_eq!(attempts, symbols.len() - 2);
                }
                if payload.len() == w.bytes.len() {
                    let mut ctx = test_ctx();
                    ctx.out = vec![0; 2];
                    let mut db = BitReader::new();
                    db.feed_slice(&seq[head..]);
                    parse_declaration_payload(&mut ctx, seq[2] as u32, &mut db).unwrap();
                    assert_eq!(ctx.pending_filters.len(), 1);
                    let f = ctx.pending_filters[0];
                    assert_eq!((f.start, f.length, f.channels), (2, 4, 1));
                    assert_eq!(f.program, StdProgram::Delta);
                }
            }
        }

        // A two-byte length of zero is malformed, whenever it is noticed.
        let symbols = [0xC8u8, 3, flags | 7, 0, 0];
        let mut seq = symbols[..2].to_vec();
        let err = collect_declaration_ppmd(&mut seq, |seq, n| {
            while seq.len() < n {
                seq.push(symbols[seq.len()]);
            }
            Ok(true)
        });
        assert_eq!(err, Err(Error::Corrupt));
    }

    /// Damaged and truncated PPMd members (a flipped bit in the first, or
    /// in the cut-short second) fail the same way whether or not the block
    /// is suspended along the way, and nothing panics.
    #[test]
    fn damaged_ppmd_block_resumes_consistently() {
        let mut seed = 0x2545_F491u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for round in 0..8 {
            let mut notes = PPMD_NOTES.to_vec();
            let mut prose = PPMD_PROSE[..2048].to_vec();
            if round % 2 == 0 {
                let at = next() as usize % notes.len();
                notes[at] ^= 1 << (next() % 8);
            } else {
                let at = next() as usize % prose.len();
                prose[at] ^= 1 << (next() % 8);
            }
            let group: &[(&[u8], u64)] = &[(&notes, 20001), (&prose, 236737)];
            let straight = decode_group_pausing(group, u64::MAX);
            for every in [1, 300] {
                let paused = decode_group_pausing(group, every);
                // Both runs decode the same symbols (no filters are in
                // play), so they stop at the same one; the paused run has
                // merely delivered more of the output by then.
                assert_eq!(paused.err, straight.err, "round {round} every {every}");
                assert_eq!(paused.members.len(), straight.members.len());
                for (p, s) in paused.members.iter().zip(&straight.members) {
                    assert!(p.len() >= s.len() && p[..s.len()] == s[..]);
                }
            }
        }
    }

    #[test]
    fn promote_offset_rotates_correctly() {
        // Construct a context-shaped struct just to test the helper.
        let mut ctx = test_ctx();
        ctx.old_offsets = [10, 20, 30, 40];
        // Promote slot 2 (value 30) — result should be [30, 10, 20, 40].
        promote_offset(&mut ctx, 2, 30);
        assert_eq!(ctx.old_offsets, [30, 10, 20, 40]);
    }
}
