//! Streaming LZX decoder.
//!
//! Implements [MS-PATCH] §2 (LZX DELTA Compression and Decompression),
//! restricted to the CAB profile: window sizes 15..=21, no DELTA-specific
//! extensions. All three block types — verbatim (1), aligned-offset (2),
//! and uncompressed (3) — are accepted.
//!
//! ## Stream framing
//!
//! Standard LZX is framed externally (CAB CFFOLDER, WIM resource header,
//! etc.). Since this crate is a stand-alone codec it adds the *minimal*
//! header documented in [`super`]:
//!
//! ```text
//! byte 0      : window_bits        (15..=21)
//! bytes 1..=4 : little-endian u32 of total uncompressed length
//! bytes 5..   : the LZX bitstream proper
//! ```
//!
//! When the uncompressed length is reached the decoder transitions to
//! `Done`; any trailing bits are tolerated.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{RawDecoder, RawProgress};

use super::bitreader::BitReader;
use super::fast;
use super::huffman::LzxHuffman;
use super::tables::{
    ALIGNED_NUM_ELEMENTS, BLOCKTYPE_ALIGNED, BLOCKTYPE_UNCOMPRESSED, BLOCKTYPE_VERBATIM,
    EXTRA_BITS, FRAME_SIZE, MAIN_TREE_MAX, MAX_MATCH, MAX_WINDOW_BITS, MIN_MATCH, MIN_WINDOW_BITS,
    NUM_CHARS, NUM_PRIMARY_LENGTHS, NUM_SECONDARY_LENGTHS, POSITION_BASE, PRETREE_NUM_ELEMENTS,
    main_tree_size,
};

// Maximum *encoded* block size (the 24-bit BLOCK_SIZE field). We use u32 for
// the remainder counter so any value fits.
const _: () = assert!(MAIN_TREE_MAX <= 656);

/// Streaming LZX decoder. See module docs for framing.
pub struct Decoder {
    state: DecState,
    poisoned: bool,
}

enum DecState {
    /// Awaiting the 1-byte window_bits + 4-byte LE uncompressed-length header.
    Header { buf: [u8; 5], have: u8 },
    /// Header parsed; running the LZX state machine.
    Running(Box<RunCtx>),
    /// Reached the declared uncompressed length; absorbing.
    Done,
}

struct RunCtx {
    bit_reader: BitReader,
    window_bits: u8,
    window: Vec<u8>,
    window_pos: usize,
    /// How many output bytes have actually been emitted so far.
    output_so_far: u64,
    /// Total uncompressed length declared in the header.
    output_total: u64,
    /// LZX header_read flag — false until the leading "intel translation"
    /// preamble bit (plus possible 32-bit filesize) has been consumed.
    header_read: bool,
    /// True iff the intel-translation post-filter is active for this stream.
    intel_started: bool,
    /// True once the 32-bit intel filesize field has been read. Tracked
    /// separately from the value so a legitimate filesize of 0xFFFFFFFF is
    /// not mistaken for an "unread" sentinel and re-read forever.
    intel_filesize_read: bool,
    intel_filesize: u32,
    /// Current LRU repeat offsets.
    r0: u32,
    r1: u32,
    r2: u32,

    /// Per-block state.
    block: BlockState,

    /// Last-decoded MAIN_TREE / LENGTH_TREE / ALIGNED_TREE — survive across
    /// blocks (verbatim/aligned blocks may reuse the previous tree by
    /// emitting code lengths of zero for symbols they don't redefine).
    main_lens: Vec<u8>, // size = main_tree_size(window_bits)
    length_lens: [u8; NUM_SECONDARY_LENGTHS],
    aligned_lens: [u8; ALIGNED_NUM_ELEMENTS],

    main_tree: Option<Box<LzxHuffman<MAIN_TREE_MAX>>>,
    length_tree: Option<Box<LzxHuffman<NUM_SECONDARY_LENGTHS>>>,
    aligned_tree: Option<Box<LzxHuffman<ALIGNED_NUM_ELEMENTS>>>,

    /// Bytes still owed from the current frame before the E8 filter is
    /// applied. We buffer per-frame because the E8 transform is defined to
    /// happen across whole 32 KiB frames.
    frame_buf: fast::OutBuf,
    /// Number of bytes from `frame_buf` already emitted to the caller.
    frame_emitted: usize,
    /// The frame in `frame_buf` is complete (32 KiB, or the stream's final
    /// partial frame) and has been through the E8 filter, so it may be
    /// drained. A partial frame is held back: E8 translation needs the
    /// whole frame, and `output_so_far` must stay a multiple of the frame
    /// size so it locates the frame for the filter.
    frame_ready: bool,
    /// `finish` has appended one zero word past the end of the input. A
    /// Huffman decode looks ahead by the tree's longest code, which can run
    /// past the last real bit; libmspack pads the input the same way. The
    /// pad may only be looked at: consuming any of it is `UnexpectedEnd`.
    eof_padded: bool,
}

enum BlockState {
    /// Need to read a new block header.
    AwaitBlockHeader,
    /// Block in progress.
    Verbatim {
        remaining: u32,
        ph: HuffPhase,
    },
    Aligned {
        remaining: u32,
        ph: HuffPhase,
    },
    /// Uncompressed block: align to word, read R0/R1/R2, then read raw bytes.
    UncompressedAlign {
        remaining: u32,
    },
    UncompressedRRR {
        remaining: u32,
        rrr_buf: [u8; 12],
        rrr_have: u8,
    },
    UncompressedData {
        remaining: u32,
        /// High byte of the last word read, not yet emitted because the
        /// frame filled after its low byte (frame boundaries may fall at an
        /// odd byte inside an uncompressed block).
        carry: Option<u8>,
    },
}

/// Sub-state for verbatim / aligned-offset blocks while reading the headers
/// and individual match elements.
enum HuffPhase {
    /// Need to (re)build the block's Huffman trees from code-length data.
    BuildingTrees(Box<TreeBuild>),
    /// Trees ready — about to decode the next main-tree symbol.
    NextMain,
    /// Decoded a length-header == 7; need a length_tree symbol next.
    LengthFooter { pos_slot: u16 },
    /// Have length + position slot; need to read verbatim extra bits.
    VerbatimExtra { length: u16, pos_slot: u16 },
    /// Aligned block, slot with extra >= 3: need (extra-3) verbatim bits.
    AlignedHighBits {
        length: u16,
        pos_slot: u16,
        extra: u8,
    },
    /// Aligned block: need the 3-bit aligned-tree footer.
    AlignedFooter { length: u16, high_offset: u32 },
    /// Have a finished match — copy it into the window/frame.
    EmittingMatch { length: u16, distance: u32 },
    /// Pending literal that the caller hasn't drained yet.
    #[allow(dead_code)]
    PendingLiteral { byte: u8 },
}

/// While building MAIN_TREE / LENGTH_TREE / ALIGNED_TREE for a block we walk
/// through several sub-phases. This struct is heap-boxed to keep enum
/// variants small.
struct TreeBuild {
    #[allow(dead_code)]
    btype: u8,
    sub: TreeSub,
    /// For aligned blocks: the 8 ALIGNED_TREE lengths (3 bits each).
    aligned: [u8; ALIGNED_NUM_ELEMENTS],
    aligned_idx: u8,
    /// Pre-tree state for the current main/length pass.
    pretree_lens: [u8; PRETREE_NUM_ELEMENTS],
    pretree_idx: u8,
    pretree: Option<LzxHuffman<PRETREE_NUM_ELEMENTS>>,
    /// Cursor into the lens array currently being decoded.
    cursor: u16,
    /// End cursor (exclusive) for the current pass.
    end: u16,
    /// When a pretree symbol has multi-bit extra and we're waiting for them.
    pending: PendingPretree,
}

#[derive(Default, Clone, Copy)]
enum PendingPretree {
    #[default]
    None,
    /// Symbol 17 — need 4 extra bits, run of zeros = value+4.
    SeventeenExtra,
    /// Symbol 18 — need 5 extra bits, run of zeros = value+20.
    EighteenExtra,
    /// Symbol 19 — need 1 extra bit (run = value+4), then a second pretree
    /// symbol z; every `lens[x]` of the run becomes `(prev_len - z) mod 17`
    /// with `prev_len` taken at the run's first position.
    NineteenExtra,
    /// Symbol 19, run length known, need a second pretree symbol.
    NineteenSecond { run: u8 },
}

#[derive(Clone, Copy)]
enum TreeSub {
    /// Aligned block only — read 8×3 bits for ALIGNED_TREE.
    AlignedTreeLens,
    /// Main tree pass 1: pretree for symbols 0..256.
    MainPretree1Lens,
    /// Main tree pass 1: decode pretree symbols into main_lens[0..256].
    MainPretree1Data,
    /// Main tree pass 2: pretree for symbols 256..main_tree_size.
    MainPretree2Lens,
    /// Main tree pass 2: decode pretree symbols into main_lens[256..].
    MainPretree2Data,
    /// Length tree: pretree for symbols 0..NUM_SECONDARY_LENGTHS.
    LengthPretreeLens,
    /// Length tree: decode pretree symbols into length_lens[..].
    LengthPretreeData,
    /// All trees built; transition out.
    Done,
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            state: DecState::Header {
                buf: [0; 5],
                have: 0,
            },
            poisoned: false,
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
        let mut consumed = 0usize;
        let mut written = 0usize;

        loop {
            let progress_before = (consumed, written);
            match &mut self.state {
                DecState::Header { buf, have } => {
                    while (*have as usize) < buf.len() && consumed < input.len() {
                        buf[*have as usize] = input[consumed];
                        consumed += 1;
                        *have += 1;
                    }
                    if (*have as usize) < buf.len() {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let window_bits = buf[0];
                    if !(MIN_WINDOW_BITS..=MAX_WINDOW_BITS).contains(&window_bits) {
                        return Err(self.poison(Error::Unsupported));
                    }
                    let total = u32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]]) as u64;
                    let main_size = main_tree_size(window_bits);
                    // No match may reach before the start of the stream, so
                    // a stream shorter than the window only ever needs
                    // `total` bytes of it: the window wraps only once
                    // decoding has run past the declared total, into bytes
                    // that are dropped. Small streams in large windows
                    // then neither allocate nor zero the whole window.
                    let window_len = (1usize << window_bits)
                        .min(usize::try_from(total).unwrap_or(usize::MAX))
                        .max(1);
                    let ctx = RunCtx {
                        bit_reader: BitReader::new(),
                        window_bits,
                        window: vec![0u8; window_len],
                        window_pos: 0,
                        output_so_far: 0,
                        output_total: total,
                        header_read: false,
                        intel_started: false,
                        intel_filesize_read: false,
                        intel_filesize: 0,
                        r0: 1,
                        r1: 1,
                        r2: 1,
                        block: BlockState::AwaitBlockHeader,
                        main_lens: vec![0u8; main_size],
                        length_lens: [0u8; NUM_SECONDARY_LENGTHS],
                        aligned_lens: [0u8; ALIGNED_NUM_ELEMENTS],
                        main_tree: None,
                        length_tree: None,
                        aligned_tree: None,
                        frame_buf: fast::OutBuf::new(FRAME_SIZE.min(window_len)),
                        frame_emitted: 0,
                        frame_ready: false,
                        eof_padded: false,
                    };
                    // Trivially-empty streams (total == 0) skip straight to Done
                    // without parsing a single block.
                    if ctx.output_total == 0 {
                        self.state = DecState::Done;
                    } else {
                        self.state = DecState::Running(Box::new(ctx));
                    }
                }

                DecState::Running(ctx) => {
                    // First, drain the existing frame buffer into the caller's
                    // output. This must happen before we attempt to refill the
                    // bit reader and decode more, because the decoder is
                    // permitted to stall while output is full.
                    if drain_frame(ctx, output, &mut written) {
                        // Frame fully drained — fall through to keep going.
                    }
                    if written == output.len() && ctx.frame_emitted < ctx.frame_buf.len() {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    if ctx.output_so_far == ctx.output_total {
                        self.state = DecState::Done;
                        continue;
                    }

                    // Run the state machine; it refills the bit reader from
                    // `input` as it goes.
                    let res = step(ctx, input, &mut consumed);
                    match res {
                        Ok(_) => {}
                        Err(e) => return Err(self.poison(e)),
                    }
                    // Drain any newly-finished frame bytes into output.
                    drain_frame(ctx, output, &mut written);

                    if ctx.output_so_far >= ctx.output_total
                        && ctx.frame_emitted == ctx.frame_buf.len()
                    {
                        self.state = DecState::Done;
                        continue;
                    }
                }

                DecState::Done => {
                    // Terminal: report completion so the bridge yields
                    // StreamEnd. Reporting `false` left a stream with
                    // trailing bytes returning OutputFull with nothing
                    // consumed and nothing written, spinning the caller.
                    return Ok(RawProgress {
                        consumed,
                        written,
                        done: true,
                    });
                }
            }

            // Termination: no progress in this iteration, and not because we
            // were blocked waiting on more output — break and let the caller
            // supply more input.
            if (consumed, written) == progress_before {
                break;
            }
        }

        Ok(RawProgress {
            consumed,
            written,
            done: false,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        let mut written = 0usize;
        if let DecState::Running(ctx) = &mut self.state {
            match finish_running(ctx, output, &mut written) {
                Ok(true) => self.state = DecState::Done,
                Ok(false) => {}
                Err(e) => return Err(self.poison(e)),
            }
        }
        match &self.state {
            DecState::Done => Ok(RawProgress {
                consumed: 0,
                written,
                done: true,
            }),
            DecState::Header { have, .. } => {
                if *have == 0 {
                    // Empty stream — treat as Done.
                    self.state = DecState::Done;
                    Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: true,
                    })
                } else {
                    Err(self.poison(Error::UnexpectedEnd))
                }
            }
            // Bytes are still owed and `output` is full (or empty). That is
            // not an error: the caller comes back with more room.
            DecState::Running(_) => Ok(RawProgress {
                consumed: 0,
                written,
                done: false,
            }),
        }
    }

    fn raw_reset(&mut self) {
        self.state = DecState::Header {
            buf: [0; 5],
            have: 0,
        };
        self.poisoned = false;
    }
}

/// Run a stream to its end once the input is exhausted. `Ok(true)`: the
/// declared total has been delivered. `Ok(false)`: decoded bytes are waiting
/// for room in `output`. `UnexpectedEnd` only when nothing is pending and
/// the remaining bits cannot produce any more output.
fn finish_running(ctx: &mut RunCtx, output: &mut [u8], written: &mut usize) -> Result<bool, Error> {
    loop {
        drain_frame(ctx, output, written);
        if ctx.output_so_far == ctx.output_total && ctx.frame_emitted == ctx.frame_buf.len() {
            return Ok(true);
        }
        if ctx.frame_ready {
            // `drain_frame` stopped short: `output` is full.
            return Ok(false);
        }
        if !ctx.eof_padded && ctx.bit_reader.can_pad_eof() {
            ctx.bit_reader.pad_eof();
            ctx.eof_padded = true;
        }
        let res = step(ctx, &[], &mut 0);
        // The pad is lookahead only. If any of it was consumed, the stream
        // ended before its data did — whatever those bits then decoded to
        // (output bytes, or some other error) is meaningless.
        if ctx.bit_reader.eof_pad_consumed() {
            return Err(Error::UnexpectedEnd);
        }
        res?;
        // `step` returns with a frame to drain or for want of input. Out of
        // input with the pad in place is the end; without it (the reader
        // was too full to pad) go round again, now that bits were used.
        if !ctx.frame_ready && (ctx.eof_padded || !ctx.bit_reader.can_pad_eof()) {
            return Err(Error::UnexpectedEnd);
        }
    }
}

/// Drain finished frame bytes into the caller's output, never exceeding
/// the declared total uncompressed length. Returns `true` once the frame
/// buffer is fully drained.
fn drain_frame(ctx: &mut RunCtx, output: &mut [u8], written: &mut usize) -> bool {
    if !ctx.frame_ready {
        return ctx.frame_buf.is_empty();
    }
    while ctx.frame_emitted < ctx.frame_buf.len() && *written < output.len() {
        let remaining_total = ctx.output_total.saturating_sub(ctx.output_so_far) as usize;
        if remaining_total == 0 {
            break;
        }
        let n = (ctx.frame_buf.len() - ctx.frame_emitted)
            .min(output.len() - *written)
            .min(remaining_total);
        output[*written..*written + n]
            .copy_from_slice(&ctx.frame_buf[ctx.frame_emitted..ctx.frame_emitted + n]);
        ctx.frame_emitted += n;
        *written += n;
        ctx.output_so_far += n as u64;
    }
    // Even when we don't pass them to the caller, we've still "consumed"
    // them from the bitstream — drop any trailing pad bytes inside the
    // frame buffer once the total cap is reached.
    if ctx.output_so_far >= ctx.output_total {
        ctx.frame_emitted = ctx.frame_buf.len();
    }
    if ctx.frame_emitted == ctx.frame_buf.len() {
        ctx.frame_buf.clear();
        ctx.frame_emitted = 0;
        ctx.frame_ready = false;
        true
    } else {
        ctx.frame_buf.is_empty()
    }
}

/// Push a single byte into both the LZ sliding window and the current frame.
#[inline]
fn emit_window(ctx: &mut RunCtx, b: u8) {
    ctx.window[ctx.window_pos] = b;
    ctx.window_pos += 1;
    if ctx.window_pos == ctx.window.len() {
        ctx.window_pos = 0;
    }
    ctx.frame_buf.push(b);
}

/// Push `data` into both the LZ sliding window and the current frame.
fn emit_slice(ctx: &mut RunCtx, data: &[u8]) {
    let win_size = ctx.window.len();
    let mut rest = data;
    while !rest.is_empty() {
        let n = rest.len().min(win_size - ctx.window_pos);
        ctx.window[ctx.window_pos..ctx.window_pos + n].copy_from_slice(&rest[..n]);
        ctx.window_pos += n;
        if ctx.window_pos == win_size {
            ctx.window_pos = 0;
        }
        rest = &rest[n..];
    }
    ctx.frame_buf.extend_from_slice(data);
}

/// Copy `n` bytes of a match `dist` bytes back (`1 <= dist <= window
/// size`) into the window and the current frame, byte by byte in effect:
/// the source may overlap the bytes being written.
fn copy_match(ctx: &mut RunCtx, dist: usize, n: usize) {
    let win_size = ctx.window.len();
    let mut left = n;
    while left > 0 {
        let pos = ctx.window_pos;
        let src = if pos >= dist {
            pos - dist
        } else {
            pos + win_size - dist
        };
        let span = left.min(win_size - pos).min(win_size - src);
        if span <= 32 {
            // Short: a plain forward byte copy (the overlapping-copy
            // semantics as it stands) beats two library calls, and hands
            // each byte to the frame as it goes rather than reading the
            // fresh stores back.
            for i in 0..span {
                let b = ctx.window[src + i];
                ctx.window[pos + i] = b;
                ctx.frame_buf.push(b);
            }
            ctx.window_pos = pos + span;
            if ctx.window_pos == win_size {
                ctx.window_pos = 0;
            }
            left -= span;
            continue;
        } else if src > pos || src + span <= pos {
            // Either the source lies ahead of the destination (a forward
            // copy reads each byte before overwriting it, as memmove
            // does), or the two do not overlap.
            ctx.window.copy_within(src..src + span, pos);
        } else if dist == 1 {
            let b = ctx.window[src];
            ctx.window[pos..pos + span].fill(b);
        } else {
            // `[src, pos + done)` repeats with period `dist`: copy forward
            // a doubling span at a time.
            let mut done = 0;
            while done < span {
                let k = (dist + done).min(span - done);
                ctx.window.copy_within(src..src + k, pos + done);
                done += k;
            }
        }
        ctx.frame_buf
            .extend_from_slice(&ctx.window[pos..pos + span]);
        ctx.window_pos = pos + span;
        if ctx.window_pos == win_size {
            ctx.window_pos = 0;
        }
        left -= span;
    }
}

/// Top the bit reader up from `input`.
#[inline]
fn refill(ctx: &mut RunCtx, input: &[u8], consumed: &mut usize) {
    if *consumed < input.len() && ctx.bit_reader.can_accept_word() {
        *consumed += ctx.bit_reader.feed_from(&input[*consumed..]);
    }
}

/// The current frame is finished: it holds a whole 32 KiB, or the stream's
/// declared total has been reached. `step` must then close it before
/// another symbol is read. In particular the total ends the stream even
/// inside a block whose BLOCK_SIZE runs past it — reading on would make the
/// result depend on how much input happens to be buffered.
fn frame_complete(ctx: &RunCtx) -> bool {
    ctx.frame_buf.len() >= FRAME_SIZE
        || ctx.output_so_far + ctx.frame_buf.len() as u64 >= ctx.output_total
}

/// Run one or more state-machine substeps. Returns Ok when progress is
/// blocked on more input or the frame buffer is full (callers re-enter).
fn step(ctx: &mut RunCtx, input: &[u8], consumed: &mut usize) -> Result<(), Error> {
    loop {
        refill(ctx, input, consumed);
        // A finished frame must be drained before decoding continues.
        if ctx.frame_ready {
            return Ok(());
        }
        // Enforce frame boundary — once frame_buf hits FRAME_SIZE we must
        // apply the E8 filter (if active) and yield to the caller for drain.
        // The compressor pads the bitstream to a 16-bit boundary at the end
        // of every frame, so realign before the next frame's bits (libmspack
        // does the same; inside an uncompressed block this is a no-op).
        if ctx.frame_buf.len() >= FRAME_SIZE {
            apply_e8_to_frame(ctx);
            ctx.bit_reader.align_to_word();
            ctx.frame_ready = true;
            return Ok(());
        }
        if ctx.output_so_far + ctx.frame_buf.len() as u64 >= ctx.output_total {
            // Final partial frame — apply E8 (if active and large enough) and
            // hand back for drain.
            apply_e8_to_frame(ctx);
            ctx.frame_ready = true;
            return Ok(());
        }

        // ── one-time stream header ─────────────────────────────────────
        if !ctx.header_read {
            if ctx.bit_reader.bits_available() < 1 {
                return Ok(());
            }
            let flag = ctx.bit_reader.peek(1);
            ctx.bit_reader.drop_bits(1);
            if flag != 0 {
                ctx.intel_started = true;
                // We've consumed the flag bit but haven't read the 32-bit
                // filesize yet; the next iteration polls for it. Read-state
                // is tracked by `intel_filesize_read`, not the value, so a
                // legitimate filesize of 0xFFFFFFFF is accepted.
            }
            ctx.header_read = true;
            continue;
        }

        // Finish a possibly-deferred intel_filesize read.
        if ctx.intel_started && !ctx.intel_filesize_read {
            if ctx.bit_reader.bits_available() < 32 {
                return Ok(());
            }
            let hi = ctx.bit_reader.peek(16);
            ctx.bit_reader.drop_bits(16);
            let lo = ctx.bit_reader.peek(16);
            ctx.bit_reader.drop_bits(16);
            ctx.intel_filesize = (hi << 16) | lo;
            ctx.intel_filesize_read = true;
            continue;
        }

        // Use ownership transitions to avoid mutable-borrow conflicts when
        // calling helpers like emit_window(ctx, …).
        let blk = core::mem::replace(&mut ctx.block, BlockState::AwaitBlockHeader);
        match blk {
            BlockState::AwaitBlockHeader => {
                if ctx.bit_reader.bits_available() < 27 {
                    ctx.block = BlockState::AwaitBlockHeader;
                    return Ok(());
                }
                let btype = ctx.bit_reader.peek(3) as u8;
                ctx.bit_reader.drop_bits(3);
                let hi = ctx.bit_reader.peek(16);
                ctx.bit_reader.drop_bits(16);
                let lo = ctx.bit_reader.peek(8);
                ctx.bit_reader.drop_bits(8);
                let block_size: u32 = (hi << 8) | lo;
                if block_size == 0 {
                    return Err(Error::Corrupt);
                }
                match btype {
                    BLOCKTYPE_VERBATIM | BLOCKTYPE_ALIGNED => {
                        let build = TreeBuild {
                            btype,
                            sub: if btype == BLOCKTYPE_ALIGNED {
                                TreeSub::AlignedTreeLens
                            } else {
                                TreeSub::MainPretree1Lens
                            },
                            aligned: [0u8; ALIGNED_NUM_ELEMENTS],
                            aligned_idx: 0,
                            pretree_lens: [0u8; PRETREE_NUM_ELEMENTS],
                            pretree_idx: 0,
                            pretree: None,
                            cursor: 0,
                            end: NUM_CHARS as u16,
                            pending: PendingPretree::None,
                        };
                        let ph = HuffPhase::BuildingTrees(Box::new(build));
                        ctx.block = if btype == BLOCKTYPE_VERBATIM {
                            BlockState::Verbatim {
                                remaining: block_size,
                                ph,
                            }
                        } else {
                            BlockState::Aligned {
                                remaining: block_size,
                                ph,
                            }
                        };
                    }
                    BLOCKTYPE_UNCOMPRESSED => {
                        ctx.block = BlockState::UncompressedAlign {
                            remaining: block_size,
                        };
                    }
                    _ => return Err(Error::InvalidBlockType),
                }
            }

            BlockState::UncompressedAlign { remaining } => {
                // 1..=16 bits of padding, not 0..=15: a header that ends
                // exactly on a word boundary is followed by a whole zero
                // word (MS-CAB compressors emit it; libmspack skips it).
                if ctx.bit_reader.bits_available().is_multiple_of(16) {
                    if ctx.bit_reader.bits_available() < 16 {
                        ctx.block = BlockState::UncompressedAlign { remaining };
                        return Ok(());
                    }
                    ctx.bit_reader.drop_bits(16);
                }
                ctx.bit_reader.align_to_word();
                ctx.block = BlockState::UncompressedRRR {
                    remaining,
                    rrr_buf: [0u8; 12],
                    rrr_have: 0,
                };
            }

            BlockState::UncompressedRRR {
                remaining,
                mut rrr_buf,
                mut rrr_have,
            } => {
                while (rrr_have as usize) < 12 && ctx.bit_reader.bits_available() >= 16 {
                    let word = ctx.bit_reader.peek(16);
                    ctx.bit_reader.drop_bits(16);
                    let lo = (word & 0xFF) as u8;
                    let hi = (word >> 8) as u8;
                    // Wire byte order: low byte of word first, then high byte.
                    rrr_buf[rrr_have as usize] = lo;
                    rrr_have += 1;
                    if (rrr_have as usize) < 12 {
                        rrr_buf[rrr_have as usize] = hi;
                        rrr_have += 1;
                    } else {
                        // Word-aligned reads should leave us on a word
                        // boundary after the 12-byte (= 6-word) dump; the
                        // single-byte exit is unreachable.
                        return Err(Error::Corrupt);
                    }
                }
                if (rrr_have as usize) < 12 {
                    ctx.block = BlockState::UncompressedRRR {
                        remaining,
                        rrr_buf,
                        rrr_have,
                    };
                    return Ok(());
                }
                let r0 = u32::from_le_bytes([rrr_buf[0], rrr_buf[1], rrr_buf[2], rrr_buf[3]]);
                let r1 = u32::from_le_bytes([rrr_buf[4], rrr_buf[5], rrr_buf[6], rrr_buf[7]]);
                let r2 = u32::from_le_bytes([rrr_buf[8], rrr_buf[9], rrr_buf[10], rrr_buf[11]]);
                ctx.r0 = r0;
                ctx.r1 = r1;
                ctx.r2 = r2;
                ctx.block = BlockState::UncompressedData {
                    remaining,
                    carry: None,
                };
            }

            BlockState::UncompressedData {
                mut remaining,
                mut carry,
            } => {
                // Bytes come in words, low byte first. An odd-sized block's
                // pad byte is the high half of its last word, dropped below.
                while remaining > 0
                    && ctx.frame_buf.len() < FRAME_SIZE
                    && ctx.output_so_far + (ctx.frame_buf.len() as u64) < ctx.output_total
                {
                    let b = match carry.take() {
                        Some(b) => b,
                        None => {
                            if ctx.bit_reader.is_empty() && *consumed < input.len() {
                                // Nothing buffered: the payload is the raw
                                // input bytes, word-aligned. Copy whole
                                // words straight across; an odd last byte
                                // (or room for just one) takes the word
                                // path below.
                                let frame_room = FRAME_SIZE - ctx.frame_buf.len();
                                let total_room = ctx.output_total
                                    - ctx.output_so_far
                                    - ctx.frame_buf.len() as u64;
                                let n = (remaining as usize)
                                    .min(frame_room)
                                    .min(total_room.min(usize::MAX as u64) as usize)
                                    .min(input.len() - *consumed)
                                    & !1;
                                if n > 0 {
                                    let start = *consumed;
                                    emit_slice(ctx, &input[start..start + n]);
                                    *consumed += n;
                                    remaining -= n as u32;
                                    continue;
                                }
                                // Fewer than two bytes of room or input: feed
                                // the reader and go on word by word.
                                refill(ctx, input, consumed);
                            }
                            if ctx.bit_reader.bits_available() < 16 {
                                break;
                            }
                            // The block's last byte may be the last byte of
                            // the stream, its pad byte left off.
                            let half = if remaining == 1 {
                                ctx.bit_reader.take_eof_half_byte()
                            } else {
                                None
                            };
                            match half {
                                Some(b) => b,
                                None => {
                                    let word = ctx.bit_reader.peek(16);
                                    ctx.bit_reader.drop_bits(16);
                                    if remaining > 1 {
                                        carry = Some((word >> 8) as u8);
                                    }
                                    (word & 0xFF) as u8
                                }
                            }
                        }
                    };
                    emit_window(ctx, b);
                    remaining -= 1;
                }
                if remaining > 0 {
                    ctx.block = BlockState::UncompressedData { remaining, carry };
                    if ctx.frame_buf.len() < FRAME_SIZE
                        && ctx.output_so_far + (ctx.frame_buf.len() as u64) < ctx.output_total
                    {
                        // Out of input bits; the frame checks at the top of
                        // the loop handle the other two exits.
                        return Ok(());
                    }
                    continue;
                }
                ctx.block = BlockState::AwaitBlockHeader;
            }

            BlockState::Verbatim { remaining, ph } => {
                ctx.block = BlockState::Verbatim { remaining, ph };
                let made = step_huff(ctx, input, consumed)?;
                if !made {
                    return Ok(());
                }
            }
            BlockState::Aligned { remaining, ph } => {
                ctx.block = BlockState::Aligned { remaining, ph };
                let made = step_huff(ctx, input, consumed)?;
                if !made {
                    return Ok(());
                }
            }
        }
    }
}

/// One sub-step inside a verbatim or aligned block. Returns true if forward
/// progress happened. The block-level `remaining` counter is updated whenever
/// a literal or match completes (counted in *output bytes*, matching the LZX
/// spec's BLOCK_SIZE semantics).
fn step_huff(ctx: &mut RunCtx, input: &[u8], consumed: &mut usize) -> Result<bool, Error> {
    let is_aligned = matches!(ctx.block, BlockState::Aligned { .. });
    let (mut remaining, mut ph) =
        match core::mem::replace(&mut ctx.block, BlockState::AwaitBlockHeader) {
            BlockState::Verbatim { remaining, ph } => (remaining, ph),
            BlockState::Aligned { remaining, ph } => (remaining, ph),
            other => {
                ctx.block = other;
                return Ok(false);
            }
        };

    // Helper macros to repack the current phase before yielding back to the
    // outer loop. They're inline-expanded (so `ph` and `remaining` are still
    // in scope at the return site).
    macro_rules! yield_blocked {
        ($phase:expr) => {{
            let phase: HuffPhase = $phase;
            ctx.block = if is_aligned {
                BlockState::Aligned {
                    remaining,
                    ph: phase,
                }
            } else {
                BlockState::Verbatim {
                    remaining,
                    ph: phase,
                }
            };
            return Ok(false);
        }};
    }
    macro_rules! yield_progress {
        ($phase:expr) => {{
            let phase: HuffPhase = $phase;
            ctx.block = if is_aligned {
                BlockState::Aligned {
                    remaining,
                    ph: phase,
                }
            } else {
                BlockState::Verbatim {
                    remaining,
                    ph: phase,
                }
            };
            return Ok(true);
        }};
    }

    loop {
        if ctx.bit_reader.bits_available() < 32 {
            refill(ctx, input, consumed);
        }
        // Take ownership of the current phase for this iteration.
        let cur = ph;
        match cur {
            HuffPhase::BuildingTrees(mut build) => {
                let progress = step_tree_build(ctx, &mut build)?;
                if matches!(build.sub, TreeSub::Done) {
                    yield_progress!(HuffPhase::NextMain);
                }
                ph = HuffPhase::BuildingTrees(build);
                if !progress {
                    let phase = core::mem::replace(&mut ph, HuffPhase::NextMain);
                    yield_blocked!(phase);
                }
            }
            HuffPhase::NextMain => {
                fast_run(ctx, input, consumed, &mut remaining, is_aligned);
                // Top up as the loop head does: the run may have left fewer
                // bits buffered than the code needs.
                if ctx.bit_reader.bits_available() < 32 {
                    refill(ctx, input, consumed);
                }
                let mt = ctx.main_tree.as_ref().ok_or(Error::InvalidHuffmanTree)?;
                match mt.decode(&mut ctx.bit_reader) {
                    Ok(Some(sym)) => {
                        if (sym as usize) < NUM_CHARS {
                            if remaining == 0 {
                                return Err(Error::Corrupt);
                            }
                            emit_window(ctx, sym as u8);
                            remaining -= 1;
                            if remaining == 0 {
                                ctx.block = BlockState::AwaitBlockHeader;
                                return Ok(true);
                            }
                            if frame_complete(ctx) {
                                yield_progress!(HuffPhase::NextMain);
                            }
                            // Literals tend to come in runs.
                            literal_run(ctx, input, consumed, &mut remaining);
                            ph = HuffPhase::NextMain;
                            continue;
                        }
                        let m = sym - NUM_CHARS as u16;
                        let length_header = m & NUM_PRIMARY_LENGTHS;
                        let pos_slot = m >> 3;
                        if length_header == NUM_PRIMARY_LENGTHS {
                            ph = HuffPhase::LengthFooter { pos_slot };
                        } else {
                            let length = MIN_MATCH + length_header;
                            ph = if is_aligned {
                                start_offset_decode_aligned(ctx, length, pos_slot)?
                            } else {
                                start_offset_decode_verbatim(ctx, length, pos_slot)?
                            };
                        }
                    }
                    Ok(None) => yield_blocked!(HuffPhase::NextMain),
                    Err(e) => return Err(e),
                }
            }
            HuffPhase::LengthFooter { pos_slot } => {
                let lt = ctx.length_tree.as_ref().ok_or(Error::InvalidHuffmanTree)?;
                if lt.is_empty() {
                    return Err(Error::Corrupt);
                }
                match lt.decode(&mut ctx.bit_reader) {
                    Ok(Some(lsym)) => {
                        let length = MIN_MATCH + NUM_PRIMARY_LENGTHS + lsym;
                        ph = if is_aligned {
                            start_offset_decode_aligned(ctx, length, pos_slot)?
                        } else {
                            start_offset_decode_verbatim(ctx, length, pos_slot)?
                        };
                    }
                    Ok(None) => yield_blocked!(HuffPhase::LengthFooter { pos_slot }),
                    Err(e) => return Err(e),
                }
            }
            HuffPhase::VerbatimExtra { length, pos_slot } => {
                let extra = if (pos_slot as usize) < EXTRA_BITS.len() {
                    EXTRA_BITS[pos_slot as usize]
                } else {
                    17
                };
                if ctx.bit_reader.bits_available() < extra as u32 {
                    yield_blocked!(HuffPhase::VerbatimExtra { length, pos_slot });
                }
                let footer = if extra == 0 {
                    0
                } else {
                    ctx.bit_reader.peek(extra as u32)
                };
                ctx.bit_reader.drop_bits(extra as u32);
                let match_offset = compute_offset(ctx, pos_slot, footer)?;
                ph = HuffPhase::EmittingMatch {
                    length,
                    distance: match_offset,
                };
            }
            HuffPhase::AlignedHighBits {
                length,
                pos_slot,
                extra,
            } => {
                let high_bits = extra - 3;
                if ctx.bit_reader.bits_available() < high_bits as u32 {
                    yield_blocked!(HuffPhase::AlignedHighBits {
                        length,
                        pos_slot,
                        extra,
                    });
                }
                let high = if high_bits == 0 {
                    0
                } else {
                    ctx.bit_reader.peek(high_bits as u32)
                };
                ctx.bit_reader.drop_bits(high_bits as u32);
                let base = POSITION_BASE[pos_slot as usize];
                let high_offset = base.wrapping_sub(2).wrapping_add(high << 3);
                ph = HuffPhase::AlignedFooter {
                    length,
                    high_offset,
                };
            }
            HuffPhase::AlignedFooter {
                length,
                high_offset,
            } => {
                let at = ctx.aligned_tree.as_ref().ok_or(Error::InvalidHuffmanTree)?;
                match at.decode(&mut ctx.bit_reader) {
                    Ok(Some(asym)) => {
                        let match_offset = high_offset.wrapping_add(asym as u32);
                        ctx.r2 = ctx.r1;
                        ctx.r1 = ctx.r0;
                        ctx.r0 = match_offset;
                        ph = HuffPhase::EmittingMatch {
                            length,
                            distance: match_offset,
                        };
                    }
                    Ok(None) => yield_blocked!(HuffPhase::AlignedFooter {
                        length,
                        high_offset
                    }),
                    Err(e) => return Err(e),
                }
            }
            HuffPhase::EmittingMatch { length, distance } => {
                // A match may only reach bytes this stream has produced.
                // Further back the window still holds its initial zeros,
                // which a damaged stream would otherwise copy out as data
                // (CAB has no per-file checksum to catch that); libmspack
                // and libarchive refuse it too. The count never shrinks, so
                // the check also holds when a match resumes after a frame
                // boundary.
                let history = ctx.output_so_far + ctx.frame_buf.len() as u64;
                if distance == 0
                    || (distance as usize) > ctx.window.len()
                    || distance as u64 > history
                {
                    return Err(Error::InvalidDistance);
                }
                let mut copied = 0u16;
                while copied < length {
                    if ctx.frame_buf.len() >= FRAME_SIZE {
                        yield_progress!(HuffPhase::EmittingMatch {
                            length: length - copied,
                            distance,
                        });
                    }
                    if remaining == 0 {
                        return Err(Error::Corrupt);
                    }
                    let frame_room = FRAME_SIZE - ctx.frame_buf.len();
                    let avail = (length - copied) as usize;
                    let chunk = avail.min(frame_room).min(remaining as usize);
                    copy_match(ctx, distance as usize, chunk);
                    copied += chunk as u16;
                    remaining -= chunk as u32;
                    if remaining == 0 {
                        ctx.block = BlockState::AwaitBlockHeader;
                        return Ok(true);
                    }
                }
                // A match that ends exactly on the frame boundary must hand
                // back to `step` (E8 pass + bitstream realign) before the
                // next symbol is read, just like a literal does. So must one
                // that reaches the declared total: the copy itself needs no
                // input and always runs to its end (surplus bytes are
                // dropped on drain), but nothing after it may be read.
                if frame_complete(ctx) {
                    yield_progress!(HuffPhase::NextMain);
                }
                ph = HuffPhase::NextMain;
            }
            HuffPhase::PendingLiteral { byte } => {
                if ctx.frame_buf.len() >= FRAME_SIZE {
                    yield_progress!(HuffPhase::PendingLiteral { byte });
                }
                emit_window(ctx, byte);
                if remaining == 0 {
                    ctx.block = BlockState::AwaitBlockHeader;
                    return Ok(true);
                }
                remaining -= 1;
                if remaining == 0 {
                    ctx.block = BlockState::AwaitBlockHeader;
                    return Ok(true);
                }
                ph = HuffPhase::NextMain;
            }
        }
    }
}

/// Decode whole tokens in bulk (see [`super::fast`]) while none of them
/// can reach the block end, the frame end or the declared total.
#[inline(never)]
fn fast_run(
    ctx: &mut RunCtx,
    input: &[u8],
    consumed: &mut usize,
    remaining: &mut u32,
    is_aligned: bool,
) {
    let RunCtx {
        bit_reader,
        window,
        window_pos,
        frame_buf,
        main_tree,
        length_tree,
        aligned_tree,
        output_so_far,
        output_total,
        r0,
        r1,
        r2,
        ..
    } = ctx;
    let Some(main) = main_tree.as_deref() else {
        return;
    };
    let aligned = match (is_aligned, aligned_tree.as_deref()) {
        (false, _) => None,
        (true, Some(t)) => Some(t),
        (true, None) => return,
    };
    let history = *output_so_far + frame_buf.len() as u64;
    let room = (*remaining as usize)
        .min(FRAME_SIZE.saturating_sub(frame_buf.len()))
        .min(output_total.saturating_sub(history).min(FRAME_SIZE as u64) as usize);
    if room <= MAX_MATCH as usize {
        return;
    }
    let trees = fast::Trees {
        main,
        length: length_tree.as_deref(),
        aligned,
    };
    let mut r = [*r0, *r1, *r2];
    let n = fast::decode_run(
        bit_reader, input, consumed, window, window_pos, frame_buf, room, history, &trees, &mut r,
    );
    *remaining -= n as u32;
    [*r0, *r1, *r2] = r;
}

/// Decode a run of literals with the bit buffer and window in locals,
/// stopping before anything the general symbol loop must see: a match
/// symbol, a code the primary table does not resolve, too few bits, or a
/// literal that would end the block, fill the frame or reach the declared
/// total. Decodes exactly what that loop would.
#[inline(never)]
fn literal_run(ctx: &mut RunCtx, input: &[u8], consumed: &mut usize, remaining: &mut u32) {
    let RunCtx {
        bit_reader,
        window,
        window_pos,
        frame_buf,
        main_tree,
        output_so_far,
        output_total,
        ..
    } = ctx;
    let Some(mt) = main_tree.as_deref() else {
        return;
    };
    let frame_room = (FRAME_SIZE - 1).saturating_sub(frame_buf.len());
    let total_room = output_total
        .saturating_sub(*output_so_far + frame_buf.len() as u64)
        .saturating_sub(1);
    let limit = (remaining.saturating_sub(1) as usize)
        .min(frame_room)
        .min(total_room.min(FRAME_SIZE as u64) as usize);
    if limit == 0 {
        return;
    }
    let mut br = *bit_reader;
    let mut pos = *window_pos;
    let win_size = window.len();
    let mut n = 0;
    while n < limit {
        if br.bits_available() < 16 {
            if *consumed < input.len() {
                *consumed += br.feed_from(&input[*consumed..]);
            }
            if br.bits_available() < 16 {
                break;
            }
        }
        let Some((sym, len)) = mt.peek_primary(&br) else {
            break;
        };
        if sym as usize >= NUM_CHARS {
            break;
        }
        br.drop_bits(len);
        let b = sym as u8;
        window[pos] = b;
        pos += 1;
        if pos == win_size {
            pos = 0;
        }
        frame_buf.push(b);
        n += 1;
    }
    *bit_reader = br;
    *window_pos = pos;
    *remaining -= n as u32;
}

fn start_offset_decode_verbatim(
    _ctx: &mut RunCtx,
    length: u16,
    pos_slot: u16,
) -> Result<HuffPhase, Error> {
    Ok(HuffPhase::VerbatimExtra { length, pos_slot })
}

fn start_offset_decode_aligned(
    ctx: &mut RunCtx,
    length: u16,
    pos_slot: u16,
) -> Result<HuffPhase, Error> {
    let extra = if (pos_slot as usize) < EXTRA_BITS.len() {
        EXTRA_BITS[pos_slot as usize]
    } else {
        17
    };
    if pos_slot < 3 {
        // LRU slot — handled like verbatim path.
        let match_offset = compute_offset(ctx, pos_slot, 0)?;
        Ok(HuffPhase::EmittingMatch {
            length,
            distance: match_offset,
        })
    } else if extra >= 3 {
        Ok(HuffPhase::AlignedHighBits {
            length,
            pos_slot,
            extra,
        })
    } else {
        // extra in 0..3 with pos_slot >= 3: read verbatim bits, then update LRU.
        Ok(HuffPhase::VerbatimExtra { length, pos_slot })
    }
}

fn compute_offset(ctx: &mut RunCtx, pos_slot: u16, footer: u32) -> Result<u32, Error> {
    let match_offset = match pos_slot {
        0 => ctx.r0,
        1 => {
            core::mem::swap(&mut ctx.r1, &mut ctx.r0);
            ctx.r0
        }
        2 => {
            core::mem::swap(&mut ctx.r2, &mut ctx.r0);
            ctx.r0
        }
        _ => {
            let base = POSITION_BASE[pos_slot as usize];
            let mo = base.wrapping_sub(2).wrapping_add(footer);
            ctx.r2 = ctx.r1;
            ctx.r1 = ctx.r0;
            ctx.r0 = mo;
            mo
        }
    };
    if match_offset == 0 {
        return Err(Error::InvalidDistance);
    }
    Ok(match_offset)
}

// ─── Tree-building substeps ─────────────────────────────────────────────

fn step_tree_build(ctx: &mut RunCtx, build: &mut TreeBuild) -> Result<bool, Error> {
    loop {
        match build.sub {
            TreeSub::AlignedTreeLens => {
                while (build.aligned_idx as usize) < ALIGNED_NUM_ELEMENTS {
                    if ctx.bit_reader.bits_available() < 3 {
                        return Ok(false);
                    }
                    let v = ctx.bit_reader.peek(3) as u8;
                    ctx.bit_reader.drop_bits(3);
                    build.aligned[build.aligned_idx as usize] = v;
                    build.aligned_idx += 1;
                }
                ctx.aligned_lens.copy_from_slice(&build.aligned);
                ctx.aligned_tree = Some(Box::new(
                    LzxHuffman::<ALIGNED_NUM_ELEMENTS>::from_lengths(&ctx.aligned_lens)?,
                ));
                build.sub = TreeSub::MainPretree1Lens;
                build.pretree_idx = 0;
                return Ok(true);
            }
            TreeSub::MainPretree1Lens | TreeSub::MainPretree2Lens | TreeSub::LengthPretreeLens => {
                while (build.pretree_idx as usize) < PRETREE_NUM_ELEMENTS {
                    if ctx.bit_reader.bits_available() < 4 {
                        return Ok(false);
                    }
                    let v = ctx.bit_reader.peek(4) as u8;
                    ctx.bit_reader.drop_bits(4);
                    build.pretree_lens[build.pretree_idx as usize] = v;
                    build.pretree_idx += 1;
                }
                build.pretree = Some(LzxHuffman::<PRETREE_NUM_ELEMENTS>::from_lengths(
                    &build.pretree_lens,
                )?);
                build.cursor = match build.sub {
                    TreeSub::MainPretree1Lens => 0,
                    TreeSub::MainPretree2Lens => NUM_CHARS as u16,
                    TreeSub::LengthPretreeLens => 0,
                    _ => unreachable!(),
                };
                build.end = match build.sub {
                    TreeSub::MainPretree1Lens => NUM_CHARS as u16,
                    TreeSub::MainPretree2Lens => main_tree_size(ctx.window_bits) as u16,
                    TreeSub::LengthPretreeLens => NUM_SECONDARY_LENGTHS as u16,
                    _ => unreachable!(),
                };
                build.sub = match build.sub {
                    TreeSub::MainPretree1Lens => TreeSub::MainPretree1Data,
                    TreeSub::MainPretree2Lens => TreeSub::MainPretree2Data,
                    TreeSub::LengthPretreeLens => TreeSub::LengthPretreeData,
                    _ => unreachable!(),
                };
                build.pending = PendingPretree::None;
                return Ok(true);
            }
            TreeSub::MainPretree1Data | TreeSub::MainPretree2Data | TreeSub::LengthPretreeData => {
                let kind = build.sub;
                let progress = step_pretree_data(ctx, build, kind)?;
                if build.cursor >= build.end {
                    match build.sub {
                        TreeSub::MainPretree1Data => {
                            build.sub = TreeSub::MainPretree2Lens;
                            build.pretree_idx = 0;
                            build.pretree = None;
                            return Ok(true);
                        }
                        TreeSub::MainPretree2Data => {
                            // Build main tree.
                            ctx.main_tree = Some(Box::new(
                                LzxHuffman::<MAIN_TREE_MAX>::from_lengths(&ctx.main_lens)?,
                            ));
                            build.sub = TreeSub::LengthPretreeLens;
                            build.pretree_idx = 0;
                            build.pretree = None;
                            build.cursor = 0;
                            return Ok(true);
                        }
                        TreeSub::LengthPretreeData => {
                            ctx.length_tree =
                                Some(Box::new(LzxHuffman::<NUM_SECONDARY_LENGTHS>::from_lengths(
                                    &ctx.length_lens,
                                )?));
                            build.sub = TreeSub::Done;
                            return Ok(true);
                        }
                        _ => unreachable!(),
                    }
                }
                if !progress {
                    return Ok(false);
                }
            }
            TreeSub::Done => return Ok(false),
        }
    }
}

/// Decode pretree-coded length deltas into the target `lens` array, advancing
/// `cursor` until `end`. Returns true if any forward progress was made.
fn step_pretree_data(
    ctx: &mut RunCtx,
    build: &mut TreeBuild,
    target: TreeSub,
) -> Result<bool, Error> {
    let mut progress = false;
    loop {
        if build.cursor >= build.end {
            return Ok(progress);
        }
        // Handle pending multi-bit reads.
        match build.pending {
            PendingPretree::None => {}
            PendingPretree::SeventeenExtra => {
                if ctx.bit_reader.bits_available() < 4 {
                    return Ok(progress);
                }
                let n = ctx.bit_reader.peek(4) as u16 + 4;
                ctx.bit_reader.drop_bits(4);
                if build.cursor + n > build.end {
                    return Err(Error::Corrupt);
                }
                for _ in 0..n {
                    write_len(ctx, target, build.cursor, 0)?;
                    build.cursor += 1;
                }
                build.pending = PendingPretree::None;
                progress = true;
                continue;
            }
            PendingPretree::EighteenExtra => {
                if ctx.bit_reader.bits_available() < 5 {
                    return Ok(progress);
                }
                let n = ctx.bit_reader.peek(5) as u16 + 20;
                ctx.bit_reader.drop_bits(5);
                if build.cursor + n > build.end {
                    return Err(Error::Corrupt);
                }
                for _ in 0..n {
                    write_len(ctx, target, build.cursor, 0)?;
                    build.cursor += 1;
                }
                build.pending = PendingPretree::None;
                progress = true;
                continue;
            }
            PendingPretree::NineteenExtra => {
                if ctx.bit_reader.bits_available() < 1 {
                    return Ok(progress);
                }
                let run = ctx.bit_reader.peek(1) as u8 + 4;
                ctx.bit_reader.drop_bits(1);
                build.pending = PendingPretree::NineteenSecond { run };
                progress = true;
                continue;
            }
            PendingPretree::NineteenSecond { run } => {
                let pt = build.pretree.as_ref().ok_or(Error::InvalidHuffmanTree)?;
                match pt.decode(&mut ctx.bit_reader) {
                    Ok(Some(z)) => {
                        if z >= 17 {
                            return Err(Error::Corrupt);
                        }
                        if build.cursor + run as u16 > build.end {
                            return Err(Error::Corrupt);
                        }
                        // The new length is worked out once, from the
                        // previous length at the *first* position of the
                        // run, and repeated for the whole run ("run of the
                        // same length"); it is not a per-position delta.
                        // Only a block that redefines a tree on top of
                        // non-zero previous lengths can tell the two apart.
                        let prev = read_len(ctx, target, build.cursor);
                        let new_len = mod17(prev as i16 - z as i16);
                        for _ in 0..run {
                            write_len(ctx, target, build.cursor, new_len)?;
                            build.cursor += 1;
                        }
                        build.pending = PendingPretree::None;
                        progress = true;
                    }
                    Ok(None) => return Ok(progress),
                    Err(e) => return Err(e),
                }
                continue;
            }
        }

        // No pending — decode a fresh pretree symbol.
        let pt = build.pretree.as_ref().ok_or(Error::InvalidHuffmanTree)?;
        match pt.decode(&mut ctx.bit_reader) {
            Ok(Some(sym)) => {
                progress = true;
                match sym {
                    0..=16 => {
                        let prev = read_len(ctx, target, build.cursor);
                        let new_len = mod17(prev as i16 - sym as i16);
                        write_len(ctx, target, build.cursor, new_len)?;
                        build.cursor += 1;
                    }
                    17 => build.pending = PendingPretree::SeventeenExtra,
                    18 => build.pending = PendingPretree::EighteenExtra,
                    19 => build.pending = PendingPretree::NineteenExtra,
                    _ => return Err(Error::Corrupt),
                }
            }
            Ok(None) => return Ok(progress),
            Err(e) => return Err(e),
        }
    }
}

fn read_len(ctx: &RunCtx, target: TreeSub, idx: u16) -> u8 {
    match target {
        TreeSub::MainPretree1Data => ctx.main_lens[idx as usize],
        TreeSub::MainPretree2Data => ctx.main_lens[idx as usize],
        TreeSub::LengthPretreeData => ctx.length_lens[idx as usize],
        _ => 0,
    }
}

fn write_len(ctx: &mut RunCtx, target: TreeSub, idx: u16, val: u8) -> Result<(), Error> {
    match target {
        TreeSub::MainPretree1Data => {
            ctx.main_lens[idx as usize] = val;
        }
        TreeSub::MainPretree2Data => {
            ctx.main_lens[idx as usize] = val;
        }
        TreeSub::LengthPretreeData => {
            ctx.length_lens[idx as usize] = val;
        }
        _ => return Err(Error::Corrupt),
    }
    Ok(())
}

fn mod17(x: i16) -> u8 {
    let mut r = x % 17;
    if r < 0 {
        r += 17;
    }
    r as u8
}

// ─── E8 filter ──────────────────────────────────────────────────────────

/// Apply the LZX intel-call-translation filter to the bytes accumulated in
/// `ctx.frame_buf` (which represents one decoded frame, ≤ FRAME_SIZE bytes).
///
/// Per spec §2.4 the filter only fires when:
///   - intel_started == true (the leading flag bit was set),
///   - intel_filesize != 0,
///   - the current frame's *absolute* start offset is < 0x40000000 (1 GiB),
///   - the frame size is > 10 bytes.
///
/// For each 0xE8 byte at index `i` (scanning `i = 0..frame_size-10`) the next
/// four little-endian bytes hold the translated (absolute) call target, which
/// is turned back into a relative one against `curpos`, the absolute output
/// position of the 0xE8 byte itself (as libmspack and wimlib do).
fn apply_e8_to_frame(ctx: &mut RunCtx) {
    if !ctx.intel_started || ctx.intel_filesize == 0 {
        return;
    }
    let frame_size = ctx.frame_buf.len();
    if frame_size <= 10 {
        return;
    }
    // Absolute start of this frame in the *uncompressed* stream.
    let frame_start = ctx.output_so_far as i64;
    if frame_start >= 0x4000_0000 {
        return;
    }

    let filesize = ctx.intel_filesize as i64;
    let scan_end = frame_size - 10;
    let buf: &mut [u8] = &mut ctx.frame_buf;
    let mut i = 0usize;
    loop {
        i = find_e8(buf, i, scan_end);
        if i >= scan_end {
            break;
        }
        let curpos = frame_start + i as i64; // position of the 0xE8 byte
        let abs = i32::from_le_bytes([buf[i + 1], buf[i + 2], buf[i + 3], buf[i + 4]]) as i64;
        // Decoding rule: if (-curpos <= abs < filesize), rewrite
        //   new = abs - curpos    if abs >= 0
        //   new = abs + filesize  if abs <  0
        // The transform's inverse (used by the encoder) maps the opposite way.
        if (-curpos <= abs) && (abs < filesize) {
            let new = if abs >= 0 {
                abs - curpos
            } else {
                abs + filesize
            };
            buf[i + 1..i + 5].copy_from_slice(&(new as i32).to_le_bytes());
        }
        // Skip the 4 bytes we just inspected to avoid overlapping rewrites.
        i += 5;
    }
}

/// Index of the first 0xE8 byte in `buf[from..end]`, or `end` (or more)
/// if there is none. Looks at eight bytes at a time: a byte of `x ^ E8…`
/// is zero exactly where `x` holds 0xE8, and the lowest flagged byte of
/// the usual has-zero-byte test is always a true zero (false positives
/// only occur above a true one). `end + 8 <= buf.len()` is not needed:
/// the last partial word is scanned bytewise.
#[inline]
fn find_e8(buf: &[u8], from: usize, end: usize) -> usize {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIGHS: u64 = 0x8080_8080_8080_8080;
    let mut i = from;
    while i + 8 <= end {
        let mut w = [0u8; 8];
        w.copy_from_slice(&buf[i..i + 8]);
        let x = u64::from_le_bytes(w) ^ (0xE8 * ONES);
        let hit = x.wrapping_sub(ONES) & !x & HIGHS;
        if hit != 0 {
            return i + (hit.trailing_zeros() / 8) as usize;
        }
        i += 8;
    }
    while i < end {
        if buf[i] == 0xE8 {
            return i;
        }
        i += 1;
    }
    end
}

#[cfg(test)]
mod tests {
    use super::find_e8;

    #[test]
    fn find_e8_matches_a_bytewise_scan() {
        let mut s = 0x1234_5678u32;
        let mut buf = [0u8; 64];
        for round in 0..2000 {
            for b in buf.iter_mut() {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                // Mostly bytes near 0xE8 (0xE7, 0xE9, 0x68, …) to stress
                // the borrow-propagation false positives.
                *b = match (s >> 16) % 8 {
                    0 => 0xE8,
                    1 => 0xE7,
                    2 => 0xE9,
                    3 => 0x68,
                    4 => 0x00,
                    _ => (s >> 24) as u8,
                };
            }
            let from = round % 13;
            let end = 64 - round % 7;
            let want = (from..end).find(|&i| buf[i] == 0xE8).unwrap_or(end);
            assert_eq!(find_e8(&buf, from, end), want);
        }
    }
}
