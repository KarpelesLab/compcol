//! Streaming Zstandard decoder.
//!
//! Supports `Raw_Block` (Block_Type=0), `RLE_Block` (Block_Type=1), and
//! `Compressed_Block` (Block_Type=2). See the module-level `mod.rs` docs for
//! a full list of supported literal / sequence sub-modes.
//!
//! Frames whose Frame_Header sets the `Content_Checksum_Flag` are decoded and
//! the trailing 4-byte XXH64 checksum is validated against the decompressed
//! output (see [`crate::zstd`]).
//!
//! Concatenated frames decode as one stream and Skippable_Frames are
//! skipped; [`DecoderConfig::multi_frame`] turns the former off.
//!
//! The decoder also implements [`ContiguousDecoder`]: given the whole output
//! as one buffer it keeps no history of its own (see the impl's docs).

use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{ContiguousDecoder, Progress, RawDecoder, RawProgress, Status};
use crate::zstd::literals::{LiteralsState, decode_literals};
use crate::zstd::sequences::{
    ExecTarget, Sequence, SequencesState, WILDCOPY_SLACK, decode_execute, decode_sequences,
    execute_sequences_into, measure_sequences,
};
use crate::zstd::xxhash::Xxh64;

const MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

/// Default cap on the frame's `Window_Size` (RFC 8878 §3.1.1.1.2): 128 MiB
/// (`Window_Log` 27). RFC 8878 recommends decoders support *at least* 8 MiB and
/// allows them to reject frames requesting more memory than they are willing
/// to commit. 128 MiB keeps frames produced by `zstd --ultra -22` / `--long`
/// on large inputs decodable; use [`DecoderConfig::max_window_size`] to lower
/// (or raise) it.
pub const DEFAULT_MAX_WINDOW_SIZE: u64 = 128 * 1024 * 1024;

/// The RFC 8878 recommended minimum decoder window support (8 MiB). Handy as a
/// tighter [`DecoderConfig::max_window_size`] for memory-constrained callers.
pub const RECOMMENDED_WINDOW_SIZE: u64 = 8 * 1024 * 1024;

/// Smallest `max_window_size` a [`DecoderConfig`] can express: the minimum
/// `Window_Size` the format allows (1 KiB). Lower values are clamped up.
const MIN_WINDOW_SIZE: u64 = 1024;

/// Format-wide ceiling on `Block_Maximum_Size` (RFC 8878 §3.1.1.2.4): 128 KiB.
const MAX_BLOCK_SIZE: u64 = 128 * 1024;

/// Upper bound on the history's first allocation (see
/// [`Decoder::reserve_history`]).
const INITIAL_HISTORY: usize = 2 * 1024 * 1024;

/// How far the history may grow past `window` bytes before its front is
/// dropped. Every trim moves the `window` bytes kept, so the slack sets the
/// copying per decoded byte at `window / slack`: the window itself (one byte
/// moved per byte decoded) up to 4 MiB, a quarter of it beyond (memory over
/// copying), and never under 256 KiB.
fn history_slack(window: usize) -> usize {
    window.clamp(256 * 1024, 4 * 1024 * 1024).max(window / 4)
}

/// Decoder tunables.
///
/// The decoder keeps at most `Window_Size` bytes of decoded history (plus an
/// amortisation slack — as much again up to a 4 MiB window, a quarter of it
/// beyond — and one block) in memory, so the window limit is
/// effectively the decoder's memory budget. Frames declaring a larger window
/// (via `Window_Descriptor`, or `Frame_Content_Size` for single-segment
/// frames) are rejected with [`Error::Unsupported`] before any data is
/// decoded.
///
/// The limit bounds memory, so it does not apply when the stream is decoded
/// through [`ContiguousDecoder`]: no window is allocated there, whatever the
/// frame declares.
///
/// `#[non_exhaustive]`: construct via [`DecoderConfig::default`] and the
/// `with_*` builders rather than a struct literal, so new options can be
/// added in future without breaking downstream code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecoderConfig {
    /// Largest `Window_Size` (in bytes) a frame may declare. Defaults to
    /// [`DEFAULT_MAX_WINDOW_SIZE`] (128 MiB). Values below 1 KiB are treated
    /// as 1 KiB. Not applied to [`ContiguousDecoder`] calls, which allocate
    /// no window.
    pub max_window_size: u64,
    /// Decode concatenated frames (`cat a.zst b.zst`, `pzstd` output) as
    /// one output, like `zstd -d`. Default `true`.
    ///
    /// With `false` the decoder stops at the end of the first frame:
    /// `decode` returns `StreamEnd` as soon as the frame's last block (and
    /// its content checksum, if any) is read and leaves every byte after
    /// it unconsumed, so the caller can tell exactly where the frame
    /// ended. With `true` the end is only known once the byte after a
    /// frame turns out not to start another one (or `finish` says there is
    /// none).
    ///
    /// Skippable_Frames ahead of the frame are skipped either way.
    pub multi_frame: bool,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            max_window_size: DEFAULT_MAX_WINDOW_SIZE,
            multi_frame: true,
        }
    }
}

impl DecoderConfig {
    /// Set [`max_window_size`](Self::max_window_size).
    pub fn with_max_window_size(mut self, max_window_size: u64) -> Self {
        self.max_window_size = max_window_size;
        self
    }

    /// Set [`multi_frame`](Self::multi_frame).
    pub fn with_multi_frame(mut self, multi_frame: bool) -> Self {
        self.multi_frame = multi_frame;
        self
    }
}

/// Skippable_Frame magic numbers occupy 0x184D2A50..=0x184D2A5F: on the
/// wire, a first byte of `0x50..=0x5F` followed by `2A 4D 18`. The frame is
/// that magic, a 4-byte little-endian `Frame_Size`, and `Frame_Size` bytes
/// of user data, which the decoder discards.
const SKIPPABLE_MAGIC_HI3: [u8; 3] = [0x2A, 0x4D, 0x18];

/// Whether `b` can be the first byte of a frame: of a Zstandard frame's
/// magic or of a Skippable_Frame's.
fn starts_frame(b: u8) -> bool {
    b == MAGIC[0] || b & 0xF0 == 0x50
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DecPhase {
    /// Reading 4 bytes of frame magic.
    Magic,
    /// Reading the 4-byte `Frame_Size` of a Skippable_Frame.
    SkippableSize,
    /// Discarding the `skip_remaining` user-data bytes of a Skippable_Frame.
    SkippableData,
    /// Reading 1-byte Frame_Header_Descriptor.
    Fhd,
    /// Reading 0..=1 bytes of Window_Descriptor.
    WindowDescriptor,
    /// Reading 0/1/2/4 bytes of Dictionary_ID.
    DictionaryId,
    /// Reading 0/1/2/4/8 bytes of Frame_Content_Size.
    FrameContentSize,
    /// Reading 3-byte block header.
    BlockHeader,
    /// Streaming a Raw_Block payload through to the output.
    RawBlock,
    /// Reading the single byte of an RLE_Block.
    RleByte,
    /// Emitting the byte read in `RleByte` `rle_remaining` times.
    RleEmit,
    /// Buffering the Compressed_Block payload into `comp_buf`.
    CompressedBuffer,
    /// Emitting the bytes decoded out of a Compressed_Block (held in
    /// `emit_buf`).
    CompressedEmit,
    /// Reading and validating the 4-byte Content_Checksum trailer (entered
    /// after the last block when the Frame_Header set `Content_Checksum_Flag`).
    ContentChecksum,
    /// A frame (or a Skippable_Frame) has ended and another may follow.
    /// The next input byte decides: the first byte of a frame magic
    /// restarts at `Magic`, anything else settles into `Done`. With no
    /// input available we stay here so `raw_finish` can declare success.
    /// Only reached with [`DecoderConfig::multi_frame`].
    BetweenFrames,
    /// Stream fully decoded; subsequent input is left unconsumed.
    Done,
}

/// Which of the two ways of delivering output a stream is being decoded
/// with. Fixed by the first call after a reset.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// No call yet.
    Unset,
    /// [`Decoder::decode`](crate::Decoder::decode) /
    /// [`finish`](crate::Decoder::finish): output drained through the
    /// caller's buffers, back-references served from `history`.
    Windowed,
    /// [`ContiguousDecoder`]: the caller's one buffer is the history.
    Contiguous,
}

/// Streaming Zstandard decoder. See module-level docs for the supported subset.
pub struct Decoder {
    phase: DecPhase,
    poisoned: bool,
    mode: Mode,
    /// Bytes written through [`ContiguousDecoder`] calls since the last
    /// reset: what the caller's `filled` must be.
    contig_total: u64,
    /// Decoded literals of the current Compressed_Block, followed by
    /// padding (see [`crate::zstd::literals::LITERALS_PADDING`]). Reused
    /// from block to block.
    lits: Vec<u8>,
    /// Contiguous mode: the literal count (in `lits`), sequences and
    /// regenerated size of a Compressed_Block that has been decoded and
    /// validated but not yet executed into the caller's buffer (which may
    /// first have to grow). Bounded by the block, never by the window.
    pend_lit_len: usize,
    pend_seqs: Vec<Sequence>,
    pend_regen: usize,

    /// Buffer used by every multi-byte fixed-length phase (Magic, FHD, WD,
    /// Dictionary_ID, Frame_Content_Size, Block_Header, RLE byte read,
    /// Content_Checksum). The exact field sizes are small (≤ 8), so one
    /// shared buffer keeps the struct compact.
    scratch: [u8; 8],
    scratch_idx: u8,
    scratch_need: u8,

    single_segment: bool,
    fcs_field_size: u8,     // 0, 1, 2, 4, or 8
    dict_id_field_size: u8, // 0, 1, 2, or 4
    has_content_checksum: bool,

    /// Frame `Window_Size`: maximum back-reference distance and the amount of
    /// history retained across blocks.
    window_size: u64,
    /// Configured upper bound on `window_size`.
    max_window_size: u64,
    /// Decode concatenated frames as one stream
    /// ([`DecoderConfig::multi_frame`]).
    multi_frame: bool,
    /// User-data bytes of the current Skippable_Frame still to discard.
    skip_remaining: u32,
    /// Frame_Content_Size, if the header carries it (Single_Segment frames
    /// always do). The decoded length is validated against it block by block
    /// (see [`Self::account_block`]).
    frame_content_size: Option<u64>,
    /// Decompressed bytes of every block admitted so far in this frame.
    decoded_size: u64,

    /// `Last_Block` bit of the block currently being decoded.
    last_block: bool,
    /// Block_Size remaining for the in-flight Raw_Block.
    raw_remaining: u32,
    /// RLE_Block payload byte.
    rle_byte: u8,
    /// RLE_Block remaining repeats.
    rle_remaining: u32,

    /// Total bytes a Compressed_Block expects to consume from the input.
    comp_total: u32,
    /// Buffer holding the Compressed_Block payload as it's accumulated from
    /// the input stream.
    comp_buf: Vec<u8>,

    /// Previously decoded output (back-reference history) in
    /// `history[..hist_len]`. The rest of the vector is initialised slack
    /// that blocks are decoded into (with chunked copies that may run past a
    /// sequence's end), so it only grows: the logical length is `hist_len`.
    /// Kept across blocks; the LZ77 reconstruction reads from this.
    history: Vec<u8>,
    /// Logical length of `history`.
    hist_len: usize,
    /// Bytes of `history` already delivered — we slice
    /// `history[history_emitted..hist_len]` to find bytes still to deliver.
    history_emitted: usize,

    /// Carry-over state for Treeless_Literals_Block (most recent Huffman
    /// tree).
    lit_state: LiteralsState,
    /// Carry-over state for sequence FSE tables (Repeat_Mode) and the
    /// previous-offsets stack.
    seq_state: SequencesState,

    /// Running XXH64 over the decompressed output, fed at every emit site.
    /// Only consulted (and the per-byte update only performed) when
    /// `has_content_checksum` is set; finalized against the frame trailer.
    content_hash: Xxh64,
}

impl Decoder {
    /// Build a decoder with the default [`DecoderConfig`].
    pub fn new() -> Self {
        Self::with_config(DecoderConfig::default())
    }

    /// Build a decoder with explicit configuration (e.g. a tighter window
    /// limit for memory-constrained or untrusted-input use).
    pub fn with_config(config: DecoderConfig) -> Self {
        Self {
            phase: DecPhase::Magic,
            poisoned: false,
            mode: Mode::Unset,
            contig_total: 0,
            lits: Vec::new(),
            pend_lit_len: 0,
            pend_seqs: Vec::new(),
            pend_regen: 0,
            scratch: [0u8; 8],
            scratch_idx: 0,
            scratch_need: 4,
            single_segment: false,
            fcs_field_size: 0,
            dict_id_field_size: 0,
            has_content_checksum: false,
            window_size: 0,
            max_window_size: config.max_window_size.max(MIN_WINDOW_SIZE),
            multi_frame: config.multi_frame,
            skip_remaining: 0,
            frame_content_size: None,
            decoded_size: 0,
            last_block: false,
            raw_remaining: 0,
            rle_byte: 0,
            rle_remaining: 0,
            comp_total: 0,
            comp_buf: Vec::new(),
            history: Vec::new(),
            hist_len: 0,
            history_emitted: 0,
            lit_state: LiteralsState::default(),
            seq_state: SequencesState::new(),
            content_hash: Xxh64::new(),
        }
    }

    /// Capacity of the internal history buffer, for tests asserting that
    /// contiguous decoding allocates no window. Not part of the public API.
    #[doc(hidden)]
    pub fn _history_capacity(&self) -> usize {
        self.history.capacity()
    }

    /// Whether a frame declaring `window_size` is refused. The limit is a
    /// memory budget, and contiguous mode allocates no window.
    fn window_too_large(&self) -> bool {
        self.window_size > self.max_window_size && self.mode != Mode::Contiguous
    }

    fn poison(&mut self, e: Error) -> Error {
        self.poisoned = true;
        e
    }

    /// Fill `scratch[..scratch_need]` from `input`, advancing `consumed`.
    /// Returns true if the scratch buffer is now full.
    fn fill_scratch(&mut self, input: &[u8], consumed: &mut usize) -> bool {
        while self.scratch_idx < self.scratch_need && *consumed < input.len() {
            self.scratch[self.scratch_idx as usize] = input[*consumed];
            self.scratch_idx += 1;
            *consumed += 1;
        }
        self.scratch_idx == self.scratch_need
    }

    fn begin_scratch(&mut self, need: u8) {
        self.scratch_idx = 0;
        self.scratch_need = need;
    }

    /// Forget everything the previous frame left behind. Frames are
    /// independent: each starts with an empty window, no Huffman / FSE
    /// tables to repeat, the initial repeat offsets, and its own content
    /// size and checksum. Buffers keep their allocations.
    fn begin_frame(&mut self) {
        self.single_segment = false;
        self.fcs_field_size = 0;
        self.dict_id_field_size = 0;
        self.has_content_checksum = false;
        self.window_size = 0;
        self.frame_content_size = None;
        self.decoded_size = 0;
        self.last_block = false;
        self.raw_remaining = 0;
        self.rle_remaining = 0;
        self.comp_total = 0;
        self.comp_buf.clear();
        self.hist_len = 0;
        self.history_emitted = 0;
        self.pend_lit_len = 0;
        self.pend_seqs.clear();
        self.pend_regen = 0;
        self.lit_state = LiteralsState::default();
        self.seq_state.reset();
        self.content_hash = Xxh64::new();
    }

    /// Where to go once a frame (or a Skippable_Frame) has been read to
    /// its last byte.
    fn end_frame(&mut self, skippable: bool) {
        if self.multi_frame {
            self.phase = DecPhase::BetweenFrames;
        } else if skippable {
            // A single-frame decoder still wants its one frame.
            self.phase = DecPhase::Magic;
            self.begin_scratch(4);
        } else {
            self.phase = DecPhase::Done;
        }
    }

    fn parse_fhd(&mut self) -> Result<(), Error> {
        let fhd = self.scratch[0];

        let reserved_bit = (fhd >> 3) & 1;
        if reserved_bit != 0 {
            return Err(self.poison(Error::Corrupt));
        }

        let dict_id_flag = fhd & 0b11;
        let cchk_flag = (fhd >> 2) & 1;
        let ss_flag = (fhd >> 5) & 1;
        let fcs_flag = (fhd >> 6) & 0b11;

        self.single_segment = ss_flag != 0;
        self.has_content_checksum = cchk_flag != 0;

        self.dict_id_field_size = match dict_id_flag {
            0 => 0,
            1 => 1,
            2 => 2,
            3 => 4,
            _ => unreachable!(),
        };

        // FCS_Field_Size lookup (RFC 8478 §3.1.1.1.4):
        // FCS_Flag | Single_Segment_Flag=0 | Single_Segment_Flag=1
        //    0    |          0            |          1
        //    1    |          2            |          2
        //    2    |          4            |          4
        //    3    |          8            |          8
        self.fcs_field_size = match fcs_flag {
            0 => {
                if self.single_segment {
                    1
                } else {
                    0
                }
            }
            1 => 2,
            2 => 4,
            3 => 8,
            _ => unreachable!(),
        };

        // We don't support Dictionary_ID lookup (no dictionary registry); we
        // still parse and skip the field for forward-compat with framed data
        // that names a dictionary it doesn't actually need (rare in practice;
        // most real frames using a dictionary cannot be decoded without it).
        // To keep behavior honest we reject any non-zero Dictionary_ID later.
        Ok(())
    }

    fn parse_window_descriptor(&mut self) -> Result<(), Error> {
        let wd = self.scratch[0];
        let exponent = ((wd >> 3) & 0x1F) as u32;
        let mantissa = (wd & 0x07) as u32;
        // RFC 8878 §3.1.1.1.2: windowLog = 10 + Exponent;
        // Window_Size = (1 << windowLog) + ((1 << windowLog) / 8) * Mantissa.
        // Max is (1 << 41) + 7 * (1 << 38), which fits a u64 comfortably.
        let base = 1u64 << (exponent + 10);
        let add = (base >> 3) * mantissa as u64;
        self.window_size = base + add;
        // RFC 8878 lets a decoder reject frames requesting more memory than it
        // is willing to commit; do so before decoding any block.
        if self.window_too_large() {
            return Err(self.poison(Error::Unsupported));
        }
        Ok(())
    }

    fn parse_dictionary_id(&mut self) -> Result<(), Error> {
        let mut id: u32 = 0;
        for i in 0..self.dict_id_field_size {
            id |= (self.scratch[i as usize] as u32) << (8 * i);
        }
        if id != 0 {
            // We have no dictionary registry; frames that name a specific
            // dictionary cannot be decoded.
            return Err(self.poison(Error::Unsupported));
        }
        Ok(())
    }

    fn parse_fcs(&mut self) -> Result<(), Error> {
        if self.fcs_field_size == 0 {
            self.frame_content_size = None;
            return Ok(());
        }
        let mut v: u64 = 0;
        for i in 0..self.fcs_field_size {
            v |= (self.scratch[i as usize] as u64) << (8 * i);
        }
        // RFC quirk: when FCS_Field_Size == 2, the field encodes
        // `frame_content_size - 256`.
        if self.fcs_field_size == 2 {
            v += 256;
        }
        self.frame_content_size = Some(v);
        // Single_Segment frames carry no Window_Descriptor; per RFC 8478
        // §3.1.1.1.2 the effective Window_Size equals Frame_Content_Size.
        // Apply the same hard cap so a single-segment bomb is rejected too.
        if self.single_segment {
            self.window_size = v;
            if self.window_too_large() {
                return Err(self.poison(Error::Unsupported));
            }
        }
        Ok(())
    }

    fn parse_block_header(&mut self) -> Result<DecPhase, Error> {
        // 3-byte little-endian.
        let bh = (self.scratch[0] as u32)
            | ((self.scratch[1] as u32) << 8)
            | ((self.scratch[2] as u32) << 16);
        let last = (bh & 1) != 0;
        let block_type = (bh >> 1) & 0b11;
        let block_size = (bh >> 3) & 0x1F_FFFF;
        self.last_block = last;

        // RFC 8878 §3.1.1.2.4: for every block type `Block_Size` is bounded
        // by Block_Maximum_Size. For Raw and Compressed blocks that is the
        // size on the wire; for an RLE_Block it is the regenerated size (the
        // block itself is one byte). The regenerated size of a
        // Compressed_Block is bounded separately, in
        // `decode_compressed_block`.
        if block_size as u64 > self.block_max_size() {
            return Err(self.poison(Error::Corrupt));
        }
        if block_type != 3 {
            self.reserve_history();
        }

        match block_type {
            0 => {
                // Raw_Block: `block_size` literal bytes follow.
                self.account_block(block_size as u64)?;
                self.raw_remaining = block_size;
                Ok(DecPhase::RawBlock)
            }
            1 => {
                // RLE_Block: 1 payload byte, expanded to `block_size` bytes.
                if block_size == 0 {
                    // An RLE block with size 0 makes no sense — still need
                    // to consume the byte? RFC implies size > 0 for RLE.
                    // Be defensive: treat as corrupt.
                    return Err(self.poison(Error::Corrupt));
                }
                self.account_block(block_size as u64)?;
                self.rle_remaining = block_size;
                Ok(DecPhase::RleByte)
            }
            2 => {
                // Compressed_Block: buffer `block_size` bytes, then decode.
                if block_size < 2 {
                    // Compressed blocks need at least a literals section
                    // header (1 byte) and a sequences-count byte. Anything
                    // smaller is malformed.
                    return Err(self.poison(Error::Corrupt));
                }
                self.comp_total = block_size;
                self.comp_buf.clear();
                Ok(DecPhase::CompressedBuffer)
            }
            3 => {
                // Reserved.
                Err(self.poison(Error::Corrupt))
            }
            _ => unreachable!(),
        }
    }

    /// Give the history its first allocation in one go, before the first
    /// block lands in it: the frame's window, its declared content size and
    /// [`INITIAL_HISTORY`], whichever is smallest. Growing it from nothing a
    /// block at a time instead costs a chain of reallocations, and a stream
    /// of RLE or raw blocks — which do little else — ran several times
    /// slower for it. Contiguous mode keeps no history.
    fn reserve_history(&mut self) {
        if self.mode == Mode::Contiguous || self.history.capacity() != 0 {
            return;
        }
        let window = usize::try_from(self.window_size).unwrap_or(usize::MAX);
        let content = self
            .frame_content_size
            .map_or(usize::MAX, |n| usize::try_from(n).unwrap_or(usize::MAX));
        self.history
            .reserve(window.min(content).min(INITIAL_HISTORY));
    }

    /// `Block_Maximum_Size` of the current frame (RFC 8878 §3.1.1.2.4):
    /// `min(Window_Size, 128 KiB)`. In a Single_Segment frame `Window_Size`
    /// is the Frame_Content_Size, so a frame declaring fewer than 128 KiB of
    /// content has a correspondingly smaller block limit (down to 0 for an
    /// empty frame, which can then only hold empty Raw_Blocks). This matches
    /// the reference decoder's `blockSizeMax = MIN(windowSize,
    /// ZSTD_BLOCKSIZE_MAX)`.
    ///
    /// Every frame sets `window_size` before its first block header: from the
    /// Window_Descriptor, or from the Frame_Content_Size that a
    /// Single_Segment frame always carries.
    fn block_max_size(&self) -> u64 {
        core::cmp::min(self.window_size, MAX_BLOCK_SIZE)
    }

    /// Room a Compressed_Block needs in the caller's buffer to be decoded
    /// straight into it in contiguous mode: `Block_Maximum_Size`, or what
    /// is left of `Frame_Content_Size` if that is less, since a block that
    /// would go past it is corrupt whatever the room. (With an output
    /// buffer of exactly the content size, the frame's last block would
    /// otherwise take the slower validate-then-write path.)
    fn direct_room(&self) -> usize {
        let left = self
            .frame_content_size
            .map_or(u64::MAX, |fcs| fcs.saturating_sub(self.decoded_size));
        core::cmp::min(self.block_max_size(), left) as usize
    }

    /// Account for a block that regenerates `regen` bytes and validate the
    /// running total against `Frame_Content_Size` when the header declared
    /// one: the content may never exceed it, and must equal it exactly once
    /// the last block is in. Called before any byte of the block is emitted,
    /// so a frame that lies about its size yields no output past the lie.
    /// `self.last_block` must already describe the block being accounted.
    fn account_block(&mut self, regen: u64) -> Result<(), Error> {
        self.decoded_size = self.decoded_size.saturating_add(regen);
        if let Some(fcs) = self.frame_content_size
            && (self.decoded_size > fcs || (self.last_block && self.decoded_size != fcs))
        {
            return Err(self.poison(Error::Corrupt));
        }
        Ok(())
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// The frame state machine, shared by both output modes.
    ///
    /// Output goes to `output[start..]`, and the returned
    /// `RawProgress::written` is the position reached in `output`, i.e.
    /// `start` plus the bytes written. The windowed path passes `start = 0`;
    /// the contiguous path passes the caller's `filled`, with
    /// `output[..start]` being everything decoded so far.
    fn run(&mut self, input: &[u8], output: &mut [u8], start: usize) -> Result<RawProgress, Error> {
        let contiguous = self.mode == Mode::Contiguous;
        let mut consumed = 0usize;
        let mut written = start;

        loop {
            let initial_consumed = consumed;
            let initial_written = written;

            match self.phase {
                DecPhase::Magic => {
                    if !self.fill_scratch(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    if self.scratch[..4] == MAGIC {
                        self.begin_frame();
                        self.phase = DecPhase::Fhd;
                        self.begin_scratch(1);
                    } else if self.scratch[0] & 0xF0 == 0x50
                        && self.scratch[1..4] == SKIPPABLE_MAGIC_HI3
                    {
                        // Skippable_Frame, magic 0x184D2A5?.
                        self.phase = DecPhase::SkippableSize;
                        self.begin_scratch(4);
                    } else {
                        return Err(self.poison(Error::BadHeader));
                    }
                }
                DecPhase::SkippableSize => {
                    if !self.fill_scratch(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.skip_remaining = u32::from_le_bytes(self.scratch[..4].try_into().unwrap());
                    self.phase = DecPhase::SkippableData;
                    // `continue`: an empty Skippable_Frame ends without
                    // consuming anything more, which the no-progress check
                    // below would take for a stall.
                    continue;
                }
                DecPhase::SkippableData => {
                    // The user data is dropped as it arrives; only the
                    // count of bytes still owed is kept.
                    let take = (input.len() - consumed).min(self.skip_remaining as usize);
                    consumed += take;
                    self.skip_remaining -= take as u32;
                    if self.skip_remaining != 0 {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.end_frame(true);
                    continue;
                }
                DecPhase::Fhd => {
                    if !self.fill_scratch(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.parse_fhd()?;
                    if self.single_segment {
                        // No Window_Descriptor.
                        if self.dict_id_field_size > 0 {
                            self.phase = DecPhase::DictionaryId;
                            self.begin_scratch(self.dict_id_field_size);
                        } else if self.fcs_field_size > 0 {
                            self.phase = DecPhase::FrameContentSize;
                            self.begin_scratch(self.fcs_field_size);
                        } else {
                            // FCS_Field_Size is always >= 1 when SS=1, so
                            // this branch is unreachable in well-formed
                            // input; defensively fall through to block read.
                            self.phase = DecPhase::BlockHeader;
                            self.begin_scratch(3);
                        }
                    } else {
                        self.phase = DecPhase::WindowDescriptor;
                        self.begin_scratch(1);
                    }
                }
                DecPhase::WindowDescriptor => {
                    if !self.fill_scratch(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.parse_window_descriptor()?;
                    if self.dict_id_field_size > 0 {
                        self.phase = DecPhase::DictionaryId;
                        self.begin_scratch(self.dict_id_field_size);
                    } else if self.fcs_field_size > 0 {
                        self.phase = DecPhase::FrameContentSize;
                        self.begin_scratch(self.fcs_field_size);
                    } else {
                        self.phase = DecPhase::BlockHeader;
                        self.begin_scratch(3);
                    }
                }
                DecPhase::DictionaryId => {
                    if !self.fill_scratch(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.parse_dictionary_id()?;
                    if self.fcs_field_size > 0 {
                        self.phase = DecPhase::FrameContentSize;
                        self.begin_scratch(self.fcs_field_size);
                    } else {
                        self.phase = DecPhase::BlockHeader;
                        self.begin_scratch(3);
                    }
                }
                DecPhase::FrameContentSize => {
                    if !self.fill_scratch(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.parse_fcs()?;
                    self.phase = DecPhase::BlockHeader;
                    self.begin_scratch(3);
                }
                DecPhase::BlockHeader => {
                    if !self.fill_scratch(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let next = self.parse_block_header()?;
                    self.phase = next;
                    if matches!(next, DecPhase::RleByte) {
                        self.begin_scratch(1);
                    }
                    // A zero-length Raw_Block (legal per spec) skips straight
                    // to the next block / end-of-frame.
                    if matches!(self.phase, DecPhase::RawBlock) && self.raw_remaining == 0 {
                        self.advance_after_block();
                    }
                }
                DecPhase::RawBlock => {
                    let in_avail = input.len() - consumed;
                    let out_avail = output.len() - written;
                    let n = core::cmp::min(
                        self.raw_remaining as usize,
                        core::cmp::min(in_avail, out_avail),
                    );
                    if n == 0 {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    output[written..written + n].copy_from_slice(&input[consumed..consumed + n]);
                    if self.has_content_checksum {
                        self.content_hash.update(&output[written..written + n]);
                    }
                    // Mirror into history so subsequent Compressed_Blocks can
                    // back-reference these bytes. (In contiguous mode they
                    // will read them from `output`.)
                    if !contiguous {
                        self.hist_append(&input[consumed..consumed + n]);
                    }
                    consumed += n;
                    written += n;
                    self.raw_remaining -= n as u32;
                    if self.raw_remaining == 0 {
                        self.advance_after_block();
                    }
                }
                DecPhase::RleByte => {
                    if !self.fill_scratch(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.rle_byte = self.scratch[0];
                    self.phase = DecPhase::RleEmit;
                }
                DecPhase::RleEmit => {
                    let out_avail = output.len() - written;
                    if out_avail == 0 {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let n = core::cmp::min(self.rle_remaining as usize, out_avail);
                    output[written..written + n].fill(self.rle_byte);
                    if self.has_content_checksum {
                        self.content_hash.update(&output[written..written + n]);
                    }
                    // Mirror into history.
                    if !contiguous {
                        self.hist_fill(self.rle_byte, n);
                    }
                    written += n;
                    self.rle_remaining -= n as u32;
                    if self.rle_remaining == 0 {
                        self.advance_after_block();
                    }
                }
                DecPhase::CompressedBuffer => {
                    let total = self.comp_total as usize;
                    let in_avail = input.len() - consumed;
                    // A block that is all in `input` is decoded from there;
                    // otherwise its `comp_total` bytes are accumulated in
                    // `comp_buf` first.
                    let direct = self.comp_buf.is_empty() && in_avail >= total;
                    if !direct {
                        let need = total - self.comp_buf.len();
                        let n = core::cmp::min(need, in_avail);
                        if n > 0 {
                            self.comp_buf.reserve(need);
                            self.comp_buf
                                .extend_from_slice(&input[consumed..consumed + n]);
                            consumed += n;
                        }
                    }
                    if direct || self.comp_buf.len() == total {
                        let buffered = core::mem::take(&mut self.comp_buf);
                        let block = if direct {
                            consumed += total;
                            &input[consumed - total..consumed]
                        } else {
                            &buffered[..]
                        };
                        if contiguous && output.len() - written >= self.direct_room() {
                            // Room for any valid block: decode it straight
                            // into the caller's buffer. Nothing counts as
                            // written until it is all decoded and validated.
                            let res = self.decode_compressed_block_into(block, output, written);
                            self.restore_comp_buf(buffered);
                            let end = match res {
                                Ok(end) => end,
                                Err(e) => return Err(self.poison(e)),
                            };
                            if self.has_content_checksum {
                                self.content_hash.update(&output[written..end]);
                            }
                            written = end;
                            self.advance_after_block();
                            continue;
                        }
                        // Decode the block: into history, or in contiguous
                        // mode as far as a validated sequence list.
                        let decoded = if contiguous {
                            self.prepare_compressed_block(block)
                        } else {
                            self.decode_compressed_block(block)
                        };
                        self.restore_comp_buf(buffered);
                        if let Err(e) = decoded {
                            return Err(self.poison(e));
                        }
                        self.phase = DecPhase::CompressedEmit;
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                DecPhase::CompressedEmit if contiguous => {
                    // Execute the pending block straight into the caller's
                    // buffer, all of it or none: with too little room left
                    // nothing is written and the block stays pending until
                    // the caller comes back with a longer buffer.
                    let regen = self.pend_regen;
                    if output.len() - written < regen {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let end = execute_sequences_into(
                        &self.pend_seqs,
                        &self.lits[..self.pend_lit_len],
                        output,
                        written,
                    );
                    debug_assert_eq!(end, written + regen);
                    if self.has_content_checksum {
                        self.content_hash.update(&output[written..end]);
                    }
                    written = end;
                    self.pend_lit_len = 0;
                    self.pend_seqs.clear();
                    self.pend_regen = 0;
                    self.advance_after_block();
                    continue;
                }
                DecPhase::CompressedEmit => {
                    // Drain freshly decoded bytes from history into output.
                    let out_avail = output.len() - written;
                    let pending = self.hist_len - self.history_emitted;
                    if pending == 0 {
                        // Block produced no output (legal for very small
                        // synthetic cases); advance.
                        self.advance_after_block();
                        continue;
                    }
                    if out_avail == 0 {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let n = core::cmp::min(pending, out_avail);
                    output[written..written + n].copy_from_slice(
                        &self.history[self.history_emitted..self.history_emitted + n],
                    );
                    if self.has_content_checksum {
                        self.content_hash.update(&output[written..written + n]);
                    }
                    self.history_emitted += n;
                    written += n;
                    if self.history_emitted == self.hist_len {
                        self.advance_after_block();
                    }
                }
                DecPhase::ContentChecksum => {
                    // The 4-byte trailer is the low 32 bits of XXH64 over the
                    // decompressed content (little-endian). Validate it against
                    // the running hash we fed at every emit site.
                    if !self.fill_scratch(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let expected = u32::from_le_bytes(self.scratch[..4].try_into().unwrap());
                    let actual = self.content_hash.digest() as u32;
                    if expected != actual {
                        return Err(self.poison(Error::ChecksumMismatch));
                    }
                    self.end_frame(false);
                    continue;
                }
                DecPhase::BetweenFrames => {
                    if consumed >= input.len() {
                        // No byte to inspect. The caller may hand us
                        // another frame in a later call, or call
                        // `raw_finish` to settle into `Done`.
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    if starts_frame(input[consumed]) {
                        // Another frame (or Skippable_Frame) follows. The
                        // byte stays in `input` for the `Magic` phase,
                        // which holds it to the full 4-byte magic: from
                        // here on anything else is an error.
                        self.phase = DecPhase::Magic;
                        self.begin_scratch(4);
                    } else {
                        // Not ours: the stream ended with the previous
                        // frame and these are trailing bytes, left
                        // unconsumed.
                        self.phase = DecPhase::Done;
                    }
                    // `continue` past the no-progress check below: the
                    // transition is real though no byte was consumed.
                    continue;
                }
                DecPhase::Done => {
                    // Report completion so the bridge yields
                    // `Status::StreamEnd`. This is terminal, and trailing
                    // bytes stay unconsumed so the caller can see where
                    // the Zstandard data stops.
                    // Reporting `false` here left a frame with trailing bytes
                    // returning `OutputFull` with nothing consumed and nothing
                    // written, spinning any caller that loops until StreamEnd.
                    return Ok(RawProgress {
                        consumed,
                        written,
                        done: true,
                    });
                }
            }

            if consumed == initial_consumed && written == initial_written {
                return Ok(RawProgress {
                    consumed,
                    written,
                    done: matches!(self.phase, DecPhase::Done),
                });
            }
        }
    }
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        if self.mode != Mode::Windowed {
            if self.mode == Mode::Contiguous {
                // The stream so far lives in the caller's contiguous buffer;
                // there is no history here to continue from.
                return Err(Error::Unsupported);
            }
            self.mode = Mode::Windowed;
        }
        self.run(input, output, 0)
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        let empty: [u8; 0] = [];
        let p = self.raw_decode(&empty, output)?;
        match self.phase {
            DecPhase::Done | DecPhase::BetweenFrames => {
                // BetweenFrames with no more input: the stream ended
                // cleanly at a frame boundary. Promote to Done so later
                // calls are idempotent.
                self.phase = DecPhase::Done;
                Ok(RawProgress {
                    consumed: 0,
                    written: p.written,
                    done: true,
                })
            }
            // If we're still in RLE_Emit and the output filled up, we owe
            // more bytes — not done yet, no error.
            DecPhase::RleEmit | DecPhase::CompressedEmit => Ok(RawProgress {
                consumed: 0,
                written: p.written,
                done: false,
            }),
            _ => Err(self.poison(Error::UnexpectedEnd)),
        }
    }

    fn raw_reset(&mut self) {
        // Configuration survives a reset, and so do the buffers' allocations
        // (their content is dead: every length that matters starts at 0), so
        // a decoder reused for stream after stream does not page in a fresh
        // window each time.
        let history = core::mem::take(&mut self.history);
        let comp_buf = core::mem::take(&mut self.comp_buf);
        let lits = core::mem::take(&mut self.lits);
        let pend_seqs = core::mem::take(&mut self.pend_seqs);
        let mut seq_state = core::mem::take(&mut self.seq_state);
        seq_state.reset();
        *self = Self::with_config(DecoderConfig {
            max_window_size: self.max_window_size,
            multi_frame: self.multi_frame,
        });
        self.history = history;
        self.comp_buf = comp_buf;
        self.comp_buf.clear();
        self.lits = lits;
        self.pend_seqs = pend_seqs;
        self.pend_seqs.clear();
        self.seq_state = seq_state;
    }
}

impl Decoder {
    /// Append delivered bytes to the history. Past the initialised part the
    /// vector grows by the bytes themselves, not by zeros first.
    fn hist_append(&mut self, bytes: &[u8]) {
        let at = self.hist_len;
        let end = at + bytes.len();
        if self.history.len() < end {
            self.history.truncate(at);
            self.history.extend_from_slice(bytes);
        } else {
            self.history[at..end].copy_from_slice(bytes);
        }
        self.hist_len = end;
        self.history_emitted = end;
    }

    /// Append `n` delivered copies of `byte` to the history.
    fn hist_fill(&mut self, byte: u8, n: usize) {
        let at = self.hist_len;
        let end = at + n;
        if self.history.len() < end {
            self.history.truncate(at);
            self.history.resize(end, byte);
        } else {
            self.history[at..end].fill(byte);
        }
        self.hist_len = end;
        self.history_emitted = end;
    }

    /// Hand `comp_buf`'s allocation back, emptied, for the next block.
    fn restore_comp_buf(&mut self, mut buf: Vec<u8>) {
        buf.clear();
        self.comp_buf = buf;
    }

    /// Decode the Compressed_Block `block` into the history, where
    /// `CompressedEmit` drains it from. Later blocks reference it there.
    fn decode_compressed_block(&mut self, block: &[u8]) -> Result<(), Error> {
        // Per RFC 8478 §3.1.1.2 a single Compressed_Block decodes to at most
        // Block_Maximum_Size = min(Window_Size, 128 KiB): the history gets
        // that much room (plus copy slack) and the block is held to it, so a
        // malicious block (e.g. RLE_Mode FSE tables emitting huge
        // match-lengths from cheap sequences) can't expand it.
        let block_max = self.block_max_size() as usize;
        let need = self.hist_len + block_max + WILDCOPY_SLACK;
        if self.history.len() < need {
            self.history.resize(need, 0);
        }
        let start = self.hist_len;
        let mut history = core::mem::take(&mut self.history);
        let end = self.decode_compressed_block_into(block, &mut history, start);
        self.history = history;
        self.hist_len = end?;
        Ok(())
    }

    /// Decode the Compressed_Block `block` into `out[pos..]`, with
    /// `out[..pos]` holding this frame's output so far (or, for the history,
    /// at least its last `Window_Size` bytes), and account for it against
    /// Frame_Content_Size. Returns the position after the block. `out` must
    /// have room for `Block_Maximum_Size` bytes at `pos`; bytes past the
    /// block are scratch.
    fn decode_compressed_block_into(
        &mut self,
        block: &[u8],
        out: &mut [u8],
        pos: usize,
    ) -> Result<usize, Error> {
        let end = self.decode_block_body(block, out, pos)?;
        // Frame_Content_Size check, before any of this block is emitted.
        self.account_block((end - pos) as u64)?;
        Ok(end)
    }

    fn decode_block_body(
        &mut self,
        block: &[u8],
        out: &mut [u8],
        pos: usize,
    ) -> Result<usize, Error> {
        // 1. Literals section.
        let lit = decode_literals(block, &mut self.lit_state, &mut self.lits)?;
        let seq_data = block.get(lit.consumed..).ok_or(Error::Corrupt)?;
        // The frame's bytes before this block: all of `out[..pos]` in the
        // history (trimmed to no less than the window, which bounds offsets
        // anyway), the frame's own share of the caller's buffer otherwise.
        let frame_start = if self.mode == Mode::Contiguous {
            usize::try_from(self.decoded_size)
                .ok()
                .and_then(|d| pos.checked_sub(d))
                .ok_or(Error::Corrupt)?
        } else {
            0
        };
        // 2 + 3. Sequences, executed as they are decoded. RFC 8878 §3.1.1.4:
        // offsets must stay within Window_Size.
        let max_offset = usize::try_from(self.window_size).unwrap_or(usize::MAX);
        let max_block_output = self.block_max_size() as usize;
        decode_execute(
            seq_data,
            &mut self.seq_state,
            &self.lits,
            lit.regenerated,
            ExecTarget {
                out,
                pos,
                frame_start,
                max_offset,
                max_block_output,
            },
        )
    }

    /// Contiguous-mode counterpart of [`Self::decode_compressed_block`]:
    /// decode the literals and the sequence list of the block `block`
    /// and validate them exactly as execution into a history would — block
    /// size, literal bounds, every offset against the frame's start and its
    /// window, then Frame_Content_Size — leaving them pending for
    /// `CompressedEmit` to execute into the caller's buffer once it has
    /// `pend_regen` bytes of room. Nothing is written here, so a block that
    /// does not fit yet costs no output and no second copy.
    fn prepare_compressed_block(&mut self, block: &[u8]) -> Result<(), Error> {
        let lit = decode_literals(block, &mut self.lit_state, &mut self.lits)?;
        let after_lit = lit.consumed;
        if after_lit > block.len() {
            return Err(Error::Corrupt);
        }
        let seqs = decode_sequences(&block[after_lit..], &mut self.seq_state)?;
        // Every earlier block of this frame is already in the caller's
        // buffer, so `decoded_size` is how far back a match may reach before
        // it would leave the frame; `window_size` bounds it as well.
        let regen = measure_sequences(
            &seqs,
            lit.regenerated,
            self.decoded_size,
            self.block_max_size() as usize,
            self.window_size,
        )?;
        self.account_block(regen as u64)?;
        self.pend_lit_len = lit.regenerated;
        self.pend_seqs = seqs;
        self.pend_regen = regen;
        Ok(())
    }

    /// Drop history older than `Window_Size` once every decoded byte has been
    /// delivered, so memory stays bounded by the window rather than the total
    /// decoded size. The prefix is only discarded once it exceeds a slack
    /// (see [`history_slack`]), amortising the memmove to O(1) per byte.
    fn trim_history(&mut self) {
        if self.history_emitted != self.hist_len {
            return;
        }
        let window = usize::try_from(self.window_size).unwrap_or(usize::MAX);
        let excess = self.hist_len.saturating_sub(window);
        if excess > history_slack(window) {
            self.history.copy_within(excess..self.hist_len, 0);
            self.hist_len -= excess;
            self.history_emitted = self.hist_len;
        }
    }

    /// Called after a block body has been fully consumed/emitted. Transitions
    /// either to the next block header, the optional content checksum, or
    /// the end of the frame.
    fn advance_after_block(&mut self) {
        self.trim_history();
        if self.last_block {
            if self.has_content_checksum {
                self.phase = DecPhase::ContentChecksum;
                self.begin_scratch(4);
            } else {
                self.end_frame(false);
            }
        } else {
            self.phase = DecPhase::BlockHeader;
            self.begin_scratch(3);
        }
    }
}

impl Decoder {
    /// Checks common to both [`ContiguousDecoder`] calls; commits the
    /// stream to contiguous mode.
    fn enter_contiguous(&mut self, output_len: usize, filled: usize) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        // Mixing the two modes, or a `filled` that is not what this decoder
        // wrote: the caller's buffer is not the history we need.
        if self.mode == Mode::Windowed || filled > output_len || filled as u64 != self.contig_total
        {
            return Err(Error::Unsupported);
        }
        if self.mode == Mode::Unset {
            // A history kept from before a reset is no use here.
            self.history = Vec::new();
        }
        self.mode = Mode::Contiguous;
        Ok(())
    }
}

/// Decoding with the caller's buffer as the window.
///
/// In this mode the decoder keeps **no history**: Raw and RLE blocks are
/// written straight into `output[filled..]`, and a Compressed_Block's
/// sequences are executed there too, literals copied in and matches copied
/// from `output[..pos]`. What it still holds is one block's worth of state
/// (the compressed block, at most 128 KiB, its decoded literals and its
/// sequence list) plus the entropy tables — nothing that grows with
/// `Window_Size`.
///
/// * **Same streams, same errors.** Frames, concatenated and skippable
///   frames, [`DecoderConfig::multi_frame`], trailing bytes, checksums and
///   every validity rule are those of [`Decoder::decode`](crate::Decoder):
///   the frame state machine is shared and only the sink differs. In
///   particular a match may reach neither before the first byte of its own
///   frame nor further back than the frame's `Window_Size`, although the
///   bytes are there in `output`.
/// * **[`DecoderConfig::max_window_size`] is not applied.** It bounds the
///   memory a frame can make the decoder allocate, and here that is nothing;
///   a frame declaring a multi-gigabyte window decodes with the same small
///   footprint. (The output itself is the caller's to bound.)
/// * **A Compressed_Block is written whole or not at all.** If `output` has
///   less room than the block regenerates (at most 128 KiB), the call
///   returns [`Status::OutputFull`] having written nothing of it, even
///   though some room is left; call again with a longer buffer. So with a
///   buffer of exactly the decoded size `OutputFull` is never returned, and
///   a buffer of unknown final size should grow by at least 128 KiB at a
///   time to avoid repeated calls.
/// * Calling `decode` / `finish` on a stream started here, or the reverse,
///   or passing a `filled` that is not the total this decoder has written
///   since the last reset, is [`Error::Unsupported`]; the decoder's state
///   is left as it was. [`reset`](crate::Decoder::reset) allows either mode
///   again.
impl ContiguousDecoder for Decoder {
    fn decode_contiguous(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        filled: usize,
    ) -> Result<(Progress, Status), Error> {
        self.enter_contiguous(output.len(), filled)?;
        let p = self.run(input, output, filled)?;
        let written = p.written - filled;
        self.contig_total += written as u64;
        let status = if p.done {
            Status::StreamEnd
        } else {
            match self.phase {
                // A decoded block, or the rest of an RLE run, is waiting
                // for room.
                DecPhase::CompressedEmit | DecPhase::RleEmit => Status::OutputFull,
                // A Raw_Block stops on whichever side ran out first.
                _ if p.consumed < input.len() => Status::OutputFull,
                _ => Status::InputEmpty,
            }
        };
        Ok((
            Progress {
                consumed: p.consumed,
                written,
            },
            status,
        ))
    }

    fn finish_contiguous(
        &mut self,
        output: &mut [u8],
        filled: usize,
    ) -> Result<(Progress, Status), Error> {
        self.enter_contiguous(output.len(), filled)?;
        let p = self.run(&[], output, filled)?;
        let written = p.written - filled;
        self.contig_total += written as u64;
        let status = match self.phase {
            DecPhase::Done | DecPhase::BetweenFrames => {
                self.phase = DecPhase::Done;
                Status::StreamEnd
            }
            // Output still owed: not done yet, no error.
            DecPhase::RleEmit | DecPhase::CompressedEmit => Status::OutputFull,
            _ => return Err(self.poison(Error::UnexpectedEnd)),
        };
        Ok((
            Progress {
                consumed: 0,
                written,
            },
            status,
        ))
    }
}
