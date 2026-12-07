//! Streaming Zstandard encoder.
//!
//! Emits a single Zstd frame whose body is one or more blocks. Per block we
//! pick the smallest of three encodings:
//!
//! - `RLE_Block` (Block_Type=1) when every byte of the pending block is the
//!   same — costs just one payload byte regardless of block size.
//! - `Compressed_Block` (Block_Type=2): runs the LZ77 match finder — the
//!   single-table one ([`crate::zstd::fast`]) at level 1 and below, the
//!   double-fast one ([`crate::zstd::dfast`]) at levels 2 and 3, the
//!   hash-chain one ([`crate::zstd::matcher`]) above — to produce
//!   literals and sequences. Literals are
//!   coded as `Compressed_Literals_Block` (fresh canonical Huffman tree
//!   built per block, encoded via direct nibble-packed weight encoding) or
//!   `Treeless_Literals_Block` (reusing the previous block's tree when its
//!   alphabet covers the current literals and skipping the tree saves
//!   bytes), with the 1-stream layout for ≤1023 literals and the 4-stream
//!   layout otherwise. Sequence tables (LL, OF, ML) are each independently
//!   chosen between Predefined_Mode and FSE_Compressed_Mode based on
//!   estimated FSE-bitstream byte count + custom-table header overhead.
//! - `Raw_Block` (Block_Type=0) when neither of the above wins.
//!
//! Offsets are encoded with repeat-offset awareness: when a match's distance
//! equals one of the three most recent distinct distances, we emit
//! `offset_value ∈ 1..=3` rather than `distance + 3`, with the
//! `literal_length == 0` shifting rule per RFC 8478 §3.1.1.5. The
//! `prev_offsets` ring is carried across blocks.
//!
//! Frame layout we emit:
//! - 4 bytes magic (`0x28 0xB5 0x2F 0xFD`)
//! - Frame header, written when the first block is emitted:
//!   - single-block frames (whole input ≤ 128 KiB, known at `finish`):
//!     Frame_Header_Descriptor with `Single_Segment_Flag` set followed by
//!     `Frame_Content_Size` (1, 2 or 4 bytes), so decoders know the exact
//!     decompressed size;
//!   - otherwise: Frame_Header_Descriptor = `0x00` and a Window_Descriptor
//!     giving the level's window: libzstd's 512 KiB, 1 MiB and 2 MiB at
//!     levels ≤ 1, 2 and 3 (whose match finders keep their distances within
//!     it), 16 MiB (`0x70`) above. The actual block ceiling is 128 KiB
//!     (RFC 8478 cap).
//! - One or more blocks; the last carries `Last_Block = 1`.
//!
//! `flush` closes the current partial block as a non-last block, so the
//! bytes emitted so far decode to everything given to the encoder. A frame
//! that has been flushed before its first full block uses the windowed
//! header (its size is no longer known when that header is written).
//! `Flush::Full` also drops the match window so later blocks never reference
//! pre-flush data.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Flush, RawEncoder, RawProgress};
use crate::zstd::dfast::{DfastParams, DoubleFast};
use crate::zstd::encoder_fse::{
    DEFAULT_LL_ACCURACY_LOG, DEFAULT_LL_COUNTS, DEFAULT_ML_ACCURACY_LOG, DEFAULT_ML_COUNTS,
    DEFAULT_OF_ACCURACY_LOG, DEFAULT_OF_COUNTS, FseEncoder, build_normalised_counts,
    encode_fse_table_header,
};
use crate::zstd::encoder_huffman::{
    HuffLengths, append_huff_stream, build_huff_encoder, build_huff_lengths,
    encode_huff_tree_direct, encode_huff_tree_fse, histogram, lengths_to_weights, predicted_bits,
};
use crate::zstd::encoder_seq::{
    BIT_MASK, LL_BITS, ML_BITS, encode_sequence_count, ll_code, ll_code_fast, ml_code,
    ml_code_fast, of_code,
};
use crate::zstd::fast::Fast;
use crate::zstd::matcher::{MAX_MATCH, MIN_MATCH, MatchFinder};

const MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
const FHD: u8 = 0x00;
/// Window_Log advertised by the levels whose match finders do not bound
/// their distances themselves (4 and up): 24, a 16 MiB window. RFC 8478 caps
/// block size at min(Window_Size, 128 KiB), so the effective block ceiling
/// is 128 KiB.
const WIDE_WINDOW_LOG: u8 = 24;

/// Block size threshold. We emit one block per [`BLOCK_SIZE`] bytes (or
/// whatever's left at `finish` time). 128 KiB is the per-block ceiling; using
/// the max size amortises the literal-section and FSE-table overhead across
/// more sequences per block.
const BLOCK_SIZE: usize = 128 * 1024;

// ─── compression level ──────────────────────────────────────────────────

/// Tunables for the Zstandard encoder.
///
/// `level` controls the speed/ratio trade-off, following Zstandard's own
/// [`MIN_LEVEL`]`..=`[`MAX_LEVEL`] range (`-131072..=22`) with a default of
/// [`DEFAULT_LEVEL`] (`3`):
///
/// - Negative levels are libzstd's "fast" levels (`zstd --fast=N` is level
///   `-N`). They use level 1's match-finder settings plus an *acceleration*
///   of `-level`: after a miss the parser skips ahead by a stride that grows
///   with the acceleration and with the length of the current literal run,
///   so the more negative the level, the faster the encoder gets through
///   poorly-compressible input and the lower the ratio.
/// - `0` means "default" (level 3), as in libzstd.
/// - Level 1 uses a single-table match finder (zstd's `fast` strategy): one
///   position table keyed on the next 6 bytes, one probe per position plus
///   a repeat-offset probe, and a 512 KiB window.
/// - Levels 2 and 3 use a "double fast" match finder (zstd's `dfast`
///   strategy): two position tables keyed on the next 8 and 5 bytes, one
///   probe each per position and no chains, plus a repeat-offset probe;
///   level 3 has bigger tables. Their windows are 1 and 2 MiB.
/// - Levels 4..=9 grow the chain budget and nice cutoff to find better
///   matches at a moderate CPU cost (`greedy`/`lazy`/`lazy2` territory).
/// - Levels 10..=19 walk deep chains and use a very high nice cutoff
///   (`btlazy2`-ish behaviour without the actual binary-tree match finder).
/// - Levels 20..=22 max out the chain budget (`btopt`/`btultra` territory).
///   Our encoder still uses a hash chain, so the upside saturates well below
///   the reference encoder's at those levels — but the size relation
///   `level=9 ≤ level=1` continues to hold.
///
/// Values outside the range are clamped at encoder construction time rather
/// than rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderConfig {
    /// Compression level in [`MIN_LEVEL`]`..=`[`MAX_LEVEL`]
    /// (`-131072..=22`); `0` selects [`DEFAULT_LEVEL`]. Defaults to `3`.
    /// Signed, like libzstd's `int compressionLevel`, so the negative "fast"
    /// levels are expressible.
    pub level: i32,
}

/// Lowest accepted level, libzstd's `ZSTD_minCLevel()` (`-(1 << 17)`).
pub const MIN_LEVEL: i32 = -(1 << 17);
/// Highest accepted level, libzstd's `ZSTD_maxCLevel()`.
pub const MAX_LEVEL: i32 = 22;
/// Level used when [`EncoderConfig::level`] is `0`, libzstd's
/// `ZSTD_CLEVEL_DEFAULT`.
pub const DEFAULT_LEVEL: i32 = 3;

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            level: DEFAULT_LEVEL,
        }
    }
}

/// Internal expansion of [`EncoderConfig::level`] into the match-finder
/// tuning knobs the LZ77 pass actually consults. Mirrors the shape of the
/// reference Zstandard `ZSTD_compressionParameters` table: higher levels
/// walk deeper chains and accept longer matches before bailing out.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LevelParams {
    /// Clamped compression level (1..=22; negative levels map to 1).
    /// Retained so the parser can gate behaviour (e.g. the
    /// statistics-driven repricing passes) on it.
    pub level: u8,
    /// Acceleration of the negative "fast" levels (`-level`); 0 for levels
    /// ≥ 1. Mirrors libzstd's use of `targetLength` as the `fast` strategy's
    /// step size: on a miss the greedy parser advances by [`miss_step`]
    /// instead of one byte, and only the probed positions are indexed.
    pub accel: usize,
    /// Maximum number of hash-chain links the match finder walks per probe.
    pub max_chain: usize,
    /// Length at which the match finder stops looking for a longer candidate.
    pub nice_match: usize,
    /// When true, the parser uses lazy match selection: after finding a
    /// match at `pos` it also probes `pos+1`, and may emit a literal and
    /// take the later match if it's meaningfully longer. Mirrors zstd's
    /// `lazy`/`lazy2` strategies (we do single-step lookahead only).
    pub lazy_search: bool,
    /// When true, the parser runs a price-based optimal parse (forward DP over
    /// the whole block) instead of greedy/lazy. Enabled at high levels where
    /// the extra CPU is acceptable. Mirrors zstd's `btopt`/`btultra`.
    pub optimal: bool,
    /// Table sizes of the double-fast matcher, which levels 2 and 3 use
    /// instead of the hash chain.
    pub dfast: Option<DfastParams>,
    /// Level 1 and the negative levels use the single-table
    /// [`crate::zstd::fast`] matcher.
    pub fast: bool,
    /// For the levels whose match finders keep every distance within a
    /// window of their own (`fast` and `dfast`), that window's log2: the
    /// frame advertises it, so decoders need only that much history.
    /// `None` for the others, which advertise [`WIDE_WINDOW_LOG`] and stay
    /// inside it by trimming their history to [`MATCH_WINDOW`].
    pub window_log: Option<u8>,
}

/// Lowest level at which the optimal parser is used.
const OPTIMAL_LEVEL: u8 = 13;

/// Per-position hash-chain depth cap for the optimal parser, by level. The DP
/// visits every position, so an uncapped chain (up to 16384 at level 22) makes
/// each block quadratic; this bound keeps encode time in the single-digit
/// seconds while preserving nearly all of the ratio (the DP's win comes mostly
/// from cross-block matching and length/repeat pricing, not from exhaustive
/// chain walks — beyond ~256 links the marginal ratio is < 1%).
fn optimal_chain_cap(level: u8) -> usize {
    match level {
        0..=15 => 128,
        16..=19 => 256,
        // 20..=22: spend more chain budget for the top presets.
        _ => 384,
    }
}

impl LevelParams {
    /// Clamp `level` to [`MIN_LEVEL`]`..=`[`MAX_LEVEL`] and expand to
    /// match-finder tuning. The table broadly tracks zstd's reference presets
    /// but doesn't try to reproduce them exactly — the strategy here is
    /// single-table greedy parsing at level 1, double-fast greedy parsing at
    /// levels 2 and 3, hash-chain lazy parsing
    /// from level 4 and an optimal parse from level 13. Repeat-offset
    /// checks fire at every level (they're cheap enough that even level 1
    /// can afford them). `0` is the default level; a
    /// negative level is level 1 with an acceleration of `-level`, as in
    /// libzstd.
    pub(crate) fn from_level(level: i32) -> Self {
        let level = match level {
            0 => DEFAULT_LEVEL,
            l => l.clamp(MIN_LEVEL, MAX_LEVEL),
        };
        let accel = if level < 0 {
            level.unsigned_abs() as usize
        } else {
            0
        };
        let level = level.max(1) as u8;
        // Lazy parsing kicks in at level 4 — matches zstd's reference table
        // where `lazy` strategies start at level 4.
        let lazy_search = level >= 4;
        let optimal = level >= OPTIMAL_LEVEL;
        let (max_chain, nice_match) = match level {
            1 => (4, 8),
            2 => (8, 12),
            3 => (16, 16),
            4 => (24, 24),
            5 => (32, 32),
            6 => (48, 48),
            7 => (64, 64),
            8 => (96, 96),
            9 => (128, 128),
            10 => (192, 160),
            11 => (256, 192),
            12 => (384, 224),
            13 => (512, 256),
            14 => (768, 384),
            15 => (1024, 512),
            16 => (1536, 768),
            17 => (2048, 1024),
            18 => (3072, 1536),
            19 => (4096, 2048),
            20 => (6144, 3072),
            21 => (8192, 4096),
            // 22 (and clamp-from-above)
            _ => (16384, super::matcher::MAX_MATCH),
        };
        let fast = level == 1;
        // libzstd's window sizes for these levels (inputs of unknown or
        // large size): 512 KiB, 1 MiB, 2 MiB.
        let window_log = match level {
            1 => Some(19),
            2 => Some(20),
            3 => Some(21),
            _ => None,
        };
        let dfast = match level {
            2 => Some(DfastParams {
                long_log: 16,
                short_log: 15,
            }),
            3 => Some(DfastParams {
                long_log: 17,
                short_log: 16,
            }),
            _ => None,
        };
        Self {
            level,
            accel,
            max_chain,
            nice_match,
            lazy_search,
            optimal,
            dfast,
            fast,
            window_log,
        }
    }
}

impl LevelParams {
    /// Window_Log the frame header advertises.
    fn advertised_window_log(&self) -> u8 {
        self.window_log.unwrap_or(WIDE_WINDOW_LOG)
    }

    /// Longest distance the match finder may use.
    fn max_distance(&self) -> usize {
        match self.window_log {
            Some(log) => 1 << log,
            None => MATCH_WINDOW,
        }
    }

    /// History retained in front of the block being compressed, and how
    /// far it may grow past that before its front is cut.
    fn history_bounds(&self) -> (usize, usize) {
        match self.window_log {
            // Small windows: cut once per window's worth of input, which
            // keeps the buffer (and the pages it touches) small and the
            // memmove at one byte per byte of input.
            Some(log) => (1 << log, 1 << log),
            None => (MATCH_WINDOW, WINDOW_SLACK),
        }
    }
}

/// Literal-run length (log2) per which the miss stride of the negative levels
/// grows by one more acceleration step — libzstd's `kSearchStrength`.
const SEARCH_STRENGTH: u32 = 8;

/// Bytes to advance after a failed probe, given acceleration `accel` and a
/// current literal run of `run` bytes. Levels ≥ 1 (`accel` 0) step one byte,
/// plus one more per 256 bytes of unmatched run: inside text every miss is
/// followed by a match within a few bytes and the step stays 1, while an
/// incompressible stretch is crossed in ever larger strides instead of being
/// searched exhaustively (libzstd's greedy/lazy parsers grow their step the
/// same way, by `(ip - anchor) >> kSearchStrength`). A negative level steps
/// `1 + accel` bytes, plus `accel` more per 256 bytes of run.
#[inline]
fn miss_step(accel: usize, run: usize) -> usize {
    if accel == 0 {
        1 + (run >> SEARCH_STRENGTH)
    } else {
        1 + accel.saturating_mul(1 + (run >> SEARCH_STRENGTH))
    }
}

/// Window the encoder retains as match context across blocks at the levels
/// without a window of their own. The frame advertises a 16 MiB window
/// ([`WIDE_WINDOW_LOG`]), so back-references up to this many
/// bytes are spec-legal and `zstd -d` will accept them. We cap the *retained*
/// history at 8 MiB to bound encoder memory and the per-block re-index cost;
/// real inputs rarely benefit from references beyond a few MiB and the cap
/// keeps total work near-linear.
const MATCH_WINDOW: usize = 8 * 1024 * 1024;

/// How far the retained history may grow past [`MATCH_WINDOW`] before its
/// front is cut. Cutting shifts every position, so the match finder's tables
/// are rebased (one pass over them); doing it once per 2 MiB of input rather
/// than once per block keeps that cost, and the memmove, amortised O(1) per
/// byte. Distances stay below `MATCH_WINDOW + SLACK + BLOCK_SIZE`, well inside
/// the advertised 16 MiB window.
const WINDOW_SLACK: usize = 2 * 1024 * 1024;

/// Streaming Zstandard encoder.
pub struct Encoder {
    state: State,
    /// Match context retained from already-emitted blocks (the sliding window)
    /// followed by the input pending block emission: `window[..block_start]`
    /// is history, `window[block_start..]` the block being buffered.
    /// Back-references in the current block may point anywhere in the
    /// history, giving cross-block matching over at least [`MATCH_WINDOW`]
    /// bytes. One buffer, so a block is compressed in place: no per-block
    /// copy of the history.
    window: Vec<u8>,
    /// Start of the pending block in `window`.
    block_start: usize,
    /// Output bytes ready to drain into the caller's buffer.
    out_buf: Vec<u8>,
    /// Cursor into `out_buf`.
    out_idx: usize,
    /// Reusable matcher over `window`, so that back-references in the current
    /// block can reach into earlier blocks (cross-block matching within the
    /// advertised window). Its chains persist across blocks.
    matcher: MatchFinder,
    /// The double-fast matcher of the low levels, built on first use (the
    /// hash-chain `matcher` then stays empty).
    dfast: Option<DoubleFast>,
    /// Sequences and literals of the block being compressed by `fast` or
    /// `dfast`, kept to reuse its allocations.
    seq_store: SeqStore,
    /// Per-sequence codes for the entropy stage of those blocks.
    code_scratch: CodeScratch,
    /// The single-table matcher of level 1 and below, built on first use.
    fast: Option<Fast>,
    /// Have we written the frame header yet?
    header_written: bool,
    /// Repeat-offset ring (last three distinct match distances), carried across
    /// blocks. Initial state per RFC 8478 §3.1.1.5: `[1, 4, 8]`.
    prev_offsets: [u32; 3],
    /// The entropy tables of the last compressed block, which the next one
    /// may repeat instead of describing its own.
    carry: EntropyCarry,
    /// Match-finder tuning derived from [`EncoderConfig::level`]. Persisted
    /// across `reset` since configuration is meant to survive resets.
    params: LevelParams,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    /// Accepting new input and accumulating into `pending`.
    Accepting,
    /// `out_buf[out_idx..]` is being drained into the caller's output.
    Draining { last: bool },
    /// All output drained; the codec is fully finished.
    Done,
}

impl Encoder {
    /// Build an encoder at the default compression level (3).
    pub fn new() -> Self {
        Self::with_config(EncoderConfig::default())
    }

    /// Build an encoder with explicit configuration. `config.level` is
    /// clamped to [`MIN_LEVEL`]`..=`[`MAX_LEVEL`] internally — out-of-range
    /// values are snapped to the nearest valid level rather than rejected —
    /// and `0` selects [`DEFAULT_LEVEL`].
    pub fn with_config(config: EncoderConfig) -> Self {
        Self {
            state: State::Accepting,
            window: Vec::with_capacity(BLOCK_SIZE),
            block_start: 0,
            out_buf: Vec::new(),
            out_idx: 0,
            matcher: MatchFinder::new(BLOCK_SIZE),
            dfast: None,
            seq_store: SeqStore::new(),
            code_scratch: CodeScratch::default(),
            fast: None,
            header_written: false,
            prev_offsets: [1, 4, 8],
            carry: EntropyCarry::default(),
            params: LevelParams::from_level(config.level),
        }
    }

    /// Append the frame header to `out_buf`.
    ///
    /// The header is deferred until the first block is emitted. When the
    /// whole input is known by then — `finish` was reached before a single
    /// block filled up, i.e. the frame is one block of at most 128 KiB —
    /// `content_size` is `Some` and we write a Single_Segment frame carrying
    /// Frame_Content_Size (RFC 8878 §3.1.1.1.4): decoders learn the exact
    /// output size up front and Window_Size becomes that size. Otherwise the
    /// size is unknown and we advertise the level's window instead
    /// ([`LevelParams::advertised_window_log`]).
    fn write_frame_header(&mut self, content_size: Option<u64>) {
        self.out_buf.extend_from_slice(&MAGIC);
        match content_size {
            None => {
                self.out_buf.push(FHD);
                // Window_Descriptor: Exponent = Window_Log - 10, Mantissa 0.
                self.out_buf
                    .push((self.params.advertised_window_log() - 10) << 3);
            }
            Some(n) => {
                // FHD: Single_Segment_Flag (bit 5) set, FCS_Flag in bits 7-6.
                // With Single_Segment set, FCS_Flag 0 means a 1-byte field.
                const SS: u8 = 1 << 5;
                if n <= 0xFF {
                    self.out_buf.push(SS);
                    self.out_buf.push(n as u8);
                } else if n <= 0xFFFF + 256 {
                    // 2-byte field stores `size - 256`.
                    self.out_buf.push(SS | (1 << 6));
                    self.out_buf
                        .extend_from_slice(&((n - 256) as u16).to_le_bytes());
                } else if n <= u64::from(u32::MAX) {
                    self.out_buf.push(SS | (2 << 6));
                    self.out_buf.extend_from_slice(&(n as u32).to_le_bytes());
                } else {
                    self.out_buf.push(SS | (3 << 6));
                    self.out_buf.extend_from_slice(&n.to_le_bytes());
                }
            }
        }
    }

    /// Append a 3-byte block header for the given body size, type, and
    /// last-block flag.
    fn push_block_header(out: &mut Vec<u8>, body_size: u32, block_type: u32, last: bool) {
        debug_assert!(body_size < (1u32 << 21));
        debug_assert!(block_type < 4);
        let bh: u32 = (if last { 1 } else { 0 }) | (block_type << 1) | (body_size << 3);
        out.push((bh & 0xFF) as u8);
        out.push(((bh >> 8) & 0xFF) as u8);
        out.push(((bh >> 16) & 0xFF) as u8);
    }

    /// Append a Raw_Block (header + payload) for `body`.
    fn append_raw_block(out: &mut Vec<u8>, body: &[u8], last: bool) {
        Self::push_block_header(out, body.len() as u32, 0, last);
        out.extend_from_slice(body);
    }

    /// Try to encode `pending` as a Compressed_Block. Returns the block body
    /// (without the 3-byte block header) if successful and smaller than a
    /// Raw_Block; otherwise `None`.
    ///
    /// Side effect: on success, updates [`Self::prev_offsets`] from the
    /// sequences emitted. On failure (return `None`), `prev_offsets` is left
    /// unchanged so the next block sees the same pre-block state.
    fn try_compress_block(&mut self) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
        if self.pending_len() < 16 {
            // Too small to bother — the framing overhead eats any savings.
            return None;
        }

        // Cross-block matching: `window` holds the retained history followed
        // by the current block; compress only the `[start, end)` tail.
        // Back-references in this block may point anywhere in the history
        // within the advertised window — `zstd -d` accepts them. The fast
        // and double-fast matchers bound their distances by the level's
        // window themselves; for the others the history is trimmed (see
        // `roll_history_from_pending`) to stay well inside the 16 MiB one.
        let start = self.block_start;
        let buffer = self.window.as_slice();
        let buf_len = buffer.len();

        if self.params.fast || self.params.dfast.is_some() {
            let store = &mut self.seq_store;
            store.reset(buf_len - start);
            let mut block_offsets = self.prev_offsets;
            let tail = if let Some(p) = self.params.dfast {
                let df = self.dfast.get_or_insert_with(|| DoubleFast::new(p));
                df.parse(
                    buffer,
                    start,
                    &mut block_offsets,
                    self.params.max_distance(),
                    store,
                )
            } else {
                let f = self.fast.get_or_insert_with(Fast::new);
                f.parse(
                    buffer,
                    start,
                    &mut block_offsets,
                    self.params.accel,
                    self.params.max_distance(),
                    store,
                )
            };
            if store.seqs().is_empty() {
                return None;
            }
            store.add_literals(buffer, tail, buf_len - tail);
            return compress_fast_block(
                buf_len - start,
                store.literals(),
                store.seqs(),
                // Level 3 cuts blocks in two where that pays.
                self.params.level >= 3,
                &self.carry,
                &mut self.code_scratch,
            )
            .map(|(body, second, carry)| {
                self.prev_offsets = block_offsets;
                self.carry = carry;
                (body, second)
            });
        }

        // Pre-index the retained history (`[0, start)`) so cross-block
        // back-references are findable; each parser then splices in the
        // *current block's* positions lazily as it advances, preserving the LZ
        // invariant that the chains never contain positions ahead of the probe.
        //
        // The chains persist across blocks (the history prefix is byte-stable
        // until the window is trimmed), so we only index the positions not
        // already indexed by earlier blocks — `[inserted_upto, start)`. The old
        // code re-indexed all of history every block, which is O(history) per
        // block and quadratic over a stream; this makes it amortised O(input).
        // `prepare_incremental` keeps the existing chains (rebuilding only on a
        // head-size change); window trims call `resize_for`, which resets the
        // high-water so the next block re-indexes from scratch.
        self.matcher.prepare_incremental(buf_len);
        let index_to = start.min(buf_len.saturating_sub(3));
        for i in self.matcher.inserted_upto()..index_to {
            self.matcher.insert(buffer, i);
        }

        let lazy = self.params.lazy_search;
        let accel = self.params.accel;
        let max_chain = self.params.max_chain;
        let nice_match = self.params.nice_match;

        // High levels: price-based optimal parse over the block. The DP probes a
        // match candidate at every input position, so we cap the per-position
        // chain depth to keep the per-block cost bounded.
        let body = if self.params.optimal {
            let opt_chain = max_chain.min(optimal_chain_cap(self.params.level));
            // Statistics-driven repricing at high levels (btultra2-style).
            let reprice_passes = if self.params.level >= REPRICE_LEVEL {
                2
            } else {
                0
            };
            let cfg = ParseConfig {
                start,
                init_offsets: self.prev_offsets,
                max_chain: opt_chain,
                nice_match,
            };
            let (sequences, new_offsets) =
                optimal_parse_2pass(&mut self.matcher, buffer, &cfg, reprice_passes);
            if sequences.is_empty() {
                return None;
            }
            finish_compressed_block(
                buf_len - start,
                &reconstruct_literals(buffer, start, &sequences),
                &sequences,
                new_offsets,
                &self.carry,
            )
        } else {
            // Greedy / lazy parse with repeat-offset awareness. Positions in the
            // current block are spliced into the chain lazily up to `pos`.
            let mut sequences: Vec<Seq> = Vec::new();
            let mut lit_start: usize = start;
            let mut pos: usize = start;
            let mut block_offsets = self.prev_offsets;
            let mut next_insert = start;

            while pos + MIN_MATCH < buf_len {
                while next_insert <= pos {
                    self.matcher.insert(buffer, next_insert);
                    next_insert += 1;
                }

                let (m_dist, m_len, m_is_rep1) = best_at(
                    &self.matcher,
                    buffer,
                    pos,
                    &block_offsets,
                    max_chain,
                    nice_match,
                );

                if m_len == 0 {
                    pos += miss_step(accel, pos - lit_start);
                    // Positions skipped over are not indexed: fast levels
                    // index only the positions they probe, and the others
                    // only skip inside long incompressible runs, where
                    // indexing every byte buys next to nothing.
                    next_insert = next_insert.max(pos);
                    continue;
                }

                let (best_pos, best_dist, best_len) =
                    if lazy && m_len < nice_match && pos + 1 + MIN_MATCH < buf_len {
                        while next_insert <= pos + 1 {
                            self.matcher.insert(buffer, next_insert);
                            next_insert += 1;
                        }
                        let (n_dist, n_len, _) = best_at(
                            &self.matcher,
                            buffer,
                            pos + 1,
                            &block_offsets,
                            max_chain,
                            nice_match,
                        );
                        let margin = if m_is_rep1 { 2 } else { 1 };
                        if n_len >= m_len + margin {
                            (pos + 1, n_dist, n_len)
                        } else {
                            (pos, m_dist, m_len)
                        }
                    } else {
                        (pos, m_dist, m_len)
                    };

                // Catch up: grow the match backwards over the pending
                // literals while the bytes before both ends agree. After a
                // skip over an incompressible stretch the first hit usually
                // lands some way into a repeat, and this takes back the bytes
                // the stride jumped past. (Not at the negative levels, whose
                // ratio is meant to fall steadily with the acceleration.)
                let (mut best_pos, mut best_len) = (best_pos, best_len);
                while accel == 0
                    && best_pos > lit_start
                    && best_pos > best_dist
                    && best_len < MAX_MATCH
                    && buffer[best_pos - 1] == buffer[best_pos - 1 - best_dist]
                {
                    best_pos -= 1;
                    best_len += 1;
                }

                let literal_run = best_pos - lit_start;
                let offset_value =
                    assign_offset(best_dist as u32, literal_run as u32, &mut block_offsets);
                sequences.push(Seq {
                    literal_length: literal_run as u32,
                    match_length: best_len as u32,
                    offset_value,
                });
                let match_end = best_pos + best_len;
                if accel > 0 {
                    // Fast levels index only the match's last two positions
                    // (libzstd's `fast` strategy does the same), not its body.
                    next_insert = next_insert.max(match_end.saturating_sub(2));
                }
                while next_insert < match_end {
                    self.matcher.insert(buffer, next_insert);
                    next_insert += 1;
                }
                pos = match_end;
                lit_start = pos;
            }

            let _ = lit_start;
            if sequences.is_empty() {
                return None;
            }
            finish_compressed_block(
                buf_len - start,
                &reconstruct_literals(buffer, start, &sequences),
                &sequences,
                block_offsets,
                &self.carry,
            )
        };

        body.map(|(body, carry, committed_offsets)| {
            self.prev_offsets = committed_offsets;
            self.carry = carry;
            (body, None)
        })
    }
}

/// The entropy tables a compressed block leaves for the next one to repeat:
/// its Huffman code lengths (if its literals were Huffman-coded) and the
/// literal-length, offset and match-length distributions it used.
#[derive(Clone, Copy, Default)]
pub(crate) struct EntropyCarry {
    huff: Option<HuffLengths>,
    seq: SeqTables,
}

/// Shared back half of block compression: reconstruct the literal byte stream
/// from the chosen sequences, build the literals + sequences sections, and
/// return `(body, carry, committed_offsets)` if the compressed body beats a
/// Raw_Block. The caller commits the returned state. Free function so both
/// the greedy/lazy and the optimal parsers can share it without aliasing
/// `self.pending` (which `buffer` borrows) against `&mut self`.
fn finish_compressed_block(
    block_len: usize,
    literals: &[u8],
    sequences: &[Seq],
    block_offsets: [u32; 3],
    carry: &EntropyCarry,
) -> Option<(Vec<u8>, EntropyCarry, [u32; 3])> {
    let mut coded = Vec::with_capacity(sequences.len());
    let mut hists = [[0u32; 64]; 3];
    sequence_codes(sequences, &mut coded, &mut hists);
    let freq = histogram(literals);
    encode_block(block_len, literals, &freq, &coded, &hists, carry)
        .map(|(body, carry)| (body, carry, block_offsets))
}

/// Compressed body of a block of `block_len` bytes whose literals are
/// `literals` (with byte histogram `freq`) and whose sequences are coded as
/// `seqs` (with code histograms `hists`), and the tables it leaves; `None`
/// if it isn't smaller than the block.
fn encode_block(
    block_len: usize,
    literals: &[u8],
    freq: &[u32; 256],
    seqs: &[CodedSeq],
    hists: &CodeHists,
    carry: &EntropyCarry,
) -> Option<(Vec<u8>, EntropyCarry)> {
    let (lit_section, new_lengths) = build_literals_section(literals, freq, carry.huff.as_ref());
    let (seq_section, seq) = build_sequences_section(seqs, hists, &carry.seq);
    let carry = EntropyCarry {
        huff: new_lengths.or(carry.huff),
        seq,
    };
    let total = lit_section.len() + seq_section.len();
    if total >= block_len {
        return None; // Not worth compressing.
    }
    let mut body = Vec::with_capacity(total);
    body.extend_from_slice(&lit_section);
    body.extend_from_slice(&seq_section);
    Some((body, carry))
}

/// Block compression for the fast and double-fast matchers, whose
/// sequences and literals come ready in a [`SeqStore`]: the body (or, with
/// `may_split`, possibly two bodies to go out as consecutive blocks) and
/// the tables left for the next block. `None` if the block isn't
/// compressible.
///
/// With `may_split` the block is cut in two at the first sequence boundary
/// past its middle when the two halves' literal and code statistics differ
/// enough that coding them apart, each with its own tables, is predicted to
/// save more than the extra headers cost. The repeat offsets run on across
/// the cut, so both halves must then compress.
fn compress_fast_block(
    block_len: usize,
    literals: &[u8],
    sequences: &[Seq],
    may_split: bool,
    carry: &EntropyCarry,
    scratch: &mut CodeScratch,
) -> Option<(Vec<u8>, Option<Vec<u8>>, EntropyCarry)> {
    let may_split = may_split && block_len >= 16 * 1024 && sequences.len() >= 64;
    // The sequences starting in the first half of the block, and those
    // after, are counted apart ...
    // ... and the literals of the first.
    let (mut k, mut nl) = (sequences.len(), 0);
    if may_split {
        let mut pos = 0;
        k = 0;
        for s in sequences {
            if pos >= block_len / 2 {
                break;
            }
            pos += (s.literal_length + s.match_length) as usize;
            nl += s.literal_length as usize;
            k += 1;
        }
    }
    let mut hists = [[[0u32; 64]; 3]; 2];
    scratch.seqs.clear();
    sequence_codes(&sequences[..k], &mut scratch.seqs, &mut hists[0]);
    sequence_codes(&sequences[k..], &mut scratch.seqs, &mut hists[1]);
    let coded = &scratch.seqs[..];
    let mut freq = [0u32; 256];
    if may_split && k >= 32 && k + 32 <= sequences.len() {
        let f1 = histogram(&literals[..nl]);
        let f2 = histogram(&literals[nl..]);
        for ((f, a), b) in freq.iter_mut().zip(&f1).zip(&f2) {
            *f = a + b;
        }
        if worth_splitting([&f1, &f2], &freq, &hists, k, sequences.len()) {
            let len1: usize = sequences[..k]
                .iter()
                .map(|s| (s.literal_length + s.match_length) as usize)
                .sum();
            if let Some((body1, carry1)) =
                encode_block(len1, &literals[..nl], &f1, &coded[..k], &hists[0], carry)
                && let Some((body2, carry2)) = encode_block(
                    block_len - len1,
                    &literals[nl..],
                    &f2,
                    &coded[k..],
                    &hists[1],
                    &carry1,
                )
            {
                return Some((body1, Some(body2), carry2));
            }
        }
    } else {
        freq = histogram(literals);
    }
    let mut whole = hists[0];
    for (w, h) in whole.iter_mut().zip(&hists[1]) {
        for (w, h) in w.iter_mut().zip(h) {
            *w += h;
        }
    }
    encode_block(block_len, literals, &freq, coded, &whole, carry)
        .map(|(body, carry)| (body, None, carry))
}

/// Order-0 cost of `hist` (whose counts sum to `n`), in 1/256 bits, plus a
/// rough allowance for describing the table: `per_sym` 1/256 bits for each
/// symbol present.
fn hist_cost(hist: &[u32], n: u32, per_sym: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut c = u64::from(n) * u64::from(log2_fp(n));
    for &f in hist {
        if f != 0 {
            c -= u64::from(f) * u64::from(log2_fp(f));
            c += per_sym;
        }
    }
    c
}

/// Whether coding the two halves of a block apart (literal histograms
/// `lits`, code histograms `codes`, `k` of `n` sequences in the first half)
/// is predicted to beat coding it whole (literal histogram `whole_lits`).
fn worth_splitting(
    lits: [&[u32; 256]; 2],
    whole_lits: &[u32; 256],
    codes: &[CodeHists; 2],
    k: usize,
    n: usize,
) -> bool {
    // Allowances for a table's description, per symbol present.
    const LIT_SYM: u64 = 4 * PRICE_ONE as u64;
    const CODE_SYM: u64 = 5 * PRICE_ONE as u64;
    // A second block header, literals header and sequences header, plus a
    // margin for the estimates' noise.
    const EXTRA: u64 = 64 * 8 * PRICE_ONE as u64;
    let count = |h: &[u32]| h.iter().sum::<u32>();
    let mut whole = hist_cost(whole_lits, count(whole_lits), LIT_SYM);
    let mut apart =
        hist_cost(lits[0], count(lits[0]), LIT_SYM) + hist_cost(lits[1], count(lits[1]), LIT_SYM);
    let (n1, n2) = (k as u32, (n - k) as u32);
    for t in 0..3 {
        let mut w = [0u32; 64];
        for ((w, a), b) in w.iter_mut().zip(&codes[0][t]).zip(&codes[1][t]) {
            *w = a + b;
        }
        whole += hist_cost(&w, n1 + n2, CODE_SYM);
        apart += hist_cost(&codes[0][t], n1, CODE_SYM) + hist_cost(&codes[1][t], n2, CODE_SYM);
    }
    apart + EXTRA < whole
}

/// Code histograms of a run of sequences: literal-length, offset and
/// match-length codes, each padded to 64 entries.
type CodeHists = [[u32; 64]; 3];

/// One sequence as the sequence encoder takes it: its extra bits (LL, then
/// ML, then OF: at most 16 + 15 + 24), and its codes and extra-bit count
/// packed in a word (LL | ML << 8 | OF << 16 | count << 24).
#[derive(Clone, Copy)]
struct CodedSeq {
    extra: u64,
    code: u32,
}

/// Coded sequences of the block being compressed, kept to reuse the
/// allocation.
#[derive(Default)]
pub(crate) struct CodeScratch {
    seqs: Vec<CodedSeq>,
}

/// Append `sequences` to `coded` in the sequence encoder's form, counting
/// their codes in `hists`.
///
/// Every code's baseline is a multiple of its extra-bit span, so the extra
/// bits of a value are its low bits.
fn sequence_codes(sequences: &[Seq], coded: &mut Vec<CodedSeq>, hists: &mut CodeHists) {
    coded.extend(sequences.iter().map(|s| {
        let ml = s.match_length - 3;
        let lc = ll_code_fast(s.literal_length);
        let mc = ml_code_fast(ml);
        let oc = (s.offset_value | 1).ilog2();
        hists[0][lc as usize % 64] += 1;
        hists[1][oc as usize % 64] += 1;
        hists[2][mc as usize % 64] += 1;
        let l_bits = u32::from(LL_BITS[lc as usize % 64]);
        let m_bits = u32::from(ML_BITS[mc as usize % 64]);
        let lm_bits = l_bits + m_bits;
        CodedSeq {
            extra: u64::from(s.literal_length) & BIT_MASK[l_bits as usize]
                | (u64::from(ml) & BIT_MASK[m_bits as usize]) << l_bits
                | (u64::from(s.offset_value) & BIT_MASK[oc as usize % 64]) << lm_bits,
            code: lc | mc << 8 | oc << 16 | (lm_bits + oc) << 24,
        }
    }));
}

/// A sequence-code distribution as a block's header gives it (normalised
/// counts and accuracy log), kept so a later block can name it with
/// Repeat_Mode.
#[derive(Clone, Copy)]
pub(crate) struct FseDist {
    counts: [i16; 53],
    len: u8,
    accuracy_log: u8,
}

impl FseDist {
    fn new(counts: &[i16], accuracy_log: u8) -> Self {
        let mut c = [0i16; 53];
        c[..counts.len()].copy_from_slice(counts);
        Self {
            counts: c,
            len: counts.len() as u8,
            accuracy_log,
        }
    }

    fn counts(&self) -> &[i16] {
        &self.counts[..self.len as usize]
    }
}

/// The literal-length, offset and match-length distributions (in that
/// order) of the last block, where it had any.
pub(crate) type SeqTables = [Option<FseDist>; 3];

/// Build the sequence section bytes: header (count + symbol-modes byte)
/// followed by the FSE-encoded sequence bitstream.
///
/// Per-table mode selection: for each of LL/OF/ML we try the predefined
/// distribution, a custom FSE_Compressed_Mode distribution built from this
/// block's actual code histogram, and the previous block's distribution
/// (`prev`, Repeat_Mode). Whichever produces the smallest estimated byte
/// count wins. Also returns the distributions now in force.
fn build_sequences_section(
    seqs: &[CodedSeq],
    hists: &CodeHists,
    prev: &SeqTables,
) -> (Vec<u8>, SeqTables) {
    let n = seqs.len() as u32;
    let (ll_hist, of_hist, ml_hist) = (&hists[0][..36], &hists[1][..32], &hists[2][..53]);
    let n_codes = seqs.len();

    // Pick per-table mode and build the encoders + any header bytes.
    let (ll_enc, ll_mode, ll_header, ll_dist) = pick_table(
        ll_hist,
        n_codes,
        &DEFAULT_LL_COUNTS,
        DEFAULT_LL_ACCURACY_LOG,
        9,
        prev[0].as_ref(),
    );
    let (of_enc, of_mode, of_header, of_dist) = pick_table(
        of_hist,
        n_codes,
        &DEFAULT_OF_COUNTS,
        DEFAULT_OF_ACCURACY_LOG,
        8,
        prev[1].as_ref(),
    );
    let (ml_enc, ml_mode, ml_header, ml_dist) = pick_table(
        ml_hist,
        n_codes,
        &DEFAULT_ML_COUNTS,
        DEFAULT_ML_ACCURACY_LOG,
        9,
        prev[2].as_ref(),
    );

    // Build the sequences-section bytes.
    let mut out = encode_sequence_count(n);
    // Symbol_Compression_Modes byte: bits [7:6]=LL_Mode, [5:4]=OF_Mode,
    // [3:2]=ML_Mode, [1:0]=Reserved.
    let modes: u8 = (ll_mode << 6) | (of_mode << 4) | (ml_mode << 2);
    out.push(modes);
    out.extend_from_slice(&ll_header);
    out.extend_from_slice(&of_header);
    out.extend_from_slice(&ml_header);

    encode_sequences_bitstream(seqs, [&ll_enc, &of_enc, &ml_enc], &mut out);
    (out, [Some(ll_dist), Some(of_dist), Some(ml_dist)])
}

/// Append the FSE bitstream of the sequences [`sequence_codes`] coded as
/// `seqs` to `out`, with
/// the literal-length, offset and match-length encoders `encs`.
///
/// The sequences are written last to first, each as the reverse of the
/// decoder's reads: for every sequence but the last, the state transitions
/// (offset, match length, literal length — the decoder updates LL, ML, OF),
/// then the extra bits (LL, ML, OF — the decoder reads OF, ML, LL). The
/// initial states come from the last sequence's codes and go out at the
/// end, ahead of the start marker.
///
/// The bits go straight into `out`, grown first to the longest the stream
/// can be (under 12 bytes per sequence: 26 bits of transitions, at most
/// 16 + 15 extra bits for the lengths and 24 for the offset).
fn encode_sequences_bitstream(seqs: &[CodedSeq], encs: [&FseEncoder; 3], out: &mut Vec<u8>) {
    let [ll_enc, of_enc, ml_enc] = encs;
    let n_seq = seqs.len();
    let start = out.len();
    out.resize(start + 12 * n_seq + 24, 0);
    let buf = &mut out[start..];
    let mut pos = 0usize;
    let mut acc = 0u64;
    let mut n_bits = 0u32;
    // Store the accumulator and keep its partial byte (at most 7 bits).
    // `n_bits` is below 64 at every flush.
    let flush = |buf: &mut [u8], pos: &mut usize, acc: &mut u64, n_bits: &mut u32| {
        buf[*pos..*pos + 8].copy_from_slice(&acc.to_le_bytes());
        let whole = *n_bits >> 3;
        *pos += whole as usize;
        *acc >>= whole * 8;
        *n_bits &= 7;
    };

    let (last_seq, rest) = seqs.split_last().unwrap_or_else(|| unreachable!());
    let last = last_seq.code;
    let mut ll_state = ll_enc.init_state_hi((last & 0xFF) as usize);
    let mut ml_state = ml_enc.init_state_hi((last >> 8 & 0xFF) as usize);
    let mut of_state = of_enc.init_state_hi((last >> 16 & 0xFF) as usize);
    // The last sequence: its codes are the initial states, so only its
    // extra bits are written here.
    acc |= last_seq.extra;
    n_bits += last >> 24;
    flush(buf, &mut pos, &mut acc, &mut n_bits);

    for &CodedSeq { extra: x, code: c } in rest.iter().rev() {
        // At most 7 bits are pending here; the transitions add at most
        // 9 + 9 + 8.
        let (st, b, nb) = of_enc.step_hi(of_state, (c >> 16 & 0x3F) as usize);
        of_state = st;
        acc |= (b & BIT_MASK[nb as usize % 64]) << n_bits;
        n_bits += nb;
        let (st, b, nb) = ml_enc.step_hi(ml_state, (c >> 8 & 0x3F) as usize);
        ml_state = st;
        acc |= (b & BIT_MASK[nb as usize % 64]) << n_bits;
        n_bits += nb;
        let (st, b, nb) = ll_enc.step_hi(ll_state, (c & 0x3F) as usize);
        ll_state = st;
        acc |= (b & BIT_MASK[nb as usize % 64]) << n_bits;
        n_bits += nb;
        flush(buf, &mut pos, &mut acc, &mut n_bits);
        // At most 7 + 55 bits.
        acc |= x << n_bits;
        n_bits += c >> 24;
        flush(buf, &mut pos, &mut acc, &mut n_bits);
    }
    let ll_state = ll_state - (1 << ll_enc.accuracy_log);
    let ml_state = ml_state - (1 << ml_enc.accuracy_log);
    let of_state = of_state - (1 << of_enc.accuracy_log);

    // Initial states (the decoder reads LL, OF, ML), then the start marker.
    for (state, al) in [
        (ml_state, ml_enc.accuracy_log),
        (of_state, of_enc.accuracy_log),
        (ll_state, ll_enc.accuracy_log),
    ] {
        acc |= u64::from(state) << n_bits;
        n_bits += u32::from(al);
    }
    acc |= 1 << n_bits;
    n_bits += 1;
    buf[pos..pos + 8].copy_from_slice(&acc.to_le_bytes());
    pos += n_bits.div_ceil(8) as usize;
    out.truncate(start + pos);
}

impl Encoder {
    /// Flush `pending` as a single block (RLE / compressed / raw — whichever
    /// is smallest). Sets `last` on the block header.
    fn flush_block(&mut self, last: bool) {
        // RLE_Block: 4-byte total (3-byte header + 1 payload byte) iff every
        // byte of `pending` is identical. A clear win on any single-byte run
        // longer than 4 bytes.
        let pending = &self.window[self.block_start..];
        if pending.len() >= 4 && all_same(pending) {
            let body_size = pending.len() as u32;
            let byte = pending[0];
            Self::push_block_header(&mut self.out_buf, body_size, 1, last);
            self.out_buf.push(byte);
            self.roll_history_from_pending();
            return;
        }
        if let Some((body, second)) = self.try_compress_block() {
            Self::push_block_header(
                &mut self.out_buf,
                body.len() as u32,
                2,
                last && second.is_none(),
            );
            self.out_buf.extend_from_slice(&body);
            if let Some(body) = second {
                Self::push_block_header(&mut self.out_buf, body.len() as u32, 2, last);
                self.out_buf.extend_from_slice(&body);
            }
        } else {
            // Fall back to Raw_Block.
            Self::append_raw_block(&mut self.out_buf, &self.window[self.block_start..], last);
        }
        self.roll_history_from_pending();
    }

    /// Bytes of input buffered for the next block.
    fn pending_len(&self) -> usize {
        self.window.len() - self.block_start
    }

    /// Move the just-emitted `pending` bytes into the cross-block match window
    /// (`history`) and trim the window to the level's history bound
    /// ([`LevelParams::history_bounds`]). Every emitted block —
    /// RLE, compressed, or raw — extends the decoder's window, so back-references
    /// in later blocks may reference these bytes. Keeping `history` ≤ the window
    /// guarantees every offset we emit stays within the advertised window.
    fn roll_history_from_pending(&mut self) {
        self.block_start = self.window.len();
        let (keep, slack) = self.params.history_bounds();
        if self.block_start > keep + slack {
            let drop = self.block_start - keep;
            self.window.drain(0..drop);
            self.block_start = self.window.len();
            // Front of the buffer shifted: shift every position the matcher
            // recorded by the same amount (those that fell off are dropped),
            // so the chains stay valid without re-indexing the history.
            self.matcher.rebase(drop);
            if let Some(df) = &mut self.dfast {
                df.rebase(drop);
            }
            if let Some(f) = &mut self.fast {
                f.rebase(drop);
            }
        }
    }

    /// Forget the cross-block match window (a [`Flush::Full`] boundary): the
    /// next block indexes only bytes given after this point, so none of its
    /// matches can reach back across it. The cached Huffman table is dropped
    /// too, so the next block carries its own literal tree.
    fn drop_history(&mut self) {
        debug_assert_eq!(self.pending_len(), 0);
        self.window.clear();
        self.block_start = 0;
        self.matcher.resize_for(1);
        if let Some(df) = &mut self.dfast {
            df.clear();
        }
        if let Some(f) = &mut self.fast {
            f.clear();
        }
        self.carry = EntropyCarry::default();
    }

    /// Copy as much of `out_buf[out_idx..]` into `output[*written..]` as fits.
    fn drain_into(&mut self, output: &mut [u8], written: &mut usize) -> bool {
        let avail = output.len() - *written;
        let remaining = self.out_buf.len() - self.out_idx;
        let n = core::cmp::min(avail, remaining);
        if n > 0 {
            output[*written..*written + n]
                .copy_from_slice(&self.out_buf[self.out_idx..self.out_idx + n]);
            *written += n;
            self.out_idx += n;
        }
        let drained = self.out_idx == self.out_buf.len();
        if drained {
            self.out_buf.clear();
            self.out_idx = 0;
        }
        drained
    }
}

// ─── price-based optimal parser ───────────────────────────────────────────

/// Fixed-point fractional-bit scale. Prices are carried as `bits << PRICE_SHIFT`
/// so the DP can weigh sub-bit differences (an FSE code can cost a fractional
/// number of bits). 8 fractional bits is ample precision and keeps every block
/// price well inside `u32` (128 KiB × ~16 bits × 256 ≈ 2^31).
const PRICE_SHIFT: u32 = 8;
const PRICE_ONE: u32 = 1 << PRICE_SHIFT;

/// `round(log2(x) * 256)` for `x ≥ 1`, via the integer part plus a mantissa
/// interpolation. Converts FSE normalized counts into per-code bit prices
/// without floating point (the crate is `no_std`).
#[inline]
fn log2_fp(x: u32) -> u32 {
    let x = x | 1;
    let i = x.ilog2();
    // Fractional part: the PRICE_SHIFT mantissa bits below the leading 1,
    // which the shift puts at bit 31.
    let frac = (x << (31 - i)) >> (31 - PRICE_SHIFT) & (PRICE_ONE - 1);
    // Linear approximation log2(1 + f) ≈ f over the mantissa (max error
    // < 0.09 bit) — plenty accurate for pricing decisions.
    i * PRICE_ONE + frac
}

/// Per-code fractional-bit price model for one FSE-coded symbol stream.
///
/// Derived from the *actual* normalized counts the encoder will emit (after a
/// first parse), so the DP prices each LL/ML/OF code at its real FSE cost
/// instead of a flat constant. The cost of a symbol whose normalized count is
/// `c` under accuracy log `al` is `al - log2(c)` bits (a state covering more of
/// the table reads fewer bits) — the standard FSE entropy estimate zstd's
/// optimal parser uses.
struct CodePrices {
    /// `bits << PRICE_SHIFT` per code index. Empty → always use `fallback`.
    cost: Vec<u32>,
    /// Price for a code absent from `cost` (or with count 0).
    fallback: u32,
}

impl CodePrices {
    /// Build from a normalized FSE count table (`counts[c]` may be -1 for the
    /// "less than one" probability rows, which read `accuracy_log` bits).
    fn from_counts(counts: &[i16], accuracy_log: u8) -> Self {
        let al_fp = (accuracy_log as u32) * PRICE_ONE;
        let mut cost = Vec::with_capacity(counts.len());
        for &c in counts {
            let bits = if c <= 0 {
                // count -1 (and the degenerate 0) → one state, reads `al` bits.
                al_fp
            } else {
                al_fp.saturating_sub(log2_fp(c as u32))
            };
            cost.push(bits);
        }
        Self {
            cost,
            fallback: al_fp,
        }
    }

    #[inline]
    fn code_cost(&self, code: u8) -> u32 {
        self.cost
            .get(code as usize)
            .copied()
            .unwrap_or(self.fallback)
    }
}

/// Full fractional-bit price model used by the optimal parser.
struct PriceModel {
    ll: CodePrices,
    ml: CodePrices,
    of: CodePrices,
    /// Average literal-byte cost (`bits << PRICE_SHIFT`) under the block's
    /// Huffman tree. A single average is enough for the literal-vs-match
    /// trade-off; per-byte pricing barely moves the parse.
    lit: u32,
}

impl PriceModel {
    /// Heuristic model for the first pass (no statistics yet). Mirrors the
    /// original flat constants so pass 1 behaves like the previous encoder.
    fn heuristic() -> Self {
        Self {
            ll: CodePrices {
                cost: Vec::new(),
                fallback: 6 * PRICE_ONE,
            },
            ml: CodePrices {
                cost: Vec::new(),
                fallback: 6 * PRICE_ONE,
            },
            of: CodePrices {
                cost: Vec::new(),
                fallback: 5 * PRICE_ONE,
            },
            lit: 9 * PRICE_ONE,
        }
    }

    /// Price the offset part of a match: FSE code cost + extra bits. A distance
    /// hitting one of the active repeat offsets uses code 0..=2 (cheap, no extra
    /// bits); a fresh offset uses code `log2(distance+3)` with that many extras.
    #[inline]
    fn offset_price(&self, distance: u32, reps: &[u32; 3], ll: u32) -> u32 {
        if let Some(code) = rep_match_code(distance, reps, ll) {
            return self.of.code_cost(code);
        }
        let val = distance + 3;
        let code = 31 - val.leading_zeros();
        self.of.code_cost(code as u8) + code * PRICE_ONE
    }

    /// Price the literal-length + match-length FSE codes plus their extra bits.
    #[inline]
    fn ll_ml_price(&self, literal_length: u32, match_length: u32) -> u32 {
        let (lc, lb, _) = ll_code(literal_length);
        let (mc, mb, _) = ml_code(match_length);
        self.ll.code_cost(lc) + self.ml.code_cost(mc) + (lb + mb) * PRICE_ONE
    }

    #[inline]
    fn lit_run_price(&self, run: u32) -> u32 {
        self.lit.saturating_mul(run)
    }
}

/// If `distance` matches an active repeat offset, return the FSE *offset code*
/// it encodes to (0, 1, or 2 → offset_value 1, 2, 3). Mirrors the aliasing
/// rules in [`assign_offset`]: the `literal_length == 0` case shifts the codes.
#[inline]
fn rep_match_code(distance: u32, reps: &[u32; 3], ll: u32) -> Option<u8> {
    if ll > 0 {
        if distance == reps[0] {
            Some(0)
        } else if distance == reps[1] {
            Some(1)
        } else if distance == reps[2] {
            Some(2)
        } else {
            None
        }
    } else if distance == reps[1] {
        Some(0)
    } else if distance == reps[2] {
        Some(1)
    } else if reps[0] > 1 && distance == reps[0] - 1 {
        Some(2)
    } else {
        None
    }
}

/// Update the repeat-offset ring after a match (mirrors `assign_offset`'s
/// transitions) and return the new ring. Used to carry rep state along the
/// optimal-parse DP path.
fn advance_reps(distance: u32, literal_length: u32, reps: &[u32; 3]) -> [u32; 3] {
    let mut r = *reps;
    let _ = assign_offset(distance, literal_length, &mut r);
    r
}

/// Price-based optimal parse of `buffer` into a sequence list.
///
/// Forward dynamic program: `price[i]` is the cheapest estimated bit cost to
/// encode `buffer[0..i]`. Each position can be reached by emitting a literal
/// (advance 1) or a match of some length (advance L). Match candidates come
/// from the hash chain plus the three active repeat offsets, and every length
/// from `MIN_MATCH` up to a candidate's max is priced — so the DP can pick a
/// slightly shorter match that lands on a cheaper (closer or repeated) offset.
/// Repeat offsets are priced near-free, which is where most of the win over
/// greedy/lazy parsing comes from (their offset extra bits dominate output).
///
/// Returns the chosen sequences (in order) and the final repeat-offset ring.
///
/// Invariant block-level inputs (where the block starts, the incoming repeat
/// ring, and the match-finder knobs) are grouped in [`ParseConfig`] so the same
/// settings flow through every repricing pass without a long argument list.
struct ParseConfig {
    /// First byte of the block within `buffer`; earlier bytes are retained
    /// history that matches may reference but the block does not re-emit.
    start: usize,
    /// Repeat-offset ring entering the block (carried across blocks).
    init_offsets: [u32; 3],
    /// Hash-chain depth cap and "good enough" match length for the finder.
    max_chain: usize,
    nice_match: usize,
}

fn optimal_parse(
    matcher: &mut MatchFinder,
    buffer: &[u8],
    cfg: &ParseConfig,
    model: &PriceModel,
    block_indexed: bool,
) -> (Vec<Seq>, [u32; 3]) {
    let ParseConfig {
        start,
        init_offsets,
        max_chain,
        nice_match,
    } = *cfg;
    let n = buffer.len();
    if n < start + MIN_MATCH + 1 {
        return (Vec::new(), init_offsets);
    }

    // The caller has already indexed the retained history (`[0, start)`). On the
    // first parse pass we splice in this block's positions lazily as the DP
    // advances, so the chains never contain positions ahead of the probe (the
    // standard LZ invariant). Repricing passes reuse the now-complete index.
    let hash_end = n.saturating_sub(3);
    let mut next_insert = start;

    // DP arrays are block-relative: index `j` maps to absolute position
    // `start + j`, so memory stays proportional to the block (not the window).
    let m = n - start;
    const INF: u32 = u32::MAX;
    let mut price: Vec<u32> = vec![INF; m + 1];
    // Back-pointer: (prev_abs_pos, match_len, match_dist). match_len == 0 → literal.
    let mut back: Vec<(u32, u32, u32)> = vec![(0, 0, 0); m + 1];
    let mut reps_at: Vec<[u32; 3]> = vec![init_offsets; m + 1];
    // Length of the literal run ending at each node on its cheapest path. Used
    // to (a) price the literal-length FSE code at the following match and (b)
    // resolve repeat-offset aliasing (the LL==0 case shifts the rep codes).
    let mut runlen_at: Vec<u32> = vec![0; m + 1];
    price[0] = 0;

    // Step length sparsely for long matches to bound DP work. Dense up to 128
    // (where most matches live), then coarser.
    let push_len = |l: usize, max_l: usize| -> usize {
        let step = if l < 128 { 1 } else { 32 };
        let next = l + step;
        if next > max_l && l < max_l {
            max_l
        } else {
            next
        }
    };

    let mut cands: Vec<crate::zstd::matcher::Match> = Vec::new();

    for j in 0..m {
        let i = start + j; // absolute input position

        // Splice this position into the hash chain before it is probed (first
        // pass only). Done unconditionally — even for unreachable nodes — so the
        // chain stays complete and ordered; the match finder only ever looks at
        // positions strictly before the probe.
        if !block_indexed {
            while next_insert <= i {
                if next_insert < hash_end {
                    matcher.insert(buffer, next_insert);
                }
                next_insert += 1;
            }
        }

        let base = price[j];
        if base == INF {
            continue;
        }
        let cur_reps = reps_at[j];

        // Option A: emit a literal. Carries the running literal-run length so
        // the next match can price its literal-length FSE code correctly.
        let lit_cand = base.saturating_add(model.lit_run_price(1));
        if lit_cand < price[j + 1] {
            price[j + 1] = lit_cand;
            back[j + 1] = (i as u32, 0, 0);
            reps_at[j + 1] = cur_reps;
            runlen_at[j + 1] = runlen_at[j] + 1;
        }

        if i + MIN_MATCH > n {
            continue;
        }
        // Actual literal-run length on the cheapest path to `i`. Drives both the
        // repeat-offset aliasing (LL==0 shifts the rep codes) and the LL FSE
        // code charged on the emitted sequence.
        let ll = runlen_at[j];
        // ML code + ML extra bits + LL code + LL extra bits for this sequence.
        // The literal *bytes* are already priced step-by-step above, so only the
        // length codes are charged here.
        let ll_ml = |l: u32| model.ll_ml_price(ll, l);

        // Option B1: repeat-offset matches at the three active distances.
        for &d in &cur_reps {
            if d == 0 || (d as usize) > i {
                continue;
            }
            let mm = matcher.check_repeat_offset(buffer, i, d as usize);
            if mm >= MIN_MATCH {
                let max_l = mm.min(n - i);
                let off = model.offset_price(d, &cur_reps, ll);
                let next_reps = advance_reps(d, ll, &cur_reps);
                let mut l = MIN_MATCH;
                while l <= max_l {
                    let cost = base.saturating_add(off).saturating_add(ll_ml(l as u32));
                    if cost < price[j + l] {
                        price[j + l] = cost;
                        back[j + l] = (i as u32, l as u32, d);
                        reps_at[j + l] = next_reps;
                        runlen_at[j + l] = 0;
                    }
                    if l == max_l {
                        break;
                    }
                    l = push_len(l, max_l);
                }
            }
        }

        // Option B2: fresh hash-chain matches.
        matcher.collect_matches(buffer, i, n, max_chain, nice_match, &mut cands);
        for c in &cands {
            let d = c.distance as u32;
            // Skip candidates that coincide with a repeat offset — already
            // priced (more cheaply) in B1.
            if rep_match_code(d, &cur_reps, ll).is_some() {
                continue;
            }
            let max_l = c.length.min(n - i);
            let off = model.offset_price(d, &cur_reps, ll);
            let next_reps = advance_reps(d, ll, &cur_reps);
            let mut l = MIN_MATCH;
            while l <= max_l {
                let cost = base.saturating_add(off).saturating_add(ll_ml(l as u32));
                if cost < price[j + l] {
                    price[j + l] = cost;
                    back[j + l] = (i as u32, l as u32, d);
                    reps_at[j + l] = next_reps;
                    runlen_at[j + l] = 0;
                }
                if l == max_l {
                    break;
                }
                l = push_len(l, max_l);
            }
        }
    }

    // Backtrack to recover the chosen steps, then emit sequences forward.
    let mut steps: Vec<(u32, u32)> = Vec::new(); // (match_len, match_dist); 0 = literal
    let mut j = m;
    while j > 0 {
        let (prev_abs, mlen, mdist) = back[j];
        steps.push((mlen, mdist));
        j = (prev_abs as usize) - start;
    }
    steps.reverse();

    let mut sequences: Vec<Seq> = Vec::new();
    let mut block_offsets = init_offsets;
    let mut pending_literals: u32 = 0;
    for (mlen, mdist) in steps {
        if mlen == 0 {
            pending_literals += 1;
            continue;
        }
        let offset_value = assign_offset(mdist, pending_literals, &mut block_offsets);
        sequences.push(Seq {
            literal_length: pending_literals,
            match_length: mlen,
            offset_value,
        });
        pending_literals = 0;
    }
    // Trailing literals are emitted by the block builder; drop the counter.
    let _ = pending_literals;

    (sequences, block_offsets)
}

/// Lowest level at which the optimal parser runs a second, statistics-driven
/// repricing pass over the block. The first pass uses a flat heuristic model;
/// the second rebuilds the price model from the actual LL/ML/OF code and
/// literal-byte statistics and reparses, so prices reflect the entropy coding
/// the block will actually use. Mirrors zstd's `btultra2` two-pass parse.
const REPRICE_LEVEL: u8 = 15;

/// Build a statistics-driven [`PriceModel`] from a completed parse's sequences
/// and the block's literal bytes. The FSE code prices come from the same
/// normalized-count tables [`build_sequences_section`] / [`pick_table`] would
/// pick; the literal price is the Huffman entropy of the literal bytes.
fn build_price_model(buffer: &[u8], start: usize, sequences: &[Seq]) -> PriceModel {
    // Histogram the LL/ML/OF codes exactly as the sequence section will.
    let mut ll_hist = [0u32; 36];
    let mut ml_hist = [0u32; 53];
    let mut of_hist = [0u32; 32];
    for s in sequences {
        let (lc, _, _) = ll_code(s.literal_length);
        let (mc, _, _) = ml_code(s.match_length);
        let (oc, _, _) = of_code(s.offset_value);
        ll_hist[lc as usize] += 1;
        ml_hist[mc as usize] += 1;
        of_hist[(oc as usize).min(31)] += 1;
    }
    let n = sequences.len() as u32;

    let ll = code_prices_for(&ll_hist, &DEFAULT_LL_COUNTS, DEFAULT_LL_ACCURACY_LOG, 9, n);
    let of = code_prices_for(&of_hist, &DEFAULT_OF_COUNTS, DEFAULT_OF_ACCURACY_LOG, 8, n);
    let ml = code_prices_for(&ml_hist, &DEFAULT_ML_COUNTS, DEFAULT_ML_ACCURACY_LOG, 9, n);

    // Literal-byte price: average Huffman code length over the actual literal
    // bytes of this block (the `[start, end)` tail). Reconstruct the literal
    // stream from the sequences, build the same tree the literals section would,
    // and average its code lengths.
    let all_literals = reconstruct_literals(buffer, start, sequences);
    let lit = literal_price(&all_literals);

    PriceModel { ll, ml, of, lit }
}

/// Replay `sequences` over `buffer[start..]` to recover the block's literal
/// bytes (the bytes not covered by any match). Shared by the price model and
/// the cost predictor so they always agree with [`finish_compressed_block`].
fn reconstruct_literals(buffer: &[u8], start: usize, sequences: &[Seq]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(buffer.len() - start);
    let mut cursor = start;
    for s in sequences {
        let ll = s.literal_length as usize;
        out.extend_from_slice(&buffer[cursor..cursor + ll]);
        cursor += ll + s.match_length as usize;
    }
    out.extend_from_slice(&buffer[cursor..]);
    out
}

/// Pick the normalized FSE counts the encoder would actually emit for a code
/// stream (custom if it beats predefined, else predefined) and turn them into a
/// [`CodePrices`]. `al_cap` bounds the custom accuracy log; `n` is the sequence
/// count (used to size the custom table the way [`pick_table`] does).
fn code_prices_for(
    hist: &[u32],
    default_counts: &[i16],
    default_al: u8,
    al_cap: u8,
    n: u32,
) -> CodePrices {
    if n == 0 {
        return CodePrices::from_counts(default_counts, default_al);
    }
    // Mirror pick_table's accuracy-log selection for the custom table.
    let mut al = al_cap;
    while al > 5 && (1u32 << al) > n * 4 {
        al -= 1;
    }
    if al < 5 {
        al = 5;
    }
    if let Some(counts) = build_normalised_counts(hist, n, al) {
        // Compare predicted bitstream cost the way pick_table does; only use the
        // custom table's prices when it is the one that would be emitted.
        let pred_custom = predict_fse_bits(&counts, hist, al);
        let pred_default = predict_fse_bits(default_counts, hist, default_al);
        let header = encode_fse_table_header(&counts, al);
        let custom_bytes = (pred_custom / 8 + 1) as usize + header.len();
        let default_bytes = (pred_default / 8 + 1) as usize;
        if custom_bytes + 2 < default_bytes {
            return CodePrices::from_counts(&counts, al);
        }
    }
    CodePrices::from_counts(default_counts, default_al)
}

/// Average Huffman code length (as `bits << PRICE_SHIFT`) over `literals`,
/// using the same canonical tree the literals section builds. Falls back to a
/// flat 8 bits when the alphabet can't be Huffman-coded (tiny/degenerate input).
fn literal_price(literals: &[u8]) -> u32 {
    if literals.is_empty() {
        return 8 * PRICE_ONE;
    }
    let freq = histogram(literals);
    if let Some(lengths) = build_huff_lengths(&freq) {
        let mut total_bits: u64 = 0;
        let mut total_syms: u64 = 0;
        for (b, &f) in freq.iter().enumerate() {
            if f == 0 {
                continue;
            }
            let len = lengths[b] as u64;
            total_bits += (f as u64) * len.max(1);
            total_syms += f as u64;
        }
        // Average bits/symbol in fixed point. Clamp to ≥1 bit so the DP never
        // treats literals as free.
        if let Some(avg) = (total_bits * PRICE_ONE as u64).checked_div(total_syms) {
            return (avg as u32).max(PRICE_ONE);
        }
    }
    8 * PRICE_ONE
}

/// Drive the optimal parser: a first heuristic-priced pass, then (at high
/// levels) one or more statistics-driven repricing passes. Each repricing pass
/// rebuilds the price model from the previous pass's sequences and reparses;
/// the best (smallest predicted body) result wins. Returns the chosen sequences
/// and final repeat-offset ring.
fn optimal_parse_2pass(
    matcher: &mut MatchFinder,
    buffer: &[u8],
    cfg: &ParseConfig,
    reprice_passes: u32,
) -> (Vec<Seq>, [u32; 3]) {
    let start = cfg.start;
    // Pass 1: flat heuristic prices. Splices the current block into the chains
    // lazily (history was pre-indexed by the caller); later passes reuse them.
    let mut model = PriceModel::heuristic();
    let (mut best_seqs, mut best_offsets) = optimal_parse(matcher, buffer, cfg, &model, false);
    if best_seqs.is_empty() {
        return (best_seqs, best_offsets);
    }
    let mut best_cost = predicted_block_cost(buffer, start, &best_seqs);

    // Repricing passes: rebuild the model from the current best parse and
    // reparse. Keep iterating while it strictly improves the predicted cost.
    for _ in 0..reprice_passes {
        model = build_price_model(buffer, start, &best_seqs);
        let (seqs, offsets) = optimal_parse(
            matcher, buffer, cfg, &model, true, // chains already populated by pass 1
        );
        if seqs.is_empty() {
            break;
        }
        let cost = predicted_block_cost(buffer, start, &seqs);
        if cost < best_cost {
            best_cost = cost;
            best_seqs = seqs;
            best_offsets = offsets;
        } else {
            break; // no further improvement
        }
    }

    (best_seqs, best_offsets)
}

/// Predict the total compressed body size (in bytes) for a parse, used to pick
/// the better of two repricing passes. Sums the literals section and sequences
/// section the encoder would actually emit. Cheap relative to the parse itself.
fn predicted_block_cost(buffer: &[u8], start: usize, sequences: &[Seq]) -> usize {
    let all_literals = reconstruct_literals(buffer, start, sequences);
    let freq = histogram(&all_literals);
    let (lit_section, _) = build_literals_section(&all_literals, &freq, None);
    let mut coded = Vec::with_capacity(sequences.len());
    let mut hists = [[0u32; 64]; 3];
    sequence_codes(sequences, &mut coded, &mut hists);
    let (seq_section, _) = build_sequences_section(&coded, &hists, &[None; 3]);
    lit_section.len() + seq_section.len()
}

/// Find the best (distance, length) match at `pos`, mixing repeat-offset
/// probes with a hash-chain search.
///
/// Repeat-offset candidates are checked first: the three slots in
/// `block_offsets` (per RFC 8478 §3.1.1.5, the most-recent offset is at
/// index 0). Repeat-offset matches cost only the FSE code 1..=3 in the
/// offset stream (1 to ~5 bits depending on FSE table) versus the
/// `floor(log2(distance + 3))` extra bits a fresh offset spends, so we
/// prefer them over a fresh-offset match of equal length.
///
/// The third return value flags whether the chosen match is the most-recent
/// repeat offset (`offset_value == 1`). That's a useful hint for the lazy
/// parser: a rep-0 match is so cheap that the lazy probe should require a
/// larger gain before throwing it away.
fn best_at(
    matcher: &MatchFinder,
    buffer: &[u8],
    pos: usize,
    block_offsets: &[u32; 3],
    max_chain: usize,
    nice_match: usize,
) -> (usize, usize, bool) {
    // Repeat-offset probes. A repeat offset costs only the FSE code (1..=3) in
    // the offset stream and — crucially — emits NO offset extra bits, whereas
    // a fresh offset at distance D spends ~log2(D) FSE-code bits PLUS ~log2(D)
    // extra bits. On real corpora those offset extra bits are the single
    // largest part of the output, so a repeat match that is several bytes
    // shorter than the best fresh match is often still the cheaper encoding.
    let mut rep_len: usize = 0;
    let mut rep_dist: usize = 0;
    let mut rep_is_rep1: bool = false;
    for (i, &d) in block_offsets.iter().enumerate() {
        let len = matcher.check_repeat_offset(buffer, pos, d as usize);
        // Prefer earlier rep slots on ties (they encode in fewer bits and
        // don't perturb the ring).
        if len > rep_len {
            rep_len = len;
            rep_dist = d as usize;
            rep_is_rep1 = i == 0;
        }
    }
    if rep_len >= nice_match {
        return (rep_dist, rep_len, rep_is_rep1);
    }

    // Hash-chain probe (longest fresh match).
    let fresh = matcher.find_match(buffer, pos, buffer.len(), max_chain, nice_match);

    match fresh {
        Some(m) if rep_len >= MIN_MATCH => {
            // Both a repeat and a fresh candidate exist. The fresh match must
            // beat the repeat by enough length to pay for the offset bits it
            // spends that the repeat avoids. A fresh offset at distance D costs
            // roughly `2 * log2(D + 3)` bits more than a repeat; each matched
            // byte is worth ~6 bits, so require the fresh match to be longer by
            // at least `2 * log2(D) / 6` bytes.
            let val = m.distance as u32 + 3;
            let log2d = 31 - val.leading_zeros();
            let margin = ((2 * log2d) / 6).max(1) as usize;
            if m.length >= rep_len + margin {
                (
                    m.distance,
                    m.length,
                    m.distance == block_offsets[0] as usize,
                )
            } else {
                (rep_dist, rep_len, rep_is_rep1)
            }
        }
        Some(m) => (
            m.distance,
            m.length,
            m.distance == block_offsets[0] as usize,
        ),
        None => (rep_dist, rep_len, rep_is_rep1),
    }
}

/// Pick the best per-table FSE mode (Predefined or FSE_Compressed) given the
/// codes used. Returns `(encoder, mode_bits, header_bytes)`. `mode_bits` is
/// the 2-bit field stored in the Symbol_Compression_Modes byte
/// (`0b00`=Predefined, `0b10`=FSE_Compressed). `header_bytes` is empty for
/// Predefined.
///
/// We pick FSE_Compressed only when its predicted FSE-bitstream byte count
/// plus header bytes is smaller than the predefined-table's predicted
/// bitstream bytes by at least a 4-byte threshold (to avoid noisy wins from
/// short blocks).
fn pick_table(
    hist: &[u32],
    n: usize,
    default_counts: &[i16],
    default_al: u8,
    max_al: u8,
    prev: Option<&FseDist>,
) -> (FseEncoder, u8, Vec<u8>, FseDist) {
    // Predicted bytes using the predefined distribution.
    let default_bytes = (predict_fse_bits(default_counts, hist, default_al) / 8 + 1) as usize;
    // ... and the previous block's (no header either), if it codes every
    // symbol present.
    let repeat_bytes = prev.map(|d| {
        let bits = predict_fse_bits(d.counts(), hist, d.accuracy_log);
        if bits == u64::MAX {
            usize::MAX
        } else {
            (bits / 8 + 1) as usize
        }
    });

    // Pick an accuracy_log for custom: roughly log2(n) but capped.
    let mut al = max_al;
    while al > 5 && (1u32 << al) > (n as u32) * 4 {
        al -= 1;
    }
    if al < 5 {
        al = 5;
    }

    let mut best_fixed = default_bytes;
    if let Some(r) = repeat_bytes {
        best_fixed = best_fixed.min(r);
    }
    // Try to build normalised counts.
    let custom = build_normalised_counts(hist, n as u32, al);
    if let Some(counts) = custom {
        let pred_bits_custom = predict_fse_bits(&counts, hist, al);
        let header = encode_fse_table_header(&counts, al);
        let custom_bytes = (pred_bits_custom / 8 + 1) as usize + header.len();
        // Threshold: only switch to custom if it saves at least 2 bytes (to
        // pay for noise in the estimates without being too greedy).
        if custom_bytes + 2 < best_fixed {
            let enc = FseEncoder::from_normalized(&counts, al);
            return (enc, 0b10, header, FseDist::new(&counts, al));
        }
    }
    if let (Some(d), Some(r)) = (prev, repeat_bytes)
        && r < default_bytes
    {
        let enc = FseEncoder::from_normalized(d.counts(), d.accuracy_log);
        return (enc, 0b11, Vec::new(), *d);
    }
    let predef_enc = FseEncoder::from_normalized(default_counts, default_al);
    (
        predef_enc,
        0b00,
        Vec::new(),
        FseDist::new(default_counts, default_al),
    )
}

/// Predict the bit count of an FSE bitstream over `codes_hist` (per-code
/// occurrence counts) under the distribution given by `counts` /
/// `accuracy_log`.
///
/// For each code `s` with count `n_s` occurrences and normalised count
/// `c_s`, the average FSE step uses `accuracy_log - floor(log2(c_s))` bits
/// (with `c_s = -1` treated as a single state always reading
/// `accuracy_log` bits). We just sum that across all occurrences.
fn predict_fse_bits(counts: &[i16], hist: &[u32], accuracy_log: u8) -> u64 {
    let mut total: u64 = 0;
    let al = u64::from(accuracy_log) * u64::from(PRICE_ONE);
    for (s, &h) in hist.iter().enumerate() {
        if h == 0 {
            continue;
        }
        // A code the distribution leaves out can't be encoded with it.
        let c = counts.get(s).copied().unwrap_or(0);
        if c == 0 {
            return u64::MAX;
        }
        // `al - log2(c)` bits per occurrence, in 1/256 bits.
        let bits = al - u64::from(log2_fp(c.max(1) as u32));
        total += u64::from(h) * bits;
    }
    total >> PRICE_SHIFT
}

/// Are all bytes of `s` the same value? Used to detect RLE_Block opportunities.
fn all_same(s: &[u8]) -> bool {
    if s.is_empty() {
        return true;
    }
    let first = s[0];
    s.iter().all(|&b| b == first)
}

/// One LZ77 sequence after repeat-offset assignment. `offset_value` is the
/// number the FSE/extra-bits encoder will emit — either `distance + 3` for a
/// fresh offset, or `1..=3` aliasing one of the three previous offsets.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Seq {
    pub(crate) literal_length: u32,
    pub(crate) match_length: u32,
    pub(crate) offset_value: u32,
}

/// Sequences and literal bytes of one block, as the fast parsers produce
/// them: each sequence's literals are copied out as it is found, so the
/// literal stream needs no second pass over the block.
///
/// Both buffers are sized up front for the worst case of the block (every
/// sequence of the fast parsers covers at least [`MIN_SEQ_SPAN`] bytes), so
/// a parser writes through a [`SeqSink`] with plain stores and no growth
/// checks.
pub(crate) struct SeqStore {
    /// Sequences in `seqs[..n_seqs]`.
    seqs: Vec<Seq>,
    n_seqs: usize,
    /// Literal bytes in `lits[..lit_len]`. The buffer is kept
    /// [`LIT_SLACK`] bytes longer than the block so short runs can be copied
    /// in one fixed-size move.
    lits: Vec<u8>,
    lit_len: usize,
}

/// Fewest bytes of the block a sequence of the fast parsers accounts for
/// (their matches are at least this long).
const MIN_SEQ_SPAN: usize = 4;

/// Bytes the literal buffer extends past the block, and the length of the
/// fixed-size copy short literal runs take.
const LIT_SLACK: usize = 16;

impl SeqStore {
    pub(crate) fn new() -> Self {
        Self {
            seqs: Vec::new(),
            n_seqs: 0,
            lits: Vec::new(),
            lit_len: 0,
        }
    }

    /// Empty the store for a block of `block_len` bytes.
    pub(crate) fn reset(&mut self, block_len: usize) {
        self.n_seqs = 0;
        self.lit_len = 0;
        let max_seqs = block_len / MIN_SEQ_SPAN + 1;
        if self.seqs.len() < max_seqs {
            self.seqs.resize(
                max_seqs,
                Seq {
                    literal_length: 0,
                    match_length: 0,
                    offset_value: 0,
                },
            );
        }
        if self.lits.len() < block_len + LIT_SLACK {
            self.lits.resize(block_len + LIT_SLACK, 0);
        }
    }

    /// The sequences gathered so far.
    pub(crate) fn seqs(&self) -> &[Seq] {
        &self.seqs[..self.n_seqs]
    }

    /// The literal bytes gathered so far.
    pub(crate) fn literals(&self) -> &[u8] {
        &self.lits[..self.lit_len]
    }

    /// A writer appending to the store; hand its counts back to
    /// [`Self::commit`].
    pub(crate) fn sink(&mut self) -> SeqSink<'_> {
        SeqSink {
            seqs: &mut self.seqs,
            lits: &mut self.lits,
            ns: self.n_seqs,
            nl: self.lit_len,
        }
    }

    /// Take the counts of a finished [`SeqSink`].
    pub(crate) fn commit(&mut self, (ns, nl): (usize, usize)) {
        self.n_seqs = ns;
        self.lit_len = nl;
    }

    /// Append `buf[from..from + len]` to the literals.
    pub(crate) fn add_literals(&mut self, buf: &[u8], from: usize, len: usize) {
        let lp = self.lit_len;
        self.lits[lp..lp + len].copy_from_slice(&buf[from..from + len]);
        self.lit_len = lp + len;
    }
}

/// Appends sequences and their literals to a [`SeqStore`]'s buffers, with
/// the counts held locally so a parser's loop keeps them in registers.
pub(crate) struct SeqSink<'a> {
    seqs: &'a mut [Seq],
    lits: &'a mut [u8],
    ns: usize,
    nl: usize,
}

impl SeqSink<'_> {
    /// Record a sequence whose literals are `buf[anchor..anchor + ll]`.
    #[inline(always)]
    pub(crate) fn push(
        &mut self,
        buf: &[u8],
        anchor: usize,
        ll: usize,
        ml: usize,
        offset_value: u32,
    ) {
        let lp = self.nl;
        if ll <= LIT_SLACK && anchor + LIT_SLACK <= buf.len() {
            // `lp + ll` stays within the block, and the buffer has
            // `LIT_SLACK` bytes past it.
            self.lits[lp..lp + LIT_SLACK].copy_from_slice(&buf[anchor..anchor + LIT_SLACK]);
        } else {
            self.lits[lp..lp + ll].copy_from_slice(&buf[anchor..anchor + ll]);
        }
        self.nl = lp + ll;
        self.seqs[self.ns] = Seq {
            literal_length: ll as u32,
            match_length: ml as u32,
            offset_value,
        };
        self.ns += 1;
    }

    /// The sequence and literal counts, for [`SeqStore::commit`].
    pub(crate) fn finish(self) -> (usize, usize) {
        (self.ns, self.nl)
    }
}

/// Build a Raw_Literals_Block section: literal-section header + raw bytes.
fn build_raw_literals_section_one(literals: &[u8]) -> Vec<u8> {
    let regen = literals.len();
    let mut out = Vec::with_capacity(3 + regen);
    // Raw_Literals_Block = type 0. Choose Size_Format to fit `regen`.
    if regen < 32 {
        // 1-byte header: SF=00, type=00. Size in upper 5 bits.
        let hdr = (regen as u8) << 3;
        out.push(hdr);
    } else if regen < 4096 {
        // 2-byte header: SF=01, 12-bit regen.
        let byte0 = (((regen & 0xF) as u8) << 4) | (0b01 << 2);
        let byte1 = (regen >> 4) as u8;
        out.push(byte0);
        out.push(byte1);
    } else {
        // 3-byte header: SF=11, 20-bit regen.
        let byte0 = (((regen & 0xF) as u8) << 4) | (0b11 << 2);
        let byte1 = ((regen >> 4) & 0xFF) as u8;
        let byte2 = ((regen >> 12) & 0xFF) as u8;
        out.push(byte0);
        out.push(byte1);
        out.push(byte2);
    }
    out.extend_from_slice(literals);
    out
}

/// Build the literals section, choosing the smallest of: Compressed
/// (Block_Type=10, fresh Huffman tree), Treeless (Block_Type=11, reusing
/// `prev_lengths`), or Raw (Block_Type=00). Returns `(section_bytes, new_huff_lengths)`
/// where `new_huff_lengths` is `Some` iff the picked section carries — or
/// reuses — a Huffman tree (i.e. the next block could use Treeless from it).
///
/// The two Huffman candidates are compared by their predicted size (exact
/// up to the padding of the last byte of each stream), and only the better
/// one is encoded.
fn build_literals_section(
    literals: &[u8],
    freq: &[u32; 256],
    prev_lengths: Option<&HuffLengths>,
) -> (Vec<u8>, Option<HuffLengths>) {
    let regen = literals.len();
    let raw = |literals: &[u8]| (build_raw_literals_section_one(literals), None);
    if regen < 32 {
        return raw(literals);
    }
    // Fresh tree and its serialisation.
    let fresh = build_huff_lengths(freq)
        .and_then(|lengths| huff_tree_description(&lengths).map(|tree| (lengths, tree)));
    // The previous tree is usable if it codes every byte present.
    let prev = prev_lengths.filter(|p| freq.iter().zip(p.iter()).all(|(&f, &l)| f == 0 || l != 0));

    let fresh_cost = fresh
        .as_ref()
        .map(|(lengths, tree)| predicted_bits(lengths, freq).div_ceil(8) as usize + tree.len());
    let prev_cost = prev.map(|lengths| predicted_bits(lengths, freq).div_ceil(8) as usize);
    let use_prev = match (prev_cost, fresh_cost) {
        (Some(p), Some(f)) => p <= f,
        (Some(_), None) => true,
        _ => false,
    };
    // Not worth encoding when even the predicted payload (plus room for the
    // header and jump table) is no smaller than the raw bytes.
    let best_cost = if use_prev { prev_cost } else { fresh_cost };
    if best_cost.is_none_or(|c| c + 8 >= regen + 3) {
        return raw(literals);
    }
    let raw_len = raw_literals_section_len(regen);
    let try_fresh = || {
        let (lengths, tree) = fresh.as_ref()?;
        let section = try_build_huffman_literals_section_with(literals, lengths, Some(tree))?;
        (section.len() < raw_len).then_some((section, Some(*lengths)))
    };
    let try_prev = || {
        let lengths = prev?;
        let section = try_build_huffman_literals_section_with(literals, lengths, None)?;
        (section.len() < raw_len).then_some((section, Some(*lengths)))
    };
    let picked = if use_prev {
        try_prev().or_else(try_fresh)
    } else {
        try_fresh().or_else(try_prev)
    };
    picked.unwrap_or_else(|| raw(literals))
}

/// The smaller serialisation of a Huffman tree: direct nibble-packed weights
/// (only valid for ≤ 128 weights) or FSE-compressed weights (mandatory above
/// 128 weights, and often smaller for large skewed alphabets even below the
/// cap). `None` if neither can express it.
fn huff_tree_description(lengths: &HuffLengths) -> Option<Vec<u8>> {
    let (weights, _max_num_bits) = lengths_to_weights(lengths);
    let direct = (weights.len() <= 128).then(|| encode_huff_tree_direct(&weights));
    let fse = encode_huff_tree_fse(&weights);
    match (direct, fse) {
        (Some(d), Some(f)) => Some(if f.len() < d.len() { f } else { d }),
        (d, f) => d.or(f),
    }
}

/// Compute the byte size a Raw_Literals_Block section will take for `regen`
/// bytes (header + payload).
fn raw_literals_section_len(regen: usize) -> usize {
    let header = if regen < 32 {
        1
    } else if regen < 4096 {
        2
    } else {
        3
    };
    header + regen
}

/// Try building a literals section using a Huffman tree.
///
/// With `tree = Some(description)`, emits a Compressed_Literals_Block
/// (Block_Type=10) carrying that serialised tree; with `None`, a
/// Treeless_Literals_Block (Block_Type=11) reusing the previous block's
/// tree, which the caller has checked codes every byte of `literals`.
///
/// Returns `None` if a structural limit is exceeded (regen/comp size beyond
/// 18 bits, a stream over 64 KiB, etc.).
fn try_build_huffman_literals_section_with(
    literals: &[u8],
    lengths: &HuffLengths,
    tree: Option<&[u8]>,
) -> Option<Vec<u8>> {
    let regen = literals.len();
    if regen == 0 {
        return None;
    }
    if regen > (1 << 18) - 1 {
        return None; // Exceeds the SF=11 18-bit field.
    }
    let fresh_tree = tree.is_some();
    let tree_bytes = tree.unwrap_or(&[]);
    let enc = build_huff_encoder(lengths);

    // Encode the literal stream(s) straight into the payload, after the
    // tree description and (for 4 streams) the jump table.
    let use_4_stream = regen > 1023;
    let mut payload = Vec::with_capacity(tree_bytes.len() + 6 + regen + regen / 4 + 64);
    payload.extend_from_slice(tree_bytes);
    if use_4_stream {
        let jump = payload.len();
        payload.extend_from_slice(&[0; 6]);
        let per = regen.div_ceil(4);
        let mut sizes = [0usize; 3];
        for (k, part) in literals.chunks(per).enumerate() {
            let len = append_huff_stream(&enc, part, &mut payload);
            if k < 3 {
                sizes[k] = len;
            }
        }
        for (k, &len) in sizes.iter().enumerate() {
            let len = u16::try_from(len).ok()?;
            payload[jump + 2 * k..jump + 2 * k + 2].copy_from_slice(&len.to_le_bytes());
        }
    } else {
        append_huff_stream(&enc, literals, &mut payload);
    }

    let comp_size = payload.len();

    // Pick Size_Format / header layout.
    let (sf, header_bytes): (u8, usize) = if !use_4_stream {
        if regen >= 1024 || comp_size >= 1024 {
            return None;
        }
        (0b00, 3)
    } else if regen < 1024 && comp_size < 1024 {
        (0b01, 3)
    } else if regen < 16384 && comp_size < 16384 {
        (0b10, 4)
    } else if regen < (1 << 18) && comp_size < (1 << 18) {
        (0b11, 5)
    } else {
        return None;
    };

    let lit_block_type: u8 = if fresh_tree { 0b10 } else { 0b11 };
    let lhd_low_4_bits = lit_block_type | (sf << 2); // bits 0..3 of byte 0.

    let mut out = Vec::with_capacity(header_bytes + comp_size);
    match (sf, header_bytes) {
        (0b00, 3) | (0b01, 3) => {
            // 24-bit field: [LHD low 4 = type+sf][regen 10][comp 10] = 24 bits.
            // Layout (decoder formula):
            //   byte0 = lhd_low_4 | ((regen & 0xF) << 4)
            //   byte1 = (regen >> 4) | ((comp & 0x3) << 6)
            //   byte2 = (comp >> 2)
            let b0 = lhd_low_4_bits | (((regen & 0xF) as u8) << 4);
            let b1 = ((regen >> 4) as u8 & 0x3F) | (((comp_size & 0x3) as u8) << 6);
            let b2 = (comp_size >> 2) as u8;
            out.push(b0);
            out.push(b1);
            out.push(b2);
        }
        (0b10, 4) => {
            // 32-bit field: [LHD low 4][regen 14][comp 14].
            //   byte0 = lhd_low_4 | ((regen & 0xF) << 4)
            //   byte1 = (regen >> 4) & 0xFF
            //   byte2 = ((regen >> 12) & 0x3) | ((comp & 0x3F) << 2)
            //   byte3 = (comp >> 6)
            let b0 = lhd_low_4_bits | (((regen & 0xF) as u8) << 4);
            let b1 = ((regen >> 4) & 0xFF) as u8;
            let b2 = (((regen >> 12) & 0x3) as u8) | (((comp_size & 0x3F) as u8) << 2);
            let b3 = (comp_size >> 6) as u8;
            out.push(b0);
            out.push(b1);
            out.push(b2);
            out.push(b3);
        }
        (0b11, 5) => {
            // 40-bit field: [LHD low 4][regen 18][comp 18].
            // bits = byte0 | (byte1<<8) | (byte2<<16) | (byte3<<24) | (byte4<<32)
            // regen = (bits >> 4) & 0x3FFFF
            // comp  = (bits >> 22) & 0x3FFFF
            let bits: u64 = (lhd_low_4_bits as u64)
                | ((regen as u64 & 0x3_FFFF) << 4)
                | ((comp_size as u64 & 0x3_FFFF) << 22);
            out.push((bits & 0xFF) as u8);
            out.push(((bits >> 8) & 0xFF) as u8);
            out.push(((bits >> 16) & 0xFF) as u8);
            out.push(((bits >> 24) & 0xFF) as u8);
            out.push(((bits >> 32) & 0xFF) as u8);
        }
        _ => unreachable!(),
    }
    out.extend_from_slice(&payload);
    Some(out)
}

/// Map an LZ77 (distance, literal_length) into the encoded `offset_value`
/// the bitstream will carry, updating the per-block repeat-offset ring per
/// RFC 8478 §3.1.1.5 ("Repeat Offsets").
///
/// For a distance equal to one of the three most recent offsets, we emit a
/// code in 1..=3 — much shorter than `distance + 3` for any meaningful
/// distance. The special case `LL == 0` makes code 1 alias the second offset
/// (saving the slot when literal-less back-references repeat).
#[inline]
pub(crate) fn assign_offset(distance: u32, literal_length: u32, prev: &mut [u32; 3]) -> u32 {
    debug_assert!(distance > 0);
    if literal_length > 0 {
        // Normal case.
        if distance == prev[0] {
            // No history change.
            return 1;
        }
        if distance == prev[1] {
            prev.swap(0, 1);
            return 2;
        }
        if distance == prev[2] {
            // [prev[2], prev[0], prev[1]]
            let tmp = prev[2];
            prev[2] = prev[1];
            prev[1] = prev[0];
            prev[0] = tmp;
            return 3;
        }
    } else {
        // LL == 0: codes shift by one.
        //   code 1 → prev[1]
        //   code 2 → prev[2]
        //   code 3 → prev[0] - 1
        if distance == prev[1] {
            prev.swap(0, 1);
            return 1;
        }
        if distance == prev[2] {
            let tmp = prev[2];
            prev[2] = prev[1];
            prev[1] = prev[0];
            prev[0] = tmp;
            return 2;
        }
        if prev[0] > 1 && distance == prev[0] - 1 {
            prev[2] = prev[1];
            prev[1] = prev[0];
            prev[0] = distance;
            return 3;
        }
    }
    // No match → encode as a "literal" offset (distance + 3) and push it.
    prev[2] = prev[1];
    prev[1] = prev[0];
    prev[0] = distance;
    distance + 3
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut consumed = 0usize;
        let mut written = 0usize;

        loop {
            match self.state {
                State::Accepting => {
                    // Accept input up to BLOCK_SIZE.
                    let space = BLOCK_SIZE - self.pending_len();
                    let take = core::cmp::min(space, input.len() - consumed);
                    if take > 0 {
                        self.window
                            .extend_from_slice(&input[consumed..consumed + take]);
                        consumed += take;
                    }
                    if self.pending_len() == BLOCK_SIZE {
                        // Flush a non-final block. More input may follow, so
                        // the content size is unknown: plain windowed header.
                        if !self.header_written {
                            self.write_frame_header(None);
                            self.header_written = true;
                        }
                        self.flush_block(false);
                        self.state = State::Draining { last: false };
                    } else if !self.out_buf.is_empty() {
                        // We have header bytes pending; drain them.
                        self.state = State::Draining { last: false };
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                State::Draining { last } => {
                    let drained = self.drain_into(output, &mut written);
                    if !drained {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    if last {
                        self.state = State::Done;
                    } else {
                        self.state = State::Accepting;
                    }
                }
                State::Done => {
                    return Ok(RawProgress {
                        consumed,
                        written,
                        done: false,
                    });
                }
            }
        }
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut written = 0usize;

        loop {
            match self.state {
                State::Accepting => {
                    if !self.header_written {
                        // No block emitted yet: `pending` is the entire input,
                        // so the content size is known exactly.
                        self.write_frame_header(Some(self.pending_len() as u64));
                        self.header_written = true;
                    }
                    // Emit the final block (carries Last_Block = 1).
                    if self.pending_len() == 0 {
                        // Empty last block (Raw_Block, size 0).
                        Self::push_block_header(&mut self.out_buf, 0, 0, true);
                    } else {
                        self.flush_block(true);
                    }
                    self.state = State::Draining { last: true };
                }
                State::Draining { last } => {
                    let drained = self.drain_into(output, &mut written);
                    if !drained {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                    if last {
                        self.state = State::Done;
                    } else {
                        self.state = State::Accepting;
                    }
                }
                State::Done => {
                    return Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: true,
                    });
                }
            }
        }
    }

    /// Emit everything buffered in `pending` as a non-last block so a decoder
    /// fed the bytes produced so far reconstructs all of the input given to
    /// the encoder, without ending the frame.
    ///
    /// Zstd has no in-band sync marker: a complete block *is* the sync point,
    /// because decoders emit a block's content as soon as the whole block has
    /// arrived. The flush therefore closes the current partial block
    /// (`Last_Block = 0`) and drains it. Once a block has been flushed the
    /// frame can no longer be a known-size Single_Segment frame, so the
    /// header (if not yet written) is the windowed form.
    ///
    /// [`Flush::Full`] additionally drops the match window, so no later block
    /// back-references bytes before the flush point. The repeat-offset ring is
    /// frame-level state shared with the decoder and cannot be reset in-band,
    /// but with the window empty every candidate distance — fresh or repeat —
    /// is bounds-checked against post-flush data only, so the ring can never
    /// resolve to a pre-flush byte.
    fn raw_flush(&mut self, output: &mut [u8], mode: Flush) -> Result<RawProgress, Error> {
        let mut written = 0usize;
        loop {
            match self.state {
                State::Accepting => {
                    if self.pending_len() == 0 {
                        // Everything given so far is in emitted blocks.
                        if mode == Flush::Full {
                            self.drop_history();
                        }
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: true,
                        });
                    }
                    if !self.header_written {
                        self.write_frame_header(None);
                        self.header_written = true;
                    }
                    self.flush_block(false);
                    self.state = State::Draining { last: false };
                }
                State::Draining { last } => {
                    if !self.drain_into(output, &mut written) {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                    self.state = if last { State::Done } else { State::Accepting };
                }
                State::Done => {
                    // The frame is already complete; nothing is pending.
                    return Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: true,
                    });
                }
            }
        }
    }

    fn raw_reset(&mut self) {
        self.state = State::Accepting;
        self.window.clear();
        self.block_start = 0;
        self.out_buf.clear();
        self.out_idx = 0;
        self.matcher = MatchFinder::new(BLOCK_SIZE);
        if let Some(df) = &mut self.dfast {
            df.clear();
        }
        if let Some(f) = &mut self.fast {
            f.clear();
        }
        self.header_written = false;
        self.prev_offsets = [1, 4, 8];
        self.carry = EntropyCarry::default();
    }
}
