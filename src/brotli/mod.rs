//! Brotli (RFC 7932) — partial-but-functional implementation.
//!
//! Reference: <https://datatracker.ietf.org/doc/html/rfc7932>.
//!
//! # Scope of this build
//!
//! - **Encoder**: parses the input 64 KiB (qualities 0–3) or 256 KiB
//!   at a time. Qualities 0–3 emit a meta-block per such block, with one
//!   block type per category, a literal context map over a few trees,
//!   and the simplest distance parameters (NPOSTFIX = 0, NDIRECT = 0) —
//!   except for blocks that are a few long copies (runs, repeated data),
//!   which are gathered as from quality 4.
//!   From quality 4 the commands of several blocks are gathered into
//!   meta-blocks of up to 4 MiB, with literal and distance context maps
//!   over up to 256 trees and the distance parameters that cost least;
//!   qualities 9–11 also split each category into blocks of up to 256
//!   block types (see the private `encoder_mb` module). LZ77 matches reach back across meta-blocks up to the window — 4 MiB
//!   by default (`WBITS` 22, as the reference encoder), anything from
//!   1 KiB to 16 MiB with [`Encoder::with_window_bits`] — found by hash
//!   chains, hash buckets or a binary tree depending on the quality, which
//!   also picks a greedy or an iterative optimal parse; insert-and-copy
//!   commands use the full 704-symbol IC alphabet. **Static-dictionary
//!   references** are emitted via the private `encoder_dict::DictIndex`
//!   when a dictionary word (with one of the identity or
//!   upper-case-first transforms; at quality 11 also upper-cased whole or
//!   with its last bytes left out) sits at the current input position
//!   and would beat the in-window LZ77 match. See [`Encoder`] for memory
//!   use.
//!
//!   [`flush`](crate::Encoder::flush) is supported at every quality: the
//!   input taken so far goes out as complete meta-blocks, followed by an
//!   empty metadata meta-block that pads the stream to a byte boundary
//!   (what the reference encoder's `BROTLI_OPERATION_FLUSH` writes), so a
//!   decoder that has the output so far can produce every byte fed so
//!   far. Matches after a [`Flush::Sync`] still reach back before it;
//!   after a [`Flush::Full`] they do not.
//!
//! - **Decoder**: parses the stream header, walks the meta-block chain,
//!   and decodes:
//!   - the empty last meta-block,
//!   - metadata meta-blocks (skipped),
//!   - uncompressed meta-blocks,
//!   - **compressed meta-blocks** including simple and complex prefix
//!     codes, block-type / block-count / context-map machinery,
//!     literal context modelling, distance ring buffer, and static
//!     dictionary references via the 121-entry transform table.
//!
//! The static dictionary (Appendix A) is embedded verbatim from the
//! reference `dictionary.bin` (122,784 bytes, SHA-256
//! `20e42eb1b511c21806d4d227d07e5dd06877d8ce7b3a817f378f313653f35c70`)
//! via `include_bytes!`.
//!
//! The decoder is **buffered**: each compressed meta-block is read in
//! full into an internal buffer, then decoded synchronously, then its
//! output is streamed to the caller. The streaming API is honoured at
//! the meta-block boundary. Memory use is proportional to the largest
//! meta-block in the stream (≤ 16 MiB per spec; in practice ≤ ~256 KiB
//! for level-1+ encoders).
//!
//! Bit ordering is LSB-first within each byte (same as deflate).
//!
//! # Not implemented
//!
//! - The large-window flag (WBITS first bit = 1, next 3 bits = 0,
//!   next 3 bits = 1) is rejected as `Unsupported`.
//! - Encoder-side static-dictionary transforms that leave out the first
//!   bytes of a word, and upper-casing beyond ASCII letters. The decoder
//!   handles all 121 transforms.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Algorithm, Flush, RawDecoder, RawEncoder, RawProgress};

mod context;
mod dictionary;
mod encoder_ctx;
mod encoder_dict;
mod encoder_huffman;
mod encoder_iac;
mod encoder_lz77;
mod encoder_mb;
mod encoder_optimal;
mod huffman;
mod transforms;

#[cfg(test)]
mod decoder_tests;

use alloc::rc::Rc;

use context::ContextMode;
use huffman::{BitSource, HuffmanDecoder};

use encoder_dict::DictIndex;
use encoder_huffman::reverse_bits;
use encoder_lz77::{BucketFinder, MatchFinder, TreeFinder};

/// Zero-sized marker type implementing [`Algorithm`] for Brotli.
#[derive(Debug, Clone, Copy, Default)]
pub struct Brotli;

/// Tunables for the brotli encoder.
///
/// `quality` follows the reference brotli convention: `0` is fastest /
/// largest output, `11` is slowest / smallest output. The default `6`
/// mirrors the reference CLI and is a reasonable starting point. Values
/// outside `0..=11` are clamped at encoder construction time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderConfig {
    /// Quality level in `0..=11`. Lower is faster, higher is smaller.
    pub quality: u8,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self { quality: 6 }
    }
}

/// Internal expansion of [`EncoderConfig::quality`] into the match-
/// finder tuning knobs and feature toggles the encoder actually
/// consults. Higher quality widens the chain budget, raises the
/// nice-match cutoff, and enables the static-dictionary path.
#[derive(Debug, Clone, Copy)]
struct LevelParams {
    finder: encoder_lz77::FinderParams,
    /// When `false`, the encoder skips the static-dictionary lookup
    /// entirely (saves ~80 KiB of working memory + per-position probe
    /// cost on the lowest quality settings).
    use_dict: bool,
    /// Number of iterative optimal-parse passes (zopfli-style). `0`
    /// selects the single-pass greedy parser; `≥1` runs the forward DP in
    /// [`encoder_optimal`], rebuilding the cost model from the previous
    /// pass's histograms each round. Only enabled at the top quality
    /// tiers where the extra parse time is worth the ratio.
    opt_passes: u32,
    /// Whether the greedy parse looks one position ahead before taking a
    /// copy (lazy matching).
    lazy: bool,
    /// Meta-block size (at most [`MAX_BLOCK`]): smaller at the low
    /// qualities, where a block of incompressible data mixed with some
    /// that is not costs more time, and the larger blocks' fewer headers
    /// save less.
    block: usize,
    /// How the top qualities code their meta-blocks, which gather several
    /// parse blocks (`None`: one meta-block per parse block, coded more
    /// simply).
    mb: Option<encoder_mb::MbEffort>,
    /// Whether the optimal parse also tries the distances next to the last
    /// two (short codes 4 to 15) at every position.
    near_reps: bool,
    /// Copies the optimal parse takes whole from this length.
    take_whole: usize,
    /// Command starts the optimal parse tries copies at ring distances
    /// from (see `encoder_optimal::ParseOptions::starts`).
    starts: usize,
    /// Whether the optimal parse looks for dictionary words upper-cased
    /// whole or cut short too.
    full_dict: bool,
    /// How far back the optimal parse looks for copies of 2 and 3 bytes on
    /// machine code (0: not at all).
    short_back: usize,
}

impl LevelParams {
    /// Bytes the optimal parse's tree finder is ordered on.
    fn tree_nice(&self) -> usize {
        self.finder.nice_match.max(258)
    }

    /// Clamp `quality` to `0..=11` and expand to the matching tuning
    /// knobs. Mirrors the spirit of the reference brotli quality table:
    /// low quality → shallow chain, no dictionary; high quality → deep
    /// chain, dictionary references, eager match acceptance.
    const fn from_quality(quality: u8) -> Self {
        // Clamp instead of returning Err — keeping the public surface
        // infallible matches the reference brotli CLI's behaviour.
        let q = if quality > 11 { 11 } else { quality };
        // (max_chain, nice_match, use_dict, cost_match). At 9-11
        // `max_chain` bounds the tree walk instead: deeper than a few dozen
        // nodes, it finds little more at q9-10 but on binaries, whose
        // common four-byte patterns grow deep trees, where it costs most.
        let (max_chain, nice_match, use_dict, cost_match) = match q {
            0 => (2, 8, false, false),
            1 => (4, 16, false, false),
            2 => (8, 24, false, false),
            3 => (16, 32, false, false),
            4 => (24, 48, true, true),
            5 => (48, 96, true, true),
            6 => (64, 128, true, true),
            7 => (96, 192, true, true),
            8 => (160, 256, true, true),
            9 => (32, 384, true, true),
            10 => (64, 768, true, true),
            // 11 (and clamp-from-above)
            _ => (512, 1024, true, true),
        };
        // Middle tiers find matches in small hash buckets rather than
        // hash chains (0 = chains).
        let bucket_ways = match q {
            4 => 32,
            5 => 32,
            6 => 64,
            7 => 128,
            8 => 128,
            _ => 0,
        };
        // Iterative optimal parse on the slowest tiers, where the extra
        // DP passes buy meaningful ratio over greedy.
        let opt_passes = match q {
            9 => 2,
            10 => 2,
            11 => 3,
            _ => 0,
        };
        Self {
            finder: encoder_lz77::FinderParams {
                max_chain,
                nice_match,
                cost_match,
                bucket_ways,
            },
            use_dict,
            opt_passes,
            lazy: q >= 5,
            block: if q < 4 { 1 << 16 } else { MAX_BLOCK },
            mb: match q {
                4..=8 => Some(encoder_mb::MbEffort { split_iters: 0 }),
                9 => Some(encoder_mb::MbEffort { split_iters: 2 }),
                10 => Some(encoder_mb::MbEffort { split_iters: 3 }),
                11 => Some(encoder_mb::MbEffort { split_iters: 4 }),
                _ => None,
            },
            near_reps: q >= 11,
            take_whole: if q <= 9 { 160 } else { 256 },
            starts: if q >= 11 { 3 } else { 1 },
            full_dict: q >= 10,
            short_back: if q >= 10 { 64 } else { 0 },
        }
    }
}

impl Algorithm for Brotli {
    const NAME: &'static str = "brotli";
    type Encoder = Encoder;
    type Decoder = Decoder;
    type EncoderConfig = EncoderConfig;
    type DecoderConfig = ();
    fn encoder_with(c: EncoderConfig) -> Encoder {
        Encoder::with_config(c)
    }
    fn decoder_with(_: ()) -> Decoder {
        Decoder::new()
    }
}

// ─── shared bit primitives ───────────────────────────────────────────────
//
// LSB-first throughout. The encoder uses a streaming BitWriter; the
// decoder buffers raw stream bytes and decodes from them with a
// `BitSource` (defined in `huffman.rs`).

/// LSB-first bit writer that accumulates into a u64 and drains it into a
/// `Vec<u8>` 32 bits at a time (so fewer than 32 bits are ever pending
/// between calls). Used only by the encoder.
#[derive(Debug, Clone, Default)]
struct BitWriter {
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    const fn new() -> Self {
        Self { acc: 0, nbits: 0 }
    }
    fn write(&mut self, value: u32, n: u32, out: &mut Vec<u8>) {
        debug_assert!(n <= 32);
        let masked: u64 = (value as u64) & ((1u64 << n) - 1);
        self.put(masked, n, out);
    }

    /// Write a prefix code from a [`CodeTable`] entry.
    #[inline]
    fn write_code(&mut self, packed: u32, out: &mut Vec<u8>) {
        self.put((packed & 0xFFFF) as u64, packed >> 16, out);
    }

    /// Append `n` bits of `value`, which has no bits set above them.
    #[inline]
    fn put(&mut self, value: u64, n: u32, out: &mut Vec<u8>) {
        debug_assert!(n <= 32 && value >> n == 0 && self.nbits < 32);
        self.acc |= value << self.nbits;
        self.nbits += n;
        if self.nbits >= 32 {
            out.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.nbits -= 32;
        }
    }

    fn align(&mut self, out: &mut Vec<u8>) {
        while self.nbits > 0 {
            out.push(self.acc as u8);
            self.acc >>= 8;
            self.nbits = self.nbits.saturating_sub(8);
        }
        self.acc = 0;
    }
    const fn pending_bits(&self) -> u32 {
        self.nbits
    }
}

// ─── encoder ────────────────────────────────────────────────────────────
//
// Wire format produced (per RFC 7932 §9.2):
//
//   WBITS                 (1, 4 or 7 bits, §9.1: the window, 22 by
//                          default; less for a whole stream of at most
//                          MAX_BLOCK bytes: 16, a single 0 bit, up to
//                          64 KiB - 16)
//   [meta-block]*         (one compressed meta-block per ≤ MAX_BLOCK bytes
//                          of input, plus an empty ISLAST=1/ISLASTEMPTY=1
//                          terminator when input is empty)
//
// Per meta-block (compressed, single-block-type variant):
//
//   ISLAST                (1 bit, 1 on the last meta-block)
//   ISLASTEMPTY           (1 bit, only when ISLAST; we never use this path
//                          unless the entire stream is empty)
//   MNIBBLES              (2 bits) — 0 = 4 nibbles (we always use 4)
//   MLEN-1                (16 bits) — fits up to 65 536 in our chunks
//   ISUNCOMPRESSED        (1 bit, omitted when ISLAST=1) — always 0 here
//   NBLTYPESL/I/D         (1 bit each) — all "1 block type"
//   NPOSTFIX (2), NDIRECT (4) — both zero
//   CMODE[0]              (2 bits) — LSB6
//   NTREESL               (1 bit) — 1 context, no literal context map
//   NTREESD               (1 bit) — 1 distance tree, no distance context map
//   <literal prefix code> — complex or simple-NSYM=1
//   <IC prefix code>     — complex or simple-NSYM=1
//   <distance prefix code> — complex or simple-NSYM=1
//   <command stream>     — Huffman-coded commands + literals
//
// For empty input the encoder emits just the WBITS header + ISLAST=1 +
// ISLASTEMPTY=1 + pad → a single 0x06 byte, preserving the wire output
// the old uncompressed-only encoder produced for empty input.
//
// A flush closes the pending input as ISLAST=0 meta-blocks and appends an
// empty metadata meta-block (§9.2), whose header ends with padding to the
// next byte boundary:
//
//   ISLAST                (1 bit)  = 0
//   MNIBBLES              (2 bits) = 3 → MLEN is zero, a metadata block
//   reserved              (1 bit)  = 0
//   MSKIPBYTES            (2 bits) = 0 → MSKIPLEN is zero, no bytes follow
//   <zero bits up to the byte boundary>

/// Largest meta-block the encoder writes. Larger meta-blocks spread the
/// cost of their prefix codes over more data; the parse and the
/// statistics of one meta-block take memory in proportion.
const MAX_BLOCK: usize = 1 << 18;

/// Largest meta-block the top qualities gather (see `encoder_mb`), and
/// the most literals it may hold (the block splitting's tables grow with
/// them).
const MB_MAX_LEN: usize = 4 << 20;
const MB_MAX_LITERALS: usize = 1 << 20;

/// Qualities 0-3 gather blocks with at most a command per this many bytes
/// and a literal per [`RUN_BLOCK_BYTES_PER_LITERAL`] into one meta-block.
const RUN_BLOCK_BYTES_PER_CMD: usize = 2048;
const RUN_BLOCK_BYTES_PER_LITERAL: usize = 256;

/// Window size (`log2`) the encoder uses unless told otherwise
/// ([`Encoder::with_window_bits`]); the reference encoder's default.
pub const DEFAULT_WINDOW_BITS: u8 = 22;

/// Smallest and largest window sizes (`log2`) of RFC 7932 §9.1.
const MIN_WINDOW_BITS: u8 = 10;
const MAX_WINDOW_BITS: u8 = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EncStage {
    NeedHeader,
    Buffering,
    Draining,
    Done,
}

/// Streaming brotli encoder.
///
/// # Window and memory
///
/// Copies reach back up to the window: `2^window_bits − 16` bytes
/// ([`DEFAULT_WINDOW_BITS`] = 22, i.e. 4 MiB, unless set with
/// [`Encoder::with_window_bits`]), across meta-blocks. A stream whose whole
/// input is known to be shorter when its header is written (at most
/// 256 KiB passed to [`finish`](crate::Encoder::finish) without an
/// earlier flush) declares a smaller window, which costs nothing.
///
/// The encoder holds the window's worth of input it has already compressed,
/// plus up to a quarter window (at least a block) more before shifting
/// it, and up to two blocks of new input (blocks are 64 KiB at qualities
/// 0–3, 256 KiB above). From quality 4 it also keeps the input of the
/// meta-block it is gathering (up to 4 MiB, already within the window
/// unless that is smaller) and its commands (at most 20 bytes per 4
/// bytes of input, much less on most data); on top of that, the match
/// finder of the quality, with `W = 2^window_bits`:
///
/// | quality | match finder                                   | memory                          |
/// |---------|------------------------------------------------|---------------------------------|
/// | 0–3     | hash chains over the last `min(W, 2^18)` bytes | `4·min(W, 2^18)` + 128–512 KiB  |
/// | 4–5     | hash buckets, 32 ways                          | 4 MiB (0.5 MiB if `W` ≤ 64 KiB) |
/// | 6       | hash buckets, 64 ways                          | 8 MiB (1 MiB)                   |
/// | 7–8     | hash buckets, 128 ways                         | 16 MiB (2 MiB)                  |
/// | 9–11    | binary tree over the window                    | `8·W` + 256–512 KiB             |
///
/// Qualities 9–11 also hold the optimal parse's tables for one meta-block:
/// 52 bytes per byte of the block (60 at quality 11) plus 8 per match
/// candidate (at most 16 a byte) and 16 per dictionary-word candidate,
/// i.e. 13 MiB and up, some 18 MiB on text. Measured at the default window (`W` = 4 MiB), on
/// text: about 7 MiB in all at quality 1, 21 MiB at quality 6 and 68 MiB
/// at quality 11 (plus the encoded output not yet handed out). The
/// encoder never needs more of the input than that: it compresses a block
/// at a time as input comes (at quality 4 and above, and below it for
/// blocks of runs, the output of a meta-block appears once it is
/// complete: every 4 MiB, or at a flush).
#[derive(Debug, Clone)]
pub struct Encoder {
    /// Input already compressed (`buf[..hist]`, the window the next block
    /// may copy from) followed by input not yet compressed.
    buf: Vec<u8>,
    hist: usize,
    out: Vec<u8>,
    out_pos: usize,
    bw: BitWriter,
    stage: EncStage,
    /// Whether we've ever pushed input. When `finish` is called and we
    /// haven't pushed anything we emit the empty-stream terminator.
    seen_any_input: bool,
    /// Distance ring buffer, persistent across meta-blocks within a
    /// single stream — must mirror the decoder's view.
    ring: DistRing,
    /// Total bytes ever emitted across all completed meta-blocks of
    /// this stream. Mirrors the decoder's `total_out` and is used to
    /// compute `max_dist` for static-dictionary references.
    prev_total_out: u64,
    /// The two output bytes immediately preceding the next meta-block —
    /// the decoder's persistent `p1`/`p2` at block start. Used by the
    /// encoder's literal-context model to compute each literal's context
    /// id. Both 0 at stream start (matching the decoder).
    prev_out1: u8,
    prev_out2: u8,
    /// Lazily built static-dictionary index for encoder-side dictionary
    /// references. The index is ~80 KiB and is reused across meta-blocks.
    dict_index: Option<Rc<DictIndex>>,
    /// Match-finder tuning + feature toggles derived from
    /// [`EncoderConfig::quality`]. Persisted across `reset` since
    /// configuration is meant to survive resets.
    params: LevelParams,
    /// Configured window bits (survives `reset`).
    window_bits: u8,
    /// Window bits of the current stream, fixed when its header is
    /// written.
    wbits: u8,
    /// Reusable per-meta-block scratch — keeps match-finder boxes,
    /// frequency tables, and command vectors out of the per-block hot
    /// path allocator. Lazily initialised so empty-input streams pay no
    /// allocation cost.
    scratch: Option<EncScratch>,
}

/// Per-meta-block scratch buffers carried on the Encoder. Each field is
/// `clear()`ed (not freed) between meta-blocks so we keep the capacity
/// across the whole stream. The match finders persist across meta-blocks
/// (they cover the window), and are built on first use.
struct EncScratch {
    /// Window bits the match finders are built for.
    wbits: u32,
    /// Hash-chain match finder of the low qualities.
    mf: Option<MatchFinder>,
    /// Bucketed match finder of the middle qualities.
    bf: Option<BucketFinder>,
    /// Binary-tree match finder of the optimal parse.
    tree: Option<TreeFinder>,
    /// Tables of the optimal parse.
    parse: encoder_optimal::ParseTables,
    /// Hash table of the incompressible-block check.
    probe: Box<[u32]>,
    /// Commands produced by the LZ77 pass — each carries an
    /// `insert: Vec<u8>`.
    cmds: Vec<Command>,
    /// Free list of `Vec<u8>` buffers used as `Command::insert`. Lets us
    /// reuse the (often large) allocations across meta-blocks instead of
    /// freeing them every iteration.
    insert_pool: Vec<Vec<u8>>,
    /// Per-command planning output — all four vecs are aligned with
    /// `cmds[]` after `plan_commands`. Reused via `clear()`.
    ic_sym: Vec<u32>,
    ins_extra: Vec<(u32, u32)>,
    copy_extra: Vec<(u32, u32)>,
    dist_enc: Vec<Option<(u32, u32, u32)>>,
    /// Per-alphabet frequency tables — fixed-size arrays so they live
    /// inline in the struct rather than as boxed Vecs.
    lit_freq: [u32; 256],
    ic_freq: [u32; 704],
    dist_freq: [u32; 64],
    /// Commands gathered for the next meta-block (top qualities).
    mb: encoder_mb::PendingMb,
}

impl core::fmt::Debug for EncScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EncScratch")
            .field("cmds_cap", &self.cmds.capacity())
            .finish()
    }
}

impl Clone for EncScratch {
    fn clone(&self) -> Self {
        // Cloning an encoder is rare — produce a fresh scratch. (The clone
        // gets no match-finder history: its matches are only worse.)
        Self::new(self.wbits)
    }
}

impl EncScratch {
    fn new(wbits: u32) -> Self {
        Self {
            wbits,
            mf: None,
            bf: None,
            tree: None,
            parse: encoder_optimal::ParseTables::default(),
            probe: alloc::vec![0u32; 1 << 15].into_boxed_slice(),
            cmds: Vec::new(),
            insert_pool: Vec::new(),
            ic_sym: Vec::new(),
            ins_extra: Vec::new(),
            copy_extra: Vec::new(),
            dist_enc: Vec::new(),
            lit_freq: [0u32; 256],
            ic_freq: [0u32; 704],
            dist_freq: [0u32; 64],
            mb: encoder_mb::PendingMb::default(),
        }
    }

    /// Reset everything for a new meta-block. Capacity is retained; the
    /// match finders keep their positions.
    fn prepare(&mut self) {
        // Move existing Command::insert buffers into the pool before
        // clearing `cmds`, so we keep their capacity across blocks.
        while let Some(c) = self.cmds.pop() {
            let mut v = c.insert;
            v.clear();
            self.insert_pool.push(v);
        }
        self.ic_sym.clear();
        self.ins_extra.clear();
        self.copy_extra.clear();
        self.dist_enc.clear();
        self.lit_freq.fill(0);
        self.ic_freq.fill(0);
        self.dist_freq.fill(0);
    }

    /// Make the match finders forget every position (new stream). A
    /// stream with another window drops them, to be rebuilt to size.
    fn reset_finders(&mut self, wbits: u32) {
        if wbits != self.wbits {
            self.wbits = wbits;
            self.mf = None;
            self.bf = None;
            self.tree = None;
        }
        if let Some(f) = &mut self.mf {
            f.reset();
        }
        if let Some(f) = &mut self.bf {
            f.reset();
        }
        if let Some(f) = &mut self.tree {
            f.reset();
        }
        self.parse.forget();
    }

    /// The encoder dropped the first `n` bytes of its buffer.
    fn advance(&mut self, n: usize) {
        debug_assert!(self.mb.is_empty() || self.mb.start >= n);
        self.mb.start = self.mb.start.saturating_sub(n);
        if let Some(f) = &mut self.mf {
            f.advance(n);
        }
        if let Some(f) = &mut self.bf {
            f.advance(n);
        }
        if let Some(f) = &mut self.tree {
            f.advance(n);
        }
    }

    /// Build the match finder `level` uses, sized for the window, unless
    /// it is there already.
    fn ensure_finder(&mut self, level: &LevelParams) {
        let w = self.wbits;
        if level.opt_passes > 0 {
            let (bits, nice) = (finder_shape::tree_head_bits(w), level.tree_nice());
            if self.tree.as_ref().is_none_or(|t| !t.fits(w, bits, nice)) {
                self.tree = Some(TreeFinder::new(w, bits, nice));
            }
        } else if level.finder.bucket_ways > 0 {
            let (ways, bits) = (level.finder.bucket_ways, finder_shape::bucket_bits(w));
            let max_dist = encoder_lz77::max_distance(w);
            if self
                .bf
                .as_ref()
                .is_none_or(|b| !b.fits(ways, bits, max_dist))
            {
                self.bf = Some(BucketFinder::new(ways, bits, max_dist));
            }
        } else {
            self.ensure_chains();
        }
    }

    /// Build the hash chains (the low qualities' finder, and the greedy
    /// parse's fallback at the top ones) unless they are there already.
    fn ensure_chains(&mut self) -> &mut MatchFinder {
        let w = self.wbits;
        self.mf.get_or_insert_with(|| {
            let (hash_bits, chain_bits) = finder_shape::chain_bits(w);
            MatchFinder::new(encoder_lz77::max_distance(w), hash_bits, chain_bits)
        })
    }

    /// Whether the block `data[start..]`, which looks incompressible on
    /// its own, repeats some of the window: the match finder in use finds
    /// a long match at one of eight consecutive positions (so that one of
    /// them is a position recorded by [`Self::note_stored`]) of 32 spots
    /// spread over the block.
    fn window_repeats(&self, data: &[u8], start: usize) -> bool {
        if start == 0 {
            return false;
        }
        let step = (data.len() - start) / 32;
        (0..32).any(|k| {
            let p0 = start + k * step;
            (p0..(p0 + 8).min(data.len())).any(|p| {
                let len = if let Some(t) = &self.tree {
                    t.probe(data, p, 16)
                } else if let Some(b) = &self.bf {
                    b.probe(data, p)
                } else if let Some(m) = &self.mf {
                    m.probe(data, p, 8)
                } else {
                    0
                };
                len >= 32
            })
        })
    }

    /// Record every seventh position of the block `data[start..]`, about
    /// to be stored, in the match finder of `level`: enough for a later
    /// copy of the block to be found, for little time. (Seventh, not
    /// eighth: the greedy parse skips through data that does not repeat
    /// in strides of up to 8, which would keep missing every eighth.)
    fn note_stored(&mut self, data: &[u8], start: usize, level: &LevelParams) {
        self.ensure_finder(level);
        let positions = (start..data.len()).step_by(7);
        if level.opt_passes > 0 {
            let tree = self.tree.as_mut().expect("built above");
            for p in positions {
                tree.insert_and_find(data, p, 16, &mut []);
            }
        } else if level.finder.bucket_ways > 0 {
            let bf = self.bf.as_mut().expect("built above");
            positions.for_each(|p| bf.insert(data, p));
        } else {
            let mf = self.ensure_chains();
            positions.for_each(|p| mf.insert(data, p));
        }
    }
}

/// Table sizes of the match finders, by window (`log2`).
mod finder_shape {
    /// `(hash bits, chain bits)` of the hash chains.
    pub(super) fn chain_bits(wbits: u32) -> (u32, u32) {
        (if wbits <= 16 { 15 } else { 17 }, wbits.min(18))
    }

    /// log2 of the number of buckets of the bucket finder.
    pub(super) fn bucket_bits(wbits: u32) -> u32 {
        if wbits <= 16 { 12 } else { 15 }
    }

    /// log2 of the number of hash heads of the tree.
    pub(super) fn tree_head_bits(wbits: u32) -> u32 {
        if wbits <= 16 { 16 } else { 17 }
    }
}

impl Encoder {
    /// Build an encoder at the default quality (6).
    pub fn new() -> Self {
        Self::with_config(EncoderConfig::default())
    }

    /// Build an encoder with explicit configuration. `config.quality`
    /// is clamped to `0..=11` internally — out-of-range values are
    /// snapped to the nearest valid quality rather than rejected.
    pub fn with_config(config: EncoderConfig) -> Self {
        Self {
            buf: Vec::new(),
            hist: 0,
            out: Vec::new(),
            out_pos: 0,
            bw: BitWriter::new(),
            stage: EncStage::NeedHeader,
            seen_any_input: false,
            ring: DistRing::new(),
            prev_total_out: 0,
            prev_out1: 0,
            prev_out2: 0,
            dict_index: None,
            params: LevelParams::from_quality(config.quality),
            window_bits: DEFAULT_WINDOW_BITS,
            wbits: DEFAULT_WINDOW_BITS,
            scratch: None,
        }
    }

    /// Set the window size to `2^window_bits` bytes (the stream header's
    /// `WBITS`, RFC 7932 §9.1), clamped to `10..=24`; the default is
    /// [`DEFAULT_WINDOW_BITS`]. Copies reach back up to `2^window_bits −
    /// 16` bytes: a larger window finds more repeats in large inputs, at
    /// the cost of encoder memory (see [`Encoder`]) and of the memory a
    /// decoder needs. Takes effect at the start of the next stream (call
    /// it before the first input, or before [`reset`](crate::Encoder::reset)).
    #[must_use]
    pub fn with_window_bits(mut self, window_bits: u8) -> Self {
        self.window_bits = window_bits.clamp(MIN_WINDOW_BITS, MAX_WINDOW_BITS);
        self
    }

    /// The configured window size, as `log2` of its bytes (see
    /// [`Encoder::with_window_bits`]).
    pub fn window_bits(&self) -> u8 {
        self.window_bits
    }

    /// Build (or reuse) the dictionary index (words and transforms). It
    /// is cached on the encoder so multi-meta-block streams pay the build
    /// cost once.
    fn ensure_dict_index(&mut self) {
        if self.dict_index.is_none() {
            self.dict_index = Some(Rc::new(DictIndex::build()));
        }
    }

    fn compact_out(&mut self) {
        if self.out_pos == 0 {
            return;
        }
        if self.out_pos >= self.out.len() {
            self.out.clear();
        } else if self.out_pos * 2 >= self.out.len() {
            // Only shift once at least half the queue has been drained:
            // shifting on every call is quadratic when one `encode` call
            // queued megabytes and the caller drains it in small slices.
            self.out.drain(..self.out_pos);
        } else {
            return;
        }
        self.out_pos = 0;
    }

    fn drain_out_into(&mut self, dst: &mut [u8]) -> usize {
        let avail = self.out.len() - self.out_pos;
        let n = avail.min(dst.len());
        if n > 0 {
            dst[..n].copy_from_slice(&self.out[self.out_pos..self.out_pos + n]);
            self.out_pos += n;
        }
        n
    }

    /// Bytes of input taken but not yet compressed.
    fn pending_len(&self) -> usize {
        self.buf.len() - self.hist
    }

    /// Write the stream header (`WBITS`) if it has not been yet.
    /// `whole_input` is the length of the whole stream when it is known
    /// (all input taken and none of it written yet): a window that is
    /// larger than the input is no use, so the smallest one covering it
    /// is declared instead (`WBITS = 16`, the one-bit header, for
    /// anything up to 64 KiB − 16).
    fn ensure_header(&mut self, whole_input: Option<usize>) {
        if self.stage != EncStage::NeedHeader {
            return;
        }
        let cfg = self.window_bits;
        let mut w = cfg;
        if let Some(n) = whole_input {
            let first = if cfg > 16 { 16 } else { cfg };
            w = (first..=cfg)
                .find(|&w| w == cfg || encoder_lz77::max_distance(w as u32) >= n)
                .unwrap_or(cfg);
        }
        self.wbits = w;
        // RFC 7932 §9.1.
        match w {
            16 => self.bw.write(0, 1, &mut self.out),
            17 => self.bw.write(0b000_0001, 7, &mut self.out),
            18..=24 => self
                .bw
                .write((((w - 17) as u32) << 1) | 1, 4, &mut self.out),
            _ => self.bw.write((((w - 8) as u32) << 4) | 1, 7, &mut self.out),
        }
        self.stage = EncStage::Buffering;
    }

    /// Compress the next `mlen` pending bytes into one meta-block.
    /// `is_last` controls the ISLAST bit; when set, ISLASTEMPTY=0 and
    /// ISUNCOMPRESSED is omitted.
    fn emit_compressed_block(&mut self, mlen: usize, is_last: bool) {
        debug_assert!((1..=MAX_BLOCK).contains(&mlen));
        debug_assert!(mlen <= self.pending_len());
        self.ensure_header(None);
        // Only pay the (~80 KiB) dictionary-index build cost on
        // quality tiers that actually consult the dictionary.
        if self.params.use_dict {
            self.ensure_dict_index();
        }
        let wbits = self.wbits as u32;
        let scratch = self.scratch.get_or_insert_with(|| EncScratch::new(wbits));
        if scratch.wbits != wbits {
            scratch.reset_finders(wbits);
        }
        let dict_index = self.dict_index.clone();
        scratch.prepare();
        let start = self.hist;
        // The block, behind the window it may copy from.
        let data = &self.buf[..start + mlen];
        let block = &data[start..];
        let prev_out1 = self.prev_out1;
        let prev_out2 = self.prev_out2;
        // Incompressible input (random, already compressed) would go
        // through the whole pipeline only to lose to a stored block;
        // spot it up front from a quick match scan and the literal
        // entropy, and store it straight away — unless it repeats what
        // came before.
        if mlen >= 4096
            && !encoder_lz77::block_match_bytes_exceed(block, mlen / 128, &mut scratch.probe)
            && encoder_ctx::literals_look_random(block, prev_out1, prev_out2)
            && !scratch.window_repeats(data, start)
        {
            scratch.note_stored(data, start, &self.params);
            self.flush_mb(false);
            let block = &self.buf[start..start + mlen];
            write_stored_block(&mut self.bw, &mut self.out, block, is_last);
            self.finish_block(mlen);
            return;
        }
        let max_dist = encoder_lz77::max_distance(wbits);
        parse_commands(
            data,
            start,
            self.ring,
            self.prev_total_out,
            max_dist,
            dict_index.as_deref(),
            self.params,
            scratch,
        );
        // From quality 4 every block is gathered into a larger meta-block.
        // Below, only blocks that are a few long copies (a run, a repeated
        // pattern), which cost next to nothing but their meta-block's
        // header and prefix codes.
        let gather = self.params.mb.is_some() || {
            let literals: usize = scratch.cmds.iter().map(|c| c.insert.len()).sum();
            scratch.cmds.len() * RUN_BLOCK_BYTES_PER_CMD <= mlen
                && literals * RUN_BLOCK_BYTES_PER_LITERAL <= mlen
        };
        if gather {
            let EncScratch { cmds, mb, .. } = scratch;
            mb.push_chunk(
                cmds,
                data,
                start,
                &mut self.ring,
                self.prev_total_out,
                max_dist,
                prev_out1,
                prev_out2,
            );
            let full = mb.len + self.params.block > MB_MAX_LEN || mb.literals >= MB_MAX_LITERALS;
            self.finish_block(mlen);
            if is_last || full {
                self.flush_mb(is_last);
            }
            return;
        }
        // Blocks gathered before this one go first.
        self.flush_mb(false);
        self.emit_parsed_block(mlen, is_last);
    }

    /// Code the next `mlen` pending bytes, parsed into the scratch commands
    /// (qualities 0-3), as one meta-block, or stored if that is smaller.
    fn emit_parsed_block(&mut self, mlen: usize, is_last: bool) {
        let start_bytes = self.out.len();
        let start_bw = self.bw.clone();
        let start_ring = self.ring;
        let wbits = self.wbits as u32;
        let start = self.hist;
        let data = &self.buf[..start + mlen];
        let block = &data[start..];
        let scratch = self.scratch.as_mut().expect("set up by the caller");
        encode_meta_block(
            &mut self.bw,
            &mut self.out,
            data,
            start,
            is_last,
            &mut self.ring,
            self.prev_total_out,
            wbits,
            self.prev_out1,
            self.prev_out2,
            self.params,
            scratch,
        );
        // Incompressible data (random, already-compressed) comes out of
        // the compressed path slightly larger than it went in; store it
        // instead when that is strictly smaller. A stored meta-block
        // leaves the distance ring alone, so the ring goes back to its
        // state at the block start.
        let start_bit = start_bytes as u64 * 8 + start_bw.pending_bits() as u64;
        let compressed_end = self.out.len() as u64 * 8 + self.bw.pending_bits() as u64;
        if stored_block_end(start_bit, mlen, is_last) < compressed_end {
            self.out.truncate(start_bytes);
            self.bw = start_bw;
            self.ring = start_ring;
            write_stored_block(&mut self.bw, &mut self.out, block, is_last);
        }
        self.finish_block(mlen);
    }

    /// Write the meta-block gathered so far, if any: as a
    /// compressed meta-block, or stored if that is smaller.
    fn flush_mb(&mut self, is_last: bool) {
        let effort = self
            .params
            .mb
            .unwrap_or(encoder_mb::MbEffort { split_iters: 0 });
        let Some(scratch) = self.scratch.as_mut() else {
            return;
        };
        let mb = &mut scratch.mb;
        if mb.is_empty() {
            return;
        }
        let (start, len) = (mb.start, mb.len);
        let ring = mb.ring.expect("set with the first chunk");
        let start_bytes = self.out.len();
        let start_bw = self.bw.clone();
        encoder_mb::write_meta_block(&mut self.bw, &mut self.out, &self.buf, mb, is_last, effort);
        let start_bit = start_bytes as u64 * 8 + start_bw.pending_bits() as u64;
        let compressed_end = self.out.len() as u64 * 8 + self.bw.pending_bits() as u64;
        if stored_block_end(start_bit, len, is_last) < compressed_end {
            // A stored meta-block leaves the distance ring alone.
            self.out.truncate(start_bytes);
            self.bw = start_bw;
            self.ring = ring;
            write_stored_block(
                &mut self.bw,
                &mut self.out,
                &self.buf[start..start + len],
                is_last,
            );
        }
    }

    /// Bookkeeping after the next `mlen` pending bytes went out as one
    /// meta-block of either kind.
    fn finish_block(&mut self, mlen: usize) {
        // Carry the last two output bytes of this block into the next
        // block's literal-context state (mirrors the decoder's p1/p2).
        let end = self.hist + mlen;
        if mlen >= 2 {
            self.prev_out2 = self.buf[end - 2];
            self.prev_out1 = self.buf[end - 1];
        } else {
            self.prev_out2 = self.prev_out1;
            self.prev_out1 = self.buf[self.hist];
        }
        self.prev_total_out += mlen as u64;
        self.hist = end;
        self.trim_window();
    }

    /// Drop compressed input no copy can reach any more — once there is a
    /// quarter window (at least a block) of it, so that the window is
    /// moved down once per that much input rather than per block.
    fn trim_window(&mut self) {
        let keep = encoder_lz77::max_distance(self.wbits as u32);
        let slack = (keep / 4).max(MAX_BLOCK);
        if self.hist > keep + slack {
            let mut n = self.hist - keep;
            // The bytes of a meta-block being gathered stay.
            if let Some(s) = &self.scratch
                && !s.mb.is_empty()
            {
                n = n.min(s.mb.start);
            }
            if n > 0 {
                self.drop_history(n);
            }
        }
    }

    /// Drop the first `n` bytes of compressed input.
    fn drop_history(&mut self, n: usize) {
        debug_assert!(n <= self.hist);
        self.buf.drain(..n);
        self.hist -= n;
        if let Some(s) = &mut self.scratch {
            s.advance(n);
        }
    }

    /// Take `input`, compressing every complete block that is not
    /// possibly the last. The final block's bytes stay pending so
    /// `finish` can emit them with ISLAST=1, avoiding an extra empty
    /// terminator block when input size is an exact multiple of the block.
    /// The input goes in a block at a time, so the buffer never holds
    /// more than the window and two blocks.
    fn take_input(&mut self, input: &[u8]) {
        let block = self.params.block;
        for piece in input.chunks(block) {
            self.buf.extend_from_slice(piece);
            while self.pending_len() > block {
                self.emit_compressed_block(block, false);
            }
        }
    }

    /// Whether a flush has anything to write: input not yet in a
    /// meta-block, a stream that has not started (the peer has no header),
    /// or a bitstream that stops mid-byte.
    ///
    /// This is derived from the state rather than remembered from one
    /// `flush` call to the next, so a flush that returned `OutputFull` and
    /// was followed by `encode` instead of more `flush` is not mistaken for
    /// a finished one: input taken since is pending again, and is flushed.
    fn flush_owed(&self) -> bool {
        self.stage == EncStage::NeedHeader || self.pending_len() != 0 || self.bw.pending_bits() != 0
    }

    /// Put everything a flush owes into `out`: the pending input as
    /// ISLAST=0 meta-blocks, then an empty metadata meta-block, which
    /// byte-aligns the stream. Leaves no input pending and the bit writer
    /// on a byte boundary, i.e. [`Self::flush_owed`] false.
    fn emit_flush(&mut self) {
        self.ensure_header(None);
        while self.pending_len() > 0 {
            let mlen = self.pending_len().min(self.params.block);
            self.emit_compressed_block(mlen, false);
        }
        self.flush_mb(false);
        // ISLAST = 0
        self.bw.write(0, 1, &mut self.out);
        // MNIBBLES = 3: metadata meta-block, MLEN = 0
        self.bw.write(3, 2, &mut self.out);
        // Reserved, must be zero
        self.bw.write(0, 1, &mut self.out);
        // MSKIPBYTES = 0: nothing to skip
        self.bw.write(0, 2, &mut self.out);
        // The metadata header is followed by zero bits to a byte boundary.
        self.bw.align(&mut self.out);
        debug_assert!(!self.flush_owed());
    }

    /// Emit the stream tail. Three cases:
    ///   - never saw any input → empty-stream terminator (single byte).
    ///   - pending data left → emit it in one final compressed block.
    ///   - nothing pending but earlier non-final blocks went out → emit
    ///     the empty-last terminator (ISLAST=1, ISLASTEMPTY=1).
    fn emit_terminator(&mut self) {
        self.ensure_header(Some(self.buf.len()));
        let n = self.pending_len();
        if !self.seen_any_input || n == 0 {
            self.flush_mb(false);
            self.bw.write(1, 1, &mut self.out);
            self.bw.write(1, 1, &mut self.out);
            self.bw.align(&mut self.out);
            debug_assert_eq!(self.bw.pending_bits(), 0);
            return;
        }
        debug_assert!(n <= self.params.block);
        self.emit_compressed_block(n, true);
        debug_assert_eq!(self.bw.pending_bits(), 0);
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.stage == EncStage::Done {
            return Err(Error::Corrupt);
        }
        let mut written = 0usize;
        if self.out_pos < self.out.len() {
            written += self.drain_out_into(&mut output[written..]);
            if written == output.len() {
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: false,
                });
            }
        }
        self.compact_out();
        if !input.is_empty() {
            self.seen_any_input = true;
        }
        self.take_input(input);
        let consumed = input.len();
        written += self.drain_out_into(&mut output[written..]);
        self.compact_out();
        Ok(RawProgress {
            consumed,
            written,
            done: false,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.stage == EncStage::Done {
            return Ok(RawProgress {
                consumed: 0,
                written: 0,
                done: true,
            });
        }
        let mut written = 0usize;
        if self.out_pos < self.out.len() {
            written += self.drain_out_into(&mut output[written..]);
            if written == output.len() {
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: false,
                });
            }
        }
        self.compact_out();
        if self.stage != EncStage::Draining {
            // `take_input` leaves at most one block pending.
            self.emit_terminator();
            self.stage = EncStage::Draining;
        }
        written += self.drain_out_into(&mut output[written..]);
        self.compact_out();
        let done = self.out_pos == self.out.len();
        if done {
            self.stage = EncStage::Done;
        }
        Ok(RawProgress {
            consumed: 0,
            written,
            done,
        })
    }

    /// Both modes put every byte taken so far into meta-blocks and pad the
    /// stream to a byte (see the module docs). [`Flush::Full`] also drops
    /// the window: nothing after it copies from before it. (The distance
    /// ring and the two bytes of literal context do carry over, as the
    /// decoder's do; the format has no way to reset them mid-stream.)
    fn raw_flush(&mut self, output: &mut [u8], mode: Flush) -> Result<RawProgress, Error> {
        if matches!(self.stage, EncStage::Draining | EncStage::Done) {
            // `finish` has written the last meta-block: no sync point can
            // follow it.
            return Err(Error::Corrupt);
        }
        // What earlier calls queued goes first; the flush is added behind
        // it only once there is room to hand some of it over, so a caller
        // that keeps offering a full buffer does not grow the queue.
        let mut written = self.drain_out_into(output);
        if self.out_pos < self.out.len() {
            return Ok(RawProgress {
                consumed: 0,
                written,
                done: false,
            });
        }
        self.compact_out();
        if self.flush_owed() {
            self.emit_flush();
            written += self.drain_out_into(&mut output[written..]);
            self.compact_out();
        }
        if mode == Flush::Full {
            self.drop_history(self.hist);
        }
        Ok(RawProgress {
            consumed: 0,
            written,
            done: self.out_pos == self.out.len(),
        })
    }

    fn raw_reset(&mut self) {
        self.buf.clear();
        self.hist = 0;
        self.out.clear();
        self.out_pos = 0;
        self.bw = BitWriter::new();
        self.stage = EncStage::NeedHeader;
        self.seen_any_input = false;
        self.ring = DistRing::new();
        self.prev_total_out = 0;
        self.prev_out1 = 0;
        self.prev_out2 = 0;
        self.wbits = self.window_bits;
        if let Some(s) = &mut self.scratch {
            s.reset_finders(s.wbits);
            s.mb.clear();
        }
        // Keep `dict_index`, `params`, and `scratch` —
        // they're immutable tables / configuration / capacity we'd
        // rebuild identically. `scratch` is `prepare()`d before the next
        // meta-block so any stale state from the previous run is wiped.
    }
}

// ─── encoder helpers (compressed meta-block emission) ───────────────────

/// Whether `payload` holds at least `k` distinct byte values — a rough
/// proxy for "literal entropy is high enough to make dictionary
/// references pay off".
///
/// Low-entropy payloads are exactly the ones read to the end, so chunks
/// that only repeat the byte before them are skipped with one
/// vectorisable comparison instead of a table probe per byte.
/// Whether at least an eighth of `payload` is ASCII letters and spaces
/// (judging from every fourth byte): the static dictionary's words are
/// English text and markup, and a block with fewer letters (machine code,
/// binary data) gets next to nothing out of them.
fn mostly_text(payload: &[u8]) -> bool {
    let need = payload.len().div_ceil(4) / 8;
    let mut letters = 0;
    for &b in payload.iter().step_by(4) {
        if b.is_ascii_alphabetic() || b == b' ' {
            letters += 1;
            if letters >= need {
                return true;
            }
        }
    }
    letters >= need
}

fn has_distinct_bytes(payload: &[u8], k: usize) -> bool {
    let mut seen = [false; 256];
    let mut n = 0usize;
    let mut last: Option<u8> = None;
    for chunk in payload.chunks(64) {
        if let Some(l) = last
            && chunk.iter().fold(true, |all, &b| all & (b == l))
        {
            continue;
        }
        for &b in chunk {
            let s = &mut seen[b as usize];
            if !*s {
                *s = true;
                n += 1;
                if n >= k {
                    return true;
                }
            }
        }
        last = chunk.last().copied();
    }
    false
}

#[cfg(test)]
#[test]
fn has_distinct_bytes_counts_across_skipped_runs() {
    let naive = |p: &[u8], k: usize| {
        let mut seen = [false; 256];
        p.iter().for_each(|&b| seen[b as usize] = true);
        seen.iter().filter(|&&s| s).count() >= k
    };
    let mut p = alloc::vec![7u8; 1000];
    for (i, b) in [(0usize, 1u8), (63, 2), (64, 3), (500, 4), (999, 5)] {
        assert_eq!(has_distinct_bytes(&p, 5), naive(&p, 5), "before byte {i}");
        p[i] = b;
    }
    assert!(has_distinct_bytes(&p, 6));
    assert!(!has_distinct_bytes(&p, 7));
    assert!(!has_distinct_bytes(&[], 1));
    assert!(has_distinct_bytes(&[9], 1));
}

/// LZ77 pass over the payload. Writes commands directly into
/// `scratch.cmds`, fusing what used to be `lz77_pass` (per-position
/// atoms) and `commands_from_atoms` (atom → command) into a single
/// walk. Each command pairs an insert-run of literals with the next
/// copy event.
///
/// At each position we consider both a real LZ77 match (via the
/// hash-chain finder) and a static-dictionary reference (via
/// [`encoder_dict::find_dict_match`]). The longer winner is emitted.
/// `prev_total_out` is the number of bytes emitted in prior meta-blocks
/// of the same stream; dictionary references are gated on the per-
/// command `max_dist`, which depends on the running output total.
///
/// When `dict_index` is `None` (low quality tiers),
/// the static-dictionary path is skipped entirely.
#[allow(clippy::too_many_arguments)]
fn lz77_to_commands(
    data: &[u8],
    start: usize,
    dict_index: Option<&encoder_dict::DictIndex>,
    prev_total_out: u64,
    max_dist: usize,
    level: &LevelParams,
    ring_start: DistRing,
    scratch: &mut EncScratch,
) {
    use encoder_lz77::{MAX_MATCH, MIN_MATCH};
    let payload = &data[start..];
    let mut finder_params = level.finder;
    // Blocks that are not text (machine code, binary data; see
    // `mostly_text`) look for less: the hash chains of q0-3 are walked a
    // quarter as far (the longest of more candidates is mostly a far copy
    // that hardly pays), and the bucket finder of q4-8 tries the newer half
    // of each bucket (they fill up with positions of a few common
    // patterns, which seldom extend). The ELF sample comes out smaller,
    // 10% faster at q1 and 4% at q6.
    let text = mostly_text(payload);
    let mut bucket_cands = usize::MAX;
    if !text {
        finder_params.max_chain = (finder_params.max_chain / 4).max(1);
        bucket_cands = finder_params.bucket_ways / 2;
    }
    // Disable dict-ref matching for inputs with very low literal
    // entropy (≤ 4 distinct bytes). On such inputs the literal
    // Huffman tree collapses to NSYM=1/2 (≤ 1 bit per literal) and
    // any dict ref's IC+distance overhead is pure loss. Nor are words
    // looked for in blocks that are not text, or when the caller passed
    // no dictionary index (low quality tier).
    let use_dict = dict_index.is_some() && text && has_distinct_bytes(payload, 5);

    // Pre-reserve enough capacity for a worst-case command-count
    // estimate (one per ~8 input bytes is generous for compressible
    // text; for random input the upper bound is bytes/MIN_MATCH ≈
    // bytes/4). Keeping `cmds` from re-allocating during the hot loop
    // is a measurable win.
    let estimate = (payload.len() / 4).max(16);
    if scratch.cmds.capacity() < estimate {
        scratch.cmds.reserve(estimate - scratch.cmds.capacity());
    }

    // Split-borrow the scratch up-front so the hot inner loop talks to
    // raw fields rather than going through method calls on
    // `&mut EncScratch`.
    if finder_params.bucket_ways > 0 {
        scratch.ensure_finder(level);
    } else {
        scratch.ensure_chains();
    }
    let EncScratch {
        mf,
        bf,
        cmds,
        insert_pool,
        ..
    } = scratch;
    // The finder of the quality.
    let mut finder = match (bf.as_mut(), mf.as_mut()) {
        (Some(b), _) if finder_params.bucket_ways > 0 => GreedyFinder::Buckets(b),
        (_, Some(m)) => GreedyFinder::Chains(m),
        _ => unreachable!("built above"),
    };

    // Pending literal-run accumulator for the next command. Reuses an
    // existing `Vec<u8>` from the insert-buffer free list to keep the
    // allocator out of the hot path. Pre-reserve a chunk so the first
    // few pushes don't trigger a tiny initial allocation.
    let mut pending: Vec<u8> = insert_pool.pop().unwrap_or_default();
    if pending.capacity() < 64 {
        pending.reserve(64 - pending.capacity());
    }
    let payload_len = data.len();
    let mut pos = start;
    // Local distance ring, mirroring the one `plan_commands` will rebuild,
    // so the repeat-distance preference sees the same recent distances the
    // decoder will. Backref distances push (unless they equal the current
    // last distance — short code 0 does not push); dictionary refs never
    // push. This must stay in lockstep with `plan_commands`.
    let mut ring = ring_start;
    // Copies longer than this only insert `LONG_COPY_EDGE` positions at
    // each end into the match finder; see below.
    const LONG_COPY_INSERT_ALL: usize = 256;
    const LONG_COPY_EDGE: usize = 32;
    // Searches in a row that found nothing; see the end of the loop.
    const SKIP_AFTER_MISSES: usize = 128;
    let mut misses = 0usize;

    // The best copy at `pos`, `CopyKind::None` if none: a repeat
    // distance, the finder's match, or a dictionary word. Matches up to
    // `floor` bytes long are not looked for (but repeats are), nor
    // dictionary words unless `dict`.
    let best_at = |finder: &GreedyFinder<'_>,
                   pos: usize,
                   ring: &DistRing,
                   floor: usize,
                   lookahead: bool| {
        let mut best = Candidate::NONE;
        if pos + MIN_MATCH > payload_len {
            return best;
        }
        let last1 = ring.nth_last(1);
        // 1) Repeat distances. A match reachable at one of the four
        //    most-recent distances encodes its distance as a cheap short
        //    code (≈4 bits, no extra) instead of a full symbol plus up to
        //    24 extra bits, so even a shorter repeat-distance match
        //    usually wins on total bits (see [`Candidate::gain`]).
        for n in 1u32..=4 {
            let rd = ring.nth_last(n);
            if rd <= 0 {
                continue;
            }
            let rd = rd as usize;
            if rd > pos || rd > max_dist {
                continue;
            }
            let rl = encoder_lz77::match_len_at(data, pos, rd);
            if rl < MIN_MATCH {
                continue;
            }
            let c = Candidate::backref(rl, rd as u32, last1, true);
            if c.gain > best.gain {
                best = c;
            }
        }

        // 1b) In-window LZ77 match. At higher qualities we use the
        //     cost-aware finder, which prefers closer (cheaper-distance)
        //     matches over marginally longer far ones. A match no longer
        //     than the best repeat could not beat it: its distance costs
        //     more.
        let floor = floor.max(best.len);
        let found = match finder {
            GreedyFinder::Buckets(b) => {
                let cands = if lookahead {
                    LAZY_CANDIDATES
                } else {
                    bucket_cands
                };
                b.find_match_cost(data, pos, finder_params, floor, cands)
            }
            GreedyFinder::Chains(m) if finder_params.cost_match => {
                m.find_match_cost(data, pos, finder_params)
            }
            GreedyFinder::Chains(m) => m.find_match(data, pos, finder_params),
        };
        if let Some((len, dist)) = found {
            let len = len.min(MAX_MATCH).min(payload_len - pos);
            if len >= MIN_MATCH {
                let c = Candidate::backref(len, dist as u32, last1, false);
                if c.gain > best.gain {
                    best = c;
                }
            }
        }

        // 2) Static-dictionary reference. Heuristic: only consider dict
        //    refs when emitted length is long enough to amortise the
        //    distance-code cost (≥ 6 bytes with no LZ77 alternative,
        //    ≥ best_len + 3 when LZ77 found something).
        if use_dict && !lookahead {
            let longest = floor.max(best.len);
            let dict_min_emit = if longest >= 4 {
                (longest + 3) as u32
            } else {
                6u32
            };
            if let Some(dm) =
                encoder_dict::find_dict_match(dict_index.unwrap(), data, pos, dict_min_emit, false)
            {
                let total_out_at_pos: u64 = prev_total_out + (pos - start) as u64;
                let max_dist: u64 = core::cmp::min(max_dist as u64, total_out_at_pos);
                let len = dm.word_len as usize;
                let nwords_bits = dictionary::SIZE_BITS_BY_LENGTH[len] as u32;
                let off = (dm.word_idx as u64) | ((dm.transform_id as u64) << nwords_bits);
                let distance = max_dist + 1 + off;
                if distance <= u32::MAX as u64 && (dm.emit_len as usize) > best.len {
                    best = Candidate {
                        len: dm.emit_len as usize,
                        copy_len: dm.word_len as u32,
                        kind: CopyKind::Dict {
                            word_idx: dm.word_idx,
                            transform_id: dm.transform_id,
                            emit_len: dm.emit_len,
                        },
                        gain: Candidate::gain(dm.emit_len as usize, distance as u32, 0, false),
                    };
                }
            }
        }
        best
    };

    // A match found at the position after a previous one, which won (see
    // below): taken up at that position without searching it again.
    let mut carried: Option<Candidate> = None;
    // We mirror the decoder's `total_out`: it's `prev_total_out` plus
    // the number of input bytes encoded so far in this meta-block. For
    // dictionary references this drives `max_dist` so the chosen
    // distance survives the magnitude comparison against `max_dist`.
    while pos < payload_len {
        let best = match carried.take() {
            Some(c) => c,
            None => {
                finder.insert(data, pos);
                best_at(&finder, pos, &ring, 0, false)
            }
        };

        if !matches!(best.kind, CopyKind::None) {
            // Lazy matching: before taking a back-reference, look at the
            // position after it. When a copy from there is worth more by
            // more than the literal it leaves behind, that literal goes
            // out and the later copy is taken instead (and looked past in
            // turn). The look-ahead tries only the newest few bucket
            // candidates and no dictionary words, and is skipped after a
            // copy at a ring distance (cheap already; looking past those
            // costs time and, on binaries, ratio) or a long one.
            let mut first_insert = pos + 1;
            // A copy from farther back that starts a run: see `run_start`.
            let mut best = best;
            if let CopyKind::Backref { distance } = best.kind
                && distance > 1
                && pos + 1 + MIN_MATCH <= payload_len
                && data[pos + 1] == data[pos]
                && (pos == 0 || data[pos - 1] != data[pos])
            {
                let min_run = if level.lazy {
                    LAZY_MIN_RUN
                } else {
                    GREEDY_MIN_RUN
                };
                match run_start(data, pos, best, distance, &ring, max_dist, min_run) {
                    RunStart::Keep => {}
                    RunStart::Aligned(c) => best = c,
                    RunStart::Literal(run) => {
                        finder.insert(data, pos + 1);
                        pending.push(data[pos]);
                        pos += 1;
                        carried = Some(run);
                        continue;
                    }
                }
            }
            if level.lazy
                && matches!(best.kind, CopyKind::Backref { distance }
                    if !ring.try_short_code(distance).is_some_and(|c| c < 4))
                && best.len < finder_params.nice_match
                && pos + 1 < payload_len
            {
                finder.insert(data, pos + 1);
                first_insert = pos + 2;
                let next = best_at(&finder, pos + 1, &ring, best.len, true);
                if next.gain > best.gain + LAZY_LITERAL_COST {
                    pending.push(data[pos]);
                    pos += 1;
                    carried = Some(next);
                    continue;
                }
            }
            let best_len = best.len;
            // Splice the covered positions into the hash chains. Inside
            // a long copy (runs, repeated blocks) the bucket finder keeps
            // only its first and last positions: the ones in between would
            // mostly evict each other from the buckets anyway.
            let end = (pos + best_len).min(payload_len.saturating_sub(MIN_MATCH - 1));
            match &mut finder {
                GreedyFinder::Buckets(b) if best_len > LONG_COPY_INSERT_ALL => {
                    let tail = (end - LONG_COPY_EDGE).max(pos + LONG_COPY_EDGE);
                    for p in (first_insert..pos + LONG_COPY_EDGE).chain(tail..end) {
                        b.insert(data, p);
                    }
                }
                GreedyFinder::Buckets(b) => (first_insert..end).for_each(|p| b.insert(data, p)),
                GreedyFinder::Chains(m) => (first_insert..end).for_each(|p| m.insert(data, p)),
            }
            // Mirror the ring update `plan_commands` will perform: a
            // back-reference pushes its distance unless it equals the
            // current last distance (short code 0, which does not push);
            // dictionary references never push.
            if let CopyKind::Backref { distance } = best.kind {
                let d = distance as i32;
                if d != ring.nth_last(1) {
                    ring.push(d);
                }
            }
            // Flush pending literals + this copy as a single Command.
            // Swap a fresh empty insert Vec in via the pool to keep
            // the next iteration's pending accumulator allocation-free.
            let next_pending = insert_pool.pop().unwrap_or_default();
            cmds.push(Command {
                insert: core::mem::replace(&mut pending, next_pending),
                copy_len: best.copy_len,
                kind: best.kind,
            });
            pos += best_len;
            misses = 0;
            continue;
        }

        // No copy at this position — accumulate as a literal. After a
        // long run of misses (data that does not repeat itself, at least
        // not here) skip ahead: the next positions go out as literals
        // without being searched or inserted, a stride growing with the
        // run.
        misses += 1;
        let step = if misses > SKIP_AFTER_MISSES {
            (1 + (misses - SKIP_AFTER_MISSES) / 32)
                .min(8)
                .min(payload_len - pos)
        } else {
            1
        };
        pending.extend_from_slice(&data[pos..pos + step]);
        pos += step;
    }

    // Tail: either a final no-copy command (when literals remain), or
    // recycle the buffer if we already pushed a final command.
    if !pending.is_empty() || cmds.is_empty() {
        cmds.push(Command {
            insert: pending,
            copy_len: 0,
            kind: CopyKind::None,
        });
    } else {
        pending.clear();
        insert_pool.push(pending);
    }
}

/// Bits a literal is taken to cost by the greedy parse's lazy matching:
/// a copy one position later has to be worth this much more than the
/// copy here to be preferred.
const LAZY_LITERAL_COST: i64 = 3;
/// Runs this long or shorter (or [`LAZY_MIN_RUN`] with lazy matching)
/// are left to the greedy parse as they are by [`run_start`].
const GREEDY_MIN_RUN: usize = 8;
const LAZY_MIN_RUN: usize = 32;

/// What the greedy parse does with a copy found where a run starts.
enum RunStart {
    /// Takes it.
    Keep,
    /// Takes this one instead, from the same source run.
    Aligned(Candidate),
    /// Takes the run's first byte as a literal, then this copy of the
    /// rest of the run from one byte back.
    Literal(Candidate),
}

/// The copy `best`, at `distance`, found at `pos` where a run starts (the
/// byte differs from the one before it and the next repeats it): such a
/// copy, from the last run of the same byte, is beaten by the byte as a
/// literal and the rest of the run copied from one byte back, whose
/// distance costs next to nothing. Unless the copy goes on past the run —
/// tried too from where the source run ends with this one, should the
/// finder's source stop short of the end of the run (the finders keep
/// only a few of the positions of a long copy). Runs up to `min_run`
/// bytes long are left alone.
#[inline(never)]
fn run_start(
    data: &[u8],
    pos: usize,
    best: Candidate,
    distance: u32,
    ring: &DistRing,
    max_dist: usize,
    min_run: usize,
) -> RunStart {
    use encoder_lz77::{MAX_MATCH, match_len_at_cold as match_len_at};
    let run_len = match_len_at(data, pos + 1, 1).min(MAX_MATCH - 1) + 1;
    if run_len <= min_run || best.len > run_len {
        return RunStart::Keep;
    }
    let last1 = ring.nth_last(1);
    let aligned = distance as usize + (run_len - best.len);
    if best.len < run_len && aligned <= max_dist {
        let len = match_len_at(data, pos, aligned).min(MAX_MATCH);
        if len > run_len {
            return RunStart::Aligned(Candidate::backref(len, aligned as u32, last1, false));
        }
    }
    let run = Candidate::backref(run_len - 1, 1, last1, ring.try_short_code(1).is_some());
    if run.gain > best.gain + LAZY_LITERAL_COST {
        RunStart::Literal(run)
    } else {
        RunStart::Keep
    }
}
/// Bucket candidates the lazy look-ahead tries (the newest).
const LAZY_CANDIDATES: usize = 16;

/// The match finder of the greedy parse.
enum GreedyFinder<'a> {
    Buckets(&'a mut BucketFinder),
    Chains(&'a mut MatchFinder),
}

impl GreedyFinder<'_> {
    #[inline]
    fn insert(&mut self, data: &[u8], pos: usize) {
        match self {
            GreedyFinder::Buckets(b) => b.insert(data, pos),
            GreedyFinder::Chains(m) => m.insert(data, pos),
        }
    }
}

/// A copy the greedy parse may take at some position.
#[derive(Clone, Copy)]
struct Candidate {
    /// Input bytes covered.
    len: usize,
    /// The command's copy-length field (the word length for a dictionary
    /// reference).
    copy_len: u32,
    kind: CopyKind,
    /// [`Candidate::gain`].
    gain: i64,
}

impl Candidate {
    const NONE: Candidate = Candidate {
        len: 0,
        copy_len: 0,
        kind: CopyKind::None,
        gain: i64::MIN,
    };

    fn backref(len: usize, distance: u32, last: i32, is_repeat: bool) -> Self {
        Candidate {
            len,
            copy_len: len as u32,
            kind: CopyKind::Backref { distance },
            gain: Self::gain(len, distance, last, is_repeat),
        }
    }

    /// Approximate bits saved by a copy of `len` bytes at `distance`: a
    /// covered byte is worth about 6 bits; a distance from the ring costs
    /// a short code (≈2 bits for the last one, ≈5 for the others), any
    /// other its symbol and extra bits (≈6 + log2).
    fn gain(len: usize, distance: u32, last: i32, is_repeat: bool) -> i64 {
        const VALUE_PER_BYTE: i64 = 6;
        let dist_cost = if is_repeat {
            if distance as i32 == last { 2 } else { 5 }
        } else {
            6 + (31 - distance.max(1).leading_zeros()) as i64
        };
        len as i64 * VALUE_PER_BYTE - dist_cost
    }
}

/// What kind of copy the command carries.
#[derive(Clone, Copy)]
enum CopyKind {
    /// No copy at all (only the last command can have this).
    None,
    /// Normal back-reference. `distance` is the back-distance in bytes.
    Backref { distance: u32 },
    /// Static-dictionary reference. The encoder will compute the actual
    /// distance value at command-emit time using the running `total_out`
    /// to derive `max_dist`. `emit_len` is the number of input bytes
    /// consumed (used to advance the cursor, not the `copy_len` field).
    Dict {
        word_idx: u32,
        transform_id: u8,
        emit_len: u32,
    },
}

/// Convert the per-position LZ77 stream into brotli commands. Each
/// command consumes an insert-length run of literals followed (except
/// possibly the last) by a copy.
struct Command {
    insert: Vec<u8>,
    /// For Backref commands: copy length in bytes. For Dict commands:
    /// the dictionary word length (4..=24). Both end up in the IC
    /// command's copy-length field.
    copy_len: u32,
    kind: CopyKind,
}

/// Distance ring buffer used by the encoder to match short codes from
/// the decoder's ring buffer. Initialised per §4 to `[16, 15, 11, 4]`.
#[derive(Debug, Clone, Copy)]
struct DistRing {
    ring: [i32; 4],
    idx: u32,
}

impl DistRing {
    fn new() -> Self {
        Self {
            ring: [16, 15, 11, 4],
            idx: 0,
        }
    }

    /// Get the n-th most-recently-pushed distance (1..=4).
    fn nth_last(&self, n: u32) -> i32 {
        debug_assert!((1..=4).contains(&n));
        self.ring[((self.idx.wrapping_add(4 - n)) & 3) as usize]
    }

    fn push(&mut self, d: i32) {
        let slot = (self.idx & 3) as usize;
        self.ring[slot] = d;
        self.idx = self.idx.wrapping_add(1);
    }

    /// Try to map `distance` to a short-code 0..=15. Returns Some(code)
    /// if a short code applies; code 0 does not push to the ring, others
    /// do.
    fn try_short_code(&self, distance: u32) -> Option<u32> {
        let d = distance as i32;
        let last = self.nth_last(1);
        let last2 = self.nth_last(2);
        // Code 0: most recent distance (no ring update).
        if d == last {
            return Some(0);
        }
        if d == self.nth_last(2) {
            return Some(1);
        }
        if d == self.nth_last(3) {
            return Some(2);
        }
        if d == self.nth_last(4) {
            return Some(3);
        }
        // Codes 4..=9: last ± {1, 2, 3}.
        if d > 0 {
            if d == last - 1 {
                return Some(4);
            }
            if d == last + 1 {
                return Some(5);
            }
            if d == last - 2 {
                return Some(6);
            }
            if d == last + 2 {
                return Some(7);
            }
            if d == last - 3 {
                return Some(8);
            }
            if d == last + 3 {
                return Some(9);
            }
            // Codes 10..=15: last2 ± {1, 2, 3}.
            if d == last2 - 1 {
                return Some(10);
            }
            if d == last2 + 1 {
                return Some(11);
            }
            if d == last2 - 2 {
                return Some(12);
            }
            if d == last2 + 2 {
                return Some(13);
            }
            if d == last2 - 3 {
                return Some(14);
            }
            if d == last2 + 3 {
                return Some(15);
            }
        }
        None
    }
}

/// Plan how to encode each command: choose IC symbol, decide whether
/// to use a short distance code, etc. Mutates the supplied ring buffer
/// in-place so the encoder's view tracks the decoder's view across
/// meta-block boundaries.
///
/// Also folds in the per-alphabet frequency tally so we don't walk
/// every command twice.
///
/// `prev_total_out` is the number of bytes already emitted in prior
/// meta-blocks of this stream. The encoder uses it together with the
/// running per-meta-block emission count to compute `max_dist`, which
/// determines the distance value for static-dictionary references and
/// must agree exactly with what the decoder computes.
fn plan_commands(
    mlen: u32,
    ring: &mut DistRing,
    prev_total_out: u64,
    max_dist: usize,
    scratch: &mut EncScratch,
) {
    use encoder_iac::{copy_to_code, distance_to_normal_code, ic_command_sym, insert_to_code};

    let cmds_len = scratch.cmds.len();
    scratch.ic_sym.reserve(cmds_len);
    scratch.ins_extra.reserve(cmds_len);
    scratch.copy_extra.reserve(cmds_len);
    scratch.dist_enc.reserve(cmds_len);

    // Split the borrow so the inner per-command iteration can read
    // scratch.cmds while writing the planning vectors and frequency
    // tables.
    let EncScratch {
        cmds,
        ic_sym,
        ins_extra,
        copy_extra,
        dist_enc,
        lit_freq,
        ic_freq,
        dist_freq,
        ..
    } = scratch;

    let mut emitted: u32 = 0;
    for (i, c) in cmds.iter().enumerate() {
        let is_last_cmd = i == cmds_len - 1;
        let insert_len = c.insert.len() as u32;
        // Fold the literal-frequency tally into the planning loop — saves
        // a second walk over every Command.
        for &b in &c.insert {
            lit_freq[b as usize] += 1;
        }
        let (ins_code, ins_eb, ins_ev) = insert_to_code(insert_len);

        // For commands without a copy (only happens on the last
        // command), we still need to pick a copy code (the decoder
        // reads its extra bits even if the copy is then skipped).
        // Use copy code 0 (copy_len base 2, zero extra bits).
        let (copy_code, copy_eb, copy_ev, use_last_dist, dist_plan) = match c.kind {
            CopyKind::Backref { distance } => {
                let (cc, ceb, cev) = copy_to_code(c.copy_len);
                // Pick distance encoding. The use_last shortcut requires
                // ins_code < 8 AND copy_code < 16, since only IC cells 0
                // and 1 support use_last_dist=true. For larger inserts or
                // copies, we must use the explicit distance encoding even
                // if the distance happens to match the ring buffer.
                let can_use_last = ins_code < 8 && cc < 16;
                let short = ring.try_short_code(distance);
                match short {
                    Some(0) if can_use_last => {
                        // use_last_dist=true. No ring update (per §4 code 0).
                        (cc, ceb, cev, true, None)
                    }
                    Some(0) => {
                        // The IC cell forbids use_last_dist=true. Emit
                        // distance code 0 explicitly — the decoder
                        // resolves it to last_dist and does NOT push
                        // to the ring (§4 code 0).
                        (cc, ceb, cev, false, Some((0u32, 0u32, 0u32)))
                    }
                    Some(code) => {
                        // Short code 1..=15. Pushes to the ring.
                        ring.push(distance as i32);
                        (cc, ceb, cev, false, Some((code, 0, 0)))
                    }
                    None => {
                        let (dcode, ndistbits, dextra) =
                            distance_to_normal_code(distance).expect("encodable distance");
                        ring.push(distance as i32);
                        (cc, ceb, cev, false, Some((dcode, ndistbits, dextra)))
                    }
                }
            }
            CopyKind::Dict {
                word_idx,
                transform_id,
                ..
            } => {
                // Dictionary references: `copy_len` here is the word
                // length (4..=24). The decoder will interpret the
                // command's copy field as the word length to look up
                // in the dictionary. We must emit an explicit distance
                // (no use_last_dist, no short code), and that distance
                // must be `> max_dist` at the decoder's read time.
                let (cc, ceb, cev) = copy_to_code(c.copy_len);
                let total_out_at_cmd: u64 = prev_total_out + emitted as u64 + insert_len as u64;
                let max_dist: u64 = core::cmp::min(max_dist as u64, total_out_at_cmd);
                let nwords_bits = dictionary::SIZE_BITS_BY_LENGTH[c.copy_len as usize] as u32;
                let off = (word_idx as u64) | ((transform_id as u64) << nwords_bits);
                let distance: u64 = max_dist + 1 + off;
                debug_assert!(distance <= u32::MAX as u64, "dictionary distance overflow");
                let (dcode, ndistbits, dextra) =
                    distance_to_normal_code(distance as u32).expect("encodable dict distance");
                // Dictionary refs DO NOT push onto the ring buffer
                // (per the decoder side).
                (cc, ceb, cev, false, Some((dcode, ndistbits, dextra)))
            }
            CopyKind::None => {
                // No copy. Pick any valid (copy_code, use_last) such that
                // the resulting IC cmd is valid. The decoder breaks out
                // of the loop before reading any distance once `emitted >=
                // mlen`, so we don't write a distance regardless of
                // use_last.
                if ins_code < 8 {
                    (0, 0, 0, true, None)
                } else {
                    // use_last_dist=false (cells 0/1 are out of range).
                    (0, 0, 0, false, None)
                }
            }
        };

        let use_last_for_ic = if is_last_cmd && matches!(c.kind, CopyKind::None) {
            ins_code < 8 // can use cell 0 if ins_code fits
        } else {
            use_last_dist
        };
        let sym = ic_command_sym(ins_code, copy_code, use_last_for_ic);

        ic_sym.push(sym);
        ins_extra.push((ins_eb, ins_ev));
        copy_extra.push((copy_eb, copy_ev));
        dist_enc.push(dist_plan);

        // Fused IC + dist frequency tally — saves an extra pass over
        // every command before Huffman tree construction.
        ic_freq[sym as usize] += 1;
        if let Some((dcode, _, _)) = dist_plan {
            dist_freq[dcode as usize] += 1;
        }

        emitted += insert_len;
        match c.kind {
            CopyKind::Backref { .. } => emitted += c.copy_len,
            CopyKind::Dict { emit_len, .. } => emitted += emit_len,
            CopyKind::None => {}
        }
    }
    debug_assert!(
        emitted == mlen,
        "command emission ({emitted}) does not match mlen ({mlen})"
    );
}

/// Bit position at which [`write_stored_block`] would end if it started
/// at bit `start_bit` of the stream.
fn stored_block_end(start_bit: u64, mlen: usize, is_last: bool) -> u64 {
    // ISLAST, MNIBBLES, MLEN-1, ISUNCOMPRESSED; zero bits to the byte
    // boundary; the bytes.
    let header = 4 + 4 * mlen_nibbles(mlen as u32) as u64;
    let mut end = (start_bit + header).next_multiple_of(8) + mlen as u64 * 8;
    if is_last {
        // ISLAST, ISLASTEMPTY, padding.
        end = (end + 2).next_multiple_of(8);
    }
    end
}

/// Write `payload` (1..=MAX_BLOCK bytes) as an uncompressed meta-block
/// (RFC 7932 §9.2: ISUNCOMPRESSED = 1, padding to a byte boundary, then
/// the bytes). A stored meta-block cannot carry ISLAST, so when `is_last`
/// an empty last meta-block (ISLAST = 1, ISLASTEMPTY = 1) follows it.
fn write_stored_block(bw: &mut BitWriter, out: &mut Vec<u8>, payload: &[u8], is_last: bool) {
    debug_assert!((1..=1 << 24).contains(&payload.len()));
    // ISLAST = 0
    bw.write(0, 1, out);
    write_mlen(bw, out, payload.len() as u32);
    // ISUNCOMPRESSED = 1
    bw.write(1, 1, out);
    bw.align(out);
    out.extend_from_slice(payload);
    if is_last {
        // ISLAST = 1, ISLASTEMPTY = 1
        bw.write(0b11, 2, out);
        bw.align(out);
    }
}

/// Nibbles MLEN − 1 takes in a meta-block header: 4 to 6, as few as hold
/// it (RFC 7932 §9.2 has no leading zero nibble past the fourth).
fn mlen_nibbles(mlen: u32) -> u32 {
    let bits = 32 - (mlen - 1).leading_zeros();
    bits.div_ceil(4).max(4)
}

/// Write MNIBBLES and MLEN − 1 of a meta-block of `mlen` bytes
/// (`1..=2^24`).
fn write_mlen(bw: &mut BitWriter, out: &mut Vec<u8>, mlen: u32) {
    debug_assert!((1..=1 << 24).contains(&mlen));
    let nibbles = mlen_nibbles(mlen);
    bw.write(nibbles - 4, 2, out);
    bw.write(mlen - 1, 4 * nibbles, out);
}

/// Build the meta-block header bits *up to but not including* the
/// literal context mode. `is_last` controls whether ISLAST/ISLASTEMPTY
/// are emitted; on the last meta-block ISUNCOMPRESSED is omitted.
///
/// The CMODE / NTREESL / literal-context-map / NTREESD fields are emitted
/// separately by the caller (see [`write_literal_context_header`]) since
/// they depend on whether the encoder chose to model literal contexts.
fn write_meta_block_header(bw: &mut BitWriter, out: &mut Vec<u8>, mlen: u32, is_last: bool) {
    debug_assert!(mlen >= 1 && mlen <= MAX_BLOCK as u32);
    // ISLAST
    bw.write(if is_last { 1 } else { 0 }, 1, out);
    if is_last {
        // ISLASTEMPTY = 0
        bw.write(0, 1, out);
    }
    write_mlen(bw, out, mlen);
    if !is_last {
        // ISUNCOMPRESSED = 0
        bw.write(0, 1, out);
    }
    // NBLTYPESL = 1 → "0" (1 bit)
    bw.write(0, 1, out);
    // NBLTYPESI = 1
    bw.write(0, 1, out);
    // NBLTYPESD = 1
    bw.write(0, 1, out);
    // NPOSTFIX = 0 (2 bits)
    bw.write(0, 2, out);
    // NDIRECT = 0 (4 bits)
    bw.write(0, 4, out);
}

/// Emit `CMODE[0]`, NTREESL + (optional) literal context map, and NTREESD.
///
/// When `num_lit_trees == 1` this reproduces the legacy single-tree
/// header: CMODE is irrelevant (one tree, all-zero map), NTREESL=1,
/// NTREESD=1. When `num_lit_trees >= 2` it emits the chosen context mode,
/// NTREESL, and the literal context map `cmap` (one tree index per
/// context, 0..63).
fn write_literal_context_header(
    bw: &mut BitWriter,
    out: &mut Vec<u8>,
    cmode: u32,
    num_lit_trees: u32,
    cmap: &[u8],
) {
    // CMODE[0] (2 bits). With a single tree the value is decode-irrelevant
    // (the context map is all zero), so 0 (LSB6) keeps the legacy bytes.
    let cmode_bits = if num_lit_trees >= 2 { cmode } else { 0 };
    bw.write(cmode_bits, 2, out);
    if num_lit_trees >= 2 {
        // NTREESL = num_lit_trees, encoded with the nbltypes scheme.
        write_nbltypes(bw, out, num_lit_trees);
        // Literal context map of size 64 * NBLTYPESL = 64.
        write_context_map(bw, out, cmap, num_lit_trees);
    } else {
        // NTREESL = 1 → "0".
        bw.write(0, 1, out);
    }
    // NTREESD = 1 → "0" (we never split distance trees).
    bw.write(0, 1, out);
}

/// Encode a count using brotli's NBLTYPES / NTREES variable-length code
/// (§9.2 "1 + ..."). Inverse of [`Decoder::read_nbltypes`].
fn write_nbltypes(bw: &mut BitWriter, out: &mut Vec<u8>, value: u32) {
    debug_assert!(value >= 1);
    if value == 1 {
        bw.write(0, 1, out);
        return;
    }
    // First bit 1, then 3-bit selector N, then N extra bits.
    bw.write(1, 1, out);
    if value == 2 {
        // N = 0 → value 2.
        bw.write(0, 3, out);
        return;
    }
    // value = (1 << n) + 1 + extra, with extra < (1 << n).
    let v = value - 1; // value - 1 = (1<<n) + extra
    let n = 31 - v.leading_zeros(); // floor(log2(v)) since v >= 2
    let extra = v - (1u32 << n);
    debug_assert!(extra < (1u32 << n));
    bw.write(n, 3, out);
    bw.write(extra, n, out);
}

/// Emit a context map (literal or distance) using the simplest valid
/// encoding: RLEMAX=0 (no zero-run codes), a prefix code over `ntrees`
/// symbols built from the map's own value frequencies, the map values
/// verbatim, then IMTF=0 (no move-to-front).
///
/// Inverse of [`read_context_map`].
fn write_context_map(bw: &mut BitWriter, out: &mut Vec<u8>, map: &[u8], ntrees: u32) {
    debug_assert!(ntrees >= 2);
    // RLEMAX = 0 → single "0" bit, no extra.
    bw.write(0, 1, out);
    // Prefix code over the `ntrees` map symbols. Build from frequencies.
    let mut freq = alloc::vec![0u32; ntrees as usize];
    for &m in map {
        freq[m as usize] += 1;
    }
    let strategy = pick_huffman_strategy(&freq, ntrees as usize);
    let codes = emit_prefix_code(bw, out, &strategy, ntrees);
    // Emit each map entry as a symbol.
    for &m in map {
        write_symbol(bw, out, &codes, m as u32);
    }
    // IMTF = 0.
    bw.write(0, 1, out);
}

/// Huffman strategy chosen for one alphabet.
enum HuffStrategy {
    /// One symbol used, zero bits per emission.
    SingleSymbol(u32),
    /// Two symbols used, one bit each. `(symbols, codes)` are aligned —
    /// `codes[i]` is the 1-bit code for `symbols[i]`.
    TwoSymbols { symbols: [u32; 2], codes: [u32; 2] },
    /// General case: a code-length array per symbol of the alphabet.
    Complex(Vec<u8>),
}

/// Choose a prefix-code strategy for an alphabet given symbol frequencies.
///
/// Simple-NSYM=1 / NSYM=2 are preferred over complex codes when the
/// alphabet has only 1 or 2 distinct used symbols — both because they
/// save bits and because they sidestep cl-cl edge cases where the
/// RLE-encoded code lengths would lack the variety needed for a valid
/// Kraft-balanced cl-cl tree.
fn pick_huffman_strategy(freqs: &[u32], alphabet_size: usize) -> HuffStrategy {
    pick_huffman_strategy_with(freqs, alphabet_size, false)
}

/// [`pick_huffman_strategy`], with `even` passed on to
/// [`encoder_huffman::build_huffman_lengths`].
fn pick_huffman_strategy_with(freqs: &[u32], alphabet_size: usize, even: bool) -> HuffStrategy {
    // Scan until we've seen three nonzero symbols. Anything beyond two
    // falls into the complex-code branch — no need to record the rest.
    let mut first: Option<u32> = None;
    let mut second: Option<u32> = None;
    for (i, &f) in freqs.iter().enumerate() {
        if f == 0 {
            continue;
        }
        if first.is_none() {
            first = Some(i as u32);
        } else if second.is_none() {
            second = Some(i as u32);
        } else {
            // Third nonzero symbol — complex code wins.
            let lengths = encoder_huffman::build_huffman_lengths(freqs, alphabet_size, even);
            return HuffStrategy::Complex(lengths);
        }
    }
    match (first, second) {
        (None, _) => HuffStrategy::SingleSymbol(0),
        (Some(a), None) => HuffStrategy::SingleSymbol(a),
        (Some(a), Some(b)) => HuffStrategy::TwoSymbols {
            symbols: [a, b],
            codes: [0, 1],
        },
    }
}

/// Encode a complete compressed meta-block carrying `payload` bytes.
#[allow(clippy::too_many_arguments)]
fn encode_meta_block(
    bw: &mut BitWriter,
    out: &mut Vec<u8>,
    data: &[u8],
    start: usize,
    is_last: bool,
    ring: &mut DistRing,
    prev_total_out: u64,
    wbits: u32,
    prev1: u8,
    prev2: u8,
    level: LevelParams,
    scratch: &mut EncScratch,
) {
    let payload = &data[start..];
    let mlen = payload.len() as u32;
    debug_assert!(mlen >= 1 && mlen <= MAX_BLOCK as u32);
    let max_dist = encoder_lz77::max_distance(wbits);

    // 1. The block was parsed into `scratch.cmds` by `parse_commands`.
    // 2. Plan + tally frequencies in a single pass.
    plan_commands(mlen, ring, prev_total_out, max_dist, scratch);

    // 3. Decide whether to model literal contexts. We do so when the
    //    encoder is on a dictionary-enabled tier (quality ≥ 4) and the
    //    payload is large enough to amortise multiple prefix-code
    //    headers. Below that threshold the single-tree path wins on
    //    overhead.
    let lit_model = if level.use_dict && payload.len() >= 1024 {
        build_literal_context_model(payload, prev1, prev2, scratch, level.opt_passes > 0)
    } else {
        None
    };

    // 4. Pick Huffman strategies. For literals, either a single tree
    //    (legacy) or one tree per cluster.
    let ic_strategy = pick_huffman_strategy(&scratch.ic_freq, 704);
    let dist_strategy = pick_huffman_strategy(&scratch.dist_freq, 64);

    match lit_model {
        Some(model) if model.num_trees >= 2 => {
            encode_meta_block_with_contexts(
                bw,
                out,
                payload,
                mlen,
                is_last,
                prev1,
                prev2,
                &ic_strategy,
                &dist_strategy,
                &model,
                scratch,
            );
        }
        _ => {
            // Legacy single-literal-tree path.
            let lit_strategy = pick_huffman_strategy(&scratch.lit_freq, 256);
            write_meta_block_header(bw, out, mlen, is_last);
            write_literal_context_header(bw, out, 0, 1, &[]);
            let lit_codes = emit_prefix_code(bw, out, &lit_strategy, 256);
            let ic_codes = emit_prefix_code(bw, out, &ic_strategy, 704);
            let dist_codes = emit_prefix_code(bw, out, &dist_strategy, 64);

            let scratch_view: &EncScratch = scratch;
            let cmds_len = scratch_view.cmds.len();
            for i in 0..cmds_len {
                let sym = scratch_view.ic_sym[i];
                write_symbol(bw, out, &ic_codes, sym);
                let (ieb, iev) = scratch_view.ins_extra[i];
                if ieb > 0 {
                    bw.write(iev, ieb, out);
                }
                let (ceb, cev) = scratch_view.copy_extra[i];
                if ceb > 0 {
                    bw.write(cev, ceb, out);
                }
                for &b in &scratch_view.cmds[i].insert {
                    write_symbol(bw, out, &lit_codes, b as u32);
                }
                if let Some((dcode, ndb, dextra)) = scratch_view.dist_enc[i] {
                    write_symbol(bw, out, &dist_codes, dcode);
                    if ndb > 0 {
                        bw.write(dextra, ndb, out);
                    }
                }
            }
        }
    }

    // 7. Byte-align the stream at the end of the meta-block? Per RFC,
    //    bit-alignment is NOT required between meta-blocks (only the
    //    uncompressed type aligns). For ISLAST we DO align (to make
    //    the stream a valid byte sequence). For non-last we don't
    //    need to — bits flow into the next meta-block's header.
    if is_last {
        bw.align(out);
    }
}

/// Parse the block `data[start..]` into `scratch.cmds`: by the iterative
/// optimal parse on the top tiers, otherwise (or should it fail) by the
/// single-pass greedy parser. The finders get a copy of the block-start
/// distance ring so their repeat-distance preference matches what the
/// decoder will see.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn parse_commands(
    data: &[u8],
    start: usize,
    ring: DistRing,
    prev_total_out: u64,
    max_dist: usize,
    dict_index: Option<&DictIndex>,
    level: LevelParams,
    scratch: &mut EncScratch,
) {
    let mut used_optimal = false;
    if level.opt_passes > 0 {
        scratch.ensure_finder(&level);
        let EncScratch {
            tree,
            parse,
            cmds,
            insert_pool,
            ..
        } = scratch;
        cmds.clear();
        let dp_finder = encoder_lz77::FinderParams {
            max_chain: level.finder.max_chain,
            nice_match: level.tree_nice(),
            cost_match: false,
            bucket_ways: 0,
        };
        encoder_optimal::optimal_parse(
            data,
            start,
            tree.as_mut().expect("built above"),
            parse,
            dict_index.filter(|_| mostly_text(&data[start..])),
            prev_total_out,
            max_dist,
            ring,
            level.opt_passes,
            dp_finder,
            encoder_optimal::ParseOptions {
                near_reps: level.near_reps,
                take_whole: level.take_whole,
                starts: level.starts,
                full_dict: level.full_dict,
                short_back: level.short_back,
            },
            cmds,
            insert_pool,
        );
        used_optimal = !cmds.is_empty();
    }
    if !used_optimal {
        lz77_to_commands(
            data,
            start,
            dict_index,
            prev_total_out,
            max_dist,
            &level,
            ring,
            scratch,
        );
    }
}

/// Build the per-context literal histograms for this meta-block and run
/// the clustering. Returns `None` when the model collapses to a single
/// tree (caller falls back to the legacy single-tree path).
///
/// `prev1`/`prev2` are the two output bytes preceding the block. The
/// literal bytes are exactly the `insert` runs of the planned commands;
/// their output positions follow the command cursor, and `p1`/`p2` for
/// each literal are the two immediately-preceding output bytes (which —
/// since the decoded output equals `payload` — we read straight from
/// `payload`).
fn build_literal_context_model(
    payload: &[u8],
    prev1: u8,
    prev2: u8,
    scratch: &EncScratch,
    all_modes: bool,
) -> Option<encoder_ctx::LiteralContextModel> {
    use encoder_ctx::NUM_CONTEXTS;

    // First, count total literals — bail cheaply when there are too few to
    // benefit from per-context trees.
    let total_lits: u64 = scratch.cmds.iter().map(|c| c.insert.len() as u64).sum();
    if total_lits < 256 {
        return None;
    }

    // Tally the per-context histograms of every candidate mode in one walk
    // over the literals (the context ids of all modes come from the same
    // two preceding bytes).
    const NMODES: usize = encoder_ctx::CANDIDATE_MODES.len();
    let mut histograms: [Vec<[u32; 256]>; NMODES] =
        core::array::from_fn(|_| alloc::vec![[0u32; 256]; NUM_CONTEXTS]);
    let luts: [_; NMODES] =
        core::array::from_fn(|m| context::literal_context_luts(encoder_ctx::CANDIDATE_MODES[m]));
    let mut g: usize = 0;
    for c in &scratch.cmds {
        for &b in &c.insert {
            let (p1, p2) = prev_bytes(payload, g, prev1, prev2);
            for (h, (lut1, lut2)) in histograms.iter_mut().zip(&luts) {
                let cid = (lut1[p1 as usize] | lut2[p2 as usize]) as usize;
                h[cid & 63][b as usize] += 1;
            }
            g += 1;
        }
        match c.kind {
            CopyKind::Backref { .. } => g += c.copy_len as usize,
            CopyKind::Dict { emit_len, .. } => g += emit_len as usize,
            CopyKind::None => {}
        }
    }

    // Clustering is the expensive part. Below the top tiers, cluster only
    // UTF8 (whose many sparse contexts the estimate below judges too
    // harshly; it wins on most text) and whichever other mode has the
    // lowest unclustered cost estimate; on the top tiers cluster every
    // mode. The model with the lowest estimated cost wins.
    let mut cluster_mode = [true; NMODES];
    if !all_modes {
        debug_assert!(encoder_ctx::CANDIDATE_MODES[0] == ContextMode::Utf8);
        let other = (1..NMODES)
            .min_by_key(|&m| encoder_ctx::unclustered_cost_estimate(&histograms[m]))
            .unwrap_or(0);
        cluster_mode = core::array::from_fn(|m| m == 0 || m == other);
    }
    let mut best: Option<encoder_ctx::LiteralContextModel> = None;
    for (m, hist) in histograms.into_iter().enumerate() {
        if !cluster_mode[m] {
            continue;
        }
        let mode = encoder_ctx::CANDIDATE_MODES[m];
        let model = encoder_ctx::cluster(mode, hist, encoder_ctx::MAX_LITERAL_TREES);
        match &best {
            Some(b) if b.est_cost_bits <= model.est_cost_bits => {}
            _ => best = Some(model),
        }
    }

    match best {
        Some(model) if model.num_trees >= 2 => Some(model),
        _ => None,
    }
}

/// The two output bytes before position `g` of the block (`p1`, `p2`),
/// falling back to the bytes before the block (`prev1`, `prev2`).
#[inline]
fn prev_bytes(payload: &[u8], g: usize, prev1: u8, prev2: u8) -> (u8, u8) {
    match g {
        0 => (prev1, prev2),
        1 => (payload[0], prev1),
        _ => (payload[g - 1], payload[g - 2]),
    }
}

/// Emit a meta-block using literal context modeling: one literal Huffman
/// tree per cluster, selected per byte through the context map.
#[allow(clippy::too_many_arguments)]
fn encode_meta_block_with_contexts(
    bw: &mut BitWriter,
    out: &mut Vec<u8>,
    payload: &[u8],
    mlen: u32,
    is_last: bool,
    prev1: u8,
    prev2: u8,
    ic_strategy: &HuffStrategy,
    dist_strategy: &HuffStrategy,
    model: &encoder_ctx::LiteralContextModel,
    scratch: &EncScratch,
) {
    let _ = mlen;
    let num_trees = model.num_trees as usize;

    // Per-tree literal frequency tables: fold each context's histogram
    // into its assigned tree.
    let mut tree_freqs: Vec<[u32; 256]> = alloc::vec![[0u32; 256]; num_trees];
    for (cid, hist) in model.histograms.iter().enumerate() {
        let t = model.cmap[cid] as usize;
        let dst = &mut tree_freqs[t];
        for (d, h) in dst.iter_mut().zip(hist.iter()) {
            *d += *h;
        }
    }

    // Build a strategy + code table per tree.
    let lit_strategies: Vec<HuffStrategy> = tree_freqs
        .iter()
        .map(|f| pick_huffman_strategy(f, 256))
        .collect();

    // Header.
    write_meta_block_header(bw, out, mlen, is_last);
    write_literal_context_header(bw, out, model.mode as u32, model.num_trees, &model.cmap);

    // Literal prefix codes (one per tree), in tree-index order.
    let mut lit_codes: Vec<CodeTable> = Vec::with_capacity(num_trees);
    for strat in &lit_strategies {
        lit_codes.push(emit_prefix_code(bw, out, strat, 256));
    }
    // IC + distance prefix codes.
    let ic_codes = emit_prefix_code(bw, out, ic_strategy, 704);
    let dist_codes = emit_prefix_code(bw, out, dist_strategy, 64);

    // Emit the command stream, selecting a literal tree per byte from its
    // context. `g` tracks the output position so we can read p1/p2 from
    // `payload` (output == payload for this block).
    let cmds_len = scratch.cmds.len();
    let (lut1, lut2) = context::literal_context_luts(model.mode);
    let mut g: usize = 0;
    for i in 0..cmds_len {
        let sym = scratch.ic_sym[i];
        write_symbol(bw, out, &ic_codes, sym);
        let (ieb, iev) = scratch.ins_extra[i];
        if ieb > 0 {
            bw.write(iev, ieb, out);
        }
        let (ceb, cev) = scratch.copy_extra[i];
        if ceb > 0 {
            bw.write(cev, ceb, out);
        }
        let insert = &scratch.cmds[i].insert;
        let mut lits = insert.iter();
        // The first two literals of the block may look back past its start.
        while g < 2 {
            let Some(&b) = lits.next() else { break };
            let (p1, p2) = prev_bytes(payload, g, prev1, prev2);
            let t = model.cmap[(lut1[p1 as usize] | lut2[p2 as usize]) as usize & 63] as usize;
            write_symbol(bw, out, &lit_codes[t], b as u32);
            g += 1;
        }
        let rest = lits.as_slice();
        if !rest.is_empty() {
            // Output bytes g-2 .. g+len-1, of which each literal looks at
            // the two before it.
            let window = &payload[g - 2..g + rest.len()];
            for (w, &b) in window.windows(2).zip(rest) {
                let cid = (lut1[w[1] as usize] | lut2[w[0] as usize]) as usize;
                let t = model.cmap[cid & 63] as usize;
                write_symbol(bw, out, &lit_codes[t], b as u32);
            }
            g += rest.len();
        }
        if let Some((dcode, ndb, dextra)) = scratch.dist_enc[i] {
            write_symbol(bw, out, &dist_codes, dcode);
            if ndb > 0 {
                bw.write(dextra, ndb, out);
            }
        }
        // Advance output cursor past the copy.
        match scratch.cmds[i].kind {
            CopyKind::Backref { .. } => g += scratch.cmds[i].copy_len as usize,
            CopyKind::Dict { emit_len, .. } => g += emit_len as usize,
            CopyKind::None => {}
        }
    }
}

/// Per-symbol prefix codes ready for [`BitWriter::write_code`]: the code
/// bit-reversed into stream order in the low 16 bits, its length in bits
/// above them (0 for unused symbols and for a one-symbol code).
type CodeTable = Vec<u32>;

/// Emit the prefix-code header bits for one alphabet and return the
/// [`CodeTable`] to write its symbols with.
fn emit_prefix_code(
    bw: &mut BitWriter,
    out: &mut Vec<u8>,
    strategy: &HuffStrategy,
    alphabet_size: u32,
) -> CodeTable {
    let mut table = alloc::vec![0u32; alphabet_size as usize];
    match strategy {
        HuffStrategy::SingleSymbol(sym) => {
            encoder_huffman::emit_simple_nsym1(bw, out, *sym, alphabet_size);
        }
        HuffStrategy::TwoSymbols { symbols, codes } => {
            encoder_huffman::emit_simple_nsym2(bw, out, *symbols, alphabet_size);
            for (&sym, &code) in symbols.iter().zip(codes) {
                table[sym as usize] = (1 << 16) | (code & 1);
            }
        }
        HuffStrategy::Complex(lengths) => {
            let codes = encoder_huffman::emit_complex_prefix_code(bw, out, lengths);
            for ((t, &len), &code) in table.iter_mut().zip(lengths.iter()).zip(&codes) {
                let len = len as u32;
                if len > 0 {
                    *t = (len << 16) | reverse_bits(code as u32, len);
                }
            }
        }
    }
    table
}

/// Emit one data symbol via the appropriate prefix code.
///
/// - NSYM=1: zero bits.
/// - NSYM=2: one bit, looked up via the symbol pair.
/// - Complex: bit-reverse the canonical MSB-first code for LSB-first
///   emission.
fn write_symbol(bw: &mut BitWriter, out: &mut Vec<u8>, codes: &[u32], sym: u32) {
    bw.write_code(codes[sym as usize], out);
}

// ─── decoder ────────────────────────────────────────────────────────────
//
// Strategy:
//
//   1. Accumulate input bytes into `raw`.
//   2. While we can make progress: try to parse the next meta-block
//      from `raw` starting at `bit_pos`. If parsing fails with
//      `UnexpectedEnd`, return to the outer loop (caller must supply
//      more bytes).
//   3. Uncompressed meta-block bytes feed `out`. Compressed meta-block
//      output also feeds `out`. Metadata is silently discarded.
//   4. Drain `out` into the caller's `output` slice as room permits.
//
// A compressed meta-block is decoded as its bytes come: both its header
// (`MetaBlockHeader`) and its command loop (`MetaBlock`) keep their state
// across calls and pick up at `bit_pos`, so `raw` only ever holds bytes
// not decoded yet (plus, for the other meta-block kinds, which are parsed
// in one go, the bytes of the one being waited for).

const NUM_LITERAL_SYMBOLS: u32 = 256;
const NUM_COMMAND_SYMBOLS: u32 = 704;
const NUM_BLOCK_LEN_SYMBOLS: u32 = 26;
/// Code-length symbol order from §3.5 (complex prefix code preamble).
const CODE_LENGTH_ORDER: [usize; 18] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Block length base + extra bits per §9.2 (also used inline for
/// block-count first reads in the header).
const BLOCK_LEN_BASE: [u32; 26] = [
    1, 5, 9, 13, 17, 25, 33, 41, 49, 65, 81, 97, 113, 145, 177, 209, 241, 305, 369, 497, 753, 1265,
    2289, 4337, 8433, 16625,
];
const BLOCK_LEN_EXTRA: [u32; 26] = [
    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 24,
];

/// Insert length code → (extra bits, base) per §5.
const INS_EXTRA: [u32; 24] = [
    0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24,
];
const INS_BASE: [u32; 24] = [
    0, 1, 2, 3, 4, 5, 6, 8, 10, 14, 18, 26, 34, 50, 66, 98, 130, 194, 322, 578, 1090, 2114, 6210,
    22594,
];

/// Copy length code → (extra bits, base) per §5.
const COPY_EXTRA: [u32; 24] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24,
];
const COPY_BASE: [u32; 24] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 18, 22, 30, 38, 54, 70, 102, 134, 198, 326, 582, 1094, 2118,
];

#[derive(Debug)]
pub struct Decoder {
    #[doc(hidden)]
    pub dbg_msgs: alloc::vec::Vec<alloc::string::String>,
    /// Buffered stream bytes. We may keep up to one meta-block's worth
    /// here; trimmed once the bit-position passes complete bytes.
    raw: Vec<u8>,
    /// Bit position into `raw`. Always references bits we have not yet
    /// committed to the output. 64 bits wide: `raw.len() * 8` does not
    /// fit a 32-bit `usize` once 512 MiB are buffered.
    bit_pos: u64,
    /// Decoded output queued for the caller. Pushed to from both the
    /// uncompressed and compressed paths.
    out: Vec<u8>,
    out_pos: usize,
    /// Decoder state.
    state: DecState,
    poisoned: bool,
    /// Window size in bytes (1 << wbits). Per §9.1 the back-reference
    /// max distance is `window_size - 16`.
    window_size: u32,
    /// Distance ring buffer (last four distances), initialised to
    /// `[16, 15, 11, 4]` with index 3 being the most recent.
    dist_ring: [i32; 4],
    /// Cursor into `dist_ring`: increments with each pushed distance.
    /// `dist_ring[(ring_idx + 3) & 3]` is the most recent distance.
    ring_idx: u32,
    /// Total bytes ever decoded (sticky across meta-blocks). 64 bits
    /// wide whatever the target: a stream may well decode to more than
    /// 4 GiB, and a `usize` wrapping there on 32-bit targets made every
    /// later back-reference look out of range.
    total_out: u64,
    /// The last two bytes ever emitted (`p1` is the most recent, `p2`
    /// is the second-most-recent), used to look up literal contexts.
    p1: u8,
    p2: u8,
    /// The compressed meta-block being decoded, once its header is read
    /// and until its last command is done.
    meta_block: Option<Box<MetaBlock>>,
    /// The header of a compressed meta-block, while it is being read
    /// (then `meta_block` is `None`): the tables read so far, with
    /// `bit_pos` at the next piece to read.
    header: Option<Box<MetaBlockHeader>>,
    /// Test instrumentation: bytes of `out` shifted down by `compact_out`.
    #[cfg(test)]
    out_moved: u64,
    /// Test instrumentation: prefix codes read (or started) so far.
    #[cfg(test)]
    prefix_codes_read: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecState {
    /// Haven't read the stream header yet.
    NeedHeader,
    /// Header consumed; about to read the next meta-block.
    NeedMetaBlock,
    /// Stream finished.
    Done,
}

impl Decoder {
    pub fn _take_msgs(&mut self) -> alloc::vec::Vec<alloc::string::String> {
        core::mem::take(&mut self.dbg_msgs)
    }

    pub fn new() -> Self {
        Self {
            dbg_msgs: alloc::vec::Vec::new(),
            raw: Vec::new(),
            bit_pos: 0,
            out: Vec::new(),
            out_pos: 0,
            state: DecState::NeedHeader,
            poisoned: false,
            window_size: 1 << 16,
            // Initial ring buffer per §4. The spec lists the four
            // most recent distances as 16, 15, 11, 4 in
            // (fourth-to-last → last) order. So the *most* recent
            // initial distance is 4.
            //
            // The C reference stores the ring as
            // `dist_rb[0..4] = {16, 15, 11, 4}` with `dist_rb_idx = 0`,
            // and short-code 0 reads from `dist_rb[(idx + 3) & 3]`
            // (i.e. slot 3 initially → 4). We mirror this layout.
            dist_ring: [16, 15, 11, 4],
            ring_idx: 0,
            total_out: 0,
            p1: 0,
            p2: 0,
            meta_block: None,
            header: None,
            #[cfg(test)]
            out_moved: 0,
            #[cfg(test)]
            prefix_codes_read: 0,
        }
    }

    /// Most-recently-pushed distance. Equivalent to `nth_last_dist(1)`.
    /// With the C-style indexing this is `dist_ring[(ring_idx + 3) & 3]`.
    fn last_dist(&self) -> i32 {
        self.dist_ring[((self.ring_idx.wrapping_add(3)) & 3) as usize]
    }

    /// Get the i-th most-recently-pushed distance (i = 1..=4).
    fn nth_last_dist(&self, i: u32) -> i32 {
        debug_assert!((1..=4).contains(&i));
        let idx = self.ring_idx.wrapping_add(4 - i) & 3;
        self.dist_ring[idx as usize]
    }

    fn push_dist(&mut self, d: i32) {
        let slot = (self.ring_idx & 3) as usize;
        self.dist_ring[slot] = d;
        self.ring_idx = self.ring_idx.wrapping_add(1);
    }

    fn poison(&mut self, e: Error) -> Error {
        self.poisoned = true;
        e
    }

    /// Drop the whole bytes of `raw` before `bit_pos`. Only done once they
    /// make up at least half of `raw`: when one `decode` call hands over
    /// a long stream, shifting the rest down after every meta-block is
    /// quadratic.
    fn compact_raw(&mut self) {
        // `bit_pos` is inside `raw`, so its byte index fits a `usize`.
        let drop_bytes = (self.bit_pos >> 3) as usize;
        if drop_bytes > 0 && drop_bytes >= self.raw.len() - drop_bytes {
            self.raw.drain(..drop_bytes);
            self.bit_pos -= drop_bytes as u64 * 8;
        }
    }

    /// Drain queued output into the caller's buffer.
    fn drain_out_into(&mut self, dst: &mut [u8]) -> usize {
        let avail = self.out.len() - self.out_pos;
        let n = avail.min(dst.len());
        if n > 0 {
            dst[..n].copy_from_slice(&self.out[self.out_pos..self.out_pos + n]);
            self.out_pos += n;
        }
        n
    }

    /// Compact the output queue, retaining the last `window_size` bytes
    /// of history for back-references. Caller-consumed bytes beyond the
    /// retained history are dropped.
    ///
    /// Only done once the droppable prefix is at least as large as what
    /// stays (the window plus the output not yet handed out). Dropping
    /// just the bytes read by each call would shift everything kept —
    /// up to 16 MiB of window and as much queued output — on every call,
    /// however small the read. This way each byte kept is moved at most
    /// once per byte dropped, and `out` stays under twice what it has to
    /// hold.
    ///
    /// `out_pos` is the only index into `out` kept across calls (copies
    /// address it from its end, via `total_out`), so nothing else needs
    /// adjusting.
    fn compact_out(&mut self) {
        let want_history = self.window_size as usize;
        // Bytes already handed out that no back-reference can reach.
        let Some(drop_n) = self.out_pos.checked_sub(want_history) else {
            return;
        };
        let keep = self.out.len() - drop_n;
        if drop_n == 0 || drop_n < keep {
            return;
        }
        #[cfg(test)]
        {
            self.out_moved += keep as u64;
        }
        self.out.drain(..drop_n);
        self.out_pos -= drop_n;
    }

    /// Try to parse the stream header. Returns Ok(true) when consumed,
    /// Ok(false) when we need more bytes, Err on rejection.
    fn read_stream_header(&mut self) -> Result<bool, Error> {
        // Need at most 7 bits.
        let mut src = BitSource::at(&self.raw, self.bit_pos);
        let total_bits = self.raw.len() as u64 * 8 - self.bit_pos;
        if total_bits < 1 {
            return Ok(false);
        }
        let pos_save = src.position();
        let b0 = src.read_bit()?;
        if b0 == 0 {
            // WBITS = 16
            self.window_size = 1 << 16;
            self.bit_pos = src.position();
            return Ok(true);
        }
        if total_bits < 4 {
            return Ok(false);
        }
        let n = src.read_bits(3)? as u8;
        if n != 0 {
            // WBITS = 17 + n, in [18..=24].
            let wbits = 17 + n as u32;
            self.window_size = 1u32 << wbits;
            self.bit_pos = src.position();
            return Ok(true);
        }
        if total_bits < 7 {
            // Restore.
            src.set_position(pos_save);
            return Ok(false);
        }
        let m = src.read_bits(3)? as u8;
        match m {
            0 => {
                self.window_size = 1 << 17;
                self.bit_pos = src.position();
                Ok(true)
            }
            1 => Err(Error::Unsupported), // large-window flag
            _ => {
                // WBITS = 8 + m, in [10..=15].
                let wbits = 8 + m as u32;
                self.window_size = 1u32 << wbits;
                self.bit_pos = src.position();
                Ok(true)
            }
        }
    }

    /// Try to parse and execute the next meta-block. Returns Ok(true)
    /// when a meta-block (or the stream terminator) was processed,
    /// Ok(false) when we lack bytes, Err on a hard failure.
    fn process_next_meta_block(&mut self) -> Result<bool, Error> {
        // Snapshot in case we run out of bits mid-parse.
        let start_bit_pos = self.bit_pos;
        match self.try_process_meta_block() {
            Ok(()) => Ok(true),
            Err(Error::UnexpectedEnd) => {
                // Roll back to where we were so a later call retries —
                // unless a compressed meta-block is part-way through (its
                // header or its commands), in which case `bit_pos` already
                // marks where it resumes.
                if !self.in_compressed_meta_block() {
                    self.bit_pos = start_bit_pos;
                }
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    fn try_process_meta_block(&mut self) -> Result<(), Error> {
        // Move the raw byte buffer out for the duration of this meta-block
        // decode. The decoder mutates `self` (output, ring buffer, p1/p2)
        // while reading bits, and tying the BitSource's lifetime to
        // `self.raw` would conflict with those mutations. (It used to be
        // cloned, copying every not-yet-decoded byte — the rest of the
        // stream when one call hands it all over — for every meta-block.)
        let raw = core::mem::take(&mut self.raw);
        let r = self.try_process_meta_block_in(&raw);
        self.raw = raw;
        if r.is_ok() || (r == Err(Error::UnexpectedEnd) && self.in_compressed_meta_block()) {
            self.compact_raw();
        }
        r
    }

    /// A compressed meta-block is part-way through: `bit_pos` is inside
    /// it, at the piece of its header or the command to read next.
    fn in_compressed_meta_block(&self) -> bool {
        self.meta_block.is_some() || self.header.is_some()
    }

    fn try_process_meta_block_in(&mut self, raw: &[u8]) -> Result<(), Error> {
        // The bit source is a local of the function the command loop is
        // inlined into (it has this one caller), so that the loop can
        // keep it in registers.
        let mut src = BitSource::at(raw, self.bit_pos);
        if core::option_env!("BROTLI_DEBUG").is_some() {
            let s: alloc::string::String = raw
                .iter()
                .take(12)
                .map(|b| alloc::format!("{:02x} ", b))
                .collect();
            self.dbg_msgs.push(alloc::format!(
                "try_pmb: bit_pos={}, raw.len()={}, first 12 bytes: {}",
                self.bit_pos,
                raw.len(),
                s
            ));
        }
        let mb = match self.meta_block.take() {
            Some(mb) => mb,
            None => {
                let header = match self.header.take() {
                    Some(header) => header,
                    None => match self.read_meta_block_start(raw, &mut src)? {
                        Some(header) => header,
                        None => return Ok(()),
                    },
                };
                self.read_header(&mut src, header)?
            }
        };
        self.continue_meta_block(&mut src, mb)
    }

    /// Read the start of a meta-block: ISLAST, MLEN, and for anything
    /// but a compressed meta-block (the stream's end, metadata,
    /// uncompressed bytes) all of it, which returns `None`. For a
    /// compressed one, return its header with no table read yet; from
    /// there on nothing is read twice — the tables, then the command
    /// loop, each stop wherever the input does and resume there.
    fn read_meta_block_start(
        &mut self,
        raw: &[u8],
        src: &mut BitSource<'_>,
    ) -> Result<Option<Box<MetaBlockHeader>>, Error> {
        let is_last = src.read_bit()? != 0;
        let mut is_last_empty = false;
        if is_last {
            is_last_empty = src.read_bit()? != 0;
            if is_last_empty {
                // Stream terminator. Any trailing pad bits in this
                // byte must be zero per spec; we don't enforce it.
                self.bit_pos = src.position();
                self.state = DecState::Done;
                return Ok(None);
            }
        }
        // MNIBBLES
        let nibbles = src.read_bits(2)?;
        if nibbles == 3 {
            // Metadata path. Per §9.2 a metadata meta-block may not be
            // the last one in a stream — but encoders in practice still
            // produce them only mid-stream, so we just verify is_last
            // is false.
            if is_last {
                return Err(Error::Corrupt);
            }
            // Reserved bit, must be 0.
            let r = src.read_bit()?;
            if r != 0 {
                return Err(Error::Corrupt);
            }
            let mskip_bytes = src.read_bits(2)?;
            let mskiplen = if mskip_bytes == 0 {
                0u32
            } else {
                let mut acc: u32 = 0;
                for i in 0..mskip_bytes {
                    let b = src.read_bits(8)?;
                    acc |= b << (i * 8);
                }
                // Top byte must not be zero when more than one byte read.
                if mskip_bytes > 1 {
                    let top = (acc >> ((mskip_bytes - 1) * 8)) & 0xFF;
                    if top == 0 {
                        return Err(Error::Corrupt);
                    }
                }
                acc + 1
            };
            src.align_to_byte();
            // Need `mskiplen` raw bytes after alignment. Check we have
            // them; otherwise UnexpectedEnd.
            let byte_pos = (src.position() / 8) as usize;
            let need = byte_pos + mskiplen as usize;
            if raw.len() < need {
                return Err(Error::UnexpectedEnd);
            }
            // Skip metadata bytes (they aren't emitted).
            src.set_position(need as u64 * 8);
            self.bit_pos = src.position();
            return Ok(None);
        }

        let nibbles = nibbles + 4; // 4, 5, or 6 nibbles
        let mut mlen_minus_1: u32 = 0;
        for i in 0..nibbles {
            let nb = src.read_bits(4)?;
            mlen_minus_1 |= nb << (i * 4);
        }
        if nibbles > 4 {
            let top_shift = (nibbles - 1) * 4;
            if ((mlen_minus_1 >> top_shift) & 0xF) == 0 {
                return Err(Error::Corrupt);
            }
        }
        let mlen = mlen_minus_1 + 1;

        let is_uncompressed = if !is_last {
            src.read_bit()? != 0
        } else {
            false
        };

        if is_last && is_last_empty {
            // Already handled above.
            unreachable!();
        }

        if is_uncompressed {
            // Byte-align and copy MLEN raw bytes.
            src.align_to_byte();
            let byte_pos = (src.position() / 8) as usize;
            let need = byte_pos + mlen as usize;
            if raw.len() < need {
                return Err(Error::UnexpectedEnd);
            }
            let slice = &raw[byte_pos..need];
            // Push to output and update p1/p2/total, as `emit_literal`
            // byte by byte would.
            self.out.extend_from_slice(slice);
            if let [.., b2, b1] = *slice {
                self.p2 = b2;
                self.p1 = b1;
            } else if let [b1] = *slice {
                self.p2 = self.p1;
                self.p1 = b1;
            }
            self.total_out += slice.len() as u64;
            src.set_position(need as u64 * 8);
            self.bit_pos = src.position();
            return Ok(None);
        }

        Ok(Some(Box::new(MetaBlockHeader::new(mlen, is_last))))
    }

    /// Read (or go on reading) the tables at the head of a compressed
    /// meta-block and return the state its commands start from. If input
    /// runs out, keep the tables read so far in `self.header` with
    /// `bit_pos` at the piece to read next.
    ///
    /// Kept out of line: this runs once per meta-block, and inlining it
    /// next to the command loop only gets in that loop's way.
    #[inline(never)]
    fn read_header(
        &mut self,
        src: &mut BitSource<'_>,
        mut header: Box<MetaBlockHeader>,
    ) -> Result<Box<MetaBlock>, Error> {
        let r = header.read(src);
        #[cfg(test)]
        {
            self.prefix_codes_read += core::mem::take(&mut src.prefix_codes);
        }
        match r {
            Ok(()) => Ok(Box::new(header.into_meta_block())),
            Err(Error::UnexpectedEnd) => {
                self.bit_pos = src.position();
                self.header = Some(header);
                Err(Error::UnexpectedEnd)
            }
            Err(e) => {
                if core::option_env!("BROTLI_DEBUG").is_some() {
                    self.dbg_msgs.push(alloc::format!(
                        "read_meta_block_header ERR: {:?}, mlen={}, src.position()={}",
                        e,
                        header.mlen,
                        src.position()
                    ));
                }
                Err(e)
            }
        }
    }

    /// Run (or resume) the command loop of `mb`. If input runs out, keep it
    /// in `self.meta_block` with `bit_pos` at the unit to decode next.
    fn continue_meta_block(
        &mut self,
        src: &mut BitSource<'_>,
        mut mb: Box<MetaBlock>,
    ) -> Result<(), Error> {
        match self.run_meta_block(src, &mut mb) {
            Ok(()) => {
                self.bit_pos = src.position();
                if mb.is_last {
                    self.state = DecState::Done;
                }
                Ok(())
            }
            Err(Error::UnexpectedEnd) => {
                self.bit_pos = src.position();
                self.meta_block = Some(mb);
                Err(Error::UnexpectedEnd)
            }
            Err(e) => Err(e),
        }
    }

    /// Emit one literal byte to the output and rotate p1/p2.
    fn emit_literal(&mut self, b: u8) {
        self.out.push(b);
        self.p2 = self.p1;
        self.p1 = b;
        self.total_out += 1;
    }

    /// Emit a backward-reference copy of `len` bytes starting `distance`
    /// bytes before the current write position. `self.out` must contain
    /// at least the last `distance` bytes of history for this to
    /// succeed.
    fn emit_copy(&mut self, distance: u32, len: u32) -> Result<(), Error> {
        if distance as u64 > self.total_out {
            return Err(Error::InvalidDistance);
        }
        if len == 0 {
            return Ok(());
        }
        let out_base = self.total_out - self.out.len() as u64;
        let g0 = self.total_out - distance as u64;
        if g0 < out_base {
            // Distance reaches further back than the retained window.
            // With our `compact_out` retaining `window_size` bytes this
            // should not happen for valid streams (Brotli back-references
            // are capped at `window_size - 16`).
            return Err(Error::InvalidDistance);
        }
        let src_start = (g0 - out_base) as usize;
        let n = len as usize;
        if (distance as usize) >= n {
            // Non-overlapping: collapses to memcpy.
            self.out.extend_from_within(src_start..src_start + n);
            // Update last-two-bytes context from the tail of the copy.
            let end = self.out.len();
            if n >= 2 {
                self.p2 = self.out[end - 2];
                self.p1 = self.out[end - 1];
            } else {
                // n == 1
                self.p2 = self.p1;
                self.p1 = self.out[end - 1];
            }
            self.total_out += n as u64;
        } else if distance == 1 {
            // Byte-splat.
            let b = self.out[src_start];
            self.out.resize(self.out.len() + n, b);
            if n >= 2 {
                self.p2 = b;
                self.p1 = b;
            } else {
                self.p2 = self.p1;
                self.p1 = b;
            }
            self.total_out += n as u64;
        } else {
            // Self-overlap (distance < len): expanding copy within the
            // already-produced region. Each `extend_from_within` copies a
            // prefix of the growing tail, reproducing the exact RLE sequence
            // the per-byte loop would emit, but as bulk memcpys.
            let mut produced = 0usize;
            while produced < n {
                let chunk = (self.out.len() - src_start).min(n - produced);
                self.out.extend_from_within(src_start..src_start + chunk);
                produced += chunk;
            }
            // n >= 3 here (distance >= 2 and distance < n), so end-2 is valid.
            let end = self.out.len();
            self.p2 = self.out[end - 2];
            self.p1 = self.out[end - 1];
            self.total_out += n as u64;
        }
        Ok(())
    }

    /// Read NBLTYPES* per §9.2 (the 1..=256 prefix-encoded counter).
    fn read_nbltypes(src: &mut BitSource<'_>) -> Result<u32, Error> {
        // 1 bit: 0 => value 1
        let first = src.read_bit()?;
        if first == 0 {
            return Ok(1);
        }
        // Next 3 bits select the range; 0..=7 → bases 1, 2, 3..=4, 5..=8, ...
        // We re-implement the standard variable-length encoder used here:
        //   read 3 bits N (the "log2-1" effectively)
        //   if N == 0 → value = 2
        //   else      → value = (1 << N) + 1 + read_bits(N)
        let n = src.read_bits(3)?;
        if n == 0 {
            return Ok(2);
        }
        let extra = src.read_bits(n)?;
        Ok((1u32 << n) + 1 + extra)
    }

    /// Read a Brotli prefix code (simple or complex) over `alphabet_size`
    /// symbols. Returns the constructed HuffmanDecoder.
    fn read_prefix_code(
        src: &mut BitSource<'_>,
        alphabet_size: u32,
    ) -> Result<HuffmanDecoder, Error> {
        #[cfg(test)]
        {
            src.prefix_codes += 1;
        }
        let kind = src.read_bits(2)?;
        if kind == 1 {
            // Simple prefix code.
            return Self::read_simple_prefix_code(src, alphabet_size);
        }
        // Complex prefix code. `kind` here is the HSKIP (0, 2, or 3).
        let hskip = kind;
        Self::read_complex_prefix_code(src, alphabet_size, hskip)
    }

    fn read_simple_prefix_code(
        src: &mut BitSource<'_>,
        alphabet_size: u32,
    ) -> Result<HuffmanDecoder, Error> {
        let nsym = src.read_bits(2)? + 1; // 1..=4
        let alpha_bits = alphabet_bits(alphabet_size);
        let mut syms = [0u32; 4];
        for i in 0..nsym {
            let s = src.read_bits(alpha_bits)?;
            if s >= alphabet_size {
                return Err(Error::Corrupt);
            }
            for j in 0..i {
                if syms[j as usize] == s {
                    return Err(Error::Corrupt);
                }
            }
            syms[i as usize] = s;
        }
        match nsym {
            1 => Ok(HuffmanDecoder::single(syms[0])),
            2 => {
                // Both length 1, sorted ascending.
                let mut a = syms[0];
                let mut b = syms[1];
                if a > b {
                    core::mem::swap(&mut a, &mut b);
                }
                HuffmanDecoder::from_lengths_sparse(&[(a, 1), (b, 1)])
            }
            3 => {
                // Lengths 1, 2, 2 in the order of listed symbols. The
                // length-2 symbols are sorted by symbol value.
                let l1 = syms[0];
                let mut s2 = syms[1];
                let mut s3 = syms[2];
                if s2 > s3 {
                    core::mem::swap(&mut s2, &mut s3);
                }
                HuffmanDecoder::from_lengths_sparse(&[(l1, 1), (s2, 2), (s3, 2)])
            }
            4 => {
                let tree_select = src.read_bit()?;
                if tree_select == 0 {
                    // Lengths 2,2,2,2 sorted by symbol value
                    let mut all = [syms[0], syms[1], syms[2], syms[3]];
                    all.sort();
                    HuffmanDecoder::from_lengths_sparse(&[
                        (all[0], 2),
                        (all[1], 2),
                        (all[2], 2),
                        (all[3], 2),
                    ])
                } else {
                    // Lengths 1, 2, 3, 3 in symbol order. The two
                    // length-3 symbols are sorted by symbol value.
                    // Per spec, symbols are listed in this order:
                    // syms[0] length 1, syms[1] length 2, syms[2..4]
                    // length 3 (sorted).
                    let mut c = syms[2];
                    let mut d = syms[3];
                    if c > d {
                        core::mem::swap(&mut c, &mut d);
                    }
                    HuffmanDecoder::from_lengths_sparse(&[
                        (syms[0], 1),
                        (syms[1], 2),
                        (c, 3),
                        (d, 3),
                    ])
                }
            }
            _ => unreachable!(),
        }
    }

    fn read_complex_prefix_code(
        src: &mut BitSource<'_>,
        alphabet_size: u32,
        hskip: u32,
    ) -> Result<HuffmanDecoder, Error> {
        // 1. Read code-length lengths in the canonical order (skipping
        //    `hskip` initial slots which default to 0).
        //
        // The cl-cl code is a fixed 6-symbol Huffman with these
        // canonical code lengths:
        //   sym 0: 2, sym 1: 4, sym 2: 3, sym 3: 2, sym 4: 2, sym 5: 4
        // Codes follow §3.2 canonical assignment; we just build a tiny
        // canonical decoder.
        let cl_cl_lengths: [(u32, u8); 6] = [(0, 2), (1, 4), (2, 3), (3, 2), (4, 2), (5, 4)];
        let cl_decoder = HuffmanDecoder::from_lengths_sparse(&cl_cl_lengths)?;
        let mut cl_lengths = [0u8; 18];
        let mut space: i32 = 32;
        let mut num_codes = 0u32;
        let mut idx = hskip as usize;
        while idx < 18 {
            let sym_pos = CODE_LENGTH_ORDER[idx];
            let v = cl_decoder.decode(src)?;
            if v > 5 {
                return Err(Error::InvalidHuffmanTree);
            }
            cl_lengths[sym_pos] = v as u8;
            if v != 0 {
                num_codes += 1;
                space -= 32 >> v;
                if space <= 0 {
                    break;
                }
            }
            idx += 1;
        }
        // RFC 7932 §3.5: the code lengths must fill the code space exactly,
        // unless only one is non-zero — that symbol then has a zero-length
        // code (the reference decoder's `num_codes == 1 || space == 0`).
        if num_codes != 1 && space != 0 {
            return Err(Error::InvalidHuffmanTree);
        }
        // 2. Build the cl-symbol decoder.
        let mut cl_sym_pairs: Vec<(u32, u8)> = Vec::new();
        for (i, &l) in cl_lengths.iter().enumerate() {
            if l > 0 {
                cl_sym_pairs.push((i as u32, l));
            }
        }
        if cl_sym_pairs.is_empty() {
            return Err(Error::InvalidHuffmanTree);
        }
        let cl_sym_decoder = if cl_sym_pairs.len() == 1 {
            // Tree with one symbol whose code is empty (zero-length).
            HuffmanDecoder::single(cl_sym_pairs[0].0)
        } else {
            // The 18-symbol cl-cl alphabet itself must form a complete tree.
            HuffmanDecoder::from_lengths_sparse(&cl_sym_pairs)?
        };

        // 3. Decode the main code-length sequence, expanding 16/17 repeats.
        let mut sym_lengths: Vec<u8> = vec![0u8; alphabet_size as usize];
        let mut prev_nonzero: u8 = 8;
        let mut filled: u32 = 0;
        let mut space: i64 = 1 << 15;
        let mut prev_code: u32 = u32::MAX; // sentinel
        let mut prev_repeat_count: u32 = 0;
        while filled < alphabet_size && space > 0 {
            let code = cl_sym_decoder.decode(src)?;
            match code {
                0..=15 => {
                    sym_lengths[filled as usize] = code as u8;
                    if code != 0 {
                        prev_nonzero = code as u8;
                        space -= 1i64 << (15 - code);
                    }
                    filled += 1;
                    prev_code = code;
                    prev_repeat_count = 0;
                }
                16 => {
                    let extra = src.read_bits(2)?;
                    let new_count = if prev_code == 16 {
                        4 * (prev_repeat_count - 2) + (3 + extra)
                    } else {
                        3 + extra
                    };
                    let to_add = if prev_code == 16 {
                        new_count - prev_repeat_count
                    } else {
                        new_count
                    };
                    if filled + to_add > alphabet_size {
                        return Err(Error::Corrupt);
                    }
                    for _ in 0..to_add {
                        sym_lengths[filled as usize] = prev_nonzero;
                        filled += 1;
                        space -= 1i64 << (15 - prev_nonzero as u32);
                    }
                    prev_code = 16;
                    prev_repeat_count = new_count;
                }
                17 => {
                    let extra = src.read_bits(3)?;
                    let new_count = if prev_code == 17 {
                        8 * (prev_repeat_count - 2) + (3 + extra)
                    } else {
                        3 + extra
                    };
                    let to_add = if prev_code == 17 {
                        new_count - prev_repeat_count
                    } else {
                        new_count
                    };
                    if filled + to_add > alphabet_size {
                        return Err(Error::Corrupt);
                    }
                    for _ in 0..to_add {
                        sym_lengths[filled as usize] = 0;
                        filled += 1;
                    }
                    prev_code = 17;
                    prev_repeat_count = new_count;
                }
                _ => return Err(Error::Corrupt),
            }
        }
        if space < 0 {
            return Err(Error::Corrupt);
        }
        if filled < alphabet_size {
            // Trailing zeros are implicit.
            for slot in sym_lengths
                .iter_mut()
                .take(alphabet_size as usize)
                .skip(filled as usize)
            {
                *slot = 0;
            }
        }
        HuffmanDecoder::from_lengths_allow_single(&sym_lengths[..alphabet_size as usize])
    }

    /// Read a "block count" first-value pair: a 26-symbol Huffman tree
    /// (BLOCK_LEN), decoded then offset by extra bits.
    fn read_block_count(src: &mut BitSource<'_>, tree: &HuffmanDecoder) -> Result<u32, Error> {
        let sym = tree.decode(src)?;
        if sym >= NUM_BLOCK_LEN_SYMBOLS {
            return Err(Error::Corrupt);
        }
        let extra = src.read_bits(BLOCK_LEN_EXTRA[sym as usize])?;
        Ok(BLOCK_LEN_BASE[sym as usize] + extra)
    }

    /// Run the command loop of a compressed meta-block until `mlen` bytes
    /// have been emitted.
    ///
    /// Resumable: the loop advances in units (an insert-and-copy symbol
    /// with its extra bits, one literal, one distance with the copy it
    /// drives), and a unit that runs out of input is undone — its block
    /// cursor and bit position restored — before `UnexpectedEnd` is
    /// returned, so `mb` and `src.position()` describe the next unit to
    /// decode. Output from finished units stays in `self.out`. A meta-block
    /// arriving in pieces is thus decoded once, not again from its start
    /// on every call (quadratic, and unbounded: zero-length dictionary
    /// references let one meta-block take any number of bytes).
    fn run_meta_block(&mut self, src: &mut BitSource<'_>, mb: &mut MetaBlock) -> Result<(), Error> {
        let postfix_mask: u32 = (1u32 << mb.npostfix) - 1;

        loop {
            if !mb.in_command {
                if mb.emitted >= mb.mlen {
                    return Ok(());
                }
                // Decode the IC command symbol, switching block type first
                // if needed.
                let pos = src.position();
                let saved = mb.cur_i;
                if let Err(e) = Self::read_command(src, mb) {
                    mb.cur_i = saved;
                    src.set_position(pos);
                    return Err(e);
                }
            }

            // Emit the command's `insert_len` literals. The loop state
            // lives in locals (kept in registers across `emit_literal`);
            // if input runs out mid-literal, the literals done so far are
            // stored back and the one in progress is undone.
            let mlen = mb.mlen;
            let mut emitted = mb.emitted;
            let mut left = mb.insert_left;
            let mut cur = mb.cur_l;
            macro_rules! out_of_input {
                ($saved:expr, $pos:expr, $e:expr) => {{
                    mb.emitted = emitted;
                    mb.insert_left = left;
                    mb.cur_l = $saved;
                    src.set_position($pos);
                    return Err($e);
                }};
            }
            if mb.single_literal_tree {
                // Single literal Huffman tree: the context map is all
                // zeroes, so the per-byte context computation and the
                // `cmapl` lookup are dead work — the tree index is always
                // 0. (Block-type switches still drive the literal block
                // counter, but they never change which tree we use here.)
                let tree = &mb.htree_l[0];
                while left > 0 {
                    if emitted >= mlen {
                        return Err(Error::Corrupt);
                    }
                    let pos = src.position();
                    let saved = cur;
                    let sym = match cur.step(&mb.group_l, src).and_then(|()| tree.decode(src)) {
                        Ok(s) => s,
                        Err(e) => out_of_input!(saved, pos, e),
                    };
                    if sym > 255 {
                        return Err(Error::Corrupt);
                    }
                    self.emit_literal(sym as u8);
                    emitted += 1;
                    left -= 1;
                }
            } else {
                while left > 0 {
                    if emitted >= mlen {
                        return Err(Error::Corrupt);
                    }
                    let pos = src.position();
                    let saved = cur;
                    if let Err(e) = cur.step(&mb.group_l, src) {
                        out_of_input!(saved, pos, e);
                    }
                    let cid =
                        context::literal_context(mb.cmodes[cur.ty as usize], self.p1, self.p2);
                    let tree_idx = mb.cmapl[(64 * cur.ty + cid as u32) as usize] as usize;
                    let sym = match mb.htree_l[tree_idx].decode(src) {
                        Ok(s) => s,
                        Err(e) => out_of_input!(saved, pos, e),
                    };
                    if sym > 255 {
                        return Err(Error::Corrupt);
                    }
                    self.emit_literal(sym as u8);
                    emitted += 1;
                    left -= 1;
                }
            }
            mb.emitted = emitted;
            mb.insert_left = 0;
            mb.cur_l = cur;

            if mb.emitted >= mb.mlen {
                // Last command is allowed to have copy_len that would
                // exceed mlen if insert filled it; in that case no copy
                // is emitted.
                mb.in_command = false;
                return Ok(());
            }

            // Decode distance. For short codes the ring may be
            // updated immediately (per §4 those codes are "use a
            // previous distance"). For non-short codes we delay the
            // ring push until we know whether this resolves to a
            // back-reference (push) or a static-dictionary reference
            // (no push).
            let copy_len = mb.copy_len;
            let (distance, is_short_or_direct) = if mb.use_last_dist {
                (self.last_dist() as u32, true)
            } else {
                let pos = src.position();
                let saved = mb.cur_d;
                match self.read_distance(src, mb, postfix_mask) {
                    Ok(d) => d,
                    Err(e) => {
                        mb.cur_d = saved;
                        src.set_position(pos);
                        return Err(e);
                    }
                }
            };
            mb.in_command = false;

            // Compute max-distance: min(window_size - 16, total_out so far).
            // `total_out` counts the whole stream and passes 4 GiB, so the
            // comparison is done at 64 bits; the result is at most
            // `window_size - 16` and fits back in a u32.
            let max_dist = (self.window_size.saturating_sub(16) as u64).min(self.total_out) as u32;
            if distance <= max_dist {
                // Normal back-reference. Non-short distances are
                // pushed to the ring here. Reject a copy running past the
                // meta-block before producing it (it can be ~16 MiB).
                if copy_len > mb.mlen - mb.emitted {
                    return Err(Error::Corrupt);
                }
                if !is_short_or_direct {
                    self.push_dist(distance as i32);
                }
                self.emit_copy(distance, copy_len)?;
                mb.emitted += copy_len;
            } else {
                // Static dictionary reference (§8). Distances that
                // resolve to dictionary entries are NOT pushed onto the
                // ring buffer.
                let n = self.emit_dictionary(distance, copy_len, max_dist)?;
                mb.emitted += n;
                if mb.emitted > mb.mlen {
                    return Err(Error::Corrupt);
                }
            }
        }
    }

    /// Read one insert-and-copy symbol and its extra bits into `mb`.
    fn read_command(src: &mut BitSource<'_>, mb: &mut MetaBlock) -> Result<(), Error> {
        mb.cur_i.step(&mb.group_i, src)?;
        let cmd_sym = mb.htree_i[mb.cur_i.ty as usize].decode(src)?;
        if cmd_sym >= NUM_COMMAND_SYMBOLS {
            return Err(Error::Corrupt);
        }
        let (ins_code, copy_code, use_last_dist) = decode_ic_command(cmd_sym);

        let ins_extra = src.read_bits(INS_EXTRA[ins_code as usize])?;
        let copy_extra = src.read_bits(COPY_EXTRA[copy_code as usize])?;
        mb.insert_left = INS_BASE[ins_code as usize] + ins_extra;
        mb.copy_len = COPY_BASE[copy_code as usize] + copy_extra;
        mb.use_last_dist = use_last_dist;
        mb.in_command = true;
        Ok(())
    }

    /// Read a distance code and its extra bits. Returns the distance and
    /// whether it came from a short or direct code. Every bit is read
    /// before a short code updates the ring, so running out of input
    /// leaves the ring untouched.
    fn read_distance(
        &mut self,
        src: &mut BitSource<'_>,
        mb: &mut MetaBlock,
        postfix_mask: u32,
    ) -> Result<(u32, bool), Error> {
        mb.cur_d.step(&mb.group_d, src)?;
        let cid = context::distance_context(mb.copy_len) as u32;
        let tree_idx = mb.cmapd[(4 * mb.cur_d.ty + cid) as usize] as usize;
        let dcode = mb.htree_d[tree_idx].decode(src)?;
        if dcode >= mb.num_dist_codes {
            return Err(Error::Corrupt);
        }
        let ndirect = mb.ndirect;
        let npostfix = mb.npostfix;
        if dcode < 16 {
            // Short codes update the ring immediately per spec.
            Ok((decode_short_distance(self, dcode)?, true))
        } else if dcode < 16 + ndirect {
            // Direct distance.
            Ok((dcode - 15, false))
        } else {
            let v = dcode - ndirect - 16;
            let ndistbits = 1 + (v >> (npostfix + 1));
            let dextra = src.read_bits(ndistbits)?;
            let hcode = v >> npostfix;
            let lcode = v & postfix_mask;
            let offset = ((2 + (hcode & 1)) << ndistbits) - 4;
            let dist = ((offset + dextra) << npostfix) + lcode + ndirect + 1;
            Ok((dist, false))
        }
    }

    /// Resolve a distance code that overshoots the back-reference window
    /// as a static dictionary reference, per §8. Returns the number of
    /// bytes emitted (which is `prefix.len() + body.len() + suffix.len()`,
    /// where body may be the word truncated by omit-first/last).
    fn emit_dictionary(
        &mut self,
        distance: u32,
        copy_len: u32,
        max_dist: u32,
    ) -> Result<u32, Error> {
        // copy_len must be in 4..=24 to index a non-empty length class.
        let len = copy_len as usize;
        if !(dictionary::MIN_DICTIONARY_WORD_LENGTH..=dictionary::MAX_DICTIONARY_WORD_LENGTH)
            .contains(&len)
        {
            return Err(Error::InvalidDistance);
        }
        let nwords_bits = dictionary::SIZE_BITS_BY_LENGTH[len];
        if nwords_bits == 0 {
            return Err(Error::InvalidDistance);
        }
        let nwords: u32 = 1 << nwords_bits;
        let off = distance
            .checked_sub(max_dist)
            .ok_or(Error::InvalidDistance)?;
        let off = off.checked_sub(1).ok_or(Error::InvalidDistance)?;
        let word_id = off & (nwords - 1);
        let transform_id = off >> nwords_bits;
        if transform_id >= 121 {
            return Err(Error::InvalidDistance);
        }
        let word = dictionary::word(len, word_id).ok_or(Error::InvalidDistance)?;
        let mut scratch: Vec<u8> = Vec::with_capacity(64);
        let n = transforms::apply_transform(&mut scratch, word, transform_id as usize);
        for b in scratch {
            self.emit_literal(b);
        }
        Ok(n as u32)
    }
}

/// Minimum number of bits to encode `alphabet_size` symbol values.
fn alphabet_bits(alphabet_size: u32) -> u32 {
    debug_assert!(alphabet_size >= 1);
    // ceil(log2(alphabet_size)). For size 1 use 1 bit per spec? The
    // simple-prefix-NSYM=1 case still reads one symbol; that symbol
    // must fit in ceil(log2(alphabet_size)) bits, which is 0 for
    // alphabet_size=1. RFC actually says: "the value is in the range
    // [0, alphabet_size-1] and is encoded with ceil(log2(alphabet_size))
    // bits." That gives 0 bits for size 1, which means simple-NSYM=1
    // with a single-element alphabet reads no symbol bits. We retain
    // the same behavior.
    if alphabet_size <= 1 {
        return 0;
    }
    let mut n = 1u32;
    while (1u32 << n) < alphabet_size {
        n += 1;
    }
    n
}

/// Decode a 0..=15 short distance code into an actual back-distance.
/// Updates the ring buffer per spec.
fn decode_short_distance(dec: &mut Decoder, code: u32) -> Result<u32, Error> {
    // Per §4:
    //   code 0..3  → use nth_last_dist(1..=4) as-is, but only code 0
    //                is "do not push to ring"; codes 1..=15 push.
    //   code 4..15 → modified previous distance.
    let last = dec.nth_last_dist(1);
    let last2 = dec.nth_last_dist(2);
    let dist: i32 = match code {
        0 => last,
        1 => dec.nth_last_dist(2),
        2 => dec.nth_last_dist(3),
        3 => dec.nth_last_dist(4),
        4 => last - 1,
        5 => last + 1,
        6 => last - 2,
        7 => last + 2,
        8 => last - 3,
        9 => last + 3,
        10 => last2 - 1,
        11 => last2 + 1,
        12 => last2 - 2,
        13 => last2 + 2,
        14 => last2 - 3,
        15 => last2 + 3,
        _ => unreachable!(),
    };
    if dist <= 0 {
        return Err(Error::InvalidDistance);
    }
    if code != 0 {
        dec.push_dist(dist);
    }
    Ok(dist as u32)
}

/// Decode a 0..=703 insert-and-copy command symbol into
/// `(insert_len_code, copy_len_code, use_last_dist)`.
///
/// Cell layout from §5:
///
/// ```text
///           Copy code:    0..7      8..15     16..23
///                       +---------+---------+---------+
///  Ins 0..7 (dist=0)    |  0..63  |  64..127|   ---   |
///  Ins 0..7             | 128..191| 192..255| 384..447|
///  Ins 8..15            | 256..319| 320..383| 512..575|
///  Ins 16..23           | 448..511| 576..639| 640..703|
/// ```
fn decode_ic_command(cmd: u32) -> (u32, u32, bool) {
    // The full table:
    //   cmd in 0..64  : ins 0..7,  copy 0..7,  use_last=true
    //   cmd in 64..128: ins 0..7,  copy 8..15, use_last=true
    //   cmd in 128..192: ins 0..7,  copy 0..7
    //   cmd in 192..256: ins 0..7,  copy 8..15
    //   cmd in 256..320: ins 8..15, copy 0..7
    //   cmd in 320..384: ins 8..15, copy 8..15
    //   cmd in 384..448: ins 0..7,  copy 16..23
    //   cmd in 448..512: ins 16..23, copy 0..7
    //   cmd in 512..576: ins 8..15, copy 16..23
    //   cmd in 576..640: ins 16..23, copy 8..15
    //   cmd in 640..704: ins 16..23, copy 16..23
    let (ins_base, copy_base, use_last) = match cmd / 64 {
        0 => (0u32, 0u32, true),
        1 => (0, 8, true),
        2 => (0, 0, false),
        3 => (0, 8, false),
        4 => (8, 0, false),
        5 => (8, 8, false),
        6 => (0, 16, false),
        7 => (16, 0, false),
        8 => (8, 16, false),
        9 => (16, 8, false),
        10 => (16, 16, false),
        _ => unreachable!(),
    };
    let cell_local = cmd & 0x3F;
    let copy_code = copy_base + (cell_local & 7);
    let ins_code = ins_base + (cell_local >> 3);
    (ins_code, copy_code, use_last)
}

/// Run `f`, a read that must happen whole or not at all; if it fails
/// (input ran out part-way), put `src` back where it was.
fn all_or_nothing<T>(
    src: &mut BitSource<'_>,
    f: impl FnOnce(&mut BitSource<'_>) -> Result<T, Error>,
) -> Result<T, Error> {
    let pos = src.position();
    let r = f(src);
    if r.is_err() {
        src.set_position(pos);
    }
    r
}

/// A context map being read: its prefix code and the entries decoded so
/// far. The body can be long (up to 16384 entries), so it resumes entry
/// by entry rather than from its start.
#[derive(Debug)]
struct ContextMapReader {
    size: u32,
    rlemax: u32,
    tree: HuffmanDecoder,
    map: Vec<u8>,
}

impl ContextMapReader {
    /// Read the head of a context map of `size` entries over `ntrees`
    /// trees: RLEMAX and the prefix code. Not resumable; the caller
    /// rewinds `src` if it fails.
    fn start(src: &mut BitSource<'_>, size: u32, ntrees: u32) -> Result<Self, Error> {
        // RLEMAX: 1 bit; if 1, 4 more bits give RLEMAX in 1..=16.
        let has_rle = src.read_bit()?;
        let rlemax = if has_rle == 1 {
            src.read_bits(4)? + 1
        } else {
            0
        };
        let tree = Decoder::read_prefix_code(src, ntrees + rlemax)?;
        Ok(Self {
            size,
            rlemax,
            tree,
            map: Vec::with_capacity(size as usize),
        })
    }

    /// Read entries until the map is full. If input runs out, `src` is
    /// left at the first symbol not read and `map` holds the ones before.
    fn fill(&mut self, src: &mut BitSource<'_>) -> Result<(), Error> {
        while (self.map.len() as u32) < self.size {
            // One symbol with its extra bits: a value, or a run of zeros.
            let pos = src.position();
            let rlemax = self.rlemax;
            let unit = self.tree.decode(src).and_then(|sym| {
                if sym == 0 {
                    Ok((0u8, 1u32))
                } else if sym <= rlemax {
                    let extra = src.read_bits(sym)?;
                    Ok((0, (1u32 << sym) + extra))
                } else {
                    Ok(((sym - rlemax) as u8, 1))
                }
            });
            let (value, run) = match unit {
                Ok(u) => u,
                Err(e) => {
                    src.set_position(pos);
                    return Err(e);
                }
            };
            if run > self.size - self.map.len() as u32 {
                return Err(Error::Corrupt);
            }
            let filled = self.map.len() + run as usize;
            self.map.resize(filled, value);
        }
        Ok(())
    }
}

/// Read a context map of `size` entries with `ntrees` distinct trees,
/// going on from `reader` if an earlier call started it. If input runs
/// out, `reader` and `src` are left ready for the next call.
fn read_context_map(
    src: &mut BitSource<'_>,
    reader: &mut Option<ContextMapReader>,
    size: u32,
    ntrees: u32,
) -> Result<Vec<u8>, Error> {
    let r = match reader {
        Some(r) => r,
        None => {
            let r = all_or_nothing(src, |src| ContextMapReader::start(src, size, ntrees))?;
            reader.insert(r)
        }
    };
    r.fill(src)?;
    // Inverse MTF if requested.
    let imtf = src.read_bit()?;
    let mut map = core::mem::take(&mut r.map);
    *reader = None;
    if imtf == 1 {
        inverse_mtf(&mut map);
    }
    Ok(map)
}

fn inverse_mtf(v: &mut [u8]) {
    let mut mtf = [0u8; 256];
    for (i, slot) in mtf.iter_mut().enumerate() {
        *slot = i as u8;
    }
    for slot in v.iter_mut() {
        let index = *slot as usize;
        let value = mtf[index];
        *slot = value;
        for i in (1..=index).rev() {
            mtf[i] = mtf[i - 1];
        }
        mtf[0] = value;
    }
}

/// Per-category state read from the meta-block header (literals,
/// insert-copy, distance). When NBLTYPES = 1, the type/count trees are
/// absent and only `first_count` matters (and equals `1<<24` to
/// effectively disable block-switch).
#[derive(Debug)]
struct BlockGroup {
    nbltypes: u32,
    type_tree: Option<HuffmanDecoder>,
    count_tree: Option<HuffmanDecoder>,
    first_count: u32,
}

impl BlockGroup {
    /// The group of a category with one block type (NBLTYPES = 1).
    fn single() -> Self {
        Self {
            nbltypes: 1,
            type_tree: None,
            count_tree: None,
            // Effectively infinite block (will never reach zero).
            first_count: 1u32 << 24,
        }
    }
}

fn read_block_group(src: &mut BitSource<'_>) -> Result<BlockGroup, Error> {
    let nbltypes = Decoder::read_nbltypes(src)?;
    if nbltypes >= 2 {
        let alphabet_type = nbltypes + 2;
        let type_tree = Decoder::read_prefix_code(src, alphabet_type)?;
        let count_tree = Decoder::read_prefix_code(src, NUM_BLOCK_LEN_SYMBOLS)?;
        let first_count = Decoder::read_block_count(src, &count_tree)?;
        Ok(BlockGroup {
            nbltypes,
            type_tree: Some(type_tree),
            count_tree: Some(count_tree),
            first_count,
        })
    } else {
        Ok(BlockGroup::single())
    }
}

/// Where a category (literal, insert-copy, distance) stands in its run
/// of blocks: the current block type, the one before it, and how many
/// symbols are left in the current block.
#[derive(Debug, Clone, Copy)]
struct BlockCursor {
    len: u32,
    ty: u32,
    prev: u32,
}

impl BlockCursor {
    fn new(group: &BlockGroup) -> Self {
        // "Previous block type" starts at 1, used for block-type code
        // value 0 (use prev) and value 1 (use prev+1 mod NBLTYPES).
        Self {
            len: group.first_count,
            ty: 0,
            prev: 1,
        }
    }

    /// Count one symbol of this category, first switching block type when
    /// the current block is used up.
    #[inline]
    fn step(&mut self, group: &BlockGroup, src: &mut BitSource<'_>) -> Result<(), Error> {
        if self.len == 0 {
            // When NBLTYPES == 1 the type/count trees are absent and
            // there is only one block type, so there is never a switch.
            // The block-length counter decrements once per command (IC)
            // or per literal/distance, and a command can emit zero
            // output bytes (e.g. a dictionary reference whose transform
            // omits the whole word), so after `first_count` (1<<24) such
            // commands the counter can reach 0. Reload it to an
            // effectively-infinite value instead of unwrapping the
            // `None` trees (which would panic).
            match (group.type_tree.as_ref(), group.count_tree.as_ref()) {
                (Some(type_tree), Some(count_tree)) => {
                    let nbl = group.nbltypes;
                    let code = type_tree.decode(src)?;
                    let next_type = if code == 0 {
                        self.prev
                    } else if code == 1 {
                        (self.ty + 1) % nbl
                    } else {
                        code - 2
                    };
                    if next_type >= nbl {
                        return Err(Error::Corrupt);
                    }
                    self.len = Decoder::read_block_count(src, count_tree)?;
                    self.prev = self.ty;
                    self.ty = next_type;
                }
                _ => {
                    // Single block type: never switch, just keep going.
                    self.len = u32::MAX;
                }
            }
        }
        self.len -= 1;
        Ok(())
    }
}

/// Which piece of a compressed meta-block's header comes next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeaderStage {
    /// Block-type groups for literals, insert-and-copy, distances.
    Groups,
    /// NPOSTFIX and NDIRECT.
    DistParams,
    /// One context mode per literal block type.
    ContextModes,
    /// NTREESL, then the literal context map.
    TreeCountL,
    ContextMapL,
    /// NTREESD, then the distance context map.
    TreeCountD,
    ContextMapD,
    /// The literal, insert-and-copy and distance prefix codes.
    Codes,
}

/// The header of a compressed meta-block, as far as it has been read.
///
/// These tables can be large — 256 block types per category, context
/// maps of 16384 and 1024 entries, up to 768 prefix codes: kilobytes of
/// input — and may arrive over any number of calls. Reading them again
/// from the meta-block's start whenever input ran out made every call
/// cost as much as the whole header (a millisecond or more), so a peer
/// sending it a few bytes at a time could keep a decoder busy
/// indefinitely. Instead each finished piece (a block-type group, a
/// field, a context-map entry, a prefix code) is kept here and the bit
/// position moves past it; only the piece that ran out of input is read
/// again, and no piece is larger than one prefix code.
#[derive(Debug)]
struct MetaBlockHeader {
    is_last: bool,
    mlen: u32,
    stage: HeaderStage,
    /// Groups for L, I, D; the first `ngroups` have been read.
    groups: [BlockGroup; 3],
    ngroups: usize,
    npostfix: u32,
    ndirect: u32,
    num_dist_codes: u32,
    cmodes: Vec<ContextMode>,
    ntreesl: u32,
    ntreesd: u32,
    cmapl: Vec<u8>,
    cmapd: Vec<u8>,
    /// The context map being read in `ContextMapL` / `ContextMapD`.
    cmap: Option<ContextMapReader>,
    htree_l: Vec<HuffmanDecoder>,
    htree_i: Vec<HuffmanDecoder>,
    htree_d: Vec<HuffmanDecoder>,
}

impl MetaBlockHeader {
    fn new(mlen: u32, is_last: bool) -> Self {
        Self {
            is_last,
            mlen,
            stage: HeaderStage::Groups,
            groups: [
                BlockGroup::single(),
                BlockGroup::single(),
                BlockGroup::single(),
            ],
            ngroups: 0,
            npostfix: 0,
            ndirect: 0,
            num_dist_codes: 0,
            cmodes: Vec::new(),
            ntreesl: 0,
            ntreesd: 0,
            cmapl: Vec::new(),
            cmapd: Vec::new(),
            cmap: None,
            htree_l: Vec::new(),
            htree_i: Vec::new(),
            htree_d: Vec::new(),
        }
    }

    /// Read the tables (block-type groups, distance parameters, context
    /// modes and maps, prefix codes), going on from where an earlier
    /// call ran out of input. On `UnexpectedEnd`, `self` holds every
    /// piece finished so far and `src` is at the start of the one that
    /// was cut short; on `Ok`, `src` is at the first command.
    fn read(&mut self, src: &mut BitSource<'_>) -> Result<(), Error> {
        loop {
            match self.stage {
                HeaderStage::Groups => {
                    while self.ngroups < 3 {
                        self.groups[self.ngroups] = all_or_nothing(src, read_block_group)?;
                        self.ngroups += 1;
                    }
                    self.stage = HeaderStage::DistParams;
                }
                HeaderStage::DistParams => {
                    // NPOSTFIX (2 bits), then NDIRECT >> NPOSTFIX (4 bits).
                    let bits = src.read_bits(6)?;
                    self.npostfix = bits & 3;
                    self.ndirect = (bits >> 2) << self.npostfix;
                    self.num_dist_codes = 16 + self.ndirect + (48u32 << self.npostfix);
                    self.stage = HeaderStage::ContextModes;
                }
                HeaderStage::ContextModes => {
                    // NBLTYPESL × 2 bits.
                    let n = self.groups[0].nbltypes as usize;
                    self.cmodes.reserve_exact(n - self.cmodes.len());
                    while self.cmodes.len() < n {
                        self.cmodes.push(ContextMode::from_bits(src.read_bits(2)?));
                    }
                    self.stage = HeaderStage::TreeCountL;
                }
                HeaderStage::TreeCountL => {
                    self.ntreesl = all_or_nothing(src, Decoder::read_nbltypes)?;
                    self.stage = HeaderStage::ContextMapL;
                }
                HeaderStage::ContextMapL => {
                    let size = 64 * self.groups[0].nbltypes;
                    self.cmapl = if self.ntreesl >= 2 {
                        read_context_map(src, &mut self.cmap, size, self.ntreesl)?
                    } else {
                        vec![0u8; size as usize]
                    };
                    self.stage = HeaderStage::TreeCountD;
                }
                HeaderStage::TreeCountD => {
                    self.ntreesd = all_or_nothing(src, Decoder::read_nbltypes)?;
                    self.stage = HeaderStage::ContextMapD;
                }
                HeaderStage::ContextMapD => {
                    let size = 4 * self.groups[2].nbltypes;
                    self.cmapd = if self.ntreesd >= 2 {
                        read_context_map(src, &mut self.cmap, size, self.ntreesd)?
                    } else {
                        vec![0u8; size as usize]
                    };
                    self.stage = HeaderStage::Codes;
                }
                HeaderStage::Codes => {
                    // Literal codes (NTREESL of them, alphabet 256),
                    // insert-and-copy codes (NBLTYPESI, alphabet 704),
                    // distance codes (NTREESD, alphabet `num_dist_codes`).
                    let num_dist_codes = self.num_dist_codes;
                    let ntreesi = self.groups[1].nbltypes;
                    for (trees, n, alphabet) in [
                        (&mut self.htree_l, self.ntreesl, NUM_LITERAL_SYMBOLS),
                        (&mut self.htree_i, ntreesi, NUM_COMMAND_SYMBOLS),
                        (&mut self.htree_d, self.ntreesd, num_dist_codes),
                    ] {
                        let n = n as usize;
                        trees.reserve_exact(n - trees.len());
                        while trees.len() < n {
                            trees.push(all_or_nothing(src, |src| {
                                Decoder::read_prefix_code(src, alphabet)
                            })?);
                        }
                    }
                    return Ok(());
                }
            }
        }
    }

    /// The decode state for the commands that follow a fully read header.
    fn into_meta_block(self) -> MetaBlock {
        let [group_l, group_i, group_d] = self.groups;
        MetaBlock {
            is_last: self.is_last,
            mlen: self.mlen,
            emitted: 0,
            cur_l: BlockCursor::new(&group_l),
            cur_i: BlockCursor::new(&group_i),
            cur_d: BlockCursor::new(&group_d),
            group_l,
            group_i,
            group_d,
            npostfix: self.npostfix,
            ndirect: self.ndirect,
            num_dist_codes: self.num_dist_codes,
            cmodes: self.cmodes,
            cmapl: self.cmapl,
            cmapd: self.cmapd,
            htree_l: self.htree_l,
            htree_i: self.htree_i,
            htree_d: self.htree_d,
            // When there is a single literal Huffman tree the context map
            // is all zeroes, so literal decoding can skip the per-byte
            // context lookup entirely (the tree index is constant 0).
            single_literal_tree: self.ntreesl == 1,
            in_command: false,
            insert_left: 0,
            copy_len: 0,
            use_last_dist: false,
        }
    }
}

/// A compressed meta-block being decoded: its tables, and where the
/// command loop stands, kept across calls while its bytes arrive.
#[derive(Debug)]
struct MetaBlock {
    is_last: bool,
    mlen: u32,
    emitted: u32,
    group_l: BlockGroup,
    group_i: BlockGroup,
    group_d: BlockGroup,
    cur_l: BlockCursor,
    cur_i: BlockCursor,
    cur_d: BlockCursor,
    npostfix: u32,
    ndirect: u32,
    num_dist_codes: u32,
    cmodes: Vec<ContextMode>,
    cmapl: Vec<u8>,
    cmapd: Vec<u8>,
    htree_l: Vec<HuffmanDecoder>,
    htree_i: Vec<HuffmanDecoder>,
    htree_d: Vec<HuffmanDecoder>,
    single_literal_tree: bool,
    /// An insert-and-copy symbol has been read and its command is not
    /// finished: `insert_left` literals are still to come, then (unless
    /// the meta-block fills first) the copy of `copy_len` bytes.
    in_command: bool,
    insert_left: u32,
    copy_len: u32,
    use_last_dist: bool,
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
        let mut consumed = input.len();
        self.raw.extend_from_slice(input);

        let mut written = 0usize;

        loop {
            // Drain any already-queued output first.
            if self.out_pos < self.out.len() {
                let drained = self.drain_out_into(&mut output[written..]);
                written += drained;
                if written == output.len() {
                    break;
                }
            }

            // Then make whatever forward progress we can.
            match self.state {
                DecState::NeedHeader => match self.read_stream_header() {
                    Ok(true) => {
                        self.compact_raw();
                        self.state = DecState::NeedMetaBlock;
                    }
                    Ok(false) => break,
                    Err(e) => return Err(self.poison(e)),
                },
                DecState::NeedMetaBlock => match self.process_next_meta_block() {
                    Ok(true) => {
                        if self.state == DecState::Done {
                            // Final flush below.
                            continue;
                        }
                        // Loop to drain any newly-queued output.
                    }
                    Ok(false) => {
                        // A part-decoded meta-block may have queued output.
                        written += self.drain_out_into(&mut output[written..]);
                        break;
                    }
                    Err(e) => return Err(self.poison(e)),
                },
                DecState::Done => {
                    // Drain remaining queued output.
                    if self.out_pos >= self.out.len() {
                        break;
                    }
                }
            }
        }
        self.compact_out();
        if self.state == DecState::Done {
            // Bytes after the last meta-block are not part of the stream:
            // hand back the ones that came from this call so the caller
            // can see where the brotli data stops, and drop the rest.
            let end = self.bit_pos.div_ceil(8) as usize;
            if self.raw.len() > end {
                consumed -= (self.raw.len() - end).min(consumed);
                self.raw.truncate(end);
            }
        }
        Ok(RawProgress {
            consumed,
            written,
            // Report the end once every decoded byte has been handed out,
            // so `decode` answers `StreamEnd` as the contract requires
            // (it used to leave that to `finish`).
            done: self.state == DecState::Done && self.out_pos == self.out.len(),
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        let mut written = 0usize;
        // Why a finish-side loop? raw_decode returns as soon as the
        // caller's output slice fills, even if there are still meta-blocks
        // pending in `self.raw`. The caller naturally responds by calling
        // finish (input is exhausted from their POV). finish then has to
        // do both: drain queued output AND keep processing any pending
        // meta-blocks until either output fills again or the stream ends.
        // The outcome is encoded by `output_full` so we can distinguish
        // "buffer overflowed, retry" from "genuinely out of input".
        let mut output_full = false;
        loop {
            if self.out_pos < self.out.len() {
                let drained = self.drain_out_into(&mut output[written..]);
                written += drained;
                if written == output.len() {
                    output_full = true;
                    break;
                }
            }
            match self.state {
                DecState::NeedHeader => match self.read_stream_header() {
                    Ok(true) => {
                        self.compact_raw();
                        self.state = DecState::NeedMetaBlock;
                    }
                    Ok(false) => break,
                    Err(e) => return Err(self.poison(e)),
                },
                DecState::NeedMetaBlock => match self.process_next_meta_block() {
                    Ok(true) => {
                        // Newly-emitted bytes wait in self.out; loop back
                        // to drain them.
                    }
                    Ok(false) => break,
                    Err(e) => return Err(self.poison(e)),
                },
                DecState::Done => {
                    if self.out_pos >= self.out.len() {
                        break;
                    }
                }
            }
        }
        self.compact_out();
        let fully_done = self.state == DecState::Done && self.out_pos == self.out.len();
        if fully_done {
            return Ok(RawProgress {
                consumed: 0,
                written,
                done: true,
            });
        }
        // Three "not fully done" cases:
        //   1. Output filled — caller should drain and call us again.
        //   2. State is Done but some bytes still queued — same.
        //   3. Stream still expects more input but the caller said
        //      "that's all". That's the real UnexpectedEnd.
        if output_full || self.state == DecState::Done || self.out_pos < self.out.len() {
            return Ok(RawProgress {
                consumed: 0,
                written,
                done: false,
            });
        }
        Err(self.poison(Error::UnexpectedEnd))
    }

    fn raw_reset(&mut self) {
        self.raw.clear();
        self.bit_pos = 0;
        self.out.clear();
        self.out_pos = 0;
        self.state = DecState::NeedHeader;
        self.poisoned = false;
        self.window_size = 1 << 16;
        self.dist_ring = [16, 15, 11, 4];
        self.ring_idx = 0;
        self.total_out = 0;
        self.p1 = 0;
        self.p2 = 0;
        self.meta_block = None;
        self.header = None;
    }
}
