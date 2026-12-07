//! Canonical LZ4 Frame format (`.lz4`) encoder + decoder.
//!
//! Reference: <https://github.com/lz4/lz4/blob/dev/doc/lz4_Frame_format.md>.
//!
//! ## Layout
//!
//! ```text
//! Frame   := Magic ‖ FrameDescriptor ‖ Block* ‖ EndMark ‖ ContentChecksum?
//! Magic   := 0x184D2204  (u32 LE)
//! FrameDescriptor := FLG ‖ BD ‖ ContentSize? ‖ DictID? ‖ HC
//!
//! FLG: version(7-6=01) | B.Indep(5) | B.Checksum(4)
//!      | C.Size(3) | C.Checksum(2) | Reserved(1=0) | DictID(0)
//! BD : Reserved(7=0) | MaxSize(6-4: 4=64K,5=256K,6=1M,7=4M) | Reserved(3-0=0)
//! HC : high byte of xxHash32(FLG ‖ BD ‖ ContentSize? ‖ DictID?)
//!
//! Block:
//!   BlockSize:    u32 LE — bit 31 = uncompressed flag, bits 30-0 = length
//!   Data:         BlockSize bytes (raw if flag set, else LZ4-compressed)
//!   BlockChecksum: u32 LE (only if FLG.B.Checksum = 1) — xxHash32(Data)
//!
//! EndMark: BlockSize == 0
//! ContentChecksum: u32 LE (only if FLG.C.Checksum = 1) — xxHash32 of raw content
//! ```
//!
//! The encoder buffers `block_max_size` bytes of input, compresses each
//! block with the [`super::block`] match finders, and emits each block with a
//! 4-byte LZ4-frame block header. If the compressed result is larger than
//! the raw input, the block is emitted uncompressed with the high bit of
//! the size set.
//!
//! ## Linked vs independent blocks
//!
//! When `block_independence = false` (the LZ4 CLI default and ours), the
//! decoder must keep up to 64 KiB of the previously-decoded payload
//! available so the next block's back-references can address it. Our
//! encoder produces such references: it keeps the block being buffered
//! behind a sliding window of the earlier raw input in one buffer, so a
//! match in one block can reference bytes that were emitted by previous
//! blocks. The fast parse (levels below 3, the default) keeps its hash table
//! across blocks, as the reference's streaming compressor does, so the
//! history is already indexed; the HC parses are handed the trailing 64 KiB
//! as a dictionary (see [`block::encode_block_level_dict`]). The decoder
//! likewise decodes each block straight onto its history buffer. This is what gives linked mode its ratio edge over independent
//! blocks, whose match window is just the block's own ≤ 64 KiB.
//!
//! When `block_independence = true`, the window is never populated and each
//! block is compressed in isolation, decoding correctly on its own.
//!
//! ## Concatenated and skippable frames
//!
//! An `.lz4` file is any number of frames back to back (`cat a.lz4 b.lz4`),
//! and the decoder decodes them as one, like `lz4 -d`: the output continues
//! seamlessly, while each frame has its own descriptor, window, content
//! size and checksums. Skippable frames (magic `0x184D2A50..=0x184D2A5F`,
//! then a 4-byte little-endian length and that many bytes) are skipped
//! wherever a frame may start; their payload is discarded as it arrives.
//!
//! After a frame, the next byte tells: the first byte of a frame magic
//! (`0x04`, or `0x50..=0x5F` for a skippable one) starts another frame,
//! which must then be valid — a wrong magic is `BadHeader`, an input that
//! stops inside it is `UnexpectedEnd`. Any other byte ends the stream
//! (`StreamEnd`), leaving the trailing bytes unconsumed, as the gzip decoder
//! does (`lz4 -d` rejects such input instead). Since only the next byte
//! tells, `decode` cannot report `StreamEnd` right at the end of the input;
//! `finish` does.
//!
//! [`DecoderConfig::with_multi_frame(false)`](DecoderConfig::with_multi_frame)
//! stops after the first frame instead — for a container that embeds one
//! frame followed by other data: `decode` reports `StreamEnd` right after
//! the frame's last byte and consumes nothing past it.
//!
//! The legacy frame format (magic `0x184C2102`) is not supported.

use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Algorithm, RawDecoder, RawEncoder, RawProgress};

use super::block;

/// Frame magic number, little-endian: `0x184D2204`.
const MAGIC: u32 = 0x184D_2204;

/// Skippable-frame magic numbers are `0x184D2A50..=0x184D2A5F`: this value
/// once the low four bits are masked off.
const SKIPPABLE_MAGIC: u32 = 0x184D_2A50;
const SKIPPABLE_MAGIC_MASK: u32 = 0xFFFF_FFF0;

/// Whether `b` can be the first byte of a frame: of an LZ4 frame's magic or
/// of a skippable frame's (both are stored little-endian).
fn starts_frame(b: u8) -> bool {
    b == MAGIC.to_le_bytes()[0] || b & 0xF0 == 0x50
}

/// High two bits of `FLG`: version (must be `01`).
const FLG_VERSION_MASK: u8 = 0b1100_0000;
const FLG_VERSION_BITS: u8 = 0b0100_0000;
const FLG_BLOCK_INDEP: u8 = 1 << 5;
const FLG_BLOCK_CHECKSUM: u8 = 1 << 4;
const FLG_CONTENT_SIZE: u8 = 1 << 3;
const FLG_CONTENT_CHECKSUM: u8 = 1 << 2;
const FLG_RESERVED: u8 = 1 << 1;
const FLG_DICT_ID: u8 = 1 << 0;

const BD_RESERVED_HIGH: u8 = 1 << 7;
const BD_RESERVED_LOW: u8 = 0b0000_1111;
const BD_BLOCK_MAX_SHIFT: u32 = 4;

/// Sliding-window size for linked-block back-references (64 KiB).
const WINDOW_SIZE: usize = 64 * 1024;

/// How large the decoder lets its history buffer grow before trimming it
/// back to [`WINDOW_SIZE`]. Twice the window amortises the trim's memmove
/// to O(1) per decoded byte.
const WINDOW_HIGH_WATER: usize = 2 * WINDOW_SIZE;

// ─── BlockMaxSize ─────────────────────────────────────────────────────────

/// Maximum uncompressed payload size of a single LZ4 frame block.
///
/// The four legal values (64 KiB, 256 KiB, 1 MiB, 4 MiB) match the
/// canonical `lz4` CLI's `-B4..=-B7`. 64 KiB matches `lz4 -c` with no
/// explicit `-B` flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlockMaxSize {
    /// 64 KiB (BD value 4). The `lz4 -c` default.
    #[default]
    Max64KB,
    /// 256 KiB (BD value 5).
    Max256KB,
    /// 1 MiB (BD value 6).
    Max1MB,
    /// 4 MiB (BD value 7).
    Max4MB,
}

impl BlockMaxSize {
    /// On-the-wire BD value (4..=7).
    pub const fn bd_value(self) -> u8 {
        match self {
            BlockMaxSize::Max64KB => 4,
            BlockMaxSize::Max256KB => 5,
            BlockMaxSize::Max1MB => 6,
            BlockMaxSize::Max4MB => 7,
        }
    }

    /// Block size in bytes.
    pub const fn bytes(self) -> usize {
        match self {
            BlockMaxSize::Max64KB => 64 * 1024,
            BlockMaxSize::Max256KB => 256 * 1024,
            BlockMaxSize::Max1MB => 1024 * 1024,
            BlockMaxSize::Max4MB => 4 * 1024 * 1024,
        }
    }

    fn from_bd_value(v: u8) -> Result<Self, Error> {
        match v {
            4 => Ok(BlockMaxSize::Max64KB),
            5 => Ok(BlockMaxSize::Max256KB),
            6 => Ok(BlockMaxSize::Max1MB),
            7 => Ok(BlockMaxSize::Max4MB),
            _ => Err(Error::Unsupported),
        }
    }
}

// ─── Algorithm marker ─────────────────────────────────────────────────────

/// Zero-sized marker type implementing [`Algorithm`] for the canonical
/// LZ4 Frame format.
#[derive(Debug, Clone, Copy, Default)]
pub struct LZ4Frame;

/// Encoder configuration. The `Default` impl matches what `lz4 -c`
/// produces with no flags: 64 KiB linked blocks, no per-block checksum,
/// content checksum on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderConfig {
    /// Maximum size of one block's raw payload. Default: 64 KiB.
    pub block_max_size: BlockMaxSize,
    /// `true` = each block decodes independently. `false` (default)
    /// allows the decoder to back-reference into the previous block's
    /// data, slightly improving compression ratio at the cost of
    /// non-randomly-seekable output.
    pub block_independence: bool,
    /// `true` = append xxHash32 after each block's payload.
    pub block_checksum: bool,
    /// `true` (default) = append xxHash32 of the raw content at the
    /// frame end. Matches `lz4 -c`.
    pub content_checksum: bool,
    /// Block-compression level forwarded to
    /// [`block::encode_block_level`]. Low levels use the fast greedy parse;
    /// higher levels engage the HC hash-chain match finder with lazy matching
    /// for a better ratio. The emitted bitstream is a valid LZ4 block in every
    /// case. Default `0` (fast path, matching `lz4 -c`'s default speed).
    pub level: u8,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            block_max_size: BlockMaxSize::Max64KB,
            block_independence: false,
            block_checksum: false,
            content_checksum: true,
            level: 0,
        }
    }
}

/// Decoder configuration. Everything about a frame is read from the
/// stream; this only says how many frames to read.
///
/// `#[non_exhaustive]`: construct via [`DecoderConfig::default`] and the
/// `with_*` builders rather than a struct literal, so new options can be
/// added in future without breaking downstream code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecoderConfig {
    /// Decode concatenated frames (`cat a.lz4 b.lz4`) as one output, like
    /// `lz4 -d`. Default `true`.
    ///
    /// With `false` the decoder stops at the end of the first frame:
    /// `decode` returns `StreamEnd` as soon as the frame's EndMark (and
    /// its content checksum, if any) is read and leaves every byte after
    /// it unconsumed, so the caller can tell exactly where the frame
    /// ended. With `true` the end is only known once the byte after a
    /// frame turns out not to start another one (or `finish` says there is
    /// none).
    ///
    /// Skippable frames ahead of the frame are skipped either way.
    pub multi_frame: bool,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self { multi_frame: true }
    }
}

impl DecoderConfig {
    /// Set [`multi_frame`](Self::multi_frame).
    pub fn with_multi_frame(mut self, multi_frame: bool) -> Self {
        self.multi_frame = multi_frame;
        self
    }
}

impl Algorithm for LZ4Frame {
    const NAME: &'static str = "lz4-frame";
    type Encoder = Encoder;
    type Decoder = Decoder;
    type EncoderConfig = EncoderConfig;
    type DecoderConfig = DecoderConfig;

    fn encoder_with(c: EncoderConfig) -> Encoder {
        Encoder::with_config(c)
    }
    fn decoder_with(c: DecoderConfig) -> Decoder {
        Decoder::with_config(c)
    }
}

// ─── xxHash32 ─────────────────────────────────────────────────────────────

/// xxHash32 — incremental, seed-0 (the only seed LZ4 Frame uses).
///
/// Reference spec: <https://github.com/Cyan4973/xxHash/blob/dev/doc/xxhash_spec.md>.
#[derive(Clone, Copy)]
struct XxHash32 {
    total_len: u64,
    /// Mixed state — only used once `total_len >= 16`.
    v1: u32,
    v2: u32,
    v3: u32,
    v4: u32,
    /// Buffered tail bytes (length 0..16).
    buf: [u8; 16],
    buf_len: u8,
    /// Whether `v1..v4` have been initialised (i.e. we've seen >= 16 bytes).
    primed: bool,
}

const XXH_PRIME32_1: u32 = 0x9E37_79B1;
const XXH_PRIME32_2: u32 = 0x85EB_CA77;
const XXH_PRIME32_3: u32 = 0xC2B2_AE3D;
const XXH_PRIME32_4: u32 = 0x27D4_EB2F;
const XXH_PRIME32_5: u32 = 0x1656_67B1;

impl XxHash32 {
    fn new() -> Self {
        // Seed = 0 always. v1..v4 stay unused until the first 16 bytes
        // are buffered (or fed straight through).
        Self {
            total_len: 0,
            v1: 0,
            v2: 0,
            v3: 0,
            v4: 0,
            buf: [0; 16],
            buf_len: 0,
            primed: false,
        }
    }

    /// One 16-byte stripe: update the four running accumulators.
    #[inline]
    fn round(acc: u32, lane: u32) -> u32 {
        acc.wrapping_add(lane.wrapping_mul(XXH_PRIME32_2))
            .rotate_left(13)
            .wrapping_mul(XXH_PRIME32_1)
    }

    /// Initialise the accumulators before the first stripe.
    fn prime(&mut self) {
        if !self.primed {
            // Seed = 0; canonical init constants.
            self.v1 = XXH_PRIME32_1.wrapping_add(XXH_PRIME32_2);
            self.v2 = XXH_PRIME32_2;
            self.v3 = 0;
            self.v4 = 0u32.wrapping_sub(XXH_PRIME32_1);
            self.primed = true;
        }
    }

    fn process_stripe(&mut self, s: &[u8; 16]) {
        self.process_stripes(s);
    }

    /// Run every whole 16-byte stripe of `data` (its length is a multiple
    /// of 16) through the accumulators, kept in locals for the loop.
    fn process_stripes(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.prime();
        let (mut v1, mut v2, mut v3, mut v4) = (self.v1, self.v2, self.v3, self.v4);
        for s in data.as_chunks::<16>().0 {
            let lane = |i: usize| u32::from_le_bytes([s[i], s[i + 1], s[i + 2], s[i + 3]]);
            v1 = Self::round(v1, lane(0));
            v2 = Self::round(v2, lane(4));
            v3 = Self::round(v3, lane(8));
            v4 = Self::round(v4, lane(12));
        }
        (self.v1, self.v2, self.v3, self.v4) = (v1, v2, v3, v4);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        // Top up the tail buffer if it has bytes from a previous call.
        if self.buf_len > 0 {
            let need = 16 - self.buf_len as usize;
            let take = data.len().min(need);
            self.buf[self.buf_len as usize..self.buf_len as usize + take]
                .copy_from_slice(&data[..take]);
            self.buf_len += take as u8;
            data = &data[take..];
            if self.buf_len < 16 {
                return;
            }
            let stripe = self.buf;
            self.process_stripe(&stripe);
            self.buf_len = 0;
        }

        // Full 16-byte stripes.
        let whole = data.len() & !15;
        self.process_stripes(&data[..whole]);
        data = &data[whole..];

        // Tail.
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len() as u8;
        }
    }

    fn finish(self) -> u32 {
        let mut h: u32;
        if self.primed {
            h = self
                .v1
                .rotate_left(1)
                .wrapping_add(self.v2.rotate_left(7))
                .wrapping_add(self.v3.rotate_left(12))
                .wrapping_add(self.v4.rotate_left(18));
        } else {
            // Seed = 0; the spec's special case for < 16-byte inputs.
            h = XXH_PRIME32_5;
        }
        // Add total length (low 32 bits).
        h = h.wrapping_add(self.total_len as u32);

        // Consume the tail buffer 4 bytes at a time, then 1 byte at a time.
        let tail = &self.buf[..self.buf_len as usize];
        let mut i = 0;
        while i + 4 <= tail.len() {
            let lane = u32::from_le_bytes([tail[i], tail[i + 1], tail[i + 2], tail[i + 3]]);
            h = h
                .wrapping_add(lane.wrapping_mul(XXH_PRIME32_3))
                .rotate_left(17)
                .wrapping_mul(XXH_PRIME32_4);
            i += 4;
        }
        while i < tail.len() {
            h = h
                .wrapping_add((tail[i] as u32).wrapping_mul(XXH_PRIME32_5))
                .rotate_left(11)
                .wrapping_mul(XXH_PRIME32_1);
            i += 1;
        }

        // Avalanche.
        h ^= h >> 15;
        h = h.wrapping_mul(XXH_PRIME32_2);
        h ^= h >> 13;
        h = h.wrapping_mul(XXH_PRIME32_3);
        h ^= h >> 16;
        h
    }
}

/// One-shot xxHash32(data), seed = 0.
fn xxhash32(data: &[u8]) -> u32 {
    let mut h = XxHash32::new();
    h.update(data);
    h.finish()
}

// ─── Encoder ──────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq)]
enum EncPhase {
    /// Header bytes pending; nothing else has been emitted yet.
    Header,
    /// Accepting raw input into `raw`.
    Buffering,
    /// `staged` holds an encoded block (header + payload + checksum?)
    /// waiting to be drained.
    Flushing,
    /// `staged` holds the EndMark (and, if configured, content checksum).
    Terminating,
    /// All bytes emitted.
    Done,
}

/// Encoder for the canonical LZ4 Frame format.
pub struct Encoder {
    cfg: EncoderConfig,
    block_size: usize,
    /// History followed by the block being buffered: `hist[block_start..]`
    /// is the current block's raw input, `hist[..block_start]` the tail of
    /// the earlier blocks (at least the last 64 KiB of them, in linked-block
    /// mode; nothing in independent mode) that its matches may reference.
    /// Holding both in one buffer lets the match finder address them with
    /// plain offsets and lets its hash table carry over from block to block.
    hist: Vec<u8>,
    block_start: usize,
    /// Fast-parse hash table over `hist`, kept across linked blocks.
    table: block::FastTable,
    staged: Vec<u8>,
    staged_idx: usize,
    /// A block that goes out uncompressed is sent straight from the
    /// history: `staged` holds only its size word, then `hist[raw_from..
    /// raw_to]` is drained, then `tail[..tail_len]` (its checksum, if any).
    raw_from: usize,
    raw_to: usize,
    tail: [u8; 4],
    tail_len: u8,
    phase: EncPhase,
    /// xxHash32 over the entire raw content. Only used when
    /// `cfg.content_checksum`.
    content_hash: XxHash32,
}

impl Encoder {
    /// Construct with default config (matches `lz4 -c`).
    pub fn new() -> Self {
        Self::with_config(EncoderConfig::default())
    }

    /// Construct with an explicit config.
    pub fn with_config(cfg: EncoderConfig) -> Self {
        let bs = cfg.block_max_size.bytes();
        let mut enc = Self {
            cfg,
            block_size: bs,
            hist: Vec::new(),
            block_start: 0,
            table: block::FastTable::new(),
            staged: Vec::with_capacity(block::compress_bound(bs) + 16),
            staged_idx: 0,
            raw_from: 0,
            raw_to: 0,
            tail: [0; 4],
            tail_len: 0,
            phase: EncPhase::Header,
            content_hash: XxHash32::new(),
        };
        enc.build_header();
        enc
    }

    /// Bytes of the block currently being buffered.
    fn pending(&self) -> usize {
        self.hist.len() - self.block_start
    }

    /// Make room for the next block once the previous one is out: drop the
    /// history entirely in independent mode, or keep its trailing 64 KiB in
    /// linked mode. The front is only cut once the buffer would outgrow a
    /// few windows, so the memmove that slides it is amortised over several
    /// small blocks.
    fn start_next_block(&mut self) {
        if self.cfg.block_independence {
            self.hist.clear();
            self.block_start = 0;
            self.table.clear();
            return;
        }
        let len = self.hist.len();
        let cap = (4 * WINDOW_SIZE).max(WINDOW_SIZE + self.block_size);
        if len > WINDOW_SIZE && len + self.block_size > cap {
            let drop = len - WINDOW_SIZE;
            self.hist.drain(..drop);
            self.table.rebase(drop);
        }
        self.block_start = self.hist.len();
    }

    /// Stage the frame header (magic + FLG + BD + HC) in `staged`.
    fn build_header(&mut self) {
        self.staged.clear();
        self.staged.extend_from_slice(&MAGIC.to_le_bytes());

        let mut flg = FLG_VERSION_BITS;
        if self.cfg.block_independence {
            flg |= FLG_BLOCK_INDEP;
        }
        if self.cfg.block_checksum {
            flg |= FLG_BLOCK_CHECKSUM;
        }
        if self.cfg.content_checksum {
            flg |= FLG_CONTENT_CHECKSUM;
        }
        // FLG.C.Size = 0 (we don't write the content-size field — it
        // requires knowing the total length up front, which is
        // incompatible with streaming).
        // FLG.DictID = 0.
        let bd = self.cfg.block_max_size.bd_value() << BD_BLOCK_MAX_SHIFT;

        // HC = high byte of xxHash32(FLG ‖ BD).
        let descriptor = [flg, bd];
        let hc = (xxhash32(&descriptor) >> 8) as u8;

        self.staged.extend_from_slice(&descriptor);
        self.staged.push(hc);

        self.staged_idx = 0;
    }

    /// Compress the buffered block (`hist[block_start..]`) and stage it. The
    /// history moves on to the next block once the block has been drained
    /// ([`Self::drain_block`]), as an uncompressed block is sent from it.
    fn build_block(&mut self) {
        debug_assert!(self.pending() > 0);
        let raw_len = self.pending();

        // Update the running content checksum with the raw payload.
        if self.cfg.content_checksum {
            self.content_hash.update(&self.hist[self.block_start..]);
        }

        // Compress straight into `staged`, behind a placeholder size word.
        // In linked-block mode the history ahead of the block (≤ 64 KiB is
        // reachable) serves as a back-reference dictionary, so matches can
        // cross the block boundary.
        self.staged.clear();
        self.staged.extend_from_slice(&[0; 4]);
        let fits = if self.cfg.level < block::HC_LEVEL_THRESHOLD {
            block::encode_block_fast_prefix(
                &self.hist,
                self.block_start,
                &mut self.table,
                &mut self.staged,
                raw_len,
            )
        } else {
            let dict_from = self.block_start.saturating_sub(WINDOW_SIZE);
            let mut compressed = Vec::new();
            block::encode_block_level_dict(
                &self.hist[dict_from..self.block_start],
                &self.hist[self.block_start..],
                &mut compressed,
                self.cfg.level,
            );
            self.staged.extend_from_slice(&compressed);
            self.staged.len() - 4 < raw_len
        };

        // The LZ4 Frame spec: if compressed >= raw, set the high bit of the
        // size and store the raw payload — saves an unnecessary decode step
        // and ensures the block never grows the output unnecessarily. That
        // payload is drained from the history, not copied aside.
        if fits {
            let payload_len = self.staged.len() - 4;
            self.staged[..4].copy_from_slice(&(payload_len as u32).to_le_bytes());
            if self.cfg.block_checksum {
                let h = xxhash32(&self.staged[4..]);
                self.staged.extend_from_slice(&h.to_le_bytes());
            }
        } else {
            self.staged.clear();
            self.staged
                .extend_from_slice(&(raw_len as u32 | 0x8000_0000).to_le_bytes());
            self.raw_from = self.block_start;
            self.raw_to = self.hist.len();
            if self.cfg.block_checksum {
                self.tail = xxhash32(&self.hist[self.block_start..]).to_le_bytes();
                self.tail_len = 4;
            }
        }
        self.staged_idx = 0;
        self.phase = EncPhase::Flushing;
    }

    /// Drain the staged block (and its uncompressed payload and checksum,
    /// when it is sent raw). Once all of it is out, the history moves on to
    /// the next block — the decoder's window tracks decoded output whether
    /// the block went out compressed or raw — and `true` is returned.
    fn drain_block(&mut self, output: &mut [u8], written: &mut usize) -> bool {
        self.drain_staged(output, written);
        if !self.staged_done() {
            return false;
        }
        let n = (self.raw_to - self.raw_from).min(output.len() - *written);
        output[*written..*written + n]
            .copy_from_slice(&self.hist[self.raw_from..self.raw_from + n]);
        self.raw_from += n;
        *written += n;
        if self.raw_from < self.raw_to {
            return false;
        }
        if self.tail_len > 0 {
            // At most 4 bytes; staged is drained, so reuse it.
            self.staged.clear();
            self.staged
                .extend_from_slice(&self.tail[..self.tail_len as usize]);
            self.staged_idx = 0;
            self.tail_len = 0;
            self.drain_staged(output, written);
            if !self.staged_done() {
                return false;
            }
        }
        self.staged.clear();
        self.staged_idx = 0;
        self.raw_from = 0;
        self.raw_to = 0;
        self.start_next_block();
        true
    }

    /// Stage the EndMark and (optionally) content checksum.
    fn build_trailer(&mut self) {
        self.staged.clear();
        // EndMark: u32 LE 0.
        self.staged.extend_from_slice(&0u32.to_le_bytes());
        if self.cfg.content_checksum {
            // Take the hash by replacing it with a fresh one; we won't
            // need to update it again.
            let h = core::mem::replace(&mut self.content_hash, XxHash32::new()).finish();
            self.staged.extend_from_slice(&h.to_le_bytes());
        }
        self.staged_idx = 0;
        self.phase = EncPhase::Terminating;
    }

    fn drain_staged(&mut self, output: &mut [u8], written: &mut usize) {
        let avail = self.staged.len() - self.staged_idx;
        let space = output.len() - *written;
        let n = avail.min(space);
        if n > 0 {
            output[*written..*written + n]
                .copy_from_slice(&self.staged[self.staged_idx..self.staged_idx + n]);
            self.staged_idx += n;
            *written += n;
        }
    }

    fn staged_done(&self) -> bool {
        self.staged_idx == self.staged.len()
    }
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
            match self.phase {
                EncPhase::Header => {
                    self.drain_staged(output, &mut written);
                    if !self.staged_done() {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.staged.clear();
                    self.staged_idx = 0;
                    self.phase = EncPhase::Buffering;
                }
                EncPhase::Flushing => {
                    if !self.drain_block(output, &mut written) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.phase = EncPhase::Buffering;
                }
                EncPhase::Buffering => {
                    if consumed == input.len() {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let room = self.block_size - self.pending();
                    let take = (input.len() - consumed).min(room);
                    self.hist
                        .extend_from_slice(&input[consumed..consumed + take]);
                    consumed += take;
                    if self.pending() == self.block_size {
                        self.build_block();
                    }
                }
                // `Terminating` / `Done` are only reachable after `finish`.
                EncPhase::Terminating | EncPhase::Done => {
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
            match self.phase {
                EncPhase::Header => {
                    self.drain_staged(output, &mut written);
                    if !self.staged_done() {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                    self.staged.clear();
                    self.staged_idx = 0;
                    self.phase = EncPhase::Buffering;
                }
                EncPhase::Buffering => {
                    if self.pending() > 0 {
                        self.build_block();
                    } else {
                        self.build_trailer();
                    }
                }
                EncPhase::Flushing => {
                    if !self.drain_block(output, &mut written) {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                    self.phase = EncPhase::Buffering;
                }
                EncPhase::Terminating => {
                    self.drain_staged(output, &mut written);
                    if !self.staged_done() {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                    self.staged.clear();
                    self.staged_idx = 0;
                    self.phase = EncPhase::Done;
                }
                EncPhase::Done => {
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
        self.hist.clear();
        self.block_start = 0;
        self.table.clear();
        self.staged.clear();
        self.staged_idx = 0;
        self.raw_from = 0;
        self.raw_to = 0;
        self.tail_len = 0;
        self.content_hash = XxHash32::new();
        self.phase = EncPhase::Header;
        self.build_header();
    }
}

// ─── Decoder ──────────────────────────────────────────────────────────────

/// Cap on the raw payload size we accept from any block, regardless of
/// the BD value (which we validate against this too). 4 MiB is the
/// largest legal `BlockMaxSize`.
const MAX_BLOCK_BYTES: usize = 4 * 1024 * 1024;

/// Upper bound on a compressed block's wire length, including the small
/// overhead the LZ4 block format can add (`compress_bound`-style). We
/// reject declared sizes above this before allocating.
fn max_compressed_block(raw_max: usize) -> usize {
    // `compress_bound` covers worst-case literal expansion; the frame
    // format also allows uncompressed blocks with the raw payload, so
    // the on-the-wire length is at most max(compressed_bound, raw_max).
    block::compress_bound(raw_max).max(raw_max)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DecPhase {
    /// Reading the 4-byte magic.
    Magic,
    /// Reading the 4-byte length of a skippable frame.
    SkippableSize,
    /// Discarding the `skip_remaining` payload bytes of a skippable frame.
    SkippableData,
    /// Reading FLG + BD.
    FlgBd,
    /// Reading optional ContentSize (8 bytes) and DictID (4 bytes), in
    /// that order. `desc_remaining` is how many bytes of those optional
    /// fields are still missing.
    DescriptorTail,
    /// Reading the 1-byte HC checksum.
    Hc,
    /// Reading the 4-byte block size word.
    BlockSize,
    /// Reading `expected_len` bytes of block data.
    BlockData,
    /// Reading the 4-byte block xxHash32 trailer (if FLG.B.Checksum=1).
    BlockChecksum,
    /// Decoding (or copying) the buffered block into `decoded`.
    Decode,
    /// Draining `decoded` to the caller's output.
    Draining,
    /// Reading the 4-byte content xxHash32 (if FLG.C.Checksum=1).
    ContentChecksum,
    /// A frame (or a skippable frame) has ended and another may follow.
    /// The next input byte decides: the first byte of a frame magic
    /// restarts at `Magic`, anything else settles into `Done`. With no
    /// input available we stay here so `raw_finish` can declare success.
    /// Only reached with [`DecoderConfig::multi_frame`].
    BetweenFrames,
    /// Stream fully decoded; subsequent input is left unconsumed.
    Done,
}

/// Decoder for the canonical LZ4 Frame format.
pub struct Decoder {
    phase: DecPhase,
    /// Generic small accumulator for the header fields (magic, FLG+BD,
    /// HC, block size, block checksum, content checksum). `accum_need`
    /// is the next field's target length.
    accum: [u8; 12],
    accum_len: u8,
    accum_need: u8,
    /// Parsed flag bits.
    flg: u8,
    bd: u8,
    /// Byte count of the optional descriptor fields (ContentSize, DictID).
    desc_remaining: u8,
    /// Bytes of FLG+BD+ContentSize+DictID, used to recompute HC. Capped
    /// at 14 bytes (2 + 8 + 4).
    descriptor: Vec<u8>,
    block_max: BlockMaxSize,
    block_independent: bool,
    block_checksum: bool,
    content_checksum: bool,
    /// Current block on-the-wire size (after stripping the high bit).
    cur_block_len: u32,
    /// `true` if the current block was emitted uncompressed in the wire.
    cur_block_uncompressed: bool,
    /// Compressed (or uncompressed) buffer for the current block, when it
    /// arrives split over several `decode` calls. A block found whole in
    /// the caller's input is decoded from there without this copy.
    compressed: Vec<u8>,
    /// Decoded output: the history earlier blocks left (linked-block mode
    /// only, see [`Decoder::start_block`]) followed by the current block's
    /// payload. Matches are resolved within this one buffer, so they cross
    /// block boundaries without special cases.
    hist: Vec<u8>,
    /// Start of the bytes of `hist` not yet handed to the caller.
    decoded_idx: usize,
    /// Running content checksum (if enabled).
    content_hash: XxHash32,
    /// The descriptor's ContentSize, when FLG.C.Size is set: the exact
    /// number of bytes the frame must decode to.
    content_size: Option<u64>,
    /// Bytes decoded in this frame so far, checked against `content_size`.
    content_count: u64,
    /// Decode concatenated frames as one stream
    /// ([`DecoderConfig::multi_frame`]).
    multi_frame: bool,
    /// Payload bytes of the current skippable frame still to discard.
    skip_remaining: u32,
    /// `true` once a malformed input was seen; further calls error.
    poisoned: bool,
}

impl Decoder {
    /// Construct a decoder with the default [`DecoderConfig`]. All
    /// per-frame options are read from the stream.
    pub fn new() -> Self {
        Self::with_config(DecoderConfig::default())
    }

    /// Construct a decoder with explicit configuration (e.g. to stop after
    /// one frame).
    pub fn with_config(config: DecoderConfig) -> Self {
        Self {
            multi_frame: config.multi_frame,
            skip_remaining: 0,
            phase: DecPhase::Magic,
            accum: [0; 12],
            accum_len: 0,
            accum_need: 4,
            flg: 0,
            bd: 0,
            desc_remaining: 0,
            descriptor: Vec::with_capacity(14),
            block_max: BlockMaxSize::Max64KB,
            block_independent: false,
            block_checksum: false,
            content_checksum: false,
            cur_block_len: 0,
            cur_block_uncompressed: false,
            compressed: Vec::new(),
            hist: Vec::new(),
            decoded_idx: 0,
            content_hash: XxHash32::new(),
            content_size: None,
            content_count: 0,
            poisoned: false,
        }
    }

    fn poison<T>(&mut self, e: Error) -> Result<T, Error> {
        self.poisoned = true;
        Err(e)
    }

    /// Forget everything the previous frame left behind. Frames are
    /// independent: each has its own descriptor, starts with an empty
    /// window, and counts and hashes its own content. Buffers keep their
    /// allocations.
    fn begin_frame(&mut self) {
        self.flg = 0;
        self.bd = 0;
        self.desc_remaining = 0;
        self.descriptor.clear();
        self.block_max = BlockMaxSize::Max64KB;
        self.block_independent = false;
        self.block_checksum = false;
        self.content_checksum = false;
        self.cur_block_len = 0;
        self.cur_block_uncompressed = false;
        self.compressed.clear();
        self.hist.clear();
        self.decoded_idx = 0;
        self.content_hash = XxHash32::new();
        self.content_size = None;
        self.content_count = 0;
    }

    /// Where to go once a frame (or a skippable frame) has been read to
    /// its last byte.
    fn end_frame(&mut self, skippable: bool) {
        if self.multi_frame {
            self.phase = DecPhase::BetweenFrames;
        } else if skippable {
            // A single-frame decoder still wants its one frame.
            self.phase = DecPhase::Magic;
            self.accum_len = 0;
            self.accum_need = 4;
        } else {
            self.phase = DecPhase::Done;
        }
    }

    /// Read up to `accum_need` bytes from `input` into `accum`. Returns
    /// `true` when the field is fully assembled.
    fn fill_accum(&mut self, input: &[u8], consumed: &mut usize) -> bool {
        while (self.accum_len as usize) < (self.accum_need as usize) && *consumed < input.len() {
            self.accum[self.accum_len as usize] = input[*consumed];
            self.accum_len += 1;
            *consumed += 1;
        }
        self.accum_len == self.accum_need
    }

    fn drain_decoded(&mut self, output: &mut [u8], written: &mut usize) {
        let avail = self.hist.len() - self.decoded_idx;
        let space = output.len() - *written;
        let n = avail.min(space);
        if n > 0 {
            output[*written..*written + n]
                .copy_from_slice(&self.hist[self.decoded_idx..self.decoded_idx + n]);
            self.decoded_idx += n;
            *written += n;
        }
    }

    /// Whether the decoded block has been handed out entirely.
    fn drained(&self) -> bool {
        self.decoded_idx == self.hist.len()
    }

    /// Prepare `hist` for the next block (called once the previous one is
    /// drained): empty it for independent blocks, or keep the history that
    /// linked blocks may reference. Only the trailing 64 KiB can be reached
    /// by a 16-bit offset; the buffer is allowed to grow to
    /// [`WINDOW_HIGH_WATER`] before its front is dropped, so the memmove that
    /// slides it happens once per 64 KiB of output rather than once per
    /// block — a frame of tiny blocks would otherwise pay a 64 KiB move for
    /// each.
    fn start_block(&mut self) {
        if self.block_independent {
            self.hist.clear();
        } else if self.hist.len() > WINDOW_HIGH_WATER {
            let drop = self.hist.len() - WINDOW_SIZE;
            self.hist.drain(..drop);
        }
        self.decoded_idx = self.hist.len();
    }

    /// Decode one block's wire payload, appending its output to `hist`.
    fn decode_payload(&mut self, payload: &[u8]) -> Result<(), Error> {
        self.start_block();
        let before = self.hist.len();
        let raw_max = self.block_max.bytes();
        if self.cur_block_uncompressed {
            // Wire payload is the raw block bytes (its length was checked
            // against `raw_max` when the size word was read).
            self.hist.extend_from_slice(payload);
        } else {
            // Linked blocks may reference the history ahead of the block;
            // for independent ones `hist` starts out empty, so any reach
            // before the block is out of range.
            block::decode_block_append(payload, &mut self.hist, raw_max)?;
        }
        let block = &self.hist[before..];
        // Backstop: the per-append cap already enforces this.
        if block.len() > raw_max {
            return Err(Error::Corrupt);
        }
        // Enforce the declared ContentSize as soon as the output overruns
        // it, before handing the block out.
        self.content_count = self.content_count.saturating_add(block.len() as u64);
        if self
            .content_size
            .is_some_and(|size| self.content_count > size)
        {
            return Err(Error::Corrupt);
        }
        if self.content_checksum {
            self.content_hash.update(block);
        }
        Ok(())
    }

    /// Decode an independent block's wire payload straight into
    /// `output[written..]` when it is sure to fit there — the room is at
    /// least the block's raw size (uncompressed) or the frame's block size
    /// (compressed) — skipping `hist` and the drain that would copy it
    /// out. Returns the bytes written, or `None` (having done nothing) when
    /// the block must go through [`Self::decode_payload`]. Checks, errors
    /// and accounting are those of [`Self::decode_payload`].
    fn decode_payload_direct(
        &mut self,
        payload: &[u8],
        output: &mut [u8],
        written: usize,
    ) -> Result<Option<usize>, Error> {
        let raw_max = self.block_max.bytes();
        let room = output.len() - written;
        let need = if self.cur_block_uncompressed {
            payload.len()
        } else {
            raw_max
        };
        if !self.block_independent || room < need {
            return Ok(None);
        }
        // An independent block starts with nothing to reference.
        self.start_block();
        let out = &mut output[written..];
        let len = if self.cur_block_uncompressed {
            out[..payload.len()].copy_from_slice(payload);
            payload.len()
        } else {
            block::decode_block_into(payload, out, raw_max)?
        };
        if len > raw_max {
            return Err(Error::Corrupt);
        }
        self.content_count = self.content_count.saturating_add(len as u64);
        if self
            .content_size
            .is_some_and(|size| self.content_count > size)
        {
            return Err(Error::Corrupt);
        }
        if self.content_checksum {
            self.content_hash.update(&out[..len]);
        }
        Ok(Some(len))
    }

    /// Parse FLG + BD, validate version + reserved bits, capture the
    /// flag set.
    fn parse_flg_bd(&mut self) -> Result<(), Error> {
        let flg = self.accum[0];
        let bd = self.accum[1];
        if (flg & FLG_VERSION_MASK) != FLG_VERSION_BITS {
            return Err(Error::Unsupported);
        }
        if (flg & FLG_RESERVED) != 0 {
            return Err(Error::BadHeader);
        }
        if (bd & BD_RESERVED_HIGH) != 0 || (bd & BD_RESERVED_LOW) != 0 {
            return Err(Error::BadHeader);
        }
        let bd_val = (bd >> BD_BLOCK_MAX_SHIFT) & 0b0111;
        self.block_max = BlockMaxSize::from_bd_value(bd_val)?;
        self.block_independent = (flg & FLG_BLOCK_INDEP) != 0;
        self.block_checksum = (flg & FLG_BLOCK_CHECKSUM) != 0;
        self.content_checksum = (flg & FLG_CONTENT_CHECKSUM) != 0;
        self.flg = flg;
        self.bd = bd;

        self.descriptor.clear();
        self.descriptor.push(flg);
        self.descriptor.push(bd);

        // ContentSize (8 bytes) + DictID (4 bytes), if their flags say so.
        let mut tail = 0u8;
        if (flg & FLG_CONTENT_SIZE) != 0 {
            tail += 8;
        }
        if (flg & FLG_DICT_ID) != 0 {
            tail += 4;
        }
        self.desc_remaining = tail;

        if tail > 0 {
            self.phase = DecPhase::DescriptorTail;
            self.accum_len = 0;
            self.accum_need = tail;
        } else {
            self.phase = DecPhase::Hc;
            self.accum_len = 0;
            self.accum_need = 1;
        }
        Ok(())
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
            match self.phase {
                DecPhase::Magic => {
                    if !self.fill_accum(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let m = u32::from_le_bytes([
                        self.accum[0],
                        self.accum[1],
                        self.accum[2],
                        self.accum[3],
                    ]);
                    if m == MAGIC {
                        self.begin_frame();
                        self.phase = DecPhase::FlgBd;
                        self.accum_len = 0;
                        self.accum_need = 2;
                    } else if m & SKIPPABLE_MAGIC_MASK == SKIPPABLE_MAGIC {
                        self.phase = DecPhase::SkippableSize;
                        self.accum_len = 0;
                        self.accum_need = 4;
                    } else {
                        return self.poison(Error::BadHeader);
                    }
                }
                DecPhase::SkippableSize => {
                    if !self.fill_accum(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.skip_remaining = u32::from_le_bytes([
                        self.accum[0],
                        self.accum[1],
                        self.accum[2],
                        self.accum[3],
                    ]);
                    self.phase = DecPhase::SkippableData;
                }
                DecPhase::SkippableData => {
                    // The payload is dropped as it arrives; only the count
                    // of bytes still owed is kept.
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
                }
                DecPhase::FlgBd => {
                    if !self.fill_accum(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    if let Err(e) = self.parse_flg_bd() {
                        return self.poison(e);
                    }
                }
                DecPhase::DescriptorTail => {
                    if !self.fill_accum(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    // Capture these bytes for the HC computation. The
                    // ContentSize (always first when present) is kept
                    // and enforced against the decoded byte count; the
                    // DictID is ignored — we don't honour it.
                    self.descriptor
                        .extend_from_slice(&self.accum[..self.accum_len as usize]);
                    if (self.flg & FLG_CONTENT_SIZE) != 0 {
                        let mut size = [0u8; 8];
                        size.copy_from_slice(&self.accum[..8]);
                        self.content_size = Some(u64::from_le_bytes(size));
                    }
                    self.phase = DecPhase::Hc;
                    self.accum_len = 0;
                    self.accum_need = 1;
                }
                DecPhase::Hc => {
                    if !self.fill_accum(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let hc = self.accum[0];
                    let expected = (xxhash32(&self.descriptor) >> 8) as u8;
                    if hc != expected {
                        return self.poison(Error::BadHeader);
                    }
                    self.descriptor.clear();
                    self.phase = DecPhase::BlockSize;
                    self.accum_len = 0;
                    self.accum_need = 4;
                }
                DecPhase::BlockSize => {
                    if !self.fill_accum(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let raw_word = u32::from_le_bytes([
                        self.accum[0],
                        self.accum[1],
                        self.accum[2],
                        self.accum[3],
                    ]);
                    if raw_word == 0 {
                        // EndMark. A frame that declared its ContentSize
                        // must have produced exactly that many bytes
                        // (the reference's `frameSize_wrong`).
                        if self
                            .content_size
                            .is_some_and(|size| size != self.content_count)
                        {
                            return self.poison(Error::Corrupt);
                        }
                        if self.content_checksum {
                            self.phase = DecPhase::ContentChecksum;
                            self.accum_len = 0;
                            self.accum_need = 4;
                        } else {
                            self.end_frame(false);
                        }
                        continue;
                    }
                    let uncompressed = (raw_word & 0x8000_0000) != 0;
                    let len = (raw_word & 0x7FFF_FFFF) as usize;
                    let raw_max = self.block_max.bytes();
                    let bound = max_compressed_block(raw_max).min(MAX_BLOCK_BYTES);
                    if len == 0 {
                        // High-bit-only word with zero length is malformed.
                        return self.poison(Error::BadHeader);
                    }
                    if len > bound {
                        return self.poison(Error::Corrupt);
                    }
                    if uncompressed && len > raw_max {
                        return self.poison(Error::Corrupt);
                    }
                    self.cur_block_len = len as u32;
                    self.cur_block_uncompressed = uncompressed;
                    self.compressed.clear();
                    self.phase = DecPhase::BlockData;
                    self.accum_len = 0;
                }
                DecPhase::BlockData => {
                    let len = self.cur_block_len as usize;
                    if self.compressed.is_empty()
                        && !self.block_checksum
                        && input.len() - consumed >= len
                    {
                        // The whole block is in the caller's input: decode
                        // it from there instead of copying it aside first,
                        // and into the caller's output if it surely fits.
                        let payload = &input[consumed..consumed + len];
                        consumed += len;
                        match self.decode_payload_direct(payload, output, written) {
                            Ok(Some(n)) => {
                                written += n;
                                self.phase = DecPhase::BlockSize;
                                self.accum_len = 0;
                                self.accum_need = 4;
                                continue;
                            }
                            Ok(None) => {}
                            Err(e) => return self.poison(e),
                        }
                        if let Err(e) = self.decode_payload(payload) {
                            return self.poison(e);
                        }
                        self.phase = DecPhase::Draining;
                        continue;
                    }
                    if self.compressed.capacity() < len {
                        self.compressed.reserve(len - self.compressed.len());
                    }
                    let need = len - self.compressed.len();
                    let avail = input.len() - consumed;
                    let take = need.min(avail);
                    if take > 0 {
                        self.compressed
                            .extend_from_slice(&input[consumed..consumed + take]);
                        consumed += take;
                    }
                    if self.compressed.len() < self.cur_block_len as usize {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    if self.block_checksum {
                        self.phase = DecPhase::BlockChecksum;
                        self.accum_len = 0;
                        self.accum_need = 4;
                    } else {
                        self.phase = DecPhase::Decode;
                    }
                }
                DecPhase::BlockChecksum => {
                    if !self.fill_accum(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let expected = u32::from_le_bytes([
                        self.accum[0],
                        self.accum[1],
                        self.accum[2],
                        self.accum[3],
                    ]);
                    let actual = xxhash32(&self.compressed);
                    if actual != expected {
                        return self.poison(Error::ChecksumMismatch);
                    }
                    self.phase = DecPhase::Decode;
                }
                DecPhase::Decode => {
                    let payload = core::mem::take(&mut self.compressed);
                    match self.decode_payload_direct(&payload, output, written) {
                        Ok(Some(n)) => {
                            self.compressed = payload;
                            self.compressed.clear();
                            written += n;
                            self.phase = DecPhase::BlockSize;
                            self.accum_len = 0;
                            self.accum_need = 4;
                            continue;
                        }
                        Ok(None) => {}
                        Err(e) => {
                            self.compressed = payload;
                            self.compressed.clear();
                            return self.poison(e);
                        }
                    }
                    let r = self.decode_payload(&payload);
                    self.compressed = payload;
                    self.compressed.clear();
                    if let Err(e) = r {
                        return self.poison(e);
                    }
                    self.phase = DecPhase::Draining;
                }
                DecPhase::Draining => {
                    self.drain_decoded(output, &mut written);
                    if !self.drained() {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.phase = DecPhase::BlockSize;
                    self.accum_len = 0;
                    self.accum_need = 4;
                }
                DecPhase::ContentChecksum => {
                    if !self.fill_accum(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let expected = u32::from_le_bytes([
                        self.accum[0],
                        self.accum[1],
                        self.accum[2],
                        self.accum[3],
                    ]);
                    let actual =
                        core::mem::replace(&mut self.content_hash, XxHash32::new()).finish();
                    if actual != expected {
                        return self.poison(Error::ChecksumMismatch);
                    }
                    self.end_frame(false);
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
                        // Another frame (or skippable frame) follows. The
                        // byte stays in `input` for the `Magic` phase,
                        // which holds it to the full 4-byte magic: from
                        // here on anything else is an error.
                        self.phase = DecPhase::Magic;
                        self.accum_len = 0;
                        self.accum_need = 4;
                    } else {
                        // Not ours: the stream ended with the previous
                        // frame and these are trailing bytes, left
                        // unconsumed.
                        self.phase = DecPhase::Done;
                    }
                }
                DecPhase::Done => {
                    // The stream is complete, and stays so if the caller
                    // keeps calling: report it as terminal rather than as
                    // "call me again with no progress". Trailing bytes
                    // stay unconsumed so the caller can see where the LZ4
                    // data stops.
                    return Ok(RawProgress {
                        consumed,
                        written,
                        done: true,
                    });
                }
            }
        }
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        let mut written = 0usize;

        // Drain whatever block payload is still staged.
        if self.phase == DecPhase::Draining {
            self.drain_decoded(output, &mut written);
            if !self.drained() {
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: false,
                });
            }
            self.phase = DecPhase::BlockSize;
            self.accum_len = 0;
            self.accum_need = 4;
        }

        match self.phase {
            DecPhase::Done | DecPhase::BetweenFrames => {
                // BetweenFrames with no more input: the stream ended
                // cleanly at a frame boundary. Promote to Done so later
                // calls are idempotent.
                self.phase = DecPhase::Done;
                Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: true,
                })
            }
            // Caller signalled "no more input" before we ever saw any —
            // legal, just no-op.
            DecPhase::Magic if self.accum_len == 0 => Ok(RawProgress {
                consumed: 0,
                written,
                done: true,
            }),
            _ => Err(Error::UnexpectedEnd),
        }
    }

    fn raw_reset(&mut self) {
        // Configuration (`multi_frame`) survives a reset.
        self.phase = DecPhase::Magic;
        self.accum_len = 0;
        self.accum_need = 4;
        self.skip_remaining = 0;
        self.begin_frame();
        self.poisoned = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxhash32_empty() {
        // Reference value for xxHash32("", seed=0).
        assert_eq!(xxhash32(b""), 0x02CC_5D05);
    }

    #[test]
    fn decoder_window_trim_is_amortised() {
        // Linked mode (block_independent = false is the `new()` default).
        let mut dec = Decoder::new();
        let mut model: Vec<u8> = Vec::new();
        let mut trims = 0usize;
        let mut push = |dec: &mut Decoder, model: &mut Vec<u8>, bytes: &[u8]| {
            let before = dec.hist.len();
            dec.start_block();
            let trimmed = dec.hist.len() < before;
            if trimmed {
                trims += 1;
            }
            assert!(dec.hist.len() <= WINDOW_HIGH_WATER);
            // Whatever is kept, its tail is the true last 64 KiB (sampled
            // for the 1-byte pushes to keep the test quick).
            if trimmed || bytes.len() > 1 || model.len().is_multiple_of(509) {
                let want = &model[model.len().saturating_sub(WINDOW_SIZE)..];
                let have = &dec.hist[dec.hist.len().saturating_sub(WINDOW_SIZE)..];
                assert_eq!(have, want);
            }
            dec.hist.extend_from_slice(bytes);
            dec.decoded_idx = dec.hist.len();
            model.extend_from_slice(bytes);
        };

        let first: Vec<u8> = (0..WINDOW_SIZE as u32).map(|i| (i * 13) as u8).collect();
        push(&mut dec, &mut model, &first);
        // 5 windows' worth of 1-byte blocks: the front may only be dropped
        // once per window, not once per block.
        for i in 0..5 * WINDOW_SIZE {
            push(&mut dec, &mut model, &[(i % 253) as u8]);
        }
        // Awkward sizes, and a block larger than the window.
        for len in [1usize, 65535, 2, 65535, 40000, 40000, 40000, 70000, 3] {
            let block: Vec<u8> = (0..len).map(|i| (i * 31 + len) as u8).collect();
            push(&mut dec, &mut model, &block);
        }
        assert!(trims <= 12, "window was trimmed {trims} times");
    }

    #[test]
    fn xxhash32_known_short() {
        // "abc" → 0x32D153FF (canonical xxHash test vector).
        assert_eq!(xxhash32(b"abc"), 0x32D1_53FF);
    }

    #[test]
    fn xxhash32_incremental_matches_oneshot() {
        let payload: Vec<u8> = (0..1000u32).map(|i| (i ^ 0x55) as u8).collect();
        let one = xxhash32(&payload);
        let mut h = XxHash32::new();
        // Feed in irregular chunks across the 16-byte stripe boundary.
        let mut i = 0;
        let chunks = [1usize, 3, 7, 16, 5, 31, 13, 19];
        let mut ci = 0;
        while i < payload.len() {
            let take = chunks[ci % chunks.len()].min(payload.len() - i);
            h.update(&payload[i..i + take]);
            i += take;
            ci += 1;
        }
        assert_eq!(h.finish(), one);
    }
}
