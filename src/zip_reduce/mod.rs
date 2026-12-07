//! PKZip Reduce (methods 2–5) — **decoder only**.
//!
//! Reduce was Phil Katz's compression scheme for PKZIP 1.x (1989–1993).
//! It combines a byte-oriented LZ77 (with a DLE-byte escape for runs and
//! match references) with a small per-previous-byte "follower set" code
//! that gives the most common successors of each byte a shorter binary
//! representation. Four sub-methods exist, called compression *factors*
//! 1..=4, which trade off length-vs-distance bit splits in the LZ77 back
//! reference encoding:
//!
//! ```text
//!     factor   match_length_bits_in_V   match_distance_high_bits
//!       1            7                         1
//!       2            6                         2
//!       3            5                         3
//!       4            4                         4
//! ```
//!
//! Higher factors mean longer reachable distances (max distance =
//! `((1 << factor) - 1) * 256 + 255 + 1`) but shorter inline lengths.
//!
//! ## Reference
//!
//! Hans Wennborg's `hwzip` `reduce.c`
//! (<https://www.hanshq.net/zip2.html>, public domain) is the cleanest
//! published implementation and was used as the algorithmic reference
//! here. PKWARE APPNOTE.TXT (pre-2.0 versions) describes the same
//! algorithm in prose. The decoder below preserves the byte-level
//! semantics of hwzip's `hwexpand` while wrapping the algorithm in the
//! crate's streaming `RawDecoder` shape.
//!
//! ## Wire format used by this crate
//!
//! The raw Reduce payload as produced by PKZIP carries neither a
//! compression factor nor an uncompressed length — both live in the ZIP
//! central directory. [`Decoder::new`] (and [`ZipReduce`]'s default
//! decoder) therefore consumes a minimal 5-byte container header it can
//! drive itself (see below for the header-less [`Decoder::raw`]):
//!
//! ```text
//!     +--------+---------------------+---------------------------+
//!     | factor | uncompressed length |   raw reduce payload      |
//!     |  u8    | u32 LE              |   (variable length)       |
//!     +--------+---------------------+---------------------------+
//! ```
//!
//! - `factor` must be in `1..=4`.
//! - `uncompressed length` is the exact number of bytes the payload
//!   decompresses to (PKZIP's CDFH `Uncompressed Size`).
//! - The raw payload starts with 256 follower sets (6 bits of count + up
//!   to 32 × 8 bits of follower bytes, indexed `255..=0`), followed by
//!   the LZ77-encoded byte stream.
//!
//! ## Raw ZIP entry data
//!
//! Callers extracting Reduce-compressed entries from real ZIP archives
//! already have the factor and size from the entry header. Use
//! [`Decoder::raw`] with `factor = method - 1` (see [`factor_for_method`])
//! and the entry's uncompressed size (a `u64`, so ZIP64 sizes work), then
//! feed the stored entry bytes unchanged — no header is expected. It ends
//! exactly like the framed form once `uncompressed_len` bytes are out.
//!
//! ## Scope
//!
//! - Decoder for all four factors (ZIP methods 2, 3, 4, 5).
//! - The [`Encoder`] returns [`Error::Unsupported`] from every method:
//!   producing Reduce streams is out of scope for this build (it would
//!   require an entire LZ77 matcher plus the offline follower-set cost
//!   optimisation that the original PKZIP performs after seeing the
//!   first 64 KiB of input).

#![cfg_attr(docsrs, doc(cfg(feature = "zip_reduce")))]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Algorithm, RawDecoder, RawEncoder, RawProgress};

/// Zero-sized marker type implementing [`Algorithm`] for PKZip Reduce.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZipReduce;

impl Algorithm for ZipReduce {
    const NAME: &'static str = "zip-reduce";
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

/// Map a ZIP compression method (2..=5) to its Reduce factor (1..=4).
///
/// Returns `None` for any other method.
pub const fn factor_for_method(method: u16) -> Option<u8> {
    match method {
        2..=5 => Some((method - 1) as u8),
        _ => None,
    }
}

// ─── encoder stub ────────────────────────────────────────────────────────

/// Encoder stub. Reduce encoding is intentionally not implemented in this
/// crate; every method here returns [`Error::Unsupported`].
#[derive(Debug, Default)]
pub struct Encoder;

impl Encoder {
    pub const fn new() -> Self {
        Self
    }
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, _input: &[u8], _output: &mut [u8]) -> Result<RawProgress, Error> {
        Err(Error::Unsupported)
    }
    fn raw_finish(&mut self, _output: &mut [u8]) -> Result<RawProgress, Error> {
        Err(Error::Unsupported)
    }
    fn raw_reset(&mut self) {}
}

// ─── follower sets ───────────────────────────────────────────────────────

/// Number of bits used to represent indices into a follower set of size
/// `n` (per hwzip's `follower_idx_bw`). The encoding spends `1 + idx_bw`
/// bits per "use-follower" decision: one selector bit plus the index.
const fn follower_idx_bw(n: u8) -> u8 {
    match n {
        17..=32 => 5,
        9..=16 => 4,
        5..=8 => 3,
        3..=4 => 2,
        1..=2 => 1,
        _ => 0,
    }
}

/// One follower set: up to 32 candidate "next bytes" for a given
/// previous byte, plus the cached `idx_bw` so we don't recompute it per
/// byte decoded.
#[derive(Debug, Clone, Copy)]
struct FollowerSet {
    size: u8,
    idx_bw: u8,
    followers: [u8; 32],
}

impl FollowerSet {
    const fn empty() -> Self {
        Self {
            size: 0,
            idx_bw: 0,
            followers: [0u8; 32],
        }
    }
}

// ─── LSB-first bit reader over a byte slice ───────────────────────────────

/// LSB-first bit reader. Matches hwzip's `istream_t` semantics:
/// bytes are read low-byte-first, low-bit-first within each byte.
/// All state is in terms of an absolute bit position that increases
/// monotonically; the underlying buffer is whatever has been accumulated
/// into the decoder's `input_buf`.
#[derive(Debug, Clone, Copy)]
struct BitReader {
    /// Position of the next bit to read, measured in bits from the
    /// start of `input_buf`.
    bitpos: u64,
}

impl BitReader {
    const fn new() -> Self {
        Self { bitpos: 0 }
    }

    /// Bit position rebased after the decoder drops a fully-consumed
    /// prefix of `input_buf`.
    fn rebase(&mut self, dropped_bytes: usize) {
        self.bitpos -= (dropped_bytes as u64) * 8;
    }

    /// Current byte-aligned read position (rounded down), used to
    /// decide which prefix of `input_buf` is safe to drop.
    fn byte_pos(&self) -> usize {
        (self.bitpos / 8) as usize
    }

    /// True if the next byte boundary lies inside `buf`.
    fn has_bits(&self, buf: &[u8], n: u32) -> bool {
        // Need `n` bits starting at `self.bitpos`; the end position is
        // `bitpos + n` and must lie within `buf.len() * 8`.
        let end_bits = self.bitpos.saturating_add(n as u64);
        end_bits <= (buf.len() as u64) * 8
    }

    /// Read `n` bits LSB-first without advancing. `n` must be `<= 32`.
    /// Returns [`Error::UnexpectedEnd`] if `buf` doesn't yet have them.
    fn peek_bits(&self, buf: &[u8], n: u32) -> Result<u32, Error> {
        debug_assert!(n <= 32);
        if !self.has_bits(buf, n) {
            return Err(Error::UnexpectedEnd);
        }
        if n == 0 {
            return Ok(0);
        }
        let byte = (self.bitpos / 8) as usize;
        let shift = (self.bitpos % 8) as u32;
        // Pull up to 5 bytes (covers the worst-case shift of 7 + 32 bits
        // = 39 bits spread across 5 bytes).
        let mut acc: u64 = 0;
        let take = (n + shift).div_ceil(8);
        for i in 0..take as usize {
            if byte + i < buf.len() {
                acc |= (buf[byte + i] as u64) << (i * 8);
            }
        }
        let mask: u64 = if n == 32 {
            0xFFFF_FFFF
        } else {
            (1u64 << n) - 1
        };
        Ok(((acc >> shift) & mask) as u32)
    }

    /// Read and consume `n` bits. Atomic: on error, position is left
    /// unchanged so the caller can rewind without explicit snapshots.
    fn read_bits(&mut self, buf: &[u8], n: u32) -> Result<u32, Error> {
        let v = self.peek_bits(buf, n)?;
        self.bitpos += n as u64;
        Ok(v)
    }
}

// ─── decoder state machine ────────────────────────────────────────────────

/// One decoded back-reference left mid-flight when the caller's output
/// buffer ran out. `remaining` shrinks as bytes are copied to output.
#[derive(Debug, Clone, Copy)]
struct PendingMatch {
    dist: usize,
    remaining: usize,
}

/// Where the decoder currently is in the wire framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Waiting for the 5-byte container header (factor + ucl). Never
    /// entered by a decoder built with [`Decoder::raw`].
    Header,
    /// Reading the 256 follower sets at the start of the raw payload.
    FollowerSets,
    /// Streaming the LZ77 payload, possibly mid-back-reference.
    Body,
    /// Finished: produced `uncomp_len` bytes.
    Done,
    /// A previous call returned `Err`; further calls also error.
    Poison,
}

/// Streaming Reduce decoder.
pub struct Decoder {
    // -- framing --------------------------------------------------------
    phase: Phase,
    factor: u8,
    uncomp_len: u64,
    /// `Some((factor, uncomp_len))` for a [`Decoder::raw`] decoder: no
    /// header is parsed and `reset` restores these values.
    raw: Option<(u8, u64)>,

    // -- byte-buffered input (bit reader is positioned within this) ----
    input_buf: Vec<u8>,
    bits: BitReader,

    // -- follower-set parsing progress ---------------------------------
    /// Next follower-set index to read (counts down 255..=0, then -1).
    next_fset: i16,
    fsets: Vec<FollowerSet>,

    // -- LZ77 body progress --------------------------------------------
    /// Sliding output window. Reduce can self-reference, but the maximum
    /// back-reference distance is bounded (`max_dist`, ≤ ~64 KiB), so we
    /// keep only a suffix of the produced stream here and drop the
    /// already-emitted, no-longer-referenceable prefix. `window_base` is
    /// the absolute index of `out[0]` in the full output stream; the total
    /// number of bytes produced so far is `window_base + out.len()`.
    /// The absolute positions are `u64`: a raw decoder's length is a `u64`
    /// (ZIP64), so they can pass 4 GiB, which a 32-bit `usize` cannot hold.
    /// Only window-relative offsets are `usize`.
    /// Retaining the whole stream (up to the attacker-controlled 4-byte
    /// `uncomp_len`) would be a decompression-bomb / OOM vector.
    out: Vec<u8>,
    /// Absolute index (in the full output stream) of `out[0]` — i.e. the
    /// number of leading bytes already dropped from the sliding window.
    window_base: u64,
    /// Cursor: absolute index in the full output stream of the next byte
    /// to emit to the caller. Always `>= window_base` (we never drop a
    /// byte before it has been emitted).
    emit_cursor: u64,
    /// Last decoded byte ("prev_byte" in the spec). Initialised to 0.
    prev_byte: u8,
    /// Match copy left mid-flight from a previous call.
    pending: Option<PendingMatch>,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// Construct a fresh decoder expecting the 5-byte container header
    /// described at the module level.
    pub fn new() -> Self {
        Self {
            phase: Phase::Header,
            factor: 0,
            uncomp_len: 0,
            raw: None,
            input_buf: Vec::new(),
            bits: BitReader::new(),
            next_fset: 255,
            fsets: Vec::new(),
            out: Vec::new(),
            window_base: 0,
            emit_cursor: 0,
            prev_byte: 0,
            pending: None,
        }
    }

    /// Construct a decoder for a bare Reduce payload, as stored in a ZIP
    /// entry, with no header in front of it.
    ///
    /// `factor` is the ZIP method minus one (methods 2..=5 → factors
    /// 1..=4, see [`factor_for_method`]) and `uncompressed_len` is the
    /// entry's uncompressed size. A factor outside `1..=4` returns
    /// [`Error::BadHeader`], as the framed form does.
    ///
    /// ```
    /// use compcol::zip_reduce::{factor_for_method, Decoder};
    /// use compcol::Error;
    ///
    /// let factor = factor_for_method(5).unwrap(); // ZIP method 5
    /// assert_eq!(factor, 4);
    /// let _dec = Decoder::raw(factor, 2048)?;
    /// assert_eq!(Decoder::raw(0, 10).err(), Some(Error::BadHeader));
    /// # Ok::<(), Error>(())
    /// ```
    pub fn raw(factor: u8, uncompressed_len: u64) -> Result<Self, Error> {
        if !(1..=4).contains(&factor) {
            return Err(Error::BadHeader);
        }
        let mut dec = Self::new();
        dec.raw = Some((factor, uncompressed_len));
        dec.start_payload(factor, uncompressed_len);
        Ok(dec)
    }

    /// Set up the payload state for `factor` / `ucl` and move to the
    /// follower-set phase. The bit reader starts at byte 0 of `input_buf`.
    fn start_payload(&mut self, factor: u8, ucl: u64) {
        self.factor = factor;
        self.uncomp_len = ucl;
        self.bits = BitReader::new();
        // Pre-size the sliding window. `out` is now a bounded window (we
        // drop the consumed prefix in `slide_window`), so we never need
        // more than the window's worth of capacity regardless of how large
        // the attacker-controlled `uncomp_len` claims to be. Cap the
        // reservation at 1 MiB — comfortably above the largest window
        // (max_dist ≈ 64 KiB plus the buffer-ahead margin) for any factor.
        let cap = ucl.min(1024 * 1024) as usize;
        self.out = Vec::with_capacity(cap);
        self.window_base = 0;
        // Build follower-sets vector lazily filled by `read_follower_sets`.
        self.fsets = vec![FollowerSet::empty(); 256];
        self.next_fset = 255;
        self.phase = Phase::FollowerSets;
    }

    /// Parse the 5-byte container header from the front of `input_buf`
    /// if present. Returns `Ok(())` once parsed, or `Err(UnexpectedEnd)`
    /// if more bytes are needed.
    fn parse_header(&mut self) -> Result<(), Error> {
        if self.input_buf.len() < 5 {
            return Err(Error::UnexpectedEnd);
        }
        let factor = self.input_buf[0];
        if !(1..=4).contains(&factor) {
            return Err(Error::BadHeader);
        }
        let ucl = u32::from_le_bytes([
            self.input_buf[1],
            self.input_buf[2],
            self.input_buf[3],
            self.input_buf[4],
        ]);
        // Drop the header from input_buf; the bit reader starts at the
        // first payload byte.
        self.input_buf.drain(0..5);
        self.start_payload(factor, u64::from(ucl));
        Ok(())
    }

    /// Read as many follower sets as the buffered input allows. Returns
    /// `Ok(())` when all 256 have been read, `Err(UnexpectedEnd)` if
    /// more input is needed mid-way.
    fn read_follower_sets(&mut self) -> Result<(), Error> {
        while self.next_fset >= 0 {
            let idx = self.next_fset as usize;
            // 6-bit count. Atomic peek-then-advance via read_bits.
            let saved = self.bits;
            let n = self.bits.read_bits(&self.input_buf, 6)? as u8;
            if n > 32 {
                // Spec caps follower-set size at 32.
                return Err(Error::Corrupt);
            }
            self.fsets[idx].size = n;
            self.fsets[idx].idx_bw = follower_idx_bw(n);
            // Read `n` follower bytes (8 bits each).
            for j in 0..n as usize {
                match self.bits.read_bits(&self.input_buf, 8) {
                    Ok(b) => self.fsets[idx].followers[j] = b as u8,
                    Err(Error::UnexpectedEnd) => {
                        // Rewind to before the count read so we redo
                        // the whole follower set when more data arrives.
                        self.bits = saved;
                        return Err(Error::UnexpectedEnd);
                    }
                    Err(e) => return Err(e),
                }
            }
            self.next_fset -= 1;
        }
        self.phase = Phase::Body;
        Ok(())
    }

    /// Read one "next byte" using the follower-set state machine.
    /// Atomic: on `UnexpectedEnd` the bit reader is rewound.
    fn read_next_byte(&mut self) -> Result<u8, Error> {
        let prev = self.prev_byte as usize;
        let fset = self.fsets[prev];
        let saved = self.bits;
        if fset.size == 0 {
            // No followers; literal byte.
            match self.bits.read_bits(&self.input_buf, 8) {
                Ok(b) => Ok(b as u8),
                Err(e) => {
                    self.bits = saved;
                    Err(e)
                }
            }
        } else {
            // 1 selector bit.
            let sel = match self.bits.read_bits(&self.input_buf, 1) {
                Ok(v) => v,
                Err(e) => {
                    self.bits = saved;
                    return Err(e);
                }
            };
            if sel == 1 {
                // Literal byte.
                match self.bits.read_bits(&self.input_buf, 8) {
                    Ok(b) => Ok(b as u8),
                    Err(e) => {
                        self.bits = saved;
                        Err(e)
                    }
                }
            } else {
                // Follower index.
                let idx_bw = fset.idx_bw as u32;
                let idx = match self.bits.read_bits(&self.input_buf, idx_bw) {
                    Ok(v) => v as usize,
                    Err(e) => {
                        self.bits = saved;
                        return Err(e);
                    }
                };
                if idx >= fset.size as usize {
                    // Bad encoded data — index beyond the declared
                    // follower-set size.
                    Err(Error::Corrupt)
                } else {
                    Ok(fset.followers[idx])
                }
            }
        }
    }

    /// Drive the LZ77 body until output produces `uncomp_len` bytes,
    /// the bit reader needs more input, or the output buffer is full.
    /// Bytes are appended to the sliding window `self.out` here; the
    /// caller's slice is filled via [`flush_emit`](Self::flush_emit) which advances
    /// `emit_cursor`, and [`slide_window`](Self::slide_window) drops the consumed prefix.
    ///
    /// Two independent bounds keep memory flat regardless of the
    /// attacker-controlled `uncomp_len`:
    ///
    /// 1. **Buffer-ahead bound** — we stop decoding once we've produced
    ///    more than `4 × max_dist` bytes past the caller's emit cursor and
    ///    the caller's slice is full, so a one-byte output slice against a
    ///    multi-megabyte stream does not race ahead.
    /// 2. **Sliding window** — [`slide_window`](Self::slide_window) drops the already-emitted
    ///    prefix that no future back-reference can reach (distances are
    ///    bounded by `max_dist`), so `self.out` never grows to the full
    ///    decompressed length. Without this the decoder retained the
    ///    entire stream (up to ~4 GiB) — a decompression-bomb / OOM vector.
    ///
    /// The window stays at least `max_dist` bytes deep (we keep
    /// `4 × max_dist` for margin) so every legal back-reference resolves.
    fn decode_body(&mut self, output: &mut [u8], written: &mut usize) -> Result<(), Error> {
        // Compute how much we're willing to buffer past the emit cursor.
        let max_dist = ((1usize << self.factor) - 1) * 256 + 255 + 1;
        let buffer_ahead = max_dist * 4;

        // Drain a pending mid-match copy first.
        if let Some(mut pm) = self.pending.take() {
            while pm.remaining > 0 {
                self.flush_emit(output, written);
                self.slide_window(max_dist);
                if self.unemitted() >= buffer_ahead && *written >= output.len() {
                    self.pending = Some(pm);
                    return Ok(());
                }
                let b = if pm.dist as u64 > self.produced() {
                    0u8
                } else {
                    self.out[self.out.len() - pm.dist]
                };
                self.out.push(b);
                pm.remaining -= 1;
                if self.produced() >= self.uncomp_len && pm.remaining > 0 {
                    return Err(Error::Corrupt);
                }
            }
        }

        let v_len_bits: u32 = (8 - self.factor) as u32;
        let len_mask: u32 = (1u32 << v_len_bits) - 1;

        while self.produced() < self.uncomp_len {
            // Periodically drain to the caller, drop the consumed prefix of
            // the window, and stop early if we've buffered too far ahead.
            self.flush_emit(output, written);
            self.slide_window(max_dist);
            if self.unemitted() >= buffer_ahead && *written >= output.len() {
                return Ok(());
            }

            let saved_bits = self.bits;
            let saved_prev = self.prev_byte;

            // Step 1: literal or DLE marker.
            let cur = match self.read_next_byte() {
                Ok(b) => b,
                Err(Error::UnexpectedEnd) => {
                    self.bits = saved_bits;
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            self.prev_byte = cur;
            if cur != DLE_BYTE {
                self.out.push(cur);
                continue;
            }

            // Step 2: V byte (post-DLE).
            let v = match self.read_next_byte() {
                Ok(b) => b,
                Err(Error::UnexpectedEnd) => {
                    self.bits = saved_bits;
                    self.prev_byte = saved_prev;
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            self.prev_byte = v;
            if v == 0 {
                self.out.push(DLE_BYTE);
                continue;
            }

            let mut len = (v as u32 & len_mask) as usize;
            if (len as u32) == len_mask {
                let elb = match self.read_next_byte() {
                    Ok(b) => b,
                    Err(Error::UnexpectedEnd) => {
                        self.bits = saved_bits;
                        self.prev_byte = saved_prev;
                        return Ok(());
                    }
                    Err(e) => return Err(e),
                };
                self.prev_byte = elb;
                len += elb as usize;
            }
            len += 3;

            let w = match self.read_next_byte() {
                Ok(b) => b,
                Err(Error::UnexpectedEnd) => {
                    self.bits = saved_bits;
                    self.prev_byte = saved_prev;
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            self.prev_byte = w;

            let dist_hi = (v as usize) >> v_len_bits;
            let dist = dist_hi * 256 + w as usize + 1;

            let remaining_out = self.uncomp_len - self.produced();
            if len as u64 > remaining_out {
                return Err(Error::Corrupt);
            }

            // Materialise the match. Note: `self.prev_byte` is NOT
            // updated to the copied bytes — per the hwzip reference the
            // "previous byte" for the next follower-set lookup is the
            // last byte read from the *bitstream* (which is W here),
            // not the last byte emitted by the match. Keeping prev =
            // W is what real PKZIP-1.x streams expect.
            //
            // `len` is small (≤ ~385 bytes: the inline length field plus
            // one optional extension byte), far below `buffer_ahead`, so
            // materialising it inline only overshoots the window bound by a
            // bounded amount that the next iteration's `slide_window` reaps.
            self.out.reserve(len);
            let mut remaining = len;
            // Phase A: any portion of the back-reference that points before the
            // start of the stream reads as zero. This can only be a contiguous
            // leading run (`pos` only grows).
            let pos0 = self.produced();
            if dist as u64 > pos0 {
                // `dist - pos0` is at most `dist`, so it fits a `usize`.
                let zeros = ((dist as u64 - pos0) as usize).min(remaining);
                for _ in 0..zeros {
                    self.out.push(0);
                }
                remaining -= zeros;
            }
            // Phase B: real back-reference into already-produced output. `src`
            // is an index into `self.out` (window-relative: `dist` back from
            // the end); it and the write head advance in lockstep, so split
            // by geometry instead of recomputing per byte.
            if remaining > 0 {
                let mut src = self.out.len() - dist;
                if dist == 1 {
                    // Distance-1 run: repeated byte.
                    let b = self.out[src];
                    for _ in 0..remaining {
                        self.out.push(b);
                    }
                } else if dist >= remaining {
                    // Non-overlapping: source range is fully materialised, copy
                    // it in one shot via copy_within.
                    let start = self.out.len();
                    self.out.extend_from_within(src..src + remaining);
                    debug_assert_eq!(self.out.len(), start + remaining);
                } else {
                    // Overlapping match: each written byte feeds a later read.
                    for _ in 0..remaining {
                        let b = self.out[src];
                        self.out.push(b);
                        src += 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// Total number of output bytes produced so far across the whole
    /// stream, including bytes already dropped from the sliding window.
    fn produced(&self) -> u64 {
        self.window_base + self.out.len() as u64
    }

    /// Offset of the emit cursor inside the window `out`. The cursor is
    /// never behind `window_base` nor past the end of the window, so the
    /// difference fits a `usize`.
    fn emit_offset(&self) -> usize {
        (self.emit_cursor - self.window_base) as usize
    }

    /// Bytes produced but not yet handed to the caller.
    fn unemitted(&self) -> usize {
        self.out.len() - self.emit_offset()
    }

    /// Drop the consumed, no-longer-referenceable prefix of the sliding
    /// output window. We retain every byte that (a) has not yet been
    /// emitted to the caller (index `>= emit_cursor`) or (b) lies within
    /// `keep` bytes of the current end so a future back-reference (bounded
    /// by `max_dist`) can still resolve. This is what keeps `out` bounded
    /// instead of growing to the attacker-controlled `uncomp_len`.
    ///
    /// This runs once per decoded token, and dropping a prefix moves the
    /// rest of the window to the front. So the drop is deferred until the
    /// droppable prefix is at least as long as what stays behind `keep`:
    /// each drop then moves no more bytes than it frees (give or take the
    /// not-yet-emitted tail, itself bounded by the buffer-ahead limit),
    /// which makes the cost amortised O(1) per byte. Dropping whatever is
    /// droppable every time would move the whole window per token. The
    /// window peaks at about `2 × keep` plus the unemitted tail.
    fn slide_window(&mut self, max_dist: usize) {
        // Retain at least `max_dist` bytes of history for back references,
        // plus a generous margin.
        let keep = max_dist.saturating_mul(4).max(max_dist + 1);
        // Highest window offset we are allowed to drop *up to* (exclusive):
        // never past the emit cursor, never within `keep` of the end.
        let drop = self.emit_offset().min(self.out.len().saturating_sub(keep));
        if drop < keep {
            return;
        }
        self.out.drain(0..drop);
        self.window_base += drop as u64;
    }

    /// Forward bytes that have been appended to `out` past `emit_cursor`
    /// to the caller's slice. Returns when either output fills or all
    /// produced bytes have been forwarded.
    fn flush_emit(&mut self, output: &mut [u8], written: &mut usize) {
        let from = self.emit_offset();
        let n = (self.out.len() - from).min(output.len() - *written);
        output[*written..*written + n].copy_from_slice(&self.out[from..from + n]);
        *written += n;
        self.emit_cursor += n as u64;
    }

    /// Compact `input_buf` by dropping the prefix already consumed by
    /// the bit reader.
    ///
    /// Called once per `decode` call. The prefix is dropped only once it
    /// is at least as long as the live remainder, so the bytes moved are
    /// paid for by bytes already consumed. Dropping it every call would
    /// move the whole remainder each time — quadratic when a large input
    /// is handed over at once and drained through a small output buffer.
    /// `input_buf` therefore holds at most twice the unconsumed input.
    fn compact_input(&mut self) {
        let bp = self.bits.byte_pos();
        if bp == 0 || bp < self.input_buf.len() - bp {
            return;
        }
        self.input_buf.drain(0..bp);
        self.bits.rebase(bp);
    }
}

/// PKZIP's DLE escape byte. A standalone DLE in the encoded stream is
/// the start of either a real DLE literal (when the following V byte is
/// 0) or a back reference (when V is non-zero).
const DLE_BYTE: u8 = 0x90;

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if matches!(self.phase, Phase::Poison) {
            return Err(Error::Corrupt);
        }
        self.input_buf.extend_from_slice(input);
        let mut written = 0usize;

        // Drain any already-produced bytes from `out` first.
        self.flush_emit(output, &mut written);
        if written == output.len() {
            return Ok(RawProgress {
                consumed: input.len(),
                written,
                done: false,
            });
        }

        if matches!(self.phase, Phase::Header) {
            match self.parse_header() {
                Ok(()) => {}
                Err(Error::UnexpectedEnd) => {
                    return Ok(RawProgress {
                        consumed: input.len(),
                        written,
                        done: false,
                    });
                }
                Err(e) => {
                    self.phase = Phase::Poison;
                    return Err(e);
                }
            }
        }

        if matches!(self.phase, Phase::FollowerSets) {
            match self.read_follower_sets() {
                Ok(()) => {}
                Err(Error::UnexpectedEnd) => {
                    self.compact_input();
                    return Ok(RawProgress {
                        consumed: input.len(),
                        written,
                        done: false,
                    });
                }
                Err(e) => {
                    self.phase = Phase::Poison;
                    return Err(e);
                }
            }
        }

        // Edge case: zero-length stream. The follower-set header is
        // still present and parsed; we go straight to Done.
        if self.produced() >= self.uncomp_len && matches!(self.phase, Phase::Body) {
            self.phase = Phase::Done;
        }

        if matches!(self.phase, Phase::Body) {
            match self.decode_body(output, &mut written) {
                Ok(()) => {}
                Err(e) => {
                    self.phase = Phase::Poison;
                    return Err(e);
                }
            }
            // Forward any leftover internal-buffer bytes to the caller.
            self.flush_emit(output, &mut written);
            if self.produced() >= self.uncomp_len && self.emit_cursor == self.produced() {
                self.phase = Phase::Done;
            }
        }

        self.compact_input();
        Ok(RawProgress {
            consumed: input.len(),
            written,
            done: matches!(self.phase, Phase::Done),
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if matches!(self.phase, Phase::Poison) {
            return Err(Error::Corrupt);
        }
        let mut written = 0usize;
        self.flush_emit(output, &mut written);
        if matches!(self.phase, Phase::Body) {
            match self.decode_body(output, &mut written) {
                Ok(()) => {}
                Err(e) => {
                    self.phase = Phase::Poison;
                    return Err(e);
                }
            }
            self.flush_emit(output, &mut written);
            if self.produced() >= self.uncomp_len && self.emit_cursor == self.produced() {
                self.phase = Phase::Done;
            }
        }
        // If we're stuck mid-stream waiting for more input, that's
        // truncation.
        let done = matches!(self.phase, Phase::Done);
        if !done && written == 0 {
            // Distinguish "still emitting" from "stalled on input".
            // If the caller's buffer isn't full *and* we wrote nothing
            // *and* we're not already done, the stream is truncated.
            if self.emit_cursor == self.produced() && !matches!(self.phase, Phase::Done) {
                self.phase = Phase::Poison;
                return Err(Error::UnexpectedEnd);
            }
        }
        Ok(RawProgress {
            consumed: 0,
            written,
            done,
        })
    }

    fn raw_reset(&mut self) {
        self.phase = Phase::Header;
        self.factor = 0;
        self.uncomp_len = 0;
        self.input_buf.clear();
        self.bits = BitReader::new();
        self.next_fset = 255;
        self.fsets.clear();
        self.out.clear();
        self.window_base = 0;
        self.emit_cursor = 0;
        self.prev_byte = 0;
        self.pending = None;
        // A raw decoder stays raw, with the same factor and length.
        if let Some((factor, ucl)) = self.raw {
            self.start_payload(factor, ucl);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follower_idx_bw_matches_reference() {
        // Sample the four boundaries from hwzip's reduce.c.
        assert_eq!(follower_idx_bw(0), 0);
        assert_eq!(follower_idx_bw(1), 1);
        assert_eq!(follower_idx_bw(2), 1);
        assert_eq!(follower_idx_bw(3), 2);
        assert_eq!(follower_idx_bw(4), 2);
        assert_eq!(follower_idx_bw(5), 3);
        assert_eq!(follower_idx_bw(8), 3);
        assert_eq!(follower_idx_bw(9), 4);
        assert_eq!(follower_idx_bw(16), 4);
        assert_eq!(follower_idx_bw(17), 5);
        assert_eq!(follower_idx_bw(32), 5);
    }

    #[test]
    fn bit_reader_reads_lsb_first() {
        // 0b10110011 0b11110000 → reading 4-bit groups gives 0x3, 0xB, 0x0, 0xF.
        let buf = [0b1011_0011u8, 0b1111_0000u8];
        let mut br = BitReader::new();
        assert_eq!(br.read_bits(&buf, 4).unwrap(), 0x3);
        assert_eq!(br.read_bits(&buf, 4).unwrap(), 0xB);
        assert_eq!(br.read_bits(&buf, 4).unwrap(), 0x0);
        assert_eq!(br.read_bits(&buf, 4).unwrap(), 0xF);
    }

    // The Reduce fixtures (raw payloads wrapped in this crate's 5-byte
    // container header) live alongside the integration tests. Pull them in
    // here so the unit tests can assert internal sliding-window invariants
    // that the public API does not expose. Only `ABC_REPEATED_R4` is used;
    // the rest are exercised by the integration suite, so silence
    // dead-code warnings for the unused fixture constants.
    #[allow(dead_code)]
    mod fixtures {
        include!("../../tests/zip_reduce_fixtures.in");
        // Re-export the one fixture the unit test needs as `pub`, since the
        // included declarations are private `const` items.
        pub(super) const ABC_REPEATED_R4_PUB: &[u8] = ABC_REPEATED_R4;
    }

    /// H6 regression: decoding a large, highly compressible stream must
    /// NOT retain the whole decompressed output in `self.out`. Before the
    /// sliding-window fix, `out` grew to the full attacker-controlled
    /// `uncomp_len` (here 66000 bytes; for adversarial headers up to
    /// ~4 GiB). Drain through a tiny output buffer and assert the live
    /// window stays bounded by the back-reference window plus margin,
    /// independent of total output length.
    #[test]
    fn sliding_window_bounds_retained_output() {
        let mut dec = Decoder::new();
        let mut buf = [0u8; 7];
        let mut total = 0usize;
        // The worst-case window we permit: keep (4*max_dist) + buffer_ahead
        // (4*max_dist) + one max match (~385) + one full input chunk's
        // worth of slack. max_dist for factor 4 is 0xFFF + 1 = 4096.
        let max_dist = ((1usize << 4) - 1) * 256 + 255 + 1;
        let window_cap = max_dist * 8 + 4096;

        let mut consumed = 0usize;
        loop {
            let (p, status) = {
                use crate::traits::RawDecoder;
                let r = dec
                    .raw_decode(&fixtures::ABC_REPEATED_R4_PUB[consumed..], &mut buf)
                    .unwrap();
                let s = r.done;
                (r, s)
            };
            consumed += p.consumed;
            total += p.written;
            // The invariant under test: live window never balloons to the
            // full output size.
            assert!(
                dec.out.len() <= window_cap,
                "retained window {} exceeded bound {} (OOM regression)",
                dec.out.len(),
                window_cap
            );
            if status {
                break;
            }
            if p.consumed == 0 && p.written == 0 {
                // No forward progress with input still pending → feed more
                // by looping (consumed slice shrinks) or finish.
                if consumed >= fixtures::ABC_REPEATED_R4_PUB.len() {
                    break;
                }
            }
        }
        assert_eq!(total, 66000, "decoded length mismatch");
    }

    /// Build a payload for `factor` whose follower sets are all empty, so
    /// every "next byte" is a plain 8-bit byte and the body can be written
    /// by hand: literals, `DLE 0` for a literal 0x90, and `DLE V [ext] W`
    /// matches (none if `matches` is false). Returns the payload and the
    /// bytes it decodes to. Matches only ever reach back into bytes this
    /// payload itself produced.
    fn handmade_payload(
        factor: u8,
        total: usize,
        matches: bool,
    ) -> (alloc::vec::Vec<u8>, alloc::vec::Vec<u8>) {
        let len_bits = 8 - factor as usize;
        let len_mask = (1usize << len_bits) - 1;
        let max_dist = ((1usize << factor) - 1) * 256 + 256;
        // 256 follower sets × a 6-bit zero count = 192 zero bytes.
        let mut payload = alloc::vec![0u8; 192];
        let mut plain: alloc::vec::Vec<u8> = alloc::vec::Vec::new();
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 24) as usize
        };
        while plain.len() < total {
            let room = total - plain.len();
            let r = next();
            if !matches || plain.len() < 16 || r % 3 == 0 || room < 3 {
                // Literal (0x90 needs the DLE escape).
                let b = (r >> 8) as u8;
                payload.push(b);
                if b == DLE_BYTE {
                    payload.push(0);
                }
                plain.push(b);
                continue;
            }
            // Match: V holds the high distance bits above a `len_bits`-bit
            // length field; distance = hi * 256 + W + 1.
            let dist = 1 + (next() % plain.len().min(max_dist));
            let len = (3 + next() % (len_mask + 200)).min(room);
            let (len_field, ext) = if len - 3 >= len_mask {
                (len_mask, Some((len - 3 - len_mask) as u8))
            } else {
                (len - 3, None)
            };
            let v = ((((dist - 1) >> 8) << len_bits) | len_field) as u8;
            if v == 0 {
                // `DLE 0` is the literal escape, not a match; skip.
                continue;
            }
            payload.push(DLE_BYTE);
            payload.push(v);
            if let Some(e) = ext {
                payload.push(e);
            }
            payload.push(((dist - 1) & 0xFF) as u8);
            for _ in 0..len {
                let b = plain[plain.len() - dist];
                plain.push(b);
            }
        }
        (payload, plain)
    }

    /// Decode `payload` with `dec` through `out_chunk`-sized output slices.
    fn drain_raw(dec: &mut Decoder, payload: &[u8], out_chunk: usize) -> alloc::vec::Vec<u8> {
        let mut got = alloc::vec::Vec::new();
        let mut buf = alloc::vec![0u8; out_chunk];
        let mut fed = 0usize;
        loop {
            let p = dec.raw_decode(&payload[fed..], &mut buf).unwrap();
            fed += p.consumed;
            got.extend_from_slice(&buf[..p.written]);
            if p.done {
                return got;
            }
            assert!(
                p.consumed > 0 || p.written > 0,
                "decoder stalled after {} bytes",
                got.len()
            );
        }
    }

    /// The raw decoder takes a `u64` length, so the stream position can
    /// pass 4 GiB. The absolute position counters used to be `usize`, which
    /// overflows there on 32-bit targets. Decoding 4 GiB in a test is not
    /// practical, so start a decoder as if it had already produced (and
    /// emitted, and dropped from its window) just under 4 GiB, and decode
    /// a payload that carries it across the boundary.
    #[test]
    fn raw_position_counters_cross_4gib() {
        const BASE: u64 = (1 << 32) - 3000;
        const N: usize = 8000;
        let (payload, plain) = handmade_payload(1, N, true);

        // Sanity: the handmade payload is what we think it is.
        let mut fresh = Decoder::raw(1, N as u64).unwrap();
        assert_eq!(drain_raw(&mut fresh, &payload, 4096), plain);

        for out_chunk in [1usize, 300, 4096] {
            let mut dec = Decoder::raw(1, BASE + N as u64).unwrap();
            dec.window_base = BASE;
            dec.emit_cursor = BASE;
            assert_eq!(
                drain_raw(&mut dec, &payload, out_chunk),
                plain,
                "out_chunk={out_chunk}"
            );
        }
    }

    /// One-shot, one input byte per call, and one output byte per call
    /// must all decode a large stream identically, for literal-only and
    /// match-heavy payloads at the smallest and largest window.
    #[test]
    fn large_streams_decode_the_same_in_any_chunking() {
        for (factor, n, matches) in [
            (1u8, 60_000usize, true),
            (4, 150_000, true),
            (4, 150_000, false),
        ] {
            let (payload, plain) = handmade_payload(factor, n, matches);
            let what = alloc::format!("factor={factor} matches={matches}");

            let mut dec = Decoder::raw(factor, n as u64).unwrap();
            assert!(
                drain_raw(&mut dec, &payload, n + 16) == plain,
                "{what} one-shot"
            );

            let mut dec = Decoder::raw(factor, n as u64).unwrap();
            assert!(
                drain_raw(&mut dec, &payload, 1) == plain,
                "{what} 1-byte output"
            );

            let mut dec = Decoder::raw(factor, n as u64).unwrap();
            let mut got = alloc::vec::Vec::new();
            let mut buf = alloc::vec![0u8; 4096];
            let mut done = false;
            for b in payload.chunks(1) {
                let mut input = b;
                loop {
                    let p = dec.raw_decode(input, &mut buf).unwrap();
                    input = &input[p.consumed..];
                    got.extend_from_slice(&buf[..p.written]);
                    done = p.done;
                    if done || p.written < buf.len() {
                        break;
                    }
                }
                if done {
                    break;
                }
            }
            while !done {
                let p = dec.raw_finish(&mut buf).unwrap();
                got.extend_from_slice(&buf[..p.written]);
                done = p.done;
            }
            assert!(got == plain, "{what} 1-byte input");
        }
    }

    /// The sliding window and the input buffer must be compacted in
    /// amortised steps, not on every token: dropping a byte or two off the
    /// front of a multi-kilobyte `Vec` per decoded token (or the consumed
    /// prefix off a large input buffer per call) moves the whole buffer
    /// each time. Count compactions and bytes moved instead of timing.
    #[test]
    fn window_and_input_compaction_is_amortised() {
        const N: usize = 150_000;
        let factor = 4u8;
        let max_dist = ((1usize << factor) - 1) * 256 + 256;
        let (payload, plain) = handmade_payload(factor, N, false);

        // All input in the first call, then one output byte per call: the
        // decoder advances about one token per call.
        let mut dec = Decoder::raw(factor, N as u64).unwrap();
        let mut got = alloc::vec::Vec::new();
        let mut buf = [0u8; 1];
        let mut fed = 0usize;
        let (mut window_drops, mut input_moved) = (0usize, 0usize);
        loop {
            let base = dec.window_base;
            // Input only ever enters `input_buf` here, so if the buffer is
            // shorter afterwards than "what it held plus what we fed", its
            // consumed prefix was dropped during this call.
            let held = dec.input_buf.len() + (payload.len() - fed);
            let p = dec.raw_decode(&payload[fed..], &mut buf).unwrap();
            fed += p.consumed;
            got.extend_from_slice(&buf[..p.written]);
            if dec.window_base != base {
                window_drops += 1;
                let dropped = (dec.window_base - base) as usize;
                assert!(dropped >= max_dist, "window dropped only {dropped} bytes");
            }
            if dec.input_buf.len() < held {
                // What is left was moved to the front.
                input_moved += dec.input_buf.len();
            }
            assert!(
                dec.out.len() <= max_dist * 8 + 4096,
                "window grew unbounded"
            );
            if p.done {
                break;
            }
        }
        assert!(got == plain);
        assert!(
            window_drops <= N / max_dist,
            "window compacted {window_drops} times for {N} bytes"
        );
        // Each compaction may move at most as many bytes as were consumed
        // since the previous one, so the total stays within the input size.
        assert!(
            input_moved <= payload.len(),
            "input compaction moved {input_moved} bytes for {} bytes of input",
            payload.len()
        );
    }
}
