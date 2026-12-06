//! LZMA (Lempel–Ziv–Markov chain Algorithm).
//!
//! This build ships **both an encoder and a decoder** for the legacy `.lzma`
//! (alone) format, and for LZMA entry data in ZIP archives (method 14, see
//! below). The encoder produces a stream that round-trips through
//! our own decoder and decompresses cleanly with external implementations
//! (Python's stdlib `lzma`, XZ Utils, 7-Zip, etc.).
//!
//! Wire format (legacy "alone"):
//! - 1 byte properties (`pp*9*5 + pp*5 + lc`, where `pb`, `lp`, `lc` are the
//!   three LZMA parameters in `0..=4`, `0..=4`, `0..=8`).
//! - 4 bytes little-endian dictionary size.
//! - 8 bytes little-endian uncompressed size; `0xFFFF_FFFF_FFFF_FFFF` means
//!   "unknown" — the stream is terminated by an explicit end-of-stream marker.
//! - The remainder of the input is a range-coded LZMA payload.
//!
//! ZIP method 14 (APPNOTE.TXT §5.8) frames the same payload differently:
//! 2 bytes LZMA SDK version, 2 bytes LE properties size (5), the 5
//! properties bytes (props byte + dictionary size), then the range-coded
//! payload. There is no size field: the uncompressed size is in the ZIP
//! header, and general-purpose flag bit 1 says the stream ends with an
//! end-of-stream marker. [`Decoder::zip`] / [`Decoder::zip_from_gp_flags`]
//! read this form and [`Encoder::zip`] writes it, with or without the
//! marker ([`Encoder::eos_marker`] gives the flag bit to set). Parsing the
//! ZIP headers is out of scope; these work on the entry's stored bytes.
//!
//! ```
//! use compcol::lzma::{Decoder, Encoder, EncoderConfig};
//! use compcol::{Decoder as _, Encoder as _, Status};
//!
//! let data = b"hello hello hello";
//! let mut enc = Encoder::zip(EncoderConfig::default(), false);
//! let gp_flags: u16 = if enc.eos_marker() { 0x0002 } else { 0 };
//! let mut entry = vec![0u8; 256];
//! let (p, _) = enc.encode(data, &mut entry).unwrap();
//! let mut n = p.written;
//! let (p, _) = enc.finish(&mut entry[n..]).unwrap();
//! n += p.written;
//!
//! let mut dec = Decoder::zip_from_gp_flags(gp_flags, Some(data.len() as u64));
//! let mut out = vec![0u8; 64];
//! let (p1, _) = dec.decode(&entry[..n], &mut out).unwrap();
//! let (p2, status) = dec.finish(&mut out[p1.written..]).unwrap();
//! assert_eq!(status, Status::StreamEnd);
//! assert_eq!(&out[..p1.written + p2.written], data);
//! ```
//!
//! References: 7-Zip / lzma-sdk source (well-commented C reference) and
//! `xz-utils` (`liblzma/lz/`, `liblzma/rangecoder/`).
//!
//! Streaming model: the decoder copies compressed input into a small
//! internal `Vec<u8>` a bounded piece at a time. Each call drains as much of
//! the caller's output as possible by attempting LZMA "packets" (a literal
//! or a match). A packet is only started once enough input is buffered for
//! the largest possible packet; otherwise the codec asks for more input on
//! the next call (`finish` lifts that gate). Input the range decoder has not
//! read when the output fills up or the stream ends is left unconsumed, so
//! the buffer stays small whatever the size of the caller's slices.
//!
//! End of stream: `decode` returns `StreamEnd` once the end marker has been
//! read or the declared size has been reached, and consumes nothing after
//! that. A `.lzma` stream with a declared size may still carry an end
//! marker; it is read too. Any other data past the declared size is
//! [`Error::Corrupt`]. Because a packet needs up to 20 bytes of lookahead,
//! a stream whose last bytes arrive without anything following them ends in
//! `finish` rather than in `decode`.
//!
//! Memory: the decoder's one large allocation is the dictionary, whose size
//! the stream's header declares (up to 4 GiB − 1). [`DecoderConfig`] bounds
//! it: a header declaring more than
//! [`max_dict_size`](DecoderConfig::max_dict_size) (64 MiB by default, what
//! `xz --format=lzma -9` writes) is [`Error::Unsupported`]. The dictionary
//! is grown as output is produced, so a stream costs at most the smaller of
//! its declared dictionary and its decoded length.
//!
//! Contiguous output: when the whole result goes into one buffer, the
//! decoder can use that buffer as its history and allocate no dictionary at
//! all — [`Decoder`] implements [`ContiguousDecoder`]
//! (`decode_contiguous` / `finish_contiguous`) for both framings. The same
//! streams are accepted and rejected as with `decode` / `finish`, except
//! that `max_dict_size` is not applied: with no dictionary there is nothing
//! for it to bound. See the notes on that implementation.
//!
//! The encoder lives in the private `encoder` submodule. It accumulates input into a buffer and
//! emits the entire compressed stream on `finish` — LZMA's range coder
//! prevents a true byte-streaming output, and full-buffer encoding is by far
//! the simplest correct strategy.

extern crate alloc;
use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Algorithm, ContiguousDecoder, Progress, RawDecoder, RawProgress, Status};

mod encoder;
pub(crate) mod engine;
pub(crate) mod kernel;
pub(crate) mod match_finder;
pub use encoder::{Encoder, EncoderConfig};
use kernel::{Limits, LzmaDec, Props, Stop, Window, run_contiguous, run_window};

// ─── algorithm marker ────────────────────────────────────────────────────

/// Zero-sized marker type implementing [`Algorithm`] for legacy `.lzma`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Lzma;

impl Algorithm for Lzma {
    const NAME: &'static str = "lzma";
    type Encoder = Encoder;
    type Decoder = Decoder;
    type EncoderConfig = EncoderConfig;
    type DecoderConfig = DecoderConfig;
    fn encoder_with(c: Self::EncoderConfig) -> Encoder {
        Encoder::with_config(c)
    }
    fn decoder_with(c: DecoderConfig) -> Decoder {
        Decoder::with_config(c)
    }
}

// ─── decoder configuration ───────────────────────────────────────────────

/// Default [`DecoderConfig::max_dict_size`]: 64 MiB, the dictionary
/// `xz --format=lzma -9` writes.
pub const DEFAULT_MAX_DICT_SIZE: u64 = 64 * 1024 * 1024;

/// Largest dictionary a [`DecoderConfig`] can allow: what the header's
/// 32-bit dictionary size field can express (4 GiB − 1), or the largest
/// allocation the target supports if that is smaller (2 GiB − 1 on 32-bit
/// targets). Higher [`DecoderConfig::max_dict_size`] values mean this.
pub const MAX_DICT_SIZE: u64 = if (isize::MAX as u64) < u32::MAX as u64 {
    isize::MAX as u64
} else {
    u32::MAX as u64
};

/// Smallest dictionary the decoder works with; a header (or a limit) asking
/// for less is treated as asking for this, as in the LZMA SDK.
const MIN_DICT_SIZE: u64 = 4096;

/// Decoder tunables, for `.lzma` streams and ZIP method-14 entries alike.
///
/// The dictionary (the sliding window of decoded history) is the decoder's
/// only large allocation, and its size comes from the stream's header, so
/// this limit is the decoder's memory budget. A header declaring a larger
/// dictionary is rejected with [`Error::Unsupported`] as soon as it has been
/// read, before any data is decoded.
///
/// The dictionary is allocated as output is produced, not when the header is
/// read: a stream costs the smaller of its declared dictionary size and the
/// bytes it has decoded to so far, so raising the limit does not by itself
/// make small streams expensive.
///
/// The limit applies to [`decode`](crate::Decoder::decode) /
/// [`finish`](crate::Decoder::finish). Decoding through
/// [`ContiguousDecoder`] allocates no dictionary, so the limit is not
/// applied there.
///
/// ```
/// use compcol::lzma::{Decoder, DecoderConfig};
///
/// // Accept the 1 GiB dictionaries of `xz --format=lzma --lzma1=dict=1GiB`.
/// let dec = Decoder::with_config(DecoderConfig::with_max_dict_size(1 << 30));
/// assert_eq!(dec.max_dict_size(), 1 << 30);
/// // Or keep a memory-constrained ZIP reader to 8 MiB per entry.
/// let dec = Decoder::zip(false, Some(1234)).with_max_dict_size(8 << 20);
/// assert_eq!(dec.max_dict_size(), 8 << 20);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderConfig {
    /// Largest dictionary size (in bytes) a stream's header may declare.
    /// Defaults to [`DEFAULT_MAX_DICT_SIZE`] (64 MiB). Values below 4 KiB
    /// are treated as 4 KiB and values above [`MAX_DICT_SIZE`] as
    /// [`MAX_DICT_SIZE`].
    pub max_dict_size: u64,
}

impl DecoderConfig {
    /// The default configuration: a [`DEFAULT_MAX_DICT_SIZE`] limit.
    pub const fn new() -> Self {
        Self {
            max_dict_size: DEFAULT_MAX_DICT_SIZE,
        }
    }

    /// Configuration accepting dictionaries of up to `bytes` bytes.
    pub const fn with_max_dict_size(bytes: u64) -> Self {
        Self {
            max_dict_size: bytes,
        }
    }

    /// The limit actually applied: `max_dict_size` brought into
    /// `4 KiB..=MAX_DICT_SIZE`.
    const fn effective_max_dict_size(self) -> u64 {
        if self.max_dict_size < MIN_DICT_SIZE {
            MIN_DICT_SIZE
        } else if self.max_dict_size > MAX_DICT_SIZE {
            MAX_DICT_SIZE
        } else {
            self.max_dict_size
        }
    }
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self::new()
    }
}

// ─── LZMA constants ──────────────────────────────────────────────────────
//
// Shared by the decoder kernel and the encoder engine.

const STATES: usize = 12;
const LIT_STATES: usize = 7;
const POS_STATES_MAX: usize = 1 << 4;

const LEN_LOW_BITS: u32 = 3;
const LEN_LOW_SYMBOLS: usize = 1 << LEN_LOW_BITS;
const LEN_MID_BITS: u32 = 3;
const LEN_MID_SYMBOLS: usize = 1 << LEN_MID_BITS;
const LEN_HIGH_BITS: u32 = 8;
const LEN_HIGH_SYMBOLS: usize = 1 << LEN_HIGH_BITS;

const MATCH_LEN_MIN: u32 = 2;

const DIST_STATES: usize = 4;
const DIST_SLOT_BITS: u32 = 6;
const DIST_SLOTS: usize = 1 << DIST_SLOT_BITS;
const DIST_MODEL_START: u32 = 4;
const DIST_MODEL_END: u32 = 14;
const FULL_DISTANCES_BITS: u32 = DIST_MODEL_END / 2;
const FULL_DISTANCES: usize = 1 << FULL_DISTANCES_BITS;
const ALIGN_BITS: u32 = 4;
const ALIGN_SIZE: usize = 1 << ALIGN_BITS;

const RC_BIT_MODEL_TOTAL_BITS: u32 = 11;
const RC_BIT_MODEL_TOTAL: u32 = 1 << RC_BIT_MODEL_TOTAL_BITS;
const RC_MOVE_BITS: u32 = 5;
const RC_TOP_VALUE: u32 = 0x0100_0000;
const PROB_INIT: u16 = (RC_BIT_MODEL_TOTAL / 2) as u16;

// State transitions per LZMA spec: each "packet" advances the state machine
// according to whether the packet was a literal, a new match, a long-rep,
// or a short-rep, with the previous state influencing the destination.

const fn state_after_literal(s: usize) -> usize {
    // 0..=3 → 0; 4..=9 → s-3; 10..=11 → s-6
    if s <= 3 {
        0
    } else if s <= 9 {
        s - 3
    } else {
        s - 6
    }
}

const fn state_after_match(s: usize) -> usize {
    if s < LIT_STATES { 7 } else { 10 }
}

const fn state_after_rep(s: usize) -> usize {
    if s < LIT_STATES { 8 } else { 11 }
}

const fn state_after_short_rep(s: usize) -> usize {
    if s < LIT_STATES { 9 } else { 11 }
}

// ─── streaming constants ─────────────────────────────────────────────────

/// Worst-case number of input bytes a single LZMA packet may consume from
/// the range decoder. Matches `LZMA_REQUIRED_INPUT_MAX` in the 7-Zip
/// reference SDK. Used to gate streaming decode attempts: a packet is only
/// started once we have at least this much forward input, otherwise the
/// decoder waits for the next call.
const REQUIRED_INPUT_MAX: usize = 20;

/// Threshold at which the consumed prefix of `Decoder::buf` is dropped.
/// Compacting on every call would memmove the buffered tail each time.
/// Input is absorbed `ABSORB_CHUNK` bytes at a time, so at most that much
/// is moved per `COMPACT_THRESHOLD` bytes consumed and the buffer never
/// holds more than about the sum of the two.
const COMPACT_THRESHOLD: usize = 64 * 1024;

// ─── public streaming decoder ───────────────────────────────────────────

/// The decoding state of a stream whose header has been read and whose
/// range coder has been started.
struct Active {
    dec: LzmaDec,
    /// The stream's dictionary size (at least `MIN_DICT_SIZE`): how far
    /// back a match may reach, wherever the history is kept.
    dict_size: usize,
    /// Bytes produced so far.
    output_pos: u64,
    /// Where decoding stops: the declared size, or `None` for "until the
    /// end marker".
    uncompressed_size: Option<u64>,
    /// The declared size (`.lzma` header field or ZIP entry size), when
    /// known. The stream must end at exactly this many bytes, by the
    /// marker or by reaching the size.
    expected_len: Option<u64>,
    /// The end marker was read, or the declared size reached: what is left
    /// is the range coder's final check.
    finished: bool,
}

#[derive(Default)]
enum HeaderState {
    #[default]
    Empty,
    /// Header parsed, range coder not yet initialised.
    HeaderParsed {
        props: Props,
        dict_size: u32,
        uncompressed_size: u64,
    },
    /// Range coder initialised; main loop active.
    Active(Box<Active>),
    /// Stream finished cleanly.
    Done,
}

/// Streaming LZMA decoder: legacy `.lzma` (alone) streams by default, or
/// ZIP method-14 entry data with [`Decoder::zip`].
///
/// Copies compressed input into a small internal buffer in bounded pieces
/// and decodes as many packets as the output has room for; a packet is only
/// attempted once enough input for the largest possible packet is buffered
/// (or `finish` was called).
///
/// When the stream ends inside a [`decode`](crate::Decoder::decode) call
/// the decoder returns `StreamEnd` and leaves the bytes after the stream
/// unconsumed (except for up to 20 bytes taken by earlier calls when the
/// input arrives in very small pieces). Later `decode` calls consume
/// nothing and return `StreamEnd` again.
pub struct Decoder {
    /// Compressed input buffer. Bounded pieces of the caller's input are
    /// appended here and the front prefix is dropped once the range decoder
    /// has moved well past it.
    buf: Vec<u8>,
    header_state: HeaderState,
    /// ZIP method-14 framing, set by [`Decoder::zip`]; `None` for `.lzma`.
    zip: Option<ZipParams>,
    /// Buffered bytes the range decoder had not read when the stream ended.
    leftover: usize,
    /// Largest dictionary size a header may declare (already brought into
    /// `MIN_DICT_SIZE..=MAX_DICT_SIZE`).
    max_dict_size: u64,
    /// The header declared a dictionary over `max_dict_size`: every call
    /// returns [`Error::Unsupported`] until `reset`.
    over_limit: bool,
    /// What the dictionary had grown to when the stream ended (it is freed
    /// then); only read by [`Decoder::dict_allocated`].
    dict_at_end: usize,
    /// Which of the two decode paths this stream is on; fixed by the first
    /// call after a reset.
    mode: Mode,
    /// The dictionary of the streaming path. Never allocated on the
    /// contiguous path.
    window: Window,
    /// Contiguous path: bytes written since the last reset, which is what
    /// the caller's `filled` must be.
    contig_filled: usize,
}

/// The decode path a stream is on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Not fed yet.
    Unset,
    /// [`decode`](crate::Decoder::decode) / [`finish`](crate::Decoder::finish):
    /// history in the decoder's own window.
    Windowed,
    /// [`ContiguousDecoder`]: history in the caller's buffer.
    Contiguous,
}

/// Out-of-band parameters of a ZIP method-14 entry.
#[derive(Clone, Copy)]
struct ZipParams {
    eos_marker: bool,
    uncompressed_len: Option<u64>,
}

/// ZIP entry header: 2 bytes SDK version, 2 bytes LE properties size (5),
/// then the 5 properties bytes.
const ZIP_HEADER_LEN: usize = 9;

/// Bytes of caller input copied into `buf` per step, so `buf` stays small
/// and the bytes past the end of the stream can be handed back unconsumed.
const ABSORB_CHUNK: usize = 4096;

/// Where a call's decoded bytes go: the streaming path's window plus the
/// caller's output, or the caller's contiguous buffer.
enum Sink<'a> {
    /// `out[written..]` is room; every byte also goes to the window.
    Window {
        win: &'a mut Window,
        out: &'a mut [u8],
        written: usize,
    },
    /// `out[..pos]` is the stream decoded so far.
    Contiguous { out: &'a mut [u8], pos: usize },
}

impl Sink<'_> {
    /// Bytes that can still be written during this call.
    fn room(&self) -> usize {
        match self {
            Sink::Window { out, written, .. } => out.len() - written,
            Sink::Contiguous { out, pos } => out.len() - pos,
        }
    }

    /// Whether a decode call stops as soon as the output has no room left
    /// (the streaming path: the caller drains and calls again), or only
    /// once a decoded byte actually has nowhere to go (the contiguous path,
    /// where "full" asks the caller to reallocate: a buffer of exactly the
    /// decoded size must be enough to reach the end of the stream).
    fn stop_when_full(&self) -> bool {
        matches!(self, Sink::Window { .. })
    }

    /// Bytes allocated for history.
    fn allocated(&self) -> usize {
        match self {
            Sink::Window { win, .. } => win.allocated(),
            Sink::Contiguous { .. } => 0,
        }
    }

    /// Decode into this sink; returns the bytes written and why it stopped.
    fn run(
        &mut self,
        dec: &mut LzmaDec,
        input: &[u8],
        dict_size: usize,
        lim: &Limits,
    ) -> (usize, Result<Stop, Error>) {
        match self {
            Sink::Window { win, out, written } => {
                let before = *written;
                let r = run_window(dec, input, win, out, written, lim);
                (*written - before, r)
            }
            Sink::Contiguous { out, pos } => {
                let before = *pos;
                let end = out.len();
                let r = run_contiguous(dec, input, out, pos, 0, end, dict_size, lim);
                (*pos - before, r)
            }
        }
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// Decoder for a legacy `.lzma` (alone) stream with its 13-byte header,
    /// with the default [`DecoderConfig`]: streams declaring a dictionary
    /// larger than [`DEFAULT_MAX_DICT_SIZE`] (64 MiB) are rejected with
    /// [`Error::Unsupported`].
    pub const fn new() -> Self {
        Self::with_config(DecoderConfig::new())
    }

    /// Decoder for a legacy `.lzma` (alone) stream with an explicit
    /// [`DecoderConfig`] (the dictionary size limit).
    pub const fn with_config(config: DecoderConfig) -> Self {
        Self {
            buf: Vec::new(),
            header_state: HeaderState::Empty,
            zip: None,
            leftover: 0,
            max_dict_size: config.effective_max_dict_size(),
            over_limit: false,
            dict_at_end: 0,
            mode: Mode::Unset,
            window: Window::new(1),
            contig_filled: 0,
        }
    }

    /// Set the largest dictionary size a stream's header may declare, as
    /// [`DecoderConfig::max_dict_size`] does; chainable after any
    /// constructor, e.g. `Decoder::zip(false, len).with_max_dict_size(n)`.
    /// A header declaring more is rejected with [`Error::Unsupported`]
    /// (except when decoding through [`ContiguousDecoder`], which has no
    /// dictionary to limit). `reset` keeps the limit.
    ///
    /// Meant for a decoder that has not been fed yet: it does not
    /// reconsider a header that has already been read.
    pub const fn with_max_dict_size(mut self, bytes: u64) -> Self {
        self.max_dict_size = DecoderConfig::with_max_dict_size(bytes).effective_max_dict_size();
        self
    }

    /// The dictionary size limit in effect, in bytes: the configured
    /// [`DecoderConfig::max_dict_size`] brought into
    /// `4 KiB..=`[`MAX_DICT_SIZE`].
    pub const fn max_dict_size(&self) -> u64 {
        self.max_dict_size
    }

    /// Bytes allocated for the dictionary of the current stream so far (it
    /// only grows; once the stream has ended, what it had grown to).
    /// Always 0 for a stream decoded through [`ContiguousDecoder`]. For
    /// tests of the allocation behaviour; not part of the stable API.
    #[doc(hidden)]
    pub fn dict_allocated(&self) -> usize {
        match &self.header_state {
            HeaderState::Active(_) => self.window.allocated(),
            HeaderState::Done => self.dict_at_end,
            _ => 0,
        }
    }

    /// Decoder for the data of a ZIP entry stored with method 14 (LZMA):
    /// a 4-byte header (SDK version, properties size), the 5 LZMA
    /// properties bytes, then the range-coded stream. ZIP headers are not
    /// parsed here; feed the entry's stored bytes.
    ///
    /// `eos_marker` is general-purpose flag bit 1: the stream ends with an
    /// end-of-stream marker. `uncompressed_len` is the entry's size, when
    /// known.
    ///
    /// - marker and size: decode `uncompressed_len` bytes, then require the
    ///   marker.
    /// - size only: stop after `uncompressed_len` bytes (a marker right
    ///   after them is read too).
    /// - marker only, or neither: decode until the marker.
    ///
    /// A marker before the declared size, or data past it (a literal, or a
    /// match that runs over it), is [`Error::Corrupt`]. When the stream ends inside a
    /// [`decode`](crate::Decoder::decode) call the decoder returns
    /// `StreamEnd` and leaves the bytes after the entry unconsumed (except
    /// for up to 20 bytes taken by earlier calls when the input arrives in
    /// very small pieces). `reset` keeps these settings.
    ///
    /// The dictionary size in the entry's properties is checked against the
    /// default [`DecoderConfig`] limit ([`DEFAULT_MAX_DICT_SIZE`]); use
    /// [`zip_with_config`](Self::zip_with_config) or chain
    /// [`with_max_dict_size`](Self::with_max_dict_size) to change it.
    pub const fn zip(eos_marker: bool, uncompressed_len: Option<u64>) -> Self {
        Self::zip_with_config(eos_marker, uncompressed_len, DecoderConfig::new())
    }

    /// Same as [`Decoder::zip`], with an explicit [`DecoderConfig`] (the
    /// dictionary size limit).
    pub const fn zip_with_config(
        eos_marker: bool,
        uncompressed_len: Option<u64>,
        config: DecoderConfig,
    ) -> Self {
        let mut d = Self::with_config(config);
        d.zip = Some(ZipParams {
            eos_marker,
            uncompressed_len,
        });
        d
    }

    /// Same as [`Decoder::zip`], taking the marker flag from a ZIP entry's
    /// general-purpose bit flag word (bit 1; other bits are ignored).
    pub const fn zip_from_gp_flags(gp_flags: u16, uncompressed_len: Option<u64>) -> Self {
        Self::zip(gp_flags & 0b10 != 0, uncompressed_len)
    }

    /// Parse the header and initialise the range coder from `buf` as far
    /// as the buffered bytes allow. Returns `true` once the main loop can
    /// run (or the stream is already done).
    fn start(&mut self, sink: &mut Sink<'_>) -> Result<bool, Error> {
        // ── header parsing ────────────────────────────────────────────
        if matches!(self.header_state, HeaderState::Empty) {
            let header_len = if self.zip.is_some() {
                ZIP_HEADER_LEN
            } else {
                13
            };
            if self.buf.len() < header_len {
                return Ok(false);
            }
            // ZIP: bytes 0..2 are the SDK version (informational), 2..4
            // the properties size, which must be 5.
            let p = if self.zip.is_some() {
                if u16::from_le_bytes([self.buf[2], self.buf[3]]) != 5 {
                    return Err(Error::BadHeader);
                }
                4
            } else {
                0
            };
            // The real LZMA constraint lc + lp <= 4 (as in LZMA2) is
            // enforced too: without it a 13-byte header with lc=8,lp=4
            // would size the literal table at 0x300 << 12 ≈ 6.3 MB, an
            // over-allocation from tiny input.
            let props = Props::parse(self.buf[p]).map_err(|_| Error::BadHeader)?;
            let dict_size = u32::from_le_bytes([
                self.buf[p + 1],
                self.buf[p + 2],
                self.buf[p + 3],
                self.buf[p + 4],
            ]);
            let uncompressed_size = if self.zip.is_some() {
                u64::MAX
            } else {
                u64::from_le_bytes([
                    self.buf[5],
                    self.buf[6],
                    self.buf[7],
                    self.buf[8],
                    self.buf[9],
                    self.buf[10],
                    self.buf[11],
                    self.buf[12],
                ])
            };
            // The dictionary is this decoder's memory budget: refuse a
            // stream that asks for more than the caller allowed, rather
            // than decode it with a smaller window and fail on the first
            // match that reaches further back.
            // (The contiguous path allocates no dictionary, so the limit
            // has nothing to bound there and is not applied.)
            if self.mode != Mode::Contiguous && dict_size as u64 > self.max_dict_size {
                self.over_limit = true;
                self.buf = Vec::new();
                return Err(Error::Unsupported);
            }
            self.buf.drain(0..header_len);
            self.header_state = HeaderState::HeaderParsed {
                props,
                dict_size,
                uncompressed_size,
            };
        }

        // ── range decoder init ────────────────────────────────────────
        if let HeaderState::HeaderParsed {
            props,
            dict_size,
            uncompressed_size,
        } = self.header_state
        {
            // `unc` caps the output; `expected` is the size the stream
            // must end at.
            let (unc, expected) = match self.zip {
                None if uncompressed_size == u64::MAX => (None, None),
                None => (Some(uncompressed_size), Some(uncompressed_size)),
                Some(z) if z.eos_marker => (None, z.uncompressed_len),
                Some(z) => (z.uncompressed_len, z.uncompressed_len),
            };
            // On the streaming path at most `max_dict_size` (checked when
            // the header was parsed), which is an allocatable size; nothing
            // is allocated for it here, the window grows with the output.
            // On the contiguous path any 32-bit value, used only to bound
            // match distances.
            let dict_size_eff = (dict_size as u64).max(MIN_DICT_SIZE) as usize;
            let mut dec = LzmaDec::new(props);
            // Try to initialise; if not enough bytes yet, stay in HeaderParsed.
            if !dec.init_range(&self.buf)? {
                return Ok(false);
            }
            if let Sink::Window { win, .. } = sink {
                **win = Window::new(dict_size_eff);
            }
            self.buf.drain(0..dec.in_pos);
            dec.in_pos = 0;
            self.header_state = HeaderState::Active(Box::new(Active {
                dec,
                dict_size: dict_size_eff,
                output_pos: 0,
                uncompressed_size: unc,
                expected_len: expected,
                finished: false,
            }));
        }
        Ok(true)
    }

    /// The decode call of both paths and both framings: copies input in
    /// bounded chunks and hands back the bytes the range decoder did not
    /// read when it stops for a full output buffer or at the end of the
    /// stream. Once the stream has ended nothing more is consumed. Returns
    /// the input bytes consumed and whether the stream has ended; what was
    /// written is in the sink.
    fn absorb_decode(&mut self, input: &[u8], sink: &mut Sink<'_>) -> Result<(usize, bool), Error> {
        if self.over_limit {
            return Err(Error::Unsupported);
        }
        if matches!(self.header_state, HeaderState::Done) {
            return Ok((0, true));
        }
        let mut taken = 0usize;
        loop {
            let take = (input.len() - taken).min(ABSORB_CHUNK);
            self.buf.extend_from_slice(&input[taken..taken + take]);
            taken += take;
            if self.start(sink)? {
                self.drain_output(sink, false)?;
            }
            let done = matches!(self.header_state, HeaderState::Done);
            let pending = match &self.header_state {
                HeaderState::Active(a) => a.dec.has_pending(),
                _ => false,
            };
            let full = (sink.stop_when_full() && sink.room() == 0) || pending;
            if !done && !full && taken < input.len() {
                continue;
            }
            // Hand back what the range decoder did not read (only bytes
            // from this call can be returned).
            let unread = match &self.header_state {
                HeaderState::Done => self.leftover,
                HeaderState::Active(a) if full => self.buf.len() - a.dec.in_pos,
                _ => 0,
            };
            let give = unread.min(taken);
            self.buf.truncate(self.buf.len() - give);
            if done {
                self.leftover -= give;
            }
            return Ok((taken - give, done));
        }
    }

    /// The finish call of both paths. Returns whether the stream has ended;
    /// what was written is in the sink.
    fn finish_into(&mut self, sink: &mut Sink<'_>) -> Result<bool, Error> {
        if self.over_limit {
            return Err(Error::Unsupported);
        }
        let room = sink.room();
        // Drain whatever we can with at_eof=true so the streaming gate is
        // disabled and any genuine short read errors with UnexpectedEnd.
        self.drain_output(sink, true)?;

        match &self.header_state {
            HeaderState::Done => Ok(true),
            HeaderState::Active(a) => {
                let no_pending = !a.dec.has_pending();
                let target_met = match a.uncompressed_size {
                    Some(t) => a.output_pos >= t,
                    None => a.finished,
                };
                if target_met && no_pending {
                    self.dict_at_end = sink.allocated();
                    self.header_state = HeaderState::Done;
                    Ok(true)
                } else if no_pending && sink.room() == room && room > 0 {
                    // Genuinely stuck: the output buffer had room, no
                    // packet could be decoded, and we have no buffered
                    // bytes to flush. The stream must be truncated.
                    Err(Error::UnexpectedEnd)
                } else {
                    Ok(false)
                }
            }
            _ => Err(Error::UnexpectedEnd),
        }
    }

    /// Drive the decoder, writing to `sink`, until the output is full, the
    /// stream is done, or more input is needed.
    ///
    /// `at_eof` (from `finish`) lifts the input gate: packets are attempted
    /// with fewer than `REQUIRED_INPUT_MAX` bytes buffered, and running out
    /// partway is [`Error::UnexpectedEnd`].
    fn drain_output(&mut self, sink: &mut Sink<'_>, at_eof: bool) -> Result<(), Error> {
        let HeaderState::Active(a) = &mut self.header_state else {
            return Ok(());
        };
        loop {
            if !a.finished {
                // Drop the consumed prefix of `buf` once it has grown
                // large enough that the memmove is amortised.
                if a.dec.in_pos >= COMPACT_THRESHOLD {
                    self.buf.drain(0..a.dec.in_pos);
                    a.dec.in_pos = 0;
                }
                let lim = Limits {
                    margin: if at_eof { 0 } else { REQUIRED_INPUT_MAX },
                    hard_left: match a.expected_len {
                        Some(t) => t.saturating_sub(a.output_pos),
                        None => u64::MAX,
                    },
                    stop_at_limit: a.uncompressed_size.is_some(),
                    exact_end: a.expected_len.is_some(),
                    marker_ok: true,
                    decode_when_full: true,
                };
                let (n, r) = sink.run(&mut a.dec, &self.buf, a.dict_size, &lim);
                a.output_pos += n as u64;
                match r? {
                    Stop::Input | Stop::Full => return Ok(()),
                    Stop::Limit | Stop::Marker => a.finished = true,
                }
            }
            // Read the stream's last byte and check the coder ended
            // cleanly, so consumption is exact.
            match a.dec.finish_range(&self.buf, at_eof)? {
                None => return Ok(()),
                Some(true) => {}
                Some(false) if a.uncompressed_size.is_some() => {
                    // Size reached but the coder has not ended: an end
                    // marker may follow even though the header (or ZIP
                    // flag) did not say so. Read it (anything else past
                    // the size is an error).
                    a.uncompressed_size = None;
                    a.finished = false;
                    continue;
                }
                Some(false) => return Err(Error::Corrupt),
            }
            self.leftover = self.buf.len() - a.dec.in_pos;
            self.dict_at_end = sink.allocated();
            self.header_state = HeaderState::Done;
            return Ok(());
        }
    }

    /// Whether the stream is on the other decode path than `mode`.
    fn on_other_path(&self, mode: Mode) -> bool {
        self.mode != Mode::Unset && self.mode != mode
    }

    /// Run `f` with the streaming path's sink over `output`; returns its
    /// result and the bytes written.
    fn with_window<R>(
        &mut self,
        output: &mut [u8],
        f: impl FnOnce(&mut Self, &mut Sink<'_>) -> Result<R, Error>,
    ) -> Result<(R, usize), Error> {
        if self.on_other_path(Mode::Windowed) {
            return Err(Error::Unsupported);
        }
        self.mode = Mode::Windowed;
        // The window moves into the sink for the call (a few words, no
        // allocation) and back afterwards.
        let mut win = core::mem::replace(&mut self.window, Window::new(1));
        let mut sink = Sink::Window {
            win: &mut win,
            out: output,
            written: 0,
        };
        let r = f(self, &mut sink);
        let written = match sink {
            Sink::Window { written, .. } => written,
            Sink::Contiguous { .. } => 0,
        };
        // The dictionary is not needed once the stream has ended.
        if !matches!(self.header_state, HeaderState::Done) {
            self.window = win;
        }
        Ok((r?, written))
    }

    /// Same for the contiguous path, after checking the caller's `filled`.
    fn with_contiguous<R>(
        &mut self,
        output: &mut [u8],
        filled: usize,
        f: impl FnOnce(&mut Self, &mut Sink<'_>) -> Result<R, Error>,
    ) -> Result<(R, usize), Error> {
        if self.on_other_path(Mode::Contiguous)
            || filled > output.len()
            || filled != self.contig_filled
        {
            return Err(Error::Unsupported);
        }
        self.mode = Mode::Contiguous;
        let mut sink = Sink::Contiguous {
            out: output,
            pos: filled,
        };
        let r = f(self, &mut sink);
        let pos = match sink {
            Sink::Contiguous { pos, .. } => pos,
            Sink::Window { .. } => filled,
        };
        // Kept in step with the decoder's position even when the call
        // fails, so a later call can never read history that is not there.
        self.contig_filled = pos;
        Ok((r?, pos - filled))
    }
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        let ((consumed, done), written) =
            self.with_window(output, |d, sink| d.absorb_decode(input, sink))?;
        Ok(RawProgress {
            consumed,
            written,
            done,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        let (done, written) = self.with_window(output, |d, sink| d.finish_into(sink))?;
        Ok(RawProgress {
            consumed: 0,
            written,
            done,
        })
    }

    fn raw_reset(&mut self) {
        self.buf.clear();
        self.header_state = HeaderState::Empty;
        self.leftover = 0;
        self.over_limit = false;
        self.dict_at_end = 0;
        self.mode = Mode::Unset;
        self.window = Window::new(1);
        self.contig_filled = 0;
    }
}

/// Decoding into one buffer that holds the whole result, with no dictionary
/// of the decoder's own: see [`ContiguousDecoder`] for the contract.
///
/// Both the `.lzma` and the ZIP method-14 decoders work this way, and
/// everything about the input side is the same as for
/// [`decode`](crate::Decoder::decode) / [`finish`](crate::Decoder::finish):
/// what is consumed, when `StreamEnd` is reported, the end-marker and
/// declared-size rules, and which streams are rejected with which error.
/// A match may reach back as far as the dictionary size in the header and
/// no further, even though the bytes before that are still in `output`.
///
/// What differs:
///
/// * **No dictionary is allocated**, whatever the header declares; the
///   decoder keeps only its probability tables (tens of kilobytes) and a
///   small input buffer.
/// * **[`max_dict_size`](DecoderConfig::max_dict_size) is not applied.**
///   The limit is a memory budget for the dictionary, and there is none
///   here: a header declaring a 4 GiB dictionary is decoded like any
///   other, at no extra cost. What bounds memory in this mode is the
///   buffer the caller chooses to provide.
/// * A stream is on one path or the other from its first call until
///   [`reset`](crate::Decoder::reset). Calling `decode`, `finish` or
///   [`discard_output`](crate::Decoder::discard_output) on a stream begun
///   with these methods, or the reverse, is [`Error::Unsupported`], as is
///   a `filled` that exceeds `output.len()` or is not the number of bytes
///   these methods have written since the last reset. Such a call changes
///   nothing; the stream can go on with correct calls.
/// * [`Status::OutputFull`] is returned only when a decoded byte has
///   nowhere to go, not as soon as `output` is full: a buffer of exactly
///   the decoded size reaches `StreamEnd` without being grown.
///
/// ```
/// use compcol::lzma::{Decoder, Encoder};
/// use compcol::{ContiguousDecoder, Encoder as _, Status};
///
/// let data = b"hello hello hello hello";
/// let mut enc = Encoder::new();
/// let mut stream = vec![0u8; 256];
/// let (p, _) = enc.encode(data, &mut stream).unwrap();
/// let mut n = p.written;
/// let (p, _) = enc.finish(&mut stream[n..]).unwrap();
/// n += p.written;
///
/// let mut dec = Decoder::new();
/// let mut out = vec![0u8; 8];
/// let (mut filled, mut pos) = (0, 0);
/// let mut end_of_input = false;
/// loop {
///     let (p, status) = if end_of_input {
///         dec.finish_contiguous(&mut out, filled).unwrap()
///     } else {
///         dec.decode_contiguous(&stream[pos..n], &mut out, filled).unwrap()
///     };
///     pos += p.consumed;
///     filled += p.written;
///     match status {
///         Status::StreamEnd => break,
///         // The buffer may be reallocated: only its contents matter.
///         Status::OutputFull => out.resize(out.len() * 2, 0),
///         Status::InputEmpty => end_of_input = true,
///     }
/// }
/// assert_eq!(&out[..filled], data);
/// ```
impl ContiguousDecoder for Decoder {
    fn decode_contiguous(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        filled: usize,
    ) -> Result<(Progress, Status), Error> {
        let ((consumed, done), written) =
            self.with_contiguous(output, filled, |d, sink| d.absorb_decode(input, sink))?;
        // `OutputFull` only when a decoded byte is waiting for room: a
        // buffer that is merely full may be all the stream needs.
        let pending = match &self.header_state {
            HeaderState::Active(a) => a.dec.has_pending(),
            _ => false,
        };
        let status = if done {
            Status::StreamEnd
        } else if pending {
            Status::OutputFull
        } else {
            debug_assert_eq!(consumed, input.len());
            Status::InputEmpty
        };
        Ok((Progress { consumed, written }, status))
    }

    fn finish_contiguous(
        &mut self,
        output: &mut [u8],
        filled: usize,
    ) -> Result<(Progress, Status), Error> {
        let (done, written) =
            self.with_contiguous(output, filled, |d, sink| d.finish_into(sink))?;
        let status = if done {
            Status::StreamEnd
        } else {
            Status::OutputFull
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::{Decoder as _, Encoder as _};
    use alloc::vec;

    fn lcg_bytes(n: usize) -> Vec<u8> {
        let mut x = 0x1234_5678u32;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 24) as u8
            })
            .collect()
    }

    fn encode(data: &[u8]) -> Vec<u8> {
        let mut enc = Encoder::with_config(EncoderConfig { level: 0 });
        let mut out = Vec::new();
        let mut buf = vec![0u8; 1 << 16];
        let mut c = 0;
        while c < data.len() {
            let (p, _) = enc.encode(&data[c..], &mut buf).unwrap();
            c += p.consumed;
            out.extend_from_slice(&buf[..p.written]);
        }
        loop {
            let (p, st) = enc.finish(&mut buf).unwrap();
            out.extend_from_slice(&buf[..p.written]);
            if st == Status::StreamEnd {
                return out;
            }
        }
    }

    /// The input buffer must stay small however the input is sliced, and
    /// must not grow once the stream has ended.
    #[test]
    fn input_buffer_stays_bounded() {
        // Length stays under threshold + chunk + one packet; the capacity
        // may be up to double that from `Vec` growth.
        let bound = 2 * (COMPACT_THRESHOLD + 2 * ABSORB_CHUNK);
        let plain = lcg_bytes(600 * 1024);
        let mut stream = encode(&plain);
        assert!(stream.len() > 500 * 1024, "payload must be incompressible");
        let stream_len = stream.len();
        stream.resize(stream_len + (1 << 20), 0x55);

        // Whole input (stream plus 1 MiB of junk) in one slice.
        let mut dec = Decoder::new();
        let mut out = vec![0u8; 1 << 16];
        let mut got = Vec::new();
        let mut c = 0;
        loop {
            let (p, st) = dec.decode(&stream[c..], &mut out).unwrap();
            c += p.consumed;
            got.extend_from_slice(&out[..p.written]);
            assert!(dec.buf.capacity() <= bound, "{}", dec.buf.capacity());
            if st == Status::StreamEnd {
                break;
            }
            assert!(p.consumed + p.written > 0, "stalled");
        }
        assert_eq!(c, stream_len);
        assert!(got == plain);

        // Junk after the end is not absorbed.
        for _ in 0..64 {
            let (p, st) = dec.decode(&[0x55; 65536], &mut out).unwrap();
            assert_eq!((p.consumed, p.written, st), (0, 0, Status::StreamEnd));
            assert!(dec.buf.capacity() <= bound, "{}", dec.buf.capacity());
        }
    }
}
