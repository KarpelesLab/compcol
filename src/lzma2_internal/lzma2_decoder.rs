//! LZMA payload decoder used inside compressed LZMA2 chunks.
//!
//! The LZMA decoding itself is the crate's one LZMA decoder kernel
//! (`crate::lzma::kernel`), shared with the `.lzma` decoder. What this
//! module adds is the LZMA2 framing around it:
//!
//! 1. There is no `.lzma` header. Properties (lc/lp/pb) arrive in the
//!    chunks' properties bytes, and the dictionary size out of band (the
//!    xz Block Header's filter properties, or the 7z coder property).
//! 2. Each chunk carries an explicit *uncompressed length*; decoding stops
//!    at exactly that many output bytes. There is no end marker inside a
//!    compressed chunk (chunks are framed externally): one is corrupt, as
//!    is a match running past the chunk's end.
//! 3. The model and the dictionary persist across chunks subject to the
//!    LZMA2 reset bits (see [`LzmaCore::reset_state`],
//!    [`LzmaCore::reset_dict`] and [`LzmaCore::reset_full`]).
//!
//! [`LzmaCore`] decodes in one of two modes: into its own sliding window
//! ([`LzmaCore::decode_ahead`], [`LzmaCore::append_literals`]), for the
//! streaming `Decoder` calls, which then hand the bytes out straight from
//! the window ([`LzmaCore::peek_ahead`]), or into the caller's contiguous
//! output buffer ([`LzmaCore::decode_contiguous`],
//! [`LzmaCore::append_contiguous`]), for the `ContiguousDecoder` ones — in
//! which case no window is allocated at all.

use crate::error::Error;
use crate::lzma::kernel::{Limits, LzmaDec, Props, Window, run_contiguous, run_window_ahead};

#[cfg(test)]
pub(crate) use crate::lzma::kernel::test_stats;

/// Default limit on the dictionary a stream may declare for the decoders
/// that keep a window (`crate::xz`, `crate::lzma2`): 128 MiB.
pub const DEFAULT_MAX_DICT_SIZE: u64 = 128 * 1024 * 1024;

/// Most bytes one compressed LZMA2 chunk decodes to (its uncompressed size
/// field is 21 bits, plus one).
pub const MAX_CHUNK_UNCOMP: usize = 1 << 21;

/// Largest dictionary such a limit can allow: what the LZMA2 dictionary
/// size property can express (4 GiB − 1), or the largest allocation the
/// target supports if that is smaller (2 GiB − 1 on 32-bit targets).
pub const MAX_DICT_SIZE: u64 = if (isize::MAX as u64) < u32::MAX as u64 {
    isize::MAX as u64
} else {
    u32::MAX as u64
};

/// Smallest LZMA2 dictionary; a stream (or a limit) asking for less is
/// treated as asking for this.
pub const MIN_DICT_SIZE: u64 = 4096;

/// A configured dictionary-size limit brought into
/// `MIN_DICT_SIZE..=MAX_DICT_SIZE`.
pub const fn effective_max_dict_size(bytes: u64) -> u64 {
    if bytes < MIN_DICT_SIZE {
        MIN_DICT_SIZE
    } else if bytes > MAX_DICT_SIZE {
        MAX_DICT_SIZE
    } else {
        bytes
    }
}

// ─── output convention ────────────────────────────────────────────────────

/// Which of its two output conventions a decoder is being driven with: the
/// streaming one ([`Decoder::decode`](crate::Decoder::decode) /
/// [`finish`](crate::Decoder::finish), the caller takes the bytes away and
/// the decoder keeps a window) or the contiguous one
/// ([`ContiguousDecoder`](crate::ContiguousDecoder), the caller's buffer is
/// the history). A stream is decoded with one of them from start to end;
/// this is what notices a mix, and a `filled` that is not what the decoder
/// wrote.
///
/// Misuse is reported as [`Error::Unsupported`] and changes nothing: the
/// decoder can go on being used correctly.
#[derive(Clone, Copy, Debug, Default)]
pub struct OutputMode {
    contiguous: Option<bool>,
    /// Bytes written by the contiguous calls since the last reset.
    written: usize,
}

impl OutputMode {
    /// A streaming call (`decode`, `finish`) is being made.
    pub fn enter_streaming(&mut self) -> Result<(), Error> {
        if self.contiguous == Some(true) {
            return Err(Error::Unsupported);
        }
        self.contiguous = Some(false);
        Ok(())
    }

    /// A contiguous call is being made with a buffer of `output_len` bytes
    /// of which the caller says `filled` are written.
    pub fn enter_contiguous(&mut self, output_len: usize, filled: usize) -> Result<(), Error> {
        if self.contiguous == Some(false) || filled > output_len || filled != self.written {
            return Err(Error::Unsupported);
        }
        self.contiguous = Some(true);
        Ok(())
    }

    /// Whether the stream is being decoded into a contiguous buffer.
    pub fn is_contiguous(&self) -> bool {
        self.contiguous == Some(true)
    }

    /// A contiguous call wrote `n` more bytes.
    pub fn advance(&mut self, n: usize) {
        self.written += n;
    }
}

// ─── LZMA core, LZMA2 framing ────────────────────────────────────────────

/// Parsed LZMA properties: lc, lp, pb. [`Lzma2Props::parse`] decodes a
/// properties byte, rejecting `lc + lp > 4` as [`Error::Corrupt`].
pub type Lzma2Props = Props;

/// The LZMA decoder kernel, parametrised by `lc/lp/pb` and a dictionary
/// size, reused across LZMA2 chunks via the various `reset_*` methods.
///
/// It decodes in one of two modes, chosen by which method is called (and
/// not to be mixed between dictionary resets): into its own sliding window
/// ([`Self::decode_ahead`], [`Self::append_literals`]) or straight into
/// the caller's contiguous output ([`Self::decode_contiguous`],
/// [`Self::append_contiguous`]), in which case no window is allocated.
pub struct LzmaCore {
    dec: LzmaDec,
    /// The sliding window of the streaming mode; in contiguous mode it
    /// stays empty and only its dictionary size (the distance bound) is
    /// used. Its ring has room for a whole chunk beyond the dictionary, so
    /// that a chunk's bytes can wait there to be handed out.
    win: Window,
    /// Bytes decoded since the last dictionary reset (in both modes).
    since_reset: u64,
    /// Streaming mode: the last bytes decoded into the window that are not
    /// handed out yet (at most a chunk's).
    ahead: usize,
}

impl LzmaCore {
    pub fn new(props: Lzma2Props, dict_size: usize) -> Self {
        #[cfg(test)]
        test_stats::add_core();
        Self {
            dec: LzmaDec::new(props),
            win: Window::with_lead(dict_size, MAX_CHUNK_UNCOMP),
            since_reset: 0,
            ahead: 0,
        }
    }

    /// Replace the props (lc/lp/pb). Reallocates the literal table if
    /// `lc + lp` changed. Caller must follow with `reset_state` for the
    /// new probability tables to be initialised.
    pub fn replace_props(&mut self, props: Lzma2Props) {
        self.dec.set_props(props);
    }

    /// The window size this core was built for (not how much of it is
    /// allocated so far), so the caller can reuse this core for a
    /// dictionary-reset chunk instead of allocating a fresh `LzmaCore`.
    pub fn dict_capacity(&self) -> usize {
        self.win.dict_size()
    }

    /// Forget the dictionary contents (an LZMA2 dictionary reset) without
    /// touching the allocation, the properties or the probability state.
    /// Nothing written before the reset can be read afterwards. In
    /// contiguous mode this is what moves the history floor up to the
    /// current output position.
    pub fn reset_dict(&mut self) {
        self.win.reset();
        self.since_reset = 0;
        self.ahead = 0;
    }

    /// Give back the sliding window's memory, if any was allocated. For a
    /// caller that, right after a dictionary reset, goes on in contiguous
    /// mode with a core that an earlier part of the stream used with a
    /// window.
    ///
    /// Used by the `crate::xz` decoder; dead under an lzma2-only build.
    #[cfg_attr(not(feature = "xz"), allow(dead_code))]
    pub fn release_window(&mut self) {
        if self.win.allocated() != 0 {
            self.win.release();
        }
    }

    /// How many bytes of sliding window are allocated right now.
    #[cfg(all(test, feature = "xz"))]
    pub(crate) fn window_allocated(&self) -> usize {
        self.win.allocated()
    }

    /// Perform a "full reset" equivalent to constructing a new `LzmaCore`
    /// with the given props, but reuse the existing dictionary allocation
    /// (and the probability/literal table allocations where their sizes
    /// match). The dictionary contents are cleared and the LZ window
    /// position reset to zero. Caller must follow with `init_range` to
    /// re-bind the range coder to the next chunk's payload.
    pub fn reset_full(&mut self, props: Lzma2Props) {
        self.replace_props(props);
        self.reset_dict();
        self.reset_state();
    }

    /// Reset all probability tables and the LZ state, but keep the
    /// dictionary contents.
    pub fn reset_state(&mut self) {
        self.dec.reset_state();
    }

    /// Re-initialise the range coder against a freshly-buffered chunk.
    /// Expects `buf[0..5]` to be the LZMA range-coder init sequence
    /// (the spec mandates the first byte is `0x00`).
    pub fn init_range(&mut self, buf: &[u8]) -> Result<(), Error> {
        if self.dec.init_range(buf)? {
            Ok(())
        } else {
            Err(Error::UnexpectedEnd)
        }
    }

    /// Feed already-known literal bytes (e.g. from an LZMA2 *uncompressed*
    /// chunk) into the LZ window so a later compressed chunk that does not
    /// reset the dictionary can back-reference them. Does not emit output.
    pub fn append_literals(&mut self, bytes: &[u8]) {
        debug_assert_eq!(self.ahead, 0);
        self.win.append(bytes);
        self.since_reset += bytes.len() as u64;
    }

    /// The contiguous-mode counterpart of [`Self::append_literals`]: the
    /// caller has written `n` bytes of an uncompressed chunk to the
    /// contiguous output itself, where they now are history like any
    /// decoded byte.
    pub fn append_contiguous(&mut self, n: usize) {
        self.since_reset += n as u64;
    }

    /// Decode a whole chunk of `len` bytes from `buf` (whose first 5 bytes
    /// were already consumed by `init_range`) into the window, where they
    /// wait to be handed out (see [`Self::peek_ahead`]).
    ///
    /// `buf` must be the chunk's whole compressed payload: on success the
    /// range coder has been checked to end exactly there (see
    /// [`Self::finish_chunk`]).
    ///
    /// Used by the raw `crate::lzma2` decoder; dead under an xz-only build.
    #[cfg_attr(not(any(feature = "lzma2", test)), allow(dead_code))]
    pub fn decode_chunk(&mut self, buf: &[u8], len: usize) -> Result<(), Error> {
        let mut produced = 0usize;
        self.decode_ahead(buf, len, 0, len, &mut produced)?;
        self.finish_chunk(buf)
    }

    /// Check that the range coder ended exactly at the end of the chunk's
    /// compressed payload `buf`, to be called once all of the chunk's
    /// output has been decoded. Returns `Error::Corrupt` otherwise.
    ///
    /// This is liblzma's rule for an LZMA2 chunk: after the last symbol the
    /// decoder normalises once more (the encoder already shifted out the
    /// byte for it), and then `code` must be zero (`rc_is_finished`) and
    /// the chunk's Compressed Size used up to the byte. A range encoder
    /// flushing its 5 final bytes always ends this way; anything else is
    /// either damage or bytes smuggled in behind the LZMA data.
    pub fn finish_chunk(&mut self, buf: &[u8]) -> Result<(), Error> {
        match self.dec.finish_range(buf, false)? {
            Some(true) if self.dec.in_pos == buf.len() => Ok(()),
            _ => Err(Error::Corrupt),
        }
    }

    /// Continue decoding a chunk whose compressed bytes may not all be in
    /// `buf` yet, into the window: `left` is how many bytes the chunk
    /// still has to produce, `step` the most to decode now (a match may be
    /// cut there, to be completed by the next call), `*produced` is
    /// advanced over the bytes decoded, which wait in the window to be
    /// handed out (see [`Self::peek_ahead`]; all of a chunk fits there with
    /// what was not handed out yet). Packets are decoded only while at least `margin`
    /// bytes of `buf` are unread, so with `margin` = [`IN_REQUIRED`] a
    /// packet never runs out of input partway — which would leave the
    /// probabilities and range coder half-updated — and decoding can resume
    /// when more bytes arrive. `margin` 0 decodes to the end of the chunk
    /// (the whole chunk is in `buf`, or nothing more will come: then an
    /// `UnexpectedEnd` leaves `*produced` covering every packet that
    /// completed, since a packet writes nothing until it has been fully
    /// read).
    pub fn decode_ahead(
        &mut self,
        buf: &[u8],
        left: usize,
        margin: usize,
        step: usize,
        produced: &mut usize,
    ) -> Result<(), Error> {
        debug_assert!(self.ahead + left <= MAX_CHUNK_UNCOMP);
        let lim = chunk_limits(margin, left as u64);
        let room = step.min(left);
        let (n, r) = run_window_ahead(&mut self.dec, buf, &mut self.win, room, &lim);
        *produced += n;
        self.ahead += n;
        self.since_reset += n as u64;
        r.map(drop)
    }

    /// How many decoded bytes wait in the window to be handed out.
    pub fn ahead(&self) -> usize {
        self.ahead
    }

    /// The next of the bytes waiting to be handed out: a contiguous run of
    /// at most `max` of them (shorter where the window's ring wraps, empty
    /// only when none wait or `max` is 0). [`Self::take_ahead`] marks them
    /// handed out.
    pub fn peek_ahead(&self, max: usize) -> &[u8] {
        self.win.recent(self.ahead, max.min(self.ahead))
    }

    /// The first `n` bytes [`Self::peek_ahead`] showed are handed out.
    pub fn take_ahead(&mut self, n: usize) {
        self.ahead -= n;
    }

    /// [`Self::decode_ahead`] for the contiguous mode: `output` is the
    /// caller's buffer holding everything decoded so far, `*pos` the
    /// absolute position of the next byte, `chunk_left` how many bytes the
    /// current chunk still has to produce. Decodes until the chunk is
    /// complete, `output` is full, or (see `margin`) the compressed bytes
    /// in `buf` run low; `*pos` is advanced over what was written — also
    /// when an error is returned, as for `decode_ahead`.
    ///
    /// No dictionary is allocated: history is read from `output` itself,
    /// from the last dictionary reset on (`reset_dict` / `reset_full` /
    /// a new core, each of which the caller performs at the then current
    /// `*pos`) and at most the dictionary size back — the same bytes the
    /// window of the streaming mode would hold. Every byte written since
    /// that reset must have gone through this method or
    /// [`Self::append_contiguous`].
    ///
    /// A match that does not fit in `output` is written as far as it goes
    /// and completed by the next call, which may pass a different (longer,
    /// moved) buffer with the same contents up to `*pos`.
    pub fn decode_contiguous(
        &mut self,
        buf: &[u8],
        output: &mut [u8],
        pos: &mut usize,
        chunk_left: usize,
        margin: usize,
    ) -> Result<(), Error> {
        let start = *pos;
        // The bytes since the last dictionary reset are all in `output`.
        let floor = usize::try_from(self.since_reset)
            .ok()
            .and_then(|n| start.checked_sub(n));
        let (Some(floor), true) = (floor, start <= output.len()) else {
            return Err(Error::Corrupt);
        };
        let end = start.saturating_add(chunk_left).min(output.len());
        let lim = chunk_limits(margin, chunk_left as u64);
        let dict_size = self.win.dict_size();
        let r = run_contiguous(&mut self.dec, buf, output, pos, floor, end, dict_size, &lim);
        self.since_reset += (*pos - start) as u64;
        r.map(drop)
    }

    /// Whether [`Self::decode_contiguous`] with this `buf` and `margin`
    /// would decode more if only it had room to write to: a cut match is
    /// waiting, or enough compressed bytes are there for another packet.
    ///
    /// Used by the `crate::xz` decoder; dead under an lzma2-only build.
    #[cfg_attr(not(feature = "xz"), allow(dead_code))]
    pub fn can_continue(&self, buf: &[u8], margin: usize) -> bool {
        self.dec.has_pending() || buf.len().saturating_sub(self.dec.in_pos) >= margin
    }
}

/// The kernel's rules inside a compressed LZMA2 chunk with `left` bytes
/// still to produce.
fn chunk_limits(margin: usize, left: u64) -> Limits {
    Limits {
        margin,
        hard_left: left,
        stop_at_limit: true,
        exact_end: false,
        marker_ok: false,
        decode_when_full: false,
    }
}

/// Most input bytes one LZMA packet can read (liblzma's
/// `LZMA_IN_REQUIRED`): at most 22 probability-coded bits, each shrinking
/// the range by at most ~6.05 bits, plus 26 direct bits of 1 bit each, so
/// 159 bits; the range coder reads one byte per 8 bits of shrink, plus
/// one.
#[cfg_attr(not(feature = "xz"), allow(dead_code))]
pub const IN_REQUIRED: usize = 21;

/// Decode the LZMA2 dictionary-size byte from the xz filter properties.
///
/// Spec (xz-file-format.txt §5.3.1): a value `b` in `0..=39` decodes to
/// `(2 | (b & 1)) << (b/2 + 11)`; `b = 40` is the special "max" value
/// `0xFFFFFFFF`. The value is the stream's true dictionary size: the
/// callers check it against their configured limit before allocating a
/// window for it, and never shrink it (a smaller distance bound would make
/// valid far matches look corrupt).
pub fn lzma2_dict_size(b: u8) -> Result<u32, Error> {
    if b > 40 {
        return Err(Error::Corrupt);
    }
    if b == 40 {
        Ok(u32::MAX)
    } else {
        let raw = (2u64 | (b as u64 & 1)) << (b as u64 / 2 + 11);
        Ok(raw as u32)
    }
}
