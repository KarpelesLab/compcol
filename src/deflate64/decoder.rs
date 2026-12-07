//! Streaming PKWARE deflate64 decoder.
//!
//! Structurally identical to the RFC 1951 deflate decoder: same three block
//! types, same code-length-code prelude, same canonical Huffman. The
//! differences are entirely in the alphabet tables (see `tables.rs`):
//!
//!  * literal/length symbol 285 now consumes 16 extra bits and decodes to a
//!    match length of 3..=65538 (rather than the fixed 258 of deflate);
//!  * distance symbols 30 and 31 are real, each consuming 14 extra bits, so
//!    distances of 32769..=65536 are reachable in the 64 KiB window.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::bits::BitReader;
use crate::error::Error;
use crate::huffman::CanonicalDecoder;
use crate::traits::{RawDecoder, RawProgress};

use super::inftable::{self, Alphabet, EXC, K_BAD, K_EOB, LIT, Table};
use super::tables::{CODE_LENGTH_ORDER, FIXED_DIST_LENGTHS, FIXED_LIT_LENGTHS, WINDOW_SIZE};

/// Root-table widths. 11 bits resolves nearly every literal/length code in
/// one lookup; distance codes are fewer, so 8 bits does the same for them.
const LIT_TABLE: usize = 1 << 11;
const DIST_TABLE: usize = 1 << 8;

/// The fast loop runs while at least this much output room is left: two
/// literals and a deflate-sized match, plus the up-to-15-byte overrun of
/// the chunked match copy. Longer matches (deflate64 allows 65538 bytes)
/// are checked against the room left one by one.
const FAST_OUT_MARGIN: usize = 2 + 258 + 16;
/// The overrun of the fast loop's chunked match copy.
const COPY_SLOP: usize = 16;
/// ... and at least this much input: two 8-byte refills per iteration.
const FAST_IN_MARGIN: usize = 16;
/// Bytes past the end of the history ring, there only so that the fast
/// loop's 16-byte chunked copies may over-read and over-write it.
const WINDOW_SLACK: usize = 16;
/// How much bigger the ring is than the window. Decoding inside the ring
/// overwrites the byte `ring` positions back, which no match may reach;
/// the fast loop's chunked copies also write up to 15 bytes past a match,
/// and this keeps those bytes out of reach too: a byte that far ahead of
/// the write position is more than a window back.
const RING_GAP: usize = 32;
/// A call whose output buffer is no larger than this decodes ahead inside
/// the ring (see [`Decoder::window`]); a larger one is decoded into
/// directly. Decoding inside the ring costs a copy of the output; decoding
/// into the caller's buffer costs a slower path for the matches that reach
/// back before the call, which only pays off for the larger buffers.
const AHEAD_MAX: usize = 4 * WINDOW_SIZE;

/// Configuration for the deflate64 decoder.
///
/// Carries one field: an optional **preset dictionary** that is loaded
/// into the 64 KiB sliding window before decoding starts. Container
/// formats whose chunked deflate64 streams reference data from a previous
/// chunk pass it through here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecoderConfig {
    /// Bytes to load into the sliding window before decoding. Up to the
    /// last 64 KiB are retained.
    pub dictionary: Vec<u8>,
}

struct DynamicLensWork {
    cl_dec: CanonicalDecoder<19>,
    hlit_count: u16,    // HLIT + 257; number of literal/length code lengths
    hdist_count: u8,    // HDIST + 1; number of distance code lengths
    lengths: [u8; 320], // capacity for max HLIT(286) + max HDIST(30) + slack
    pos: u16,
    prev_len: u8,
    sub: DynLenSub,
}

#[derive(Debug, Clone, Copy)]
enum DynLenSub {
    /// Waiting to decode the next code-length-code symbol.
    Symbol,
    /// Symbol 16 read; need 2 extra bits then emit `prev_len` repeated 3..=6 times.
    RepeatPrev,
    /// Symbol 17 read; need 3 extra bits then emit 0 repeated 3..=10 times.
    RepeatZeroShort,
    /// Symbol 18 read; need 7 extra bits then emit 0 repeated 11..=138 times.
    RepeatZeroLong,
}

/// The current block's Huffman tables, allocated once per decoder.
struct Tables {
    lit: Table<LIT_TABLE>,
    dist: Table<DIST_TABLE>,
    /// The tables hold the fixed code (so a run of fixed blocks builds it once).
    fixed: bool,
}

#[derive(Debug, Clone, Copy)]
enum HuffmanPhase {
    /// About to decode the next literal/length symbol.
    NextSymbol,
    /// Read a length code; need its extra bits.
    LengthExtra { base_length: u32, extra_bits: u8 },
    /// Have a length; need to decode the distance symbol.
    DistanceSymbol { length: u32 },
    /// Read a distance code; need its extra bits.
    DistanceExtra {
        length: u32,
        base_dist: u32,
        extra_bits: u8,
    },
    /// Copying a match into the output.
    EmittingMatch { distance: u32, remaining: u32 },
    /// A literal decoded with no output room for it.
    PendingLiteral(u8),
}

enum DecState {
    BlockHeader,
    StoredAlign,
    StoredLength,
    Stored {
        remaining: u32,
    },
    DynamicHeader,
    /// Reading the HCLEN+4 code-length-code lengths (3 bits each), permuted
    /// by `CODE_LENGTH_ORDER`.
    DynamicHCLENLengths {
        hlit: u8,
        hdist: u8,
        hclen: u8,
        idx: u8,
        cl_lens: [u8; 19],
    },
    DynamicCodeLengthsData(Box<DynamicLensWork>),
    HuffmanBlock(HuffmanPhase),
    Done,
}

/// How the fast loop stopped.
enum FastExit {
    /// Too little input or output room left; carry on symbol by symbol.
    Margin,
    /// The block's end-of-block code was decoded.
    EndOfBlock,
    /// A valid match too long for the output room left; copy it exactly.
    Match { distance: u32, length: u32 },
}

pub struct Decoder {
    bit_reader: BitReader,
    /// Circular history buffer of `ring` bytes (the 64 KiB window plus
    /// [`RING_GAP`]), plus [`WINDOW_SLACK`]. The `window_size` bytes before
    /// `window_pos` (wrapping) are the most recent output.
    ///
    /// A call with a small output buffer decodes ahead inside the ring,
    /// from `window_pos` up to the ring's end, overwriting history too old
    /// to be reached; it hands out what fits and keeps the rest (`pending`)
    /// for the next calls. A call with a large buffer decodes into it
    /// directly, reads matches that reach before the call from here, and
    /// appends its output as it returns.
    window: Box<[u8]>,
    /// The sliding-window size = the maximum legal match distance (always
    /// `WINDOW_SIZE`).
    win_cap: usize,
    /// Ring size: `win_cap + RING_GAP`.
    ring: usize,
    window_pos: usize,
    window_size: usize, // 0..=win_cap; how many valid bytes lie behind window_pos
    /// How many of the bytes just before `window_pos` were decoded ahead
    /// of the caller and not handed out yet. They are handed out before
    /// anything else is decoded, and never straddle the end of the ring.
    pending: usize,
    /// An error met while decoding ahead, reported once the output decoded
    /// before it has all been handed out (the decoder is poisoned
    /// meanwhile).
    deferred: Option<Error>,
    /// For the decoding pass in progress: the history that lies before
    /// index 0 of the slice decoded into, for the distance check (a match
    /// may reach `hist_base + written` bytes back).
    hist_base: usize,
    /// The pass in progress decodes inside the ring (taken out of
    /// `window` meanwhile): a match reaching before index 0 wraps to the
    /// ring's end.
    in_ring: bool,
    tables: Box<Tables>,
    state: DecState,
    last_block: bool,
    poisoned: bool,
    /// The configured preset dictionary (its last 64 KiB), kept so that
    /// `reset` can seed the window with it again.
    dictionary: Box<[u8]>,
    /// How many times the fixed-Huffman tables were built (test hook).
    #[cfg(test)]
    fixed_builds: u32,
}

impl Decoder {
    /// True iff the decoder has consumed a complete deflate64 stream (the
    /// last BFINAL=1 block ended in EOB), with all of its output handed
    /// out.
    pub fn is_complete(&self) -> bool {
        matches!(self.state, DecState::Done) && self.pending == 0 && !self.poisoned
    }

    /// Align the bit reader to a byte boundary and return any whole bytes
    /// still sitting in its accumulator.
    ///
    /// Once the stream has ended this returns nothing: the decoder already
    /// leaves every byte after the final block unconsumed, so whatever
    /// follows the deflate64 payload can be read straight from the input,
    /// at the sum of the `consumed` counts. Kept for callers written when
    /// the decoder read ahead.
    pub fn drain_trailing_bytes(&mut self) -> alloc::vec::Vec<u8> {
        self.bit_reader.align_to_byte();
        let mut out = alloc::vec::Vec::new();
        while self.bit_reader.bits_available() >= 8 {
            out.push(self.bit_reader.peek(8) as u8);
            self.bit_reader.drop_bits(8);
        }
        out
    }

    pub fn new() -> Self {
        Self::with_window_capacity(WINDOW_SIZE)
    }

    /// Build a decoder whose sliding window holds `cap` bytes (clamped to
    /// `1..=WINDOW_SIZE`). `cap` is both the history size and the maximum
    /// legal back-reference distance.
    fn with_window_capacity(cap: usize) -> Self {
        let cap = cap.clamp(1, WINDOW_SIZE);
        let ring = cap + RING_GAP;
        Self {
            bit_reader: BitReader::new(),
            window: alloc::vec![0u8; ring + WINDOW_SLACK].into_boxed_slice(),
            win_cap: cap,
            ring,
            window_pos: 0,
            window_size: 0,
            pending: 0,
            deferred: None,
            hist_base: 0,
            in_ring: false,
            tables: Box::new(Tables {
                lit: Table::new(),
                dist: Table::new(),
                fixed: false,
            }),
            state: DecState::BlockHeader,
            last_block: false,
            poisoned: false,
            dictionary: Box::default(),
            #[cfg(test)]
            fixed_builds: 0,
        }
    }

    /// Build a decoder with the given [`DecoderConfig`].
    pub fn with_config(config: DecoderConfig) -> Self {
        let mut d = Self::new();
        let start = config.dictionary.len().saturating_sub(d.win_cap);
        let dictionary: Box<[u8]> = config.dictionary[start..].into();
        d.load_dictionary(&dictionary);
        d.dictionary = dictionary;
        d
    }

    /// Seed the sliding window with `dict`. If `dict` is longer than
    /// 64 KiB only its trailing 64 KiB is kept.
    pub(crate) fn load_dictionary(&mut self, dict: &[u8]) {
        self.window_pos = 0;
        self.window_size = 0;
        self.pending = 0;
        self.push_history(dict);
    }

    /// Reset the bit reader and block-decode state but keep the 64 KiB
    /// sliding window intact. Useful for chained streams that share
    /// history across chunk boundaries.
    pub fn reset_keep_window(&mut self) {
        self.bit_reader.reset();
        // Output decoded ahead but not taken is dropped with the stream.
        self.pending = 0;
        self.deferred = None;
        self.state = DecState::BlockHeader;
        self.last_block = false;
        self.poisoned = false;
    }

    /// Pull bytes from `input[*consumed..]` into the bit reader, stopping
    /// at either the end of input or once the reader can't hold another
    /// byte without risking overflow.
    fn refill(&mut self, input: &[u8], consumed: &mut usize) {
        while *consumed < input.len() && self.bit_reader.bits_available() <= 56 {
            self.bit_reader.feed(input[*consumed]);
            *consumed += 1;
        }
    }

    /// Append `data` to the history ring, keeping its last `win_cap` bytes.
    fn push_history(&mut self, data: &[u8]) {
        let cap = self.win_cap;
        let ring = self.ring;
        let data = &data[data.len().saturating_sub(cap)..];
        let n = data.len();
        if n == 0 {
            return;
        }
        let first = n.min(ring - self.window_pos);
        self.window[self.window_pos..self.window_pos + first].copy_from_slice(&data[..first]);
        self.window[..n - first].copy_from_slice(&data[first..]);
        self.window_pos += n;
        if self.window_pos >= ring {
            self.window_pos -= ring;
        }
        self.window_size = (self.window_size + n).min(cap);
    }

    /// Copy up to `len` bytes of the match at `distance` into
    /// `output[*written..limit]` (as many as fit); returns how many.
    /// `distance` must be within the history: `hist_base` bytes before
    /// `output` plus `output[..*written]`.
    fn copy_match(
        &self,
        output: &mut [u8],
        limit: usize,
        written: &mut usize,
        distance: usize,
        len: usize,
    ) -> usize {
        let n = len.min(limit - *written);
        let mut done = 0;
        if distance > *written {
            // The start of the match lies before `output`, `back` bytes
            // before its start.
            let back = distance - *written;
            let take = back.min(n);
            if self.in_ring {
                // `output` is the ring, decoded into from where the history
                // ends: the match starts `back` bytes before the ring's end,
                // in history this pass has not overwritten (it lies ahead
                // of the write position), and does not wrap before it
                // reaches index 0.
                let src = self.ring - back;
                output.copy_within(src..src + take, *written);
                done = take;
            } else {
                let mut src = if self.window_pos >= back {
                    self.window_pos - back
                } else {
                    self.window_pos + self.ring - back
                };
                while done < take {
                    let span = (take - done).min(self.ring - src);
                    output[*written + done..*written + done + span]
                        .copy_from_slice(&self.window[src..src + span]);
                    done += span;
                    src += span;
                    if src == self.ring {
                        src = 0;
                    }
                }
            }
        }
        copy_overlapping(output, *written + done, distance, n - done);
        *written += n;
        n
    }

    /// Mark the decoder as poisoned and return the given error.
    fn poison(&mut self, e: Error) -> Error {
        self.poisoned = true;
        e
    }

    fn transition_after_block(&mut self) {
        if self.last_block {
            self.state = DecState::Done;
        } else {
            self.state = DecState::BlockHeader;
        }
    }

    /// Hand back the whole bytes still in the bit reader when the decoder
    /// returns for any reason other than waiting on input: the stream
    /// ended or the output is full. This keeps `consumed` exact at the end
    /// of the stream.
    ///
    /// The bytes held are always the last ones fed in this call: a call
    /// starts either with fewer than 8 bits (handed back last time) or with
    /// bits that all belong to the pending field, which was short of them,
    /// so those are used up before anything else.
    fn unfeed(&mut self, consumed: &mut usize) {
        let blocked_on_output = match &self.state {
            DecState::Done | DecState::Stored { .. } => true,
            DecState::HuffmanBlock(phase) => matches!(
                phase,
                HuffmanPhase::EmittingMatch { .. } | HuffmanPhase::PendingLiteral(_)
            ),
            _ => false,
        };
        // Only bytes fed in this call can be handed back. Should the reader
        // ever hold more than that, they stay where they are: `consumed`
        // is then not exact, but no input is lost.
        let held = (self.bit_reader.bits_available() / 8) as usize;
        if blocked_on_output && held <= *consumed {
            let n = self.bit_reader.unfeed_whole_bytes() as usize;
            *consumed -= n;
        }
    }
}

/// Copy `n` bytes to `out[dst..]` from `distance` bytes back, byte by byte
/// in effect (the source may overlap the destination). Exact: writes
/// nothing past `dst + n`.
fn copy_overlapping(out: &mut [u8], dst: usize, distance: usize, n: usize) {
    if n == 0 {
        return;
    }
    let src = dst - distance;
    if distance >= n {
        out.copy_within(src..src + n, dst);
    } else if distance == 1 {
        let b = out[src];
        out[dst..dst + n].fill(b);
    } else {
        // `[src, dst + done)` repeats with period `distance`, so its start
        // can be copied forward a growing span at a time.
        let mut done = 0;
        while done < n {
            let span = (distance + done).min(n - done);
            out.copy_within(src..src + span, dst + done);
            done += span;
        }
    }
}

/// [`copy_match_fast`] for the fast loop decoding inside the ring, where
/// the source is at `src`: `distance` bytes back, or, for a match that
/// wraps round the ring, at least 16 bytes after `dst`, with `distance`
/// set to 16 or more. Same overrun.
#[inline(always)]
fn copy_match_ring(out: &mut [u8], src: usize, dst: usize, distance: usize, n: usize) {
    if distance < 16 {
        // Never a wrapping match.
        copy_match_fast(out, dst, distance, n);
        return;
    }
    if n > 258 {
        if src > dst {
            out.copy_within(src..src + n, dst);
        } else {
            copy_overlapping(out, dst, distance, n);
        }
        return;
    }
    // A chunk is read before it is overwritten: the source is either at
    // least 16 bytes back or at least 16 bytes ahead.
    // As in `copy_match_fast`: 16 bytes, then another 16, then a loop.
    let (mut s, mut d) = (src, dst);
    let end = dst + n;
    let chunk: [u8; 16] = out[s..s + 16].try_into().unwrap();
    out[d..d + 16].copy_from_slice(&chunk);
    if n > 16 {
        let chunk: [u8; 16] = out[s + 16..s + 32].try_into().unwrap();
        out[d + 16..d + 32].copy_from_slice(&chunk);
    }
    if n > 32 {
        s += 32;
        d += 32;
        loop {
            let chunk: [u8; 16] = out[s..s + 16].try_into().unwrap();
            out[d..d + 16].copy_from_slice(&chunk);
            s += 16;
            d += 16;
            if d >= end {
                break;
            }
        }
    }
}

/// The fast loop's match copy: like [`copy_overlapping`] but it copies in
/// whole chunks, so it may write up to 32 bytes from `dst` for a short
/// match and up to 15 bytes past `dst + n` for a long one; the caller
/// guarantees that room.
#[inline(always)]
fn copy_match_fast(out: &mut [u8], dst: usize, distance: usize, n: usize) {
    if n > 258 {
        // A deflate64 long match: whole-span copies (memmove, fill or a
        // doubling copy) beat the chunk loop on runs this long.
        copy_overlapping(out, dst, distance, n);
        return;
    }
    let mut s = dst - distance;
    let mut d = dst;
    let end = dst + n;
    if distance >= 16 {
        // Most matches are short: 16 bytes, then another 16, unrolled so
        // their lengths do not cost a loop exit; then a loop.
        let chunk: [u8; 16] = out[s..s + 16].try_into().unwrap();
        out[d..d + 16].copy_from_slice(&chunk);
        if n > 16 {
            let chunk: [u8; 16] = out[s + 16..s + 32].try_into().unwrap();
            out[d + 16..d + 32].copy_from_slice(&chunk);
        }
        if n > 32 {
            s += 32;
            d += 32;
            loop {
                let chunk: [u8; 16] = out[s..s + 16].try_into().unwrap();
                out[d..d + 16].copy_from_slice(&chunk);
                s += 16;
                d += 16;
                if d >= end {
                    break;
                }
            }
        }
    } else if distance >= 8 {
        let chunk: [u8; 8] = out[s..s + 8].try_into().unwrap();
        out[d..d + 8].copy_from_slice(&chunk);
        if n > 8 {
            let chunk: [u8; 8] = out[s + 8..s + 16].try_into().unwrap();
            out[d + 8..d + 16].copy_from_slice(&chunk);
        }
        if n > 16 {
            s += 16;
            d += 16;
            loop {
                let chunk: [u8; 8] = out[s..s + 8].try_into().unwrap();
                out[d..d + 8].copy_from_slice(&chunk);
                s += 8;
                d += 8;
                if d >= end {
                    break;
                }
            }
        }
    } else if distance == 1 {
        let chunk = [out[s]; 16];
        loop {
            out[d..d + 16].copy_from_slice(&chunk);
            d += 16;
            if d >= end {
                break;
            }
        }
    } else {
        // Short period: lay down the first 8 bytes one at a time, then copy
        // 8 at a time from a multiple of the period that is at least 8 back.
        for i in 0..8 {
            out[d + i] = out[s + i];
        }
        if n > 8 {
            let period = distance * 8usize.div_ceil(distance);
            d += 8;
            s = d - period;
            loop {
                let chunk: [u8; 8] = out[s..s + 8].try_into().unwrap();
                out[d..d + 8].copy_from_slice(&chunk);
                s += 8;
                d += 8;
                if d >= end {
                    break;
                }
            }
        }
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        // Output decoded ahead by an earlier call goes out first.
        let mut written = 0;
        if self.pending != 0 {
            written = self.pending.min(output.len());
            // Pending output never straddles the end of the ring.
            let from = if self.window_pos == 0 {
                self.ring
            } else {
                self.window_pos
            } - self.pending;
            output[..written].copy_from_slice(&self.window[from..from + written]);
            self.pending -= written;
            if self.pending != 0 || written == output.len() || self.poisoned {
                return Ok(self.progress(0, written));
            }
        }
        if self.poisoned {
            return Err(self.deferred.take().unwrap_or(Error::Corrupt));
        }
        let n = output.len() - written;
        if n == 0 || n > AHEAD_MAX {
            // Straight into the caller's buffer; the ring is consulted for
            // matches that reach back before this call.
            let out = &mut output[written..];
            self.hist_base = self.window_size;
            let (consumed, w, err) = match self.decode_into(input, 0, out, 0, n) {
                Ok((c, w)) => (c, w, None),
                Err((e, w)) => (0, w, Some(e)),
            };
            self.push_history(&out[..w]);
            written += w;
            return match err {
                None => Ok(self.progress(consumed, written)),
                Some(e) => self.fail(e, written),
            };
        }
        // Decode ahead inside the ring, from where the history ends up to
        // the ring's end, so that the fast loop has room to run to near its
        // end; hand out what fits and keep the rest for the next calls.
        // Small output buffers then cost a copy each, not a decoder round
        // trip with most of the output decoded symbol by symbol near the
        // buffer's end. Only history out of reach is overwritten: the ring
        // is `RING_GAP` bytes larger than the window.
        let mut consumed = 0;
        let mut buf = core::mem::take(&mut self.window);
        self.in_ring = true;
        let mut err = None;
        while !matches!(self.state, DecState::Done) {
            let start = self.window_pos;
            // Until the history fills the window, nothing has wrapped and
            // it all lies before `start`.
            self.hist_base = if self.window_size == self.win_cap {
                self.win_cap
            } else {
                0
            };
            let end = match self.decode_into(input, consumed, &mut buf, start, self.ring) {
                Ok((c, end)) => {
                    consumed = c;
                    end
                }
                Err((e, end)) => {
                    err = Some(e);
                    end
                }
            };
            let got = end - start;
            let take = got.min(output.len() - written);
            output[written..written + take].copy_from_slice(&buf[start..start + take]);
            written += take;
            self.pending = got - take;
            self.window_pos = if end == self.ring { 0 } else { end };
            self.window_size = (self.window_size + got).min(self.win_cap);
            // Carry on from the start of the ring only if this pass filled
            // it to the end and all of it went out.
            if err.is_some() || end != self.ring || self.pending != 0 || written == output.len() {
                break;
            }
        }
        self.window = buf;
        self.in_ring = false;
        match err {
            None => Ok(self.progress(consumed, written)),
            Some(e) => self.fail(e, written),
        }
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        // (A poisoned decoder still hands out the output it decoded before
        // the error, then fails: `raw_decode` sees to both.)
        // All the input is in, but the bit reader may still hold the end of
        // the stream, and a match may be half copied, for want of output:
        // hand that out first. Only a stream that stops short with nothing
        // left to give is truncated.
        let p = self.raw_decode(&[], output)?;
        // A match or a literal waiting for room is output still owed, not a
        // truncated stream, even if this call had no room to take any of it:
        // the caller comes back with a buffer.
        let owes_output = self.pending != 0
            || matches!(
                self.state,
                DecState::HuffmanBlock(
                    HuffmanPhase::EmittingMatch { .. } | HuffmanPhase::PendingLiteral(_)
                )
            );
        if matches!(self.state, DecState::Done) || p.written > 0 || owes_output {
            return Ok(RawProgress {
                consumed: 0,
                written: p.written,
                done: p.done,
            });
        }
        Err(self.poison(Error::UnexpectedEnd))
    }

    fn raw_reset(&mut self) {
        self.bit_reader.reset();
        // Configuration survives a reset: seed the window with the preset
        // dictionary again (this also rewinds `window_pos`/`window_size`
        // and drops pending output).
        let dictionary = core::mem::take(&mut self.dictionary);
        self.load_dictionary(&dictionary);
        self.dictionary = dictionary;
        self.state = DecState::BlockHeader;
        self.last_block = false;
        self.poisoned = false;
        self.deferred = None;
    }
}

impl Decoder {
    /// Report the error `e` — after the `written` bytes of output handed
    /// out in this call, if any: then the error waits for the next call.
    fn fail(&mut self, e: Error, written: usize) -> Result<RawProgress, Error> {
        self.poisoned = true;
        if written == 0 {
            return Err(e);
        }
        self.deferred = Some(e);
        Ok(self.progress(0, written))
    }

    fn progress(&self, consumed: usize, written: usize) -> RawProgress {
        RawProgress {
            // Report completion so the bridge maps this to `Status::StreamEnd`.
            // Reporting `false` here once the BFINAL block has been consumed
            // leaves a stream with trailing bytes returning `OutputFull` with
            // nothing consumed and nothing written, and a caller that loops
            // until StreamEnd (e.g. `vec::decompress_to_vec`) then spins
            // forever on unchanged state.
            done: self.is_complete(),
            consumed,
            written,
        }
    }

    /// Decode from `input[consumed..]` into `output[written..limit]`, where
    /// `output[..written]` and the `hist_base` bytes of history before it
    /// are what matches may reach. `output` may extend past `limit`: the
    /// fast loop's chunked copies may then over-write up to 15 bytes past
    /// it. Returns the new input position and the new end of the output; an
    /// error comes with the end of the output decoded before it.
    fn decode_into(
        &mut self,
        input: &[u8],
        mut consumed: usize,
        output: &mut [u8],
        mut written: usize,
        limit: usize,
    ) -> Result<(usize, usize), (Error, usize)> {
        loop {
            // Reached Done? Caller should now call finish(); return whatever progress we made.
            if matches!(self.state, DecState::Done) {
                break;
            }

            let initial_consumed = consumed;
            let initial_written = written;
            self.refill(input, &mut consumed);

            let made_progress = match self.step(input, &mut consumed, output, &mut written, limit) {
                Ok(p) => p,
                Err(e) => return Err((e, written)),
            };

            // If nothing changed, we're blocked on more input, more output, or both.
            if !made_progress && consumed == initial_consumed && written == initial_written {
                break;
            }
        }
        self.unfeed(&mut consumed);
        Ok((consumed, written))
    }
}

impl Decoder {
    /// Decode literal/length/distance codes straight from `input` while at
    /// least [`FAST_IN_MARGIN`] input bytes and [`FAST_OUT_MARGIN`] output
    /// bytes remain, with no per-field bookkeeping: the bit buffer is
    /// refilled 8 bytes at a time and every field of a match is decoded in
    /// one go. Decodes exactly what the symbol-by-symbol path would.
    #[inline(never)]
    fn fast_huffman<const RING: bool>(
        &mut self,
        input: &[u8],
        consumed: &mut usize,
        output: &mut [u8],
        written: &mut usize,
    ) -> Result<FastExit, Error> {
        // Decoding inside the ring, `output` is the whole ring buffer and
        // the output ends at the ring's end, [`WINDOW_SLACK`] bytes before
        // the end of `output`; otherwise it ends at the end of `output`.
        // Taking it from `output.len()` lets the compiler see that the
        // writes stay in bounds.
        let limit = output.len() - if RING { WINDOW_SLACK } else { 0 };
        let (mut acc, mut nbits) = self.bit_reader.parts();
        let mut ip = *consumed;
        let mut op = *written;
        let lit = &self.tables.lit;
        let dist_t = &self.tables.dist;
        let history = self.hist_base;
        let ring = self.ring;
        let win_cap = self.win_cap;
        let mut exit = FastExit::Margin;
        let mut err = None;

        // Refill to at least 56 bits. Bytes are taken whole; the bits of the
        // next byte that also land in `acc` above `nbits` are the same ones
        // the following refill ORs in, so they do no harm, and are cleared
        // by `set_parts` on the way out.
        macro_rules! refill {
            () => {
                if nbits < 56 {
                    let w = u64::from_le_bytes(input[ip..ip + 8].try_into().unwrap());
                    acc |= w << nbits;
                    ip += ((63 - nbits) >> 3) as usize;
                    nbits |= 56;
                }
            };
        }
        macro_rules! consume {
            ($n:expr) => {{
                let n = $n;
                acc >>= n;
                nbits -= n;
            }};
        }

        // `e` is always the entry for the bits at the bottom of `acc`,
        // looked up as soon as the previous field is dropped so the table
        // load overlaps the work in between (a match copy, say). It is
        // only acted on once the loop has checked its margins, and dropped
        // unused when the loop ends, so the slow path decodes it again.
        if input.len() - ip < FAST_IN_MARGIN || limit - op < FAST_OUT_MARGIN {
            return Ok(exit);
        }
        refill!();
        let mut e = lit.lookup(acc);
        let in_end = input.len() - FAST_IN_MARGIN;
        let out_end = limit - FAST_OUT_MARGIN;
        while ip <= in_end && op <= out_end {
            refill!();
            let mut saved = acc;
            // Up to two literals per refill (15 bits each at most); the
            // lookup after them sees at least 26 bits, enough for any code.
            if e & LIT != 0 {
                consume!(inftable::total_len(e));
                let byte = inftable::value(e) as u8;
                saved = acc;
                e = lit.lookup(acc);
                output[op] = byte;
                op += 1;
                if e & LIT != 0 {
                    consume!(inftable::total_len(e));
                    let byte = inftable::value(e) as u8;
                    e = lit.lookup(acc);
                    output[op] = byte;
                    op += 1;
                    continue;
                }
            }
            if e & EXC != 0 {
                // At least 41 bits are left, more than any code, so an
                // unmatched code is an error now, as on the slow path.
                let k = inftable::kind(e);
                if k == K_EOB {
                    consume!(inftable::total_len(e));
                    exit = FastExit::EndOfBlock;
                } else if k == K_BAD {
                    err = Some(Error::Corrupt);
                } else {
                    err = Some(Error::InvalidHuffmanTree);
                }
                break;
            }
            // Length: code plus up to 16 extra bits (31 at most) from at
            // least 41, so refill before looking up the distance code.
            consume!(inftable::total_len(e));
            let length = (inftable::value(e) + inftable::extra_value(e, saved)) as usize;
            refill!();
            let de = dist_t.lookup(acc);
            if de & EXC != 0 {
                err = Some(if inftable::kind(de) == K_BAD {
                    Error::Corrupt
                } else {
                    Error::InvalidHuffmanTree
                });
                break;
            }
            // Distance: code plus up to 14 extra bits (29 at most), leaving
            // at least 27 for the next lookup.
            saved = acc;
            consume!(inftable::total_len(de));
            let distance = (inftable::value(de) + inftable::extra_value(de, saved)) as usize;
            e = lit.lookup(acc);
            if distance > history + op || distance > win_cap {
                err = Some(Error::InvalidDistance);
                break;
            }
            if length > limit - op - COPY_SLOP {
                // Only a deflate64 long match (code 285) can get here.
                exit = FastExit::Match {
                    distance: distance as u32,
                    length: length as u32,
                };
                break;
            }
            if RING {
                // Decoding inside the ring: a match reaching before index
                // 0 starts at the ring's end, ahead of the write position
                // and at least `RING_GAP` bytes from it, so it copies like
                // a far match, by chunks, unless it wraps round to index 0.
                // Picking the source without a branch keeps the matches
                // near the start of the ring as cheap as the others.
                //
                // `back` is how far before index 0 the match starts (it
                // wraps to a huge number when it does not): one compare
                // finds the rare match that runs past the ring's end.
                let back = distance.wrapping_sub(op);
                if back.wrapping_sub(1) < length - 1 {
                    op = self.copy_from_window(output, op, distance, length);
                    continue;
                }
                let wrapped = distance > op;
                let src = core::hint::select_unpredictable(
                    wrapped,
                    op.wrapping_add(ring).wrapping_sub(distance),
                    op.wrapping_sub(distance),
                );
                let period = core::hint::select_unpredictable(wrapped, RING_GAP, distance);
                copy_match_ring(output, src, op, period, length);
                op += length;
            } else if distance <= op {
                copy_match_fast(output, op, distance, length);
                op += length;
            } else {
                op = self.copy_from_window(output, op, distance, length);
            }
        }
        if let Some(e) = err {
            // The output before the bad symbol is good, and is handed out
            // before the error.
            *written = op;
            return Err(self.poison(e));
        }
        self.bit_reader.set_parts(acc, nbits);
        *consumed = ip;
        *written = op;
        if let FastExit::EndOfBlock = exit {
            self.transition_after_block();
        }
        Ok(exit)
    }

    /// The fast loop's copy of a match that starts before `output[0]`: in
    /// the output of earlier calls or, decoding inside the ring, one that
    /// runs past the ring's end. Out of line to keep the loop tight.
    /// Returns the new output position. Like [`copy_match_fast`], it may
    /// write up to 15 bytes past the match.
    #[inline(never)]
    fn copy_from_window(
        &self,
        output: &mut [u8],
        op: usize,
        distance: usize,
        length: usize,
    ) -> usize {
        let ring = self.ring;
        // The match starts `back` bytes before `output[0]`.
        let back = distance - op;
        if !self.in_ring && length <= back {
            let mut s = if back <= self.window_pos {
                self.window_pos - back
            } else {
                self.window_pos + ring - back
            };
            if s + length <= ring {
                // Wholly inside the ring and not wrapping: chunked,
                // over-reading into the ring's slack.
                let mut d = op;
                let end = op + length;
                loop {
                    let chunk: [u8; 16] = self.window[s..s + 16].try_into().unwrap();
                    output[d..d + 16].copy_from_slice(&chunk);
                    s += 16;
                    d += 16;
                    if d >= end {
                        return end;
                    }
                }
            }
        }
        let mut w = op;
        self.copy_match(output, op + length, &mut w, distance, length);
        w
    }

    /// Advance the state machine by one substep. Returns `Ok(true)` if forward
    /// progress was made (state advanced), `Ok(false)` if blocked.
    fn step(
        &mut self,
        input: &[u8],
        consumed: &mut usize,
        output: &mut [u8],
        written: &mut usize,
        limit: usize,
    ) -> Result<bool, Error> {
        match core::mem::replace(&mut self.state, DecState::Done) {
            // ── Done is the absorbing state ──────────────────────────────
            DecState::Done => {
                self.state = DecState::Done;
                Ok(false)
            }

            // ── 3-bit block header (BFINAL + BTYPE) ─────────────────────
            DecState::BlockHeader => {
                if self.bit_reader.bits_available() < 3 {
                    self.state = DecState::BlockHeader;
                    return Ok(false);
                }
                let bfinal = self.bit_reader.peek(1);
                self.bit_reader.drop_bits(1);
                let btype = self.bit_reader.peek(2) as u8;
                self.bit_reader.drop_bits(2);
                self.last_block = bfinal != 0;
                match btype {
                    0 => self.state = DecState::StoredAlign,
                    1 => {
                        // Fixed-Huffman block: the static tables, built once
                        // for a run of fixed blocks.
                        if !self.tables.fixed {
                            #[cfg(test)]
                            {
                                self.fixed_builds += 1;
                            }
                            let t = &mut *self.tables;
                            t.lit.build(&FIXED_LIT_LENGTHS, Alphabet::LitLen)?;
                            t.dist.build(&FIXED_DIST_LENGTHS, Alphabet::Dist)?;
                            t.fixed = true;
                        }
                        self.state = DecState::HuffmanBlock(HuffmanPhase::NextSymbol);
                    }
                    2 => self.state = DecState::DynamicHeader,
                    _ => return Err(self.poison(Error::InvalidBlockType)),
                }
                Ok(true)
            }

            DecState::StoredAlign => {
                self.bit_reader.align_to_byte();
                self.state = DecState::StoredLength;
                Ok(true)
            }

            DecState::StoredLength => {
                if self.bit_reader.bits_available() < 32 {
                    self.state = DecState::StoredLength;
                    return Ok(false);
                }
                let len = self.bit_reader.peek(16) as u16;
                self.bit_reader.drop_bits(16);
                let nlen = self.bit_reader.peek(16) as u16;
                self.bit_reader.drop_bits(16);
                if len != !nlen {
                    return Err(self.poison(Error::Corrupt));
                }
                self.state = DecState::Stored {
                    remaining: len as u32,
                };
                Ok(true)
            }

            DecState::Stored { mut remaining } => {
                // First drain any buffered bytes still in the bit reader.
                let mut progress = false;
                while remaining > 0 && self.bit_reader.bits_available() >= 8 && *written < limit {
                    output[*written] = self.bit_reader.peek(8) as u8;
                    *written += 1;
                    self.bit_reader.drop_bits(8);
                    remaining -= 1;
                    progress = true;
                }
                // Then copy raw input bytes directly.
                let n = (remaining as usize)
                    .min(input.len() - *consumed)
                    .min(limit - *written);
                if n > 0 {
                    output[*written..*written + n]
                        .copy_from_slice(&input[*consumed..*consumed + n]);
                    *written += n;
                    *consumed += n;
                    remaining -= n as u32;
                    progress = true;
                }
                if remaining == 0 {
                    // Ending the block is progress too, even an empty one.
                    self.transition_after_block();
                    progress = true;
                } else {
                    self.state = DecState::Stored { remaining };
                }
                Ok(progress)
            }

            DecState::DynamicHeader => {
                if self.bit_reader.bits_available() < 14 {
                    self.state = DecState::DynamicHeader;
                    return Ok(false);
                }
                let hlit = self.bit_reader.peek(5) as u8;
                self.bit_reader.drop_bits(5);
                let hdist = self.bit_reader.peek(5) as u8;
                self.bit_reader.drop_bits(5);
                let hclen = self.bit_reader.peek(4) as u8;
                self.bit_reader.drop_bits(4);
                // hlit -> 257..=286, hdist -> 1..=32 (all 32 symbols valid in deflate64),
                // hclen -> 4..=19.
                if hlit > 29 || hdist > 31 || hclen > 15 {
                    return Err(self.poison(Error::Corrupt));
                }
                self.state = DecState::DynamicHCLENLengths {
                    hlit,
                    hdist,
                    hclen,
                    idx: 0,
                    cl_lens: [0u8; 19],
                };
                Ok(true)
            }

            DecState::DynamicHCLENLengths {
                hlit,
                hdist,
                hclen,
                mut idx,
                mut cl_lens,
            } => {
                let total = hclen as usize + 4;
                let mut progress = false;
                while (idx as usize) < total {
                    if self.bit_reader.bits_available() < 3 {
                        break;
                    }
                    let len = self.bit_reader.peek(3) as u8;
                    self.bit_reader.drop_bits(3);
                    cl_lens[CODE_LENGTH_ORDER[idx as usize]] = len;
                    idx += 1;
                    progress = true;
                }
                if (idx as usize) < total {
                    self.state = DecState::DynamicHCLENLengths {
                        hlit,
                        hdist,
                        hclen,
                        idx,
                        cl_lens,
                    };
                    return Ok(progress);
                }
                let cl_dec =
                    CanonicalDecoder::<19>::from_lengths(&cl_lens).map_err(|e| self.poison(e))?;
                let hlit_count = hlit as u16 + 257;
                let hdist_count = hdist + 1;
                let work = DynamicLensWork {
                    cl_dec,
                    hlit_count,
                    hdist_count,
                    lengths: [0u8; 320],
                    pos: 0,
                    prev_len: 0,
                    sub: DynLenSub::Symbol,
                };
                self.state = DecState::DynamicCodeLengthsData(Box::new(work));
                Ok(true)
            }

            DecState::DynamicCodeLengthsData(mut work) => {
                let total = work.hlit_count as usize + work.hdist_count as usize;
                let mut progress = false;

                loop {
                    if (work.pos as usize) >= total {
                        break;
                    }
                    match work.sub {
                        DynLenSub::Symbol => {
                            match work.cl_dec.decode(&mut self.bit_reader) {
                                Ok(Some(sym)) => {
                                    progress = true;
                                    match sym {
                                        0..=15 => {
                                            work.lengths[work.pos as usize] = sym as u8;
                                            work.prev_len = sym as u8;
                                            work.pos += 1;
                                        }
                                        16 => work.sub = DynLenSub::RepeatPrev,
                                        17 => work.sub = DynLenSub::RepeatZeroShort,
                                        18 => work.sub = DynLenSub::RepeatZeroLong,
                                        _ => {
                                            return Err(self.poison(Error::Corrupt));
                                        }
                                    }
                                }
                                Ok(None) => break, // need more bits
                                Err(e) => {
                                    return Err(self.poison(e));
                                }
                            }
                        }
                        DynLenSub::RepeatPrev => {
                            if self.bit_reader.bits_available() < 2 {
                                break;
                            }
                            let n = self.bit_reader.peek(2) as usize + 3;
                            self.bit_reader.drop_bits(2);
                            if work.pos as usize + n > total || work.pos == 0 {
                                return Err(self.poison(Error::Corrupt));
                            }
                            let v = work.prev_len;
                            let p = work.pos as usize;
                            work.lengths[p..p + n].fill(v);
                            work.pos += n as u16;
                            work.sub = DynLenSub::Symbol;
                            progress = true;
                        }
                        DynLenSub::RepeatZeroShort => {
                            if self.bit_reader.bits_available() < 3 {
                                break;
                            }
                            let n = self.bit_reader.peek(3) as usize + 3;
                            self.bit_reader.drop_bits(3);
                            if work.pos as usize + n > total {
                                return Err(self.poison(Error::Corrupt));
                            }
                            let p = work.pos as usize;
                            work.lengths[p..p + n].fill(0);
                            work.pos += n as u16;
                            work.prev_len = 0;
                            work.sub = DynLenSub::Symbol;
                            progress = true;
                        }
                        DynLenSub::RepeatZeroLong => {
                            if self.bit_reader.bits_available() < 7 {
                                break;
                            }
                            let n = self.bit_reader.peek(7) as usize + 11;
                            self.bit_reader.drop_bits(7);
                            if work.pos as usize + n > total {
                                return Err(self.poison(Error::Corrupt));
                            }
                            let p = work.pos as usize;
                            work.lengths[p..p + n].fill(0);
                            work.pos += n as u16;
                            work.prev_len = 0;
                            work.sub = DynLenSub::Symbol;
                            progress = true;
                        }
                    }
                }

                if (work.pos as usize) < total {
                    self.state = DecState::DynamicCodeLengthsData(work);
                    return Ok(progress);
                }

                // Both length arrays are filled; build the two block tables.
                let hlit = work.hlit_count as usize;
                let hdist = work.hdist_count as usize;
                let t = &mut *self.tables;
                t.fixed = false;
                let r = t
                    .lit
                    .build(&work.lengths[..hlit], Alphabet::LitLen)
                    .and_then(|()| {
                        t.dist
                            .build(&work.lengths[hlit..hlit + hdist], Alphabet::Dist)
                    });
                r.map_err(|e| self.poison(e))?;
                self.state = DecState::HuffmanBlock(HuffmanPhase::NextSymbol);
                Ok(true)
            }

            DecState::HuffmanBlock(mut phase) => {
                let mut progress = false;
                loop {
                    match phase {
                        HuffmanPhase::NextSymbol => {
                            if input.len() - *consumed >= FAST_IN_MARGIN
                                && limit - *written >= FAST_OUT_MARGIN
                            {
                                let before = (*consumed, *written, self.bit_reader.parts());
                                let exit = if self.in_ring {
                                    debug_assert_eq!(limit, output.len() - WINDOW_SLACK);
                                    self.fast_huffman::<true>(input, consumed, output, written)?
                                } else {
                                    debug_assert_eq!(limit, output.len());
                                    self.fast_huffman::<false>(input, consumed, output, written)?
                                };
                                if before != (*consumed, *written, self.bit_reader.parts()) {
                                    progress = true;
                                }
                                match exit {
                                    FastExit::EndOfBlock => return Ok(true),
                                    FastExit::Match { distance, length } => {
                                        phase = HuffmanPhase::EmittingMatch {
                                            distance,
                                            remaining: length,
                                        };
                                        continue;
                                    }
                                    FastExit::Margin => {}
                                }
                            }
                            let (bits, avail) = self.bit_reader.parts();
                            let e = match self.tables.lit.decode_short(bits, avail) {
                                Ok(Some(e)) => e,
                                Ok(None) => break,
                                Err(e) => return Err(self.poison(e)),
                            };
                            self.bit_reader.drop_bits(inftable::code_len(e));
                            progress = true;
                            if e & LIT != 0 {
                                let byte = inftable::value(e) as u8;
                                if *written >= limit {
                                    // No room: hold the literal until the
                                    // next call.
                                    phase = HuffmanPhase::PendingLiteral(byte);
                                    break;
                                }
                                output[*written] = byte;
                                *written += 1;
                            } else if e & EXC == 0 {
                                phase = HuffmanPhase::LengthExtra {
                                    base_length: inftable::value(e),
                                    extra_bits: inftable::extra_bits(e) as u8,
                                };
                            } else if inftable::kind(e) == K_EOB {
                                self.transition_after_block();
                                return Ok(true);
                            } else {
                                return Err(self.poison(Error::Corrupt));
                            }
                        }
                        HuffmanPhase::LengthExtra {
                            base_length,
                            extra_bits,
                        } => {
                            if self.bit_reader.bits_available() < extra_bits as u32 {
                                break;
                            }
                            let extra = self.bit_reader.peek(extra_bits as u32) as u32;
                            self.bit_reader.drop_bits(extra_bits as u32);
                            let length = base_length + extra;
                            phase = HuffmanPhase::DistanceSymbol { length };
                            progress = true;
                        }
                        HuffmanPhase::DistanceSymbol { length } => {
                            let (bits, avail) = self.bit_reader.parts();
                            let e = match self.tables.dist.decode_short(bits, avail) {
                                Ok(Some(e)) => e,
                                Ok(None) => break,
                                Err(e) => return Err(self.poison(e)),
                            };
                            self.bit_reader.drop_bits(inftable::code_len(e));
                            progress = true;
                            if e & EXC != 0 {
                                return Err(self.poison(Error::Corrupt));
                            }
                            phase = HuffmanPhase::DistanceExtra {
                                length,
                                base_dist: inftable::value(e),
                                extra_bits: inftable::extra_bits(e) as u8,
                            };
                        }
                        HuffmanPhase::DistanceExtra {
                            length,
                            base_dist,
                            extra_bits,
                        } => {
                            if self.bit_reader.bits_available() < extra_bits as u32 {
                                break;
                            }
                            let extra = self.bit_reader.peek(extra_bits as u32) as u32;
                            self.bit_reader.drop_bits(extra_bits as u32);
                            let distance = base_dist + extra;
                            // Reject distances reaching before the start of
                            // the output (the window plus what this call has
                            // written).
                            if distance == 0
                                || (distance as usize) > self.hist_base + *written
                                || (distance as usize) > self.win_cap
                            {
                                return Err(self.poison(Error::InvalidDistance));
                            }
                            phase = HuffmanPhase::EmittingMatch {
                                distance,
                                remaining: length,
                            };
                            progress = true;
                        }
                        HuffmanPhase::EmittingMatch {
                            distance,
                            remaining,
                        } => {
                            let n = self.copy_match(
                                output,
                                limit,
                                written,
                                distance as usize,
                                remaining as usize,
                            );
                            if n > 0 {
                                progress = true;
                            }
                            let remaining = remaining - n as u32;
                            if remaining == 0 {
                                phase = HuffmanPhase::NextSymbol;
                            } else {
                                phase = HuffmanPhase::EmittingMatch {
                                    distance,
                                    remaining,
                                };
                                break;
                            }
                        }
                        HuffmanPhase::PendingLiteral(byte) => {
                            if *written >= limit {
                                break;
                            }
                            output[*written] = byte;
                            *written += 1;
                            progress = true;
                            phase = HuffmanPhase::NextSymbol;
                        }
                    }
                }
                self.state = DecState::HuffmanBlock(phase);
                Ok(progress)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `count` empty fixed-Huffman blocks (BFINAL=0, BTYPE=01, EOB): 10 bits
    /// each, no output.
    fn empty_fixed_blocks(count: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        let (mut acc, mut n) = (0u64, 0u32);
        for _ in 0..count {
            acc |= 0b010u64 << n;
            n += 10;
            while n >= 8 {
                bytes.push(acc as u8);
                acc >>= 8;
                n -= 8;
            }
        }
        bytes
    }

    #[test]
    fn fixed_tables_are_built_once() {
        let input = empty_fixed_blocks(2000);
        let mut dec = Decoder::new();
        let mut out = [0u8; 64];
        let p = dec.raw_decode(&input, &mut out).unwrap();
        assert_eq!(p.consumed, input.len());
        assert_eq!(p.written, 0);
        assert!(!p.done);
        assert_eq!(dec.fixed_builds, 1);

        // The cache survives a reset.
        dec.raw_reset();
        dec.raw_decode(&input, &mut out).unwrap();
        assert_eq!(dec.fixed_builds, 1);
    }
}
