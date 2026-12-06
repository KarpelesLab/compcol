//! ADC (Apple Data Compression).
//!
//! The simple LZSS-like codec used inside Apple disk images (`.dmg`) and HFS+
//! compressed resource forks. The stream is a flat sequence of token bytes
//! followed by their parameters — there is **no header, no trailer, no
//! checksum, no framing**. A stream simply ends when the producer stops
//! emitting bytes; the consumer stops decoding at input exhaustion.
//!
//! ## Wire format
//!
//! Each token starts with a single tag byte whose top bits select the form:
//!
//! ```text
//! 1lll_llll  (0x80..=0xFF)  raw literal run, length = (lll_llll & 0x7F) + 1
//!                           (1..=128), followed by that many literal bytes.
//!
//! 01ll_llll  (0x40..=0x7F)  "long match" — length = (lll_lll & 0x3F) + 4
//!                           (4..=67), followed by a big-endian 16-bit offset
//!                           where the actual distance back is `offset + 1`
//!                           (so 0..=65535 codes 1..=65536).
//!
//! 00ll_llHH  (0x00..=0x3F)  "short match" — length = ((b & 0x3C) >> 2) + 3
//!                           (3..=18), `HH` are the top 2 bits of a 10-bit
//!                           offset, followed by 1 byte LL holding the low
//!                           8 bits; distance = (HH<<8 | LL) + 1, 1..=1024.
//! ```
//!
//! After a match token the decoder copies from its already-decoded output
//! buffer; for runs longer than the offset, the copy is byte-by-byte and
//! repeats the window (the canonical LZ77 self-overlap trick).
//!
//! ## Streaming model
//!
//! The encoder buffers all input it has seen so far and only emits encoded
//! tokens from `raw_finish`. This is the same pattern used by `snappy` in
//! this crate — it sidesteps the otherwise tricky problem of carrying a
//! lookahead-and-deferred-emit state across `raw_encode` calls without
//! introducing an output framing layer ADC does not have. Memory cost is
//! `O(input)`; suitable for the typical ADC use case (single resource fork
//! or DMG sector, all well below tens of MiB).
//!
//! The decoder is a strict state machine — it accepts the input one byte at
//! a time and maintains a 64 KiB sliding window of already-emitted bytes
//! for match copying.

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Algorithm, RawDecoder, RawEncoder, RawProgress};

/// Zero-sized marker type implementing [`Algorithm`] for ADC.
#[derive(Debug, Clone, Copy, Default)]
pub struct Adc;

impl Algorithm for Adc {
    const NAME: &'static str = "adc";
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

// ─── encoder ──────────────────────────────────────────────────────────────

/// Maximum back-distance supported by the "long match" form.
const MAX_LONG_OFFSET: usize = 65536;
/// Maximum back-distance supported by the "short match" form.
const MAX_SHORT_OFFSET: usize = 1024;
/// Maximum length of a "long match" token.
const MAX_LONG_MATCH: usize = 67;
/// Maximum length of a "short match" token.
const MAX_SHORT_MATCH: usize = 18;
/// Minimum match length we will emit.
const MIN_MATCH: usize = 3;
/// Maximum bytes a single raw-literal token can hold.
const MAX_LITERAL_RUN: usize = 128;

/// Hash table size for the match finder. 13 bits = 8192 entries, hashed on
/// 3-byte prefixes.
const HASH_LOG: u32 = 13;
const HASH_TABLE_SIZE: usize = 1 << HASH_LOG;
const HASH_EMPTY: u32 = u32::MAX;

#[inline]
fn hash3(b0: u8, b1: u8, b2: u8) -> usize {
    let v = (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16);
    ((v.wrapping_mul(2_654_435_761)) >> (32 - HASH_LOG)) as usize
}

/// Count bytes matching at `input[a..]` and `input[b..]`, advancing the `a`
/// cursor up to (not reaching) `a_limit`. `b` is always behind `a`, so `b+len`
/// stays in bounds whenever `a+len` does. Compares 8 bytes per step via an LE
/// `u64` load + XOR + `trailing_zeros`; identical result to the scalar loop, so
/// the emitted match length (and the wire bytes) are unchanged.
#[inline]
fn match_forward(input: &[u8], a: usize, b: usize, a_limit: usize) -> usize {
    let mut len = 0usize;
    while a + len + 8 <= a_limit {
        let mut xa = [0u8; 8];
        let mut xb = [0u8; 8];
        xa.copy_from_slice(&input[a + len..a + len + 8]);
        xb.copy_from_slice(&input[b + len..b + len + 8]);
        let x = u64::from_le_bytes(xa) ^ u64::from_le_bytes(xb);
        if x != 0 {
            return len + (x.trailing_zeros() as usize >> 3);
        }
        len += 8;
    }
    while a + len < a_limit && input[a + len] == input[b + len] {
        len += 1;
    }
    len
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EncPhase {
    /// Accepting raw input bytes into `input`; nothing has been encoded yet.
    Buffering,
    /// All input has been encoded into `encoded`; bytes are being drained
    /// to the caller's output buffer.
    Flushing,
    /// Everything has been drained.
    Done,
}

pub struct Encoder {
    /// Accumulated raw input. Grows across `raw_encode` calls.
    input: Vec<u8>,
    /// Output bytes produced once `raw_finish` runs the match finder.
    encoded: Vec<u8>,
    encoded_idx: usize,
    phase: EncPhase,
}

impl Encoder {
    pub fn new() -> Self {
        Self {
            input: Vec::new(),
            encoded: Vec::new(),
            encoded_idx: 0,
            phase: EncPhase::Buffering,
        }
    }

    /// Match-find and encode `self.input` into `self.encoded`.
    fn build(&mut self) {
        self.encoded.clear();
        self.encoded_idx = 0;
        if self.input.is_empty() {
            self.phase = EncPhase::Done;
            return;
        }

        // Hash table: position of the most recent occurrence of each 3-byte
        // prefix hash. Sentinel = HASH_EMPTY.
        let mut hash_table = vec![HASH_EMPTY; HASH_TABLE_SIZE];

        let input = &self.input;
        let n = input.len();

        // Buffer of pending literal bytes that have no useful match.
        let mut pending_lit_start: usize = 0;
        let mut pending_lit_len: usize = 0;
        let mut i: usize = 0;

        // Helper: flush `pending_lit_len` literal bytes starting at
        // `pending_lit_start` into `encoded`, splitting into runs of
        // MAX_LITERAL_RUN.
        let flush_literals = |encoded: &mut Vec<u8>,
                              input: &[u8],
                              pending_lit_start: usize,
                              pending_lit_len: usize| {
            let mut off = pending_lit_start;
            let mut rem = pending_lit_len;
            while rem > 0 {
                let take = rem.min(MAX_LITERAL_RUN);
                encoded.push(0x80 | ((take - 1) as u8));
                encoded.extend_from_slice(&input[off..off + take]);
                off += take;
                rem -= take;
            }
        };

        while i + MIN_MATCH <= n {
            let h = hash3(input[i], input[i + 1], input[i + 2]);
            let prev_pos = hash_table[h] as usize;
            let prev_pos_valid = hash_table[h] != HASH_EMPTY && prev_pos < i;

            let mut best_len: usize = 0;
            let mut best_dist: usize = 0;

            if prev_pos_valid {
                let dist = i - prev_pos;
                if (1..=MAX_LONG_OFFSET).contains(&dist) {
                    // Verify the prefix matches at this hash slot, then extend.
                    if input[prev_pos] == input[i]
                        && input[prev_pos + 1] == input[i + 1]
                        && input[prev_pos + 2] == input[i + 2]
                    {
                        // Extend match length up to the maximum encodable
                        // (long form caps at 67; short form caps at 18, but
                        // we may still want the long form for offset ≤ 1024
                        // if length > 18).
                        let limit = (n - i).min(MAX_LONG_MATCH);
                        let len = 3 + match_forward(input, i + 3, prev_pos + 3, i + limit);
                        // Reject matches we cannot encode: short form needs
                        // 3+ and short offset; long form needs 4+.
                        if dist <= MAX_SHORT_OFFSET {
                            // short form covers length 3..=18, long form 4..=67.
                            // Always usable; pick at emit time.
                            best_len = len;
                            best_dist = dist;
                        } else if len >= 4 {
                            best_len = len;
                            best_dist = dist;
                        }
                    }
                }
            }

            // Update hash table for current position regardless.
            hash_table[h] = i as u32;

            if best_len >= MIN_MATCH {
                // Flush pending literals first.
                if pending_lit_len > 0 {
                    flush_literals(&mut self.encoded, input, pending_lit_start, pending_lit_len);
                    pending_lit_len = 0;
                }

                // Pick token form based on distance + length.
                // Use the SHORT form when both the offset and length fit
                // (offset ≤ 1024 AND length ≤ 18); else LONG form.
                if best_dist <= MAX_SHORT_OFFSET && best_len <= MAX_SHORT_MATCH {
                    // 00ll_llHH; length code = best_len - 3 (0..=15), offset
                    // = best_dist - 1 (0..=1023).
                    let off_code = (best_dist - 1) as u16;
                    let len_code = (best_len - MIN_MATCH) as u8; // 0..=15
                    let tag = ((len_code & 0x0F) << 2) | ((off_code >> 8) as u8 & 0x03);
                    self.encoded.push(tag);
                    self.encoded.push((off_code & 0xFF) as u8);
                } else {
                    // Long form. Need length 4..=67.
                    // Cap best_len at 67 in case caller above produced 19..=67
                    // with a short-offset (we still want the long form because
                    // the short form maxes at 18).
                    let len = best_len.min(MAX_LONG_MATCH);
                    let len_code = (len - 4) as u8; // 0..=63
                    let tag = 0x40 | (len_code & 0x3F);
                    let off_code = (best_dist - 1) as u16;
                    self.encoded.push(tag);
                    self.encoded.push((off_code >> 8) as u8);
                    self.encoded.push((off_code & 0xFF) as u8);
                }

                // Update hash table for the bytes covered by the match (we
                // skip the first byte — its hash was already recorded above).
                let match_end = i + best_len;
                let mut j = i + 1;
                while j + MIN_MATCH <= match_end.min(n) && j < n - 2 {
                    let h2 = hash3(input[j], input[j + 1], input[j + 2]);
                    hash_table[h2] = j as u32;
                    j += 1;
                }
                i = match_end;
                pending_lit_start = i;
            } else {
                pending_lit_len += 1;
                i += 1;
            }
        }

        // Anything in the tail (last MIN_MATCH-1 bytes) is a literal.
        if i < n {
            pending_lit_len += n - i;
        }
        if pending_lit_len > 0 {
            flush_literals(&mut self.encoded, input, pending_lit_start, pending_lit_len);
        }

        self.phase = EncPhase::Flushing;
    }

    fn drain_encoded(&mut self, output: &mut [u8], written: &mut usize) {
        let avail = self.encoded.len() - self.encoded_idx;
        let space = output.len() - *written;
        let n = avail.min(space);
        if n > 0 {
            output[*written..*written + n]
                .copy_from_slice(&self.encoded[self.encoded_idx..self.encoded_idx + n]);
            self.encoded_idx += n;
            *written += n;
        }
        if self.encoded_idx == self.encoded.len() {
            self.phase = EncPhase::Done;
        }
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.phase != EncPhase::Buffering {
            // Past finish — nothing further to accept.
            return Ok(RawProgress {
                consumed: 0,
                written: 0,
                done: false,
            });
        }
        let _ = output;
        self.input.extend_from_slice(input);
        Ok(RawProgress {
            consumed: input.len(),
            written: 0,
            done: false,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut written = 0usize;
        loop {
            match self.phase {
                EncPhase::Buffering => {
                    self.build();
                    // build() transitions to Flushing or Done.
                }
                EncPhase::Flushing => {
                    self.drain_encoded(output, &mut written);
                    if self.phase == EncPhase::Flushing {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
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
        self.input.clear();
        self.encoded.clear();
        self.encoded_idx = 0;
        self.phase = EncPhase::Buffering;
    }
}

// ─── decoder ──────────────────────────────────────────────────────────────

/// Decoder window size. 64 KiB covers the maximum supported back-distance.
const WINDOW_SIZE: usize = 65536;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DecPhase {
    /// Ready to read the next token tag byte.
    Tag,
    /// In a raw literal run; `remaining` literal bytes still to read from
    /// input and copy to output.
    Literal {
        remaining: u16,
    },
    /// In a long match: have the tag, need 2 more bytes for the big-endian
    /// offset. `length` is already decoded.
    LongMatchOffHi {
        length: u8,
    },
    LongMatchOffLo {
        length: u8,
        off_hi: u8,
    },
    /// In a short match: have the tag, need 1 byte for the low offset.
    /// `length` and `off_hi` already decoded.
    ShortMatchOffLo {
        length: u8,
        off_hi: u8,
    },
    /// Copying `remaining` bytes from `distance` bytes before the current
    /// output position. Stays here as long as the caller's output buffer
    /// is too small for the copy.
    Copying {
        distance: u32,
        remaining: u16,
    },
}

pub struct Decoder {
    /// Sliding window of the most recently emitted decoded bytes. Sized to
    /// `WINDOW_SIZE`; `window_pos` indexes the next byte to write.
    window: Vec<u8>,
    window_pos: usize,
    /// Total emitted byte count, used to know whether we have enough history
    /// to honor a requested back-distance.
    emitted: u64,
    phase: DecPhase,
    poisoned: bool,
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            window: vec![0u8; WINDOW_SIZE],
            window_pos: 0,
            emitted: 0,
            phase: DecPhase::Tag,
            poisoned: false,
        }
    }

    /// Bulk-emit `n` literal bytes from `src` into output and the sliding
    /// window. Caller guarantees `n` bytes of output room and `n` bytes
    /// of input. Splits the window write at the wrap boundary.
    fn emit_literal_bulk(&mut self, src: &[u8], output: &mut [u8], written: &mut usize) {
        let n = src.len();
        output[*written..*written + n].copy_from_slice(src);
        *written += n;
        // Window write: may need to split at wrap.
        let first = (WINDOW_SIZE - self.window_pos).min(n);
        self.window[self.window_pos..self.window_pos + first].copy_from_slice(&src[..first]);
        if first < n {
            let rem = n - first;
            self.window[..rem].copy_from_slice(&src[first..]);
        }
        self.window_pos = (self.window_pos + n) % WINDOW_SIZE;
        self.emitted += n as u64;
    }

    /// Bulk-copy `n` bytes from `distance` back. Caller must have
    /// verified `n <= distance` (non-overlapping) and `n` bytes of output
    /// room. Splits the read AND write at the wrap boundary.
    /// Copy the `out.len()` bytes starting `back` bytes before the window's
    /// write position (`out.len() <= back <= WINDOW_SIZE`) into `out`.
    fn read_window(&self, back: usize, out: &mut [u8]) {
        let src = (self.window_pos + WINDOW_SIZE - back) % WINDOW_SIZE;
        let a = out.len().min(WINDOW_SIZE - src);
        let (head, tail) = out.split_at_mut(a);
        head.copy_from_slice(&self.window[src..src + a]);
        tail.copy_from_slice(&self.window[..tail.len()]);
    }

    /// Append freshly decoded bytes (already in the caller's output) to the
    /// window; only the last [`WINDOW_SIZE`] can still be referenced.
    fn push_window(&mut self, mut data: &[u8]) {
        self.emitted += data.len() as u64;
        if data.len() > WINDOW_SIZE {
            let skip = data.len() - WINDOW_SIZE;
            self.window_pos = (self.window_pos + skip) % WINDOW_SIZE;
            data = &data[skip..];
        }
        while !data.is_empty() {
            let n = data.len().min(WINDOW_SIZE - self.window_pos);
            self.window[self.window_pos..self.window_pos + n].copy_from_slice(&data[..n]);
            self.window_pos = (self.window_pos + n) % WINDOW_SIZE;
            data = &data[n..];
        }
    }

    /// Decode whole tokens straight into `output` while every token is sure
    /// to fit in both buffers, then fold what was written into the window.
    /// Only called between tokens; leaves the rest to the byte-wise path.
    fn decode_fast(
        &mut self,
        input: &[u8],
        consumed: &mut usize,
        output: &mut [u8],
        written: &mut usize,
    ) -> Result<(), Error> {
        let base = *written;
        let mut i = *consumed;
        let mut o = base;
        let mut res = Ok(());
        // A token reads at most 1 + MAX_LITERAL_RUN input bytes and writes
        // at most MAX_LITERAL_RUN; the extra 16 output bytes let copies run
        // in fixed-size chunks that may spill past the token's end.
        while input.len() - i > MAX_LITERAL_RUN && output.len() - o >= MAX_LITERAL_RUN + 16 {
            // (A match is at most MAX_LONG_MATCH < MAX_LITERAL_RUN long, so
            // its 16-byte moves stay within that room too.)
            let tag = input[i];
            if tag & 0x80 != 0 {
                let n = (tag & 0x7F) as usize + 1;
                output[o..o + MAX_LITERAL_RUN]
                    .copy_from_slice(&input[i + 1..i + 1 + MAX_LITERAL_RUN]);
                i += 1 + n;
                o += n;
                continue;
            }
            let (len, dist, size) = if tag & 0x40 != 0 {
                let off = (input[i + 1] as usize) << 8 | input[i + 2] as usize;
                ((tag & 0x3F) as usize + 4, off + 1, 3)
            } else {
                let off = ((tag & 0x03) as usize) << 8 | input[i + 1] as usize;
                (((tag & 0x3C) >> 2) as usize + 3, off + 1, 2)
            };
            let back = o - base;
            if dist as u64 > self.emitted + back as u64 {
                res = Err(Error::InvalidDistance);
                break;
            }
            if dist > back {
                // The source starts in the window, before this call.
                let r = (dist - back).min(len);
                self.read_window(dist - back, &mut output[o..o + r]);
                lz_copy(output, o + r, dist, len - r);
            } else if dist >= 16 {
                // Fixed 16-byte moves beat a call to a variable-length copy
                // for these short matches. Each reads only bytes already
                // final (`dist >= 16`); the last may spill past the match
                // into bytes not decoded yet.
                let mut k = 0;
                while k < len {
                    output.copy_within(o - dist + k..o - dist + k + 16, o + k);
                    k += 16;
                }
            } else {
                // A short period: lay a 16-byte image of the repeating
                // pattern down every `step` bytes, a multiple of `dist` so
                // each copy starts in phase (the last may spill, as above).
                // The `dist` pattern bytes (the load's other bytes are
                // masked off), times a constant with a 1 every `dist` bytes.
                let mut word = [0u8; 16];
                word.copy_from_slice(&output[o - dist..o - dist + 16]);
                let pat = u128::from_le_bytes(word) & ((1u128 << (8 * dist)) - 1);
                let pat = pat.wrapping_mul(REPEAT[dist]).to_le_bytes();
                let step = 16 - 16 % dist;
                let mut k = 0;
                while k < len {
                    output[o + k..o + k + 16].copy_from_slice(&pat);
                    k += step;
                }
            }
            i += size;
            o += len;
        }
        self.push_window(&output[base..o]);
        *consumed = i;
        *written = o;
        res
    }

    /// Emit `n` bytes of a match `distance` back into `output[*written..]`
    /// and the window.
    fn copy_chunk(&mut self, distance: u32, n: usize, output: &mut [u8], written: &mut usize) {
        let d = distance as usize;
        if n == 0 {
        } else if d >= n {
            self.copy_match_bulk(distance, n, output, written);
        } else {
            // Overlapping: the first `d` bytes come from the window, the
            // rest repeat them.
            let out = &mut output[*written..*written + n];
            self.read_window(d, &mut out[..d]);
            lz_copy(out, d, d, n - d);
            self.push_window(out);
            *written += n;
        }
    }

    fn copy_match_bulk(&mut self, distance: u32, n: usize, output: &mut [u8], written: &mut usize) {
        let d = distance as usize;
        let src_idx = (self.window_pos + WINDOW_SIZE - d) % WINDOW_SIZE;
        // Source may wrap at WINDOW_SIZE.
        let src_first = (WINDOW_SIZE - src_idx).min(n);
        // Write into output (which is linear).
        output[*written..*written + src_first]
            .copy_from_slice(&self.window[src_idx..src_idx + src_first]);
        if src_first < n {
            let rem = n - src_first;
            output[*written + src_first..*written + n].copy_from_slice(&self.window[..rem]);
        }
        // Now copy those bytes back into the window at window_pos (may wrap).
        let dst_first = (WINDOW_SIZE - self.window_pos).min(n);
        // Read from the contiguous output we just wrote.
        let out_slice = &output[*written..*written + n];
        self.window[self.window_pos..self.window_pos + dst_first]
            .copy_from_slice(&out_slice[..dst_first]);
        if dst_first < n {
            let rem = n - dst_first;
            self.window[..rem].copy_from_slice(&out_slice[dst_first..]);
        }
        self.window_pos = (self.window_pos + n) % WINDOW_SIZE;
        *written += n;
        self.emitted += n as u64;
    }
}

/// `REPEAT[d]` has a 1 in the low bit of every `d`-th byte (`d` in
/// `1..16`): multiplying a `d`-byte value by it repeats the value across
/// a 16-byte word (the partial copy at the top is cut off).
const REPEAT: [u128; 16] = {
    let mut t = [0u128; 16];
    let mut d = 1;
    while d < 16 {
        let mut j = 0;
        while j < 16 {
            t[d] |= 1 << (8 * j);
            j += d;
        }
        d += 1;
    }
    t
};

/// Copy `len` bytes to `buf[dst..]` from `dist` bytes earlier
/// (`1 <= dist <= dst` unless `len == 0`), where the source may overlap
/// what is being written (so the `dist`-byte pattern repeats).
#[inline]
fn lz_copy(buf: &mut [u8], dst: usize, dist: usize, len: usize) {
    if len == 0 {
        return;
    }
    let src = dst - dist;
    if len <= dist {
        buf.copy_within(src..src + len, dst);
    } else if dist == 1 {
        let b = buf[src];
        buf[dst..dst + len].fill(b);
    } else {
        // `buf[src..dst + done]` repeats with period `dist`, and `done`
        // stays a multiple of it, so each step doubles the copied run.
        let mut done = 0;
        while done < len {
            let n = (len - done).min(dist + done);
            buf.copy_within(src..src + n, dst + done);
            done += n;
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
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        let mut consumed = 0usize;
        let mut written = 0usize;

        loop {
            // Always drain any in-progress copy first; it needs output room.
            if let DecPhase::Copying {
                distance,
                remaining,
            } = self.phase
            {
                let chunk = (remaining as usize).min(output.len() - written);
                self.copy_chunk(distance, chunk, output, &mut written);
                let rem = remaining - chunk as u16;
                if rem > 0 {
                    self.phase = DecPhase::Copying {
                        distance,
                        remaining: rem,
                    };
                    return Ok(RawProgress {
                        consumed,
                        written,
                        done: false,
                    });
                }
                self.phase = DecPhase::Tag;
                continue;
            }

            // Literal run also wants output room (and input).
            if let DecPhase::Literal { remaining } = self.phase {
                let mut rem = remaining;
                let in_room = input.len() - consumed;
                let out_room = output.len() - written;
                let chunk = (rem as usize).min(in_room).min(out_room);
                if chunk > 0 {
                    let src = &input[consumed..consumed + chunk];
                    self.emit_literal_bulk(src, output, &mut written);
                    consumed += chunk;
                    rem -= chunk as u16;
                }
                if rem > 0 {
                    self.phase = DecPhase::Literal { remaining: rem };
                    return Ok(RawProgress {
                        consumed,
                        written,
                        done: false,
                    });
                }
                self.phase = DecPhase::Tag;
                continue;
            }

            // Need an input byte for anything else.
            if consumed == input.len() {
                return Ok(RawProgress {
                    consumed,
                    written,
                    done: false,
                });
            }

            if self.phase == DecPhase::Tag {
                if let Err(e) = self.decode_fast(input, &mut consumed, output, &mut written) {
                    self.poisoned = true;
                    return Err(e);
                }
                if consumed == input.len() {
                    return Ok(RawProgress {
                        consumed,
                        written,
                        done: false,
                    });
                }
            }

            match self.phase {
                DecPhase::Tag => {
                    let tag = input[consumed];
                    consumed += 1;
                    if tag & 0x80 != 0 {
                        // Raw literal run, 1..=128 bytes.
                        let len = ((tag & 0x7F) as u16) + 1;
                        self.phase = DecPhase::Literal { remaining: len };
                    } else if tag & 0x40 != 0 {
                        // Long match: length now, offset next 2 bytes BE.
                        let length = (tag & 0x3F) + 4; // 4..=67
                        self.phase = DecPhase::LongMatchOffHi { length };
                    } else {
                        // Short match: length and high offset now, low next byte.
                        let length = ((tag & 0x3C) >> 2) + 3; // 3..=18
                        let off_hi = tag & 0x03;
                        self.phase = DecPhase::ShortMatchOffLo { length, off_hi };
                    }
                }
                DecPhase::LongMatchOffHi { length } => {
                    let off_hi = input[consumed];
                    consumed += 1;
                    self.phase = DecPhase::LongMatchOffLo { length, off_hi };
                }
                DecPhase::LongMatchOffLo { length, off_hi } => {
                    let off_lo = input[consumed];
                    consumed += 1;
                    let offset = ((off_hi as u32) << 8) | (off_lo as u32);
                    let distance = offset + 1; // 1..=65536
                    if (distance as u64) > self.emitted {
                        self.poisoned = true;
                        return Err(Error::InvalidDistance);
                    }
                    self.phase = DecPhase::Copying {
                        distance,
                        remaining: length as u16,
                    };
                }
                DecPhase::ShortMatchOffLo { length, off_hi } => {
                    let off_lo = input[consumed];
                    consumed += 1;
                    let distance = (((off_hi as u32) << 8) | (off_lo as u32)) + 1;
                    if (distance as u64) > self.emitted {
                        self.poisoned = true;
                        return Err(Error::InvalidDistance);
                    }
                    self.phase = DecPhase::Copying {
                        distance,
                        remaining: length as u16,
                    };
                }
                DecPhase::Literal { .. } | DecPhase::Copying { .. } => {
                    // Already handled above.
                    debug_assert!(false, "should have been handled at top of loop");
                }
            }
        }
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        let mut written = 0usize;

        // Drain any in-flight copy.
        if let DecPhase::Copying {
            distance,
            remaining,
        } = self.phase
        {
            let chunk = (remaining as usize).min(output.len() - written);
            self.copy_chunk(distance, chunk, output, &mut written);
            let rem = remaining - chunk as u16;
            if rem > 0 {
                self.phase = DecPhase::Copying {
                    distance,
                    remaining: rem,
                };
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: false,
                });
            }
            self.phase = DecPhase::Tag;
        }

        match self.phase {
            DecPhase::Tag => Ok(RawProgress {
                consumed: 0,
                written,
                done: true,
            }),
            DecPhase::Literal { .. }
            | DecPhase::LongMatchOffHi { .. }
            | DecPhase::LongMatchOffLo { .. }
            | DecPhase::ShortMatchOffLo { .. } => Err(Error::UnexpectedEnd),
            DecPhase::Copying { .. } => Ok(RawProgress {
                consumed: 0,
                written,
                done: false,
            }),
        }
    }

    fn raw_reset(&mut self) {
        // Zero the window so a fresh stream cannot accidentally lookback
        // into the previous run's data.
        for b in self.window.iter_mut() {
            *b = 0;
        }
        self.window_pos = 0;
        self.emitted = 0;
        self.phase = DecPhase::Tag;
        self.poisoned = false;
    }
}
