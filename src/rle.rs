//! Run-length encoding.
//!
//! Wire format: a sequence of `[count: u8][byte: u8]` pairs, where `count`
//! is in `1..=255`. Runs longer than 255 are split across multiple pairs.
//! A `count` of `0` is reserved as a corruption marker.
//!
//! This algorithm is not chosen for compression ratio — it is the smallest
//! interesting state machine for validating the streaming trait shape.

use crate::error::Error;
use crate::traits::{Algorithm, RawDecoder, RawEncoder, RawProgress};

/// Zero-sized marker type implementing [`Algorithm`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Rle;

impl Algorithm for Rle {
    const NAME: &'static str = "rle";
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

#[derive(Debug, Clone, Copy)]
enum EncState {
    /// No run in progress; encoder is fresh or just flushed.
    Empty,
    /// Accumulating a run of `byte`; `count` is `1..=255`.
    Run { byte: u8, count: u8 },
    /// A `[count][value]` pair was started in the previous call but only the
    /// count made it into the caller's output. `value` is owed on the next
    /// available output byte.
    PartialPair { value: u8 },
}

#[derive(Debug, Clone, Copy)]
pub struct Encoder {
    state: EncState,
}

impl Encoder {
    pub const fn new() -> Self {
        Self {
            state: EncState::Empty,
        }
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

/// The even-indexed bytes of a little-endian `u128`.
const EVEN_BYTES: u128 = 0x00FF_00FF_00FF_00FF_00FF_00FF_00FF_00FF;
/// A 1 in every byte.
const ONE_EACH: u128 = 0x0101_0101_0101_0101_0101_0101_0101_0101;

/// Bytes 1, 3, …, 15 of `w`, packed into a `u64` (in order).
#[inline]
fn gather_odd_bytes(w: u128) -> u64 {
    let v = (w >> 8) & EVEN_BYTES;
    let v = (v | (v >> 8)) & 0x0000_FFFF_0000_FFFF_0000_FFFF_0000_FFFF;
    let v = (v | (v >> 16)) & 0x0000_0000_FFFF_FFFF_0000_0000_FFFF_FFFF;
    (v | (v >> 32)) as u64
}

/// The bytes of `x` placed at bytes 0, 2, …, 14 of a `u128` (the inverse
/// of [`gather_odd_bytes`] up to the byte offset).
#[inline]
fn spread_bytes(x: u64) -> u128 {
    let v = x as u128;
    let v = (v | (v << 32)) & 0x0000_0000_FFFF_FFFF_0000_0000_FFFF_FFFF;
    let v = (v | (v << 16)) & 0x0000_FFFF_0000_FFFF_0000_FFFF_0000_FFFF;
    (v | (v << 8)) & EVEN_BYTES
}

/// With no run in progress, emit whole runs while each is known to be
/// complete — the byte after it is in `input` (a different byte, or a
/// 256th equal one) — and its pair fits in `output`. A run reaching the end
/// of `input` is left to the byte-at-a-time path, which may extend it on
/// the next call.
fn encode_runs(input: &[u8], consumed: &mut usize, output: &mut [u8], written: &mut usize) {
    let mut i = *consumed;
    let mut o = *written;
    while output.len() - o >= 2 && i < input.len() {
        // Eight single-byte runs in a row (no byte equal to the next among
        // nine): emit their pairs at once.
        if input.len() - i >= 9 && output.len() - o >= 16 {
            let x = u64::from_le_bytes(input[i..i + 8].try_into().unwrap_or([0; 8]));
            let y = u64::from_le_bytes(input[i + 1..i + 9].try_into().unwrap_or([0; 8]));
            let d = x ^ y;
            const ONES: u64 = 0x0101_0101_0101_0101;
            if d.wrapping_sub(ONES) & !d & (ONES << 7) == 0 {
                let pairs = (spread_bytes(x) << 8) | (EVEN_BYTES & ONE_EACH);
                output[o..o + 16].copy_from_slice(&pairs.to_le_bytes());
                i += 8;
                o += 16;
                continue;
            }
        }
        let b = input[i];
        let max = (input.len() - i).min(u8::MAX as usize);
        let mut n = 1;
        let splat = u64::from(b) * 0x0101_0101_0101_0101;
        while n + 8 <= max {
            let w = u64::from_le_bytes(input[i + n..i + n + 8].try_into().unwrap_or([0; 8]));
            let d = w ^ splat;
            if d != 0 {
                n += (d.trailing_zeros() / 8) as usize;
                break;
            }
            n += 8;
        }
        while n < max && input[i + n] == b {
            n += 1;
        }
        if i + n == input.len() {
            break;
        }
        output[o] = n as u8;
        output[o + 1] = b;
        o += 2;
        i += n;
    }
    *consumed = i;
    *written = o;
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut consumed = 0usize;
        let mut written = 0usize;

        loop {
            if let EncState::Empty = self.state {
                encode_runs(input, &mut consumed, output, &mut written);
            }
            // Always finish any owed value byte first.
            if let EncState::PartialPair { value } = self.state {
                if written == output.len() {
                    return Ok(RawProgress {
                        consumed,
                        written,
                        done: false,
                    });
                }
                output[written] = value;
                written += 1;
                self.state = EncState::Empty;
            }

            // Nothing more we can do without more input.
            if consumed == input.len() {
                return Ok(RawProgress {
                    consumed,
                    written,
                    done: false,
                });
            }

            let b = input[consumed];

            match self.state {
                EncState::Empty => {
                    self.state = EncState::Run { byte: b, count: 1 };
                    consumed += 1;
                }
                EncState::Run { byte, count } if byte == b && count < u8::MAX => {
                    self.state = EncState::Run {
                        byte,
                        count: count + 1,
                    };
                    consumed += 1;
                }
                EncState::Run { byte, count } => {
                    // Need to flush this pair before we can keep going.
                    if written == output.len() {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    output[written] = count;
                    written += 1;
                    if written == output.len() {
                        // Only the count fit; remember to emit the value later.
                        self.state = EncState::PartialPair { value: byte };
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    output[written] = byte;
                    written += 1;
                    self.state = EncState::Empty;
                    // Loop continues — we still have not consumed `b`.
                }
                EncState::PartialPair { .. } => {
                    // Already handled at the top of the loop; unreachable here.
                    debug_assert!(false, "PartialPair should have been drained");
                }
            }
        }
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut written = 0usize;

        // Drain a pending value byte first.
        if let EncState::PartialPair { value } = self.state {
            if written == output.len() {
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: false,
                });
            }
            output[written] = value;
            written += 1;
            self.state = EncState::Empty;
        }

        // Emit the trailing run, if any.
        if let EncState::Run { byte, count } = self.state {
            if written == output.len() {
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: false,
                });
            }
            output[written] = count;
            written += 1;
            if written == output.len() {
                self.state = EncState::PartialPair { value: byte };
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: false,
                });
            }
            output[written] = byte;
            written += 1;
            self.state = EncState::Empty;
        }

        Ok(RawProgress {
            consumed: 0,
            written,
            done: matches!(self.state, EncState::Empty),
        })
    }

    fn raw_reset(&mut self) {
        self.state = EncState::Empty;
    }
}

// ─── decoder ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
enum DecState {
    /// Waiting for the next pair's count byte.
    ExpectCount,
    /// Read a count; waiting for the value byte that pairs with it.
    ExpectValue { count: u8 },
    /// Emitting a fully-decoded run; `remaining` bytes of `value` still owed.
    EmittingRun { value: u8, remaining: u8 },
}

#[derive(Debug, Clone, Copy)]
pub struct Decoder {
    state: DecState,
}

impl Decoder {
    pub const fn new() -> Self {
        Self {
            state: DecState::ExpectCount,
        }
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Expand whole `[count][value]` pairs while one is sure to fit (its two
/// bytes are in `input`, and `output` has 16 bytes of room past its run so
/// short runs can be stored as one fixed 16-byte splat). Stops before a
/// zero count, leaving the error to the pair-at-a-time path.
fn decode_pairs(input: &[u8], consumed: &mut usize, output: &mut [u8], written: &mut usize) {
    let mut i = *consumed;
    let mut o = *written;
    while input.len() - i >= 2 {
        // Eight single-byte runs in a row (common on data that barely
        // repeats): their values are the odd bytes of the 16-byte group.
        if input.len() - i >= 16 && output.len() - o >= 8 {
            let w = u128::from_le_bytes(input[i..i + 16].try_into().unwrap_or([0; 16]));
            if w & EVEN_BYTES == EVEN_BYTES & ONE_EACH {
                output[o..o + 8].copy_from_slice(&gather_odd_bytes(w).to_le_bytes());
                i += 16;
                o += 8;
                continue;
            }
        }
        let (count, value) = (input[i] as usize, input[i + 1]);
        if count == 0 || output.len() - o < count.max(16) {
            break;
        }
        if count <= 16 {
            // May spill past the run into bytes not written yet.
            output[o..o + 16].fill(value);
        } else {
            output[o..o + count].fill(value);
        }
        i += 2;
        o += count;
    }
    *consumed = i;
    *written = o;
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut consumed = 0usize;
        let mut written = 0usize;

        loop {
            match self.state {
                DecState::EmittingRun { value, remaining } => {
                    if written == output.len() {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let space = output.len() - written;
                    let n = core::cmp::min(remaining as usize, space);
                    for slot in &mut output[written..written + n] {
                        *slot = value;
                    }
                    written += n;
                    let new_remaining = remaining - n as u8;
                    if new_remaining == 0 {
                        self.state = DecState::ExpectCount;
                    } else {
                        self.state = DecState::EmittingRun {
                            value,
                            remaining: new_remaining,
                        };
                        // Output buffer is full, so we cannot continue.
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                DecState::ExpectCount => {
                    decode_pairs(input, &mut consumed, output, &mut written);
                    if consumed == input.len() {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let count = input[consumed];
                    consumed += 1;
                    if count == 0 {
                        return Err(Error::Corrupt);
                    }
                    self.state = DecState::ExpectValue { count };
                }
                DecState::ExpectValue { count } => {
                    if consumed == input.len() {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    let value = input[consumed];
                    consumed += 1;
                    self.state = DecState::EmittingRun {
                        value,
                        remaining: count,
                    };
                }
            }
        }
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut written = 0usize;

        if let DecState::EmittingRun { value, remaining } = self.state {
            let space = output.len() - written;
            let n = core::cmp::min(remaining as usize, space);
            for slot in &mut output[written..written + n] {
                *slot = value;
            }
            written += n;
            let new_remaining = remaining - n as u8;
            if new_remaining == 0 {
                self.state = DecState::ExpectCount;
            } else {
                self.state = DecState::EmittingRun {
                    value,
                    remaining: new_remaining,
                };
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: false,
                });
            }
        }

        match self.state {
            DecState::ExpectCount => Ok(RawProgress {
                consumed: 0,
                written,
                done: true,
            }),
            DecState::ExpectValue { .. } => Err(Error::UnexpectedEnd),
            DecState::EmittingRun { .. } => Ok(RawProgress {
                consumed: 0,
                written,
                done: false,
            }),
        }
    }

    fn raw_reset(&mut self) {
        self.state = DecState::ExpectCount;
    }
}
