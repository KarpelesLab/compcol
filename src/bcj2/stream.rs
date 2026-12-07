//! Push-style streaming BCJ2 decoder ([`Bcj2Decoder`]).
//!
//! Holds no buffers of its own beyond a few bytes of per-branch state, so
//! memory use is constant regardless of the output length: the caller hands
//! in whatever pieces of the four streams it has and an output buffer, and
//! gets back how much of each stream was consumed, how much was written, and
//! what the decoder needs next.

use super::{
    BIT_MODEL_TOTAL, NUM_MODEL_BITS, NUM_MOVE_BITS, NUM_PROBS, PROB_INIT, TOP_VALUE, is_e8_e9,
    is_jcc, prob_index,
};
use crate::error::Error;

/// One of the four BCJ2 input streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bcj2Stream {
    /// The main stream: every output byte except converted branch operands.
    Main,
    /// Big-endian absolute targets of converted `E8` calls.
    Call,
    /// Big-endian absolute targets of converted `E9` / `0F 8x` jumps.
    Jump,
    /// The range-coded control stream.
    Rc,
}

impl Bcj2Stream {
    #[inline]
    fn index(self) -> usize {
        match self {
            Bcj2Stream::Main => 0,
            Bcj2Stream::Call => 1,
            Bcj2Stream::Jump => 2,
            Bcj2Stream::Rc => 3,
        }
    }
}

/// Bytes consumed from each input stream and written to the output by one
/// [`Bcj2Decoder::decode`] call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Bcj2Progress {
    /// Bytes read from the `main` slice.
    pub main: usize,
    /// Bytes read from the `call` slice.
    pub call: usize,
    /// Bytes read from the `jump` slice.
    pub jump: usize,
    /// Bytes read from the `rc` slice.
    pub rc: usize,
    /// Bytes written to the `output` slice.
    pub written: usize,
}

/// Why a [`Bcj2Decoder::decode`] call returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bcj2Status {
    /// The decoder used up the slice it was given for this stream and
    /// cannot go on without more of it. Supply more bytes of that stream
    /// (and the unconsumed rest of the others), or, if the stream has no
    /// more bytes, call [`Bcj2Decoder::mark_end`]: the next call then fails
    /// with [`Error::UnexpectedEnd`].
    NeedInput(Bcj2Stream),
    /// `output` is full. Drain it and call again.
    OutputFull,
    /// All `out_len` bytes have been produced. Further calls return
    /// `StreamEnd` without consuming or writing anything.
    StreamEnd,
}

#[derive(Debug, Clone, Copy)]
enum State {
    /// Collecting the 5-byte range-coder header from `rc`.
    Header {
        buf: [u8; 5],
        have: u8,
    },
    /// Copying bytes from `main`.
    Main,
    /// A branch candidate `b` was just emitted; its control bit is pending.
    Bit {
        b: u8,
        prev_before: u8,
    },
    /// Collecting a converted branch's 4-byte target from `call` / `jump`.
    Operand {
        call: bool,
        abs: u32,
        have: u8,
    },
    /// Writing out a restored 4-byte relative operand.
    Flush {
        bytes: [u8; 4],
        next: u8,
    },
    Done,
    Failed(Error),
}

/// Streaming BCJ2 decoder with constant memory use.
///
/// Recombines the four BCJ2 streams (main, call, jump, rc) into the
/// original data, `out_len` bytes of it (the 7z coder's unpack size),
/// without holding any stream in memory. It works in `no_std` and does not
/// allocate. With the `std` feature, [`Bcj2Reader`](super::Bcj2Reader)
/// wraps it around four `std::io::Read` sources.
///
/// # Driving it
///
/// Call [`decode`](Self::decode) with the bytes you currently have of each
/// stream and an output buffer. It consumes what it can, then returns a
/// [`Bcj2Progress`] (bytes consumed from each stream, bytes written) and a
/// [`Bcj2Status`]:
///
/// * [`Bcj2Status::NeedInput`]`(s)` — stream `s` ran dry. Supply more of
///   it, or call [`mark_end`](Self::mark_end)`(s)` if it has no more.
/// * [`Bcj2Status::OutputFull`] — drain the output and call again.
/// * [`Bcj2Status::StreamEnd`] — all `out_len` bytes have been written.
///
/// Unconsumed bytes of each slice must be passed again on the next call,
/// as with [`Decoder`](crate::Decoder). Bytes the decoder never needed
/// (trailing data after the last one used) are ignored, as by
/// [`decode`](super::decode).
///
/// A stream that ends early is an error, not short output: once a stream
/// has been [marked as ended](Self::mark_end), needing more of it returns
/// [`Error::UnexpectedEnd`].
///
/// # Errors
///
/// [`Error::Corrupt`] for a bad rc header or a converted branch whose
/// operand would run past `out_len`; [`Error::UnexpectedEnd`] for a stream
/// marked as ended that is needed. These are the errors
/// [`decode`](super::decode) returns for the same streams, except that
/// `decode` checks up front that `out_len` is no larger than the main, call
/// and jump streams put together, which a streaming decoder cannot know; so
/// for such input this decoder may report a `Corrupt` it meets first where
/// `decode` reports `UnexpectedEnd`. After an error the decoder keeps
/// returning that error.
///
/// # Example
///
/// ```
/// use compcol::bcj2::{self, Bcj2Decoder, Bcj2Status, Bcj2Stream};
///
/// let input: Vec<u8> = (0..1000u32).flat_map(|i| [0xE8, i as u8, 0, 0, 0, 0x90]).collect();
/// let (main, call, jump, rc) = bcj2::encode(&input);
///
/// let mut dec = Bcj2Decoder::new(input.len() as u64);
/// // Feed every stream in 7-byte pieces and drain a 100-byte output buffer.
/// let streams = [&main[..], &call[..], &jump[..], &rc[..]];
/// let mut have = [0usize; 4]; // bytes handed to the decoder so far
/// let mut used = [0usize; 4]; // bytes it consumed
/// let mut out = Vec::new();
/// let mut buf = [0u8; 100];
/// loop {
///     let s = |i: usize| &streams[i][used[i]..have[i]];
///     let (p, status) = dec.decode(s(0), s(1), s(2), s(3), &mut buf)?;
///     for (u, n) in used.iter_mut().zip([p.main, p.call, p.jump, p.rc]) {
///         *u += n;
///     }
///     out.extend_from_slice(&buf[..p.written]);
///     match status {
///         Bcj2Status::StreamEnd => break,
///         Bcj2Status::OutputFull => {}
///         Bcj2Status::NeedInput(which) => {
///             let i = match which {
///                 Bcj2Stream::Main => 0,
///                 Bcj2Stream::Call => 1,
///                 Bcj2Stream::Jump => 2,
///                 Bcj2Stream::Rc => 3,
///             };
///             if have[i] == streams[i].len() {
///                 dec.mark_end(which); // next call fails with UnexpectedEnd
///             } else {
///                 have[i] = (have[i] + 7).min(streams[i].len());
///             }
///         }
///     }
/// }
/// assert_eq!(out, input);
/// # Ok::<(), compcol::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Bcj2Decoder {
    out_len: u64,
    /// Output bytes produced so far (the format's `ip`).
    pos: u64,
    prev: u8,
    range: u32,
    code: u32,
    probs: [u16; NUM_PROBS],
    ended: [bool; 4],
    state: State,
}

impl Bcj2Decoder {
    /// Create a decoder that will produce exactly `out_len` bytes.
    pub fn new(out_len: u64) -> Self {
        Self {
            out_len,
            pos: 0,
            prev: 0,
            range: 0xFFFF_FFFF,
            code: 0,
            probs: [PROB_INIT; NUM_PROBS],
            ended: [false; 4],
            state: State::Header {
                buf: [0; 5],
                have: 0,
            },
        }
    }

    /// The total output length given to [`new`](Self::new).
    pub fn out_len(&self) -> u64 {
        self.out_len
    }

    /// Output bytes produced so far.
    pub fn position(&self) -> u64 {
        self.pos
    }

    /// True once all `out_len` bytes have been produced.
    pub fn is_finished(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// Declare that `stream` has no bytes beyond those already passed to
    /// [`decode`](Self::decode). From then on, a `decode` call that needs
    /// more of it, after using up the slice it was given, fails with
    /// [`Error::UnexpectedEnd`] instead of returning
    /// [`Bcj2Status::NeedInput`].
    pub fn mark_end(&mut self, stream: Bcj2Stream) {
        self.ended[stream.index()] = true;
    }

    /// Decode from the given pieces of the four streams into `output`.
    ///
    /// See the [type-level docs](Self) for the calling pattern. On `Err`
    /// the decoder is poisoned and the bytes written to `output` by this
    /// call are not reported.
    pub fn decode(
        &mut self,
        main: &[u8],
        call: &[u8],
        jump: &[u8],
        rc: &[u8],
        output: &mut [u8],
    ) -> Result<(Bcj2Progress, Bcj2Status), Error> {
        let mut p = Bcj2Progress::default();
        match self.run(main, call, jump, rc, output, &mut p) {
            Ok(status) => Ok((p, status)),
            Err(e) => {
                self.state = State::Failed(e);
                Err(e)
            }
        }
    }

    #[inline]
    fn need(&self, stream: Bcj2Stream) -> Result<Bcj2Status, Error> {
        if self.ended[stream.index()] {
            Err(Error::UnexpectedEnd)
        } else {
            Ok(Bcj2Status::NeedInput(stream))
        }
    }

    fn run(
        &mut self,
        main: &[u8],
        call: &[u8],
        jump: &[u8],
        rc: &[u8],
        output: &mut [u8],
        p: &mut Bcj2Progress,
    ) -> Result<Bcj2Status, Error> {
        loop {
            match self.state {
                State::Failed(e) => return Err(e),
                State::Done => return Ok(Bcj2Status::StreamEnd),
                State::Header { mut buf, mut have } => {
                    // Gather all five bytes before validating, so a short rc
                    // stream reports UnexpectedEnd exactly like `decode`.
                    while (have as usize) < buf.len() {
                        let Some(&byte) = rc.get(p.rc) else {
                            self.state = State::Header { buf, have };
                            return self.need(Bcj2Stream::Rc);
                        };
                        buf[have as usize] = byte;
                        have += 1;
                        p.rc += 1;
                    }
                    if buf[0] != 0 {
                        return Err(Error::Corrupt);
                    }
                    self.code = u32::from_be_bytes([buf[1], buf[2], buf[3], buf[4]]);
                    self.range = 0xFFFF_FFFF;
                    self.state = State::Main;
                }
                State::Main => {
                    // Hot loop: copy plain bytes until a branch candidate.
                    loop {
                        if self.pos >= self.out_len {
                            self.state = State::Done;
                            break;
                        }
                        let Some(slot) = output.get_mut(p.written) else {
                            return Ok(Bcj2Status::OutputFull);
                        };
                        let Some(&b) = main.get(p.main) else {
                            return self.need(Bcj2Stream::Main);
                        };
                        *slot = b;
                        p.main += 1;
                        p.written += 1;
                        self.pos += 1;
                        let prev_before = self.prev;
                        self.prev = b;
                        if is_e8_e9(b) || is_jcc(prev_before, b) {
                            self.state = State::Bit { b, prev_before };
                            break;
                        }
                    }
                }
                State::Bit { b, prev_before } => {
                    if self.range < TOP_VALUE {
                        let Some(&byte) = rc.get(p.rc) else {
                            return self.need(Bcj2Stream::Rc);
                        };
                        p.rc += 1;
                        self.range <<= 8;
                        self.code = (self.code << 8) | byte as u32;
                    }
                    let prob = &mut self.probs[prob_index(b, prev_before)];
                    let ttt = *prob as u32;
                    let bound = (self.range >> NUM_MODEL_BITS) * ttt;
                    if self.code < bound {
                        self.range = bound;
                        *prob = (ttt + ((BIT_MODEL_TOTAL - ttt) >> NUM_MOVE_BITS)) as u16;
                        self.state = State::Main;
                    } else {
                        self.range -= bound;
                        self.code -= bound;
                        *prob = (ttt - (ttt >> NUM_MOVE_BITS)) as u16;
                        // The converted operand must fit in the output.
                        if self.out_len.saturating_sub(self.pos) < 4 {
                            return Err(Error::Corrupt);
                        }
                        self.state = State::Operand {
                            call: b == 0xE8,
                            abs: 0,
                            have: 0,
                        };
                    }
                }
                State::Operand {
                    call: is_call,
                    mut abs,
                    mut have,
                } => {
                    let (src, used, which) = if is_call {
                        (call, &mut p.call, Bcj2Stream::Call)
                    } else {
                        (jump, &mut p.jump, Bcj2Stream::Jump)
                    };
                    while have < 4 {
                        let Some(&byte) = src.get(*used) else {
                            self.state = State::Operand {
                                call: is_call,
                                abs,
                                have,
                            };
                            return self.need(which);
                        };
                        *used += 1;
                        abs = (abs << 8) | byte as u32;
                        have += 1;
                    }
                    // dest = abs - (ip + 4), ip being the output position of
                    // the operand's first byte. Modular by definition.
                    let dest = abs.wrapping_sub((self.pos as u32).wrapping_add(4));
                    self.prev = (dest >> 24) as u8;
                    self.state = State::Flush {
                        bytes: dest.to_le_bytes(),
                        next: 0,
                    };
                }
                State::Flush { bytes, mut next } => {
                    while let Some(&byte) = bytes.get(next as usize) {
                        let Some(slot) = output.get_mut(p.written) else {
                            self.state = State::Flush { bytes, next };
                            return Ok(Bcj2Status::OutputFull);
                        };
                        *slot = byte;
                        p.written += 1;
                        self.pos += 1;
                        next += 1;
                    }
                    self.state = State::Main;
                }
            }
        }
    }
}
