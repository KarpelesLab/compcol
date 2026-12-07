//! Streaming engine for 7z-flavoured PPMd variant H (`Ppmd7` + the 7z
//! range decoder), shared by the standalone [`Decoder`](super::Decoder)
//! and [`SevenZDecoder`](super::SevenZDecoder).
//!
//! The caller supplies the order, the arena size and the output length;
//! the engine keeps a small input window, initialises the range coder from
//! its first five bytes and decodes a symbol whenever enough input is
//! buffered that no symbol can run short mid-way (`SYMBOL_MARGIN`), or
//! when told no more input is coming. Memory is the model arena plus the
//! window.

extern crate alloc;
use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::error::Error;

use super::ppmd7::Ppmd7;
use super::range_dec::{Mode, RangeDec, RangeDecState};

/// Input bytes kept buffered at most.
const WINDOW: usize = 64 * 1024;

/// Input one symbol can read at most: a symbol is one coder decision per
/// context it visits on its escape walk (at most 257 contexts, plus the
/// first), and the range coder gives up after 64 normalisation bytes per
/// decision (4 while it is healthy). The window keeps at least twice this
/// much readable once it is full, so decoding can always progress.
const SYMBOL_MARGIN: usize = 258 * 64;

const _: () = assert!(WINDOW / 2 > SYMBOL_MARGIN);

/// Size of the 7z range coder's initial read: a zero byte, then four
/// big-endian code bytes.
const RC_INIT_LEN: usize = 5;

pub(super) struct Stream7 {
    order: u32,
    mem_size: u32,
    target: u64,
    produced: u64,
    buf: Vec<u8>,
    /// `None` until the range coder has been initialised.
    rc: Option<RangeDecState>,
    /// Kept across [`reset`](Self::reset) and reused when the next stream
    /// asks for the same arena size.
    model: Option<Box<Ppmd7>>,
    done: bool,
}

impl Stream7 {
    pub(super) const fn new() -> Self {
        Self {
            order: 0,
            mem_size: 0,
            target: 0,
            produced: 0,
            buf: Vec::new(),
            rc: None,
            model: None,
            done: false,
        }
    }

    /// Start a new stream: `order` and `mem_size` must already be
    /// validated (and checked against the caller's memory cap). Nothing is
    /// allocated until the range coder's first bytes arrive.
    pub(super) fn start(&mut self, order: u32, mem_size: u32, target: u64) {
        self.order = order;
        self.mem_size = mem_size;
        self.target = target;
        self.reset();
    }

    /// Back to the start of the stream; keeps the model's arena.
    pub(super) fn reset(&mut self) {
        self.produced = 0;
        self.buf.clear();
        self.rc = None;
        self.done = false;
    }

    #[inline]
    pub(super) fn is_done(&self) -> bool {
        self.done
    }

    /// Offset in `buf` of the first byte not yet read.
    #[inline]
    fn pos(&self) -> usize {
        self.rc.map_or(0, |s| s.pos()).min(self.buf.len())
    }

    /// Move as much of `input` into the window as fits; returns how many
    /// bytes were taken. Takes nothing once the stream is complete.
    pub(super) fn refill(&mut self, input: &[u8]) -> usize {
        if self.done {
            return 0;
        }
        let pos = self.pos();
        // Compact only once half the window is spent, so a caller with a
        // tiny output buffer doesn't pay for a 64 KiB move on every call.
        if pos > 0 && (pos >= WINDOW / 2 || pos == self.buf.len()) {
            self.buf.drain(..pos);
            if let Some(s) = &mut self.rc {
                s.rebase(pos);
            }
        }
        let take = input.len().min(WINDOW.saturating_sub(self.buf.len()));
        self.buf.extend_from_slice(&input[..take]);
        take
    }

    /// Decode into `output[*written..]` as far as the buffered input
    /// allows. With `last`, no more input will come.
    pub(super) fn step(
        &mut self,
        output: &mut [u8],
        written: &mut usize,
        last: bool,
    ) -> Result<(), Error> {
        if self.done {
            return Ok(());
        }
        let state = match self.rc {
            Some(s) => s,
            None => {
                if self.buf.len() < RC_INIT_LEN {
                    return if last {
                        Err(Error::UnexpectedEnd)
                    } else {
                        Ok(())
                    };
                }
                let (rc, _) = RangeDec::init(Mode::SevenZip, &self.buf, 0)?;
                let model = match self.model.take() {
                    Some(m) if m.mem_size() == self.mem_size => m,
                    other => {
                        // Free the old arena before allocating the new one.
                        drop(other);
                        Box::new(Ppmd7::new(self.mem_size)?)
                    }
                };
                self.model.insert(model).init(self.order);
                let s = rc.save();
                self.rc = Some(s);
                s
            }
        };
        let Some(model) = self.model.as_deref_mut() else {
            return Err(Error::Corrupt);
        };
        let mut rc = RangeDec::resume(Mode::SevenZip, &self.buf, state);
        loop {
            if self.produced == self.target {
                if rc.overran() {
                    return Err(Error::UnexpectedEnd);
                }
                // A 7z stream leaves the coder at `code == 0` after its
                // last symbol; anything else is truncation or corruption.
                if !rc.is_finished_ok() {
                    return Err(Error::Corrupt);
                }
                self.done = true;
                break;
            }
            if *written == output.len() {
                break;
            }
            if !last && rc.available() < SYMBOL_MARGIN {
                break;
            }
            let sym = model.decode_symbol(&mut rc)?;
            if rc.err() {
                return Err(Error::Corrupt);
            }
            if rc.overran() {
                // Only the final call may read past the window: the margin
                // keeps every other symbol inside it.
                return Err(if last {
                    Error::UnexpectedEnd
                } else {
                    Error::Corrupt
                });
            }
            output[*written] = sym;
            *written += 1;
            self.produced += 1;
        }
        self.rc = Some(rc.save());
        Ok(())
    }
}
