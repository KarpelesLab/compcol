//! `std::io::Read` wrapper around [`Bcj2Decoder`] (`std` feature).

extern crate std;

use alloc::vec;
use alloc::vec::Vec;
use std::io::{self, Read};

use super::{Bcj2Decoder, Bcj2Status, Bcj2Stream};

/// Buffer size for the main stream, which carries nearly all the bytes.
const MAIN_BUF: usize = 16 * 1024;
/// Buffer size for the call, jump and rc streams.
const SIDE_BUF: usize = 4 * 1024;

/// One input stream's read-ahead buffer.
struct InBuf {
    buf: Vec<u8>,
    start: usize,
    end: usize,
}

impl InBuf {
    fn new(size: usize) -> Self {
        Self {
            buf: vec![0; size],
            start: 0,
            end: 0,
        }
    }

    fn data(&self) -> &[u8] {
        self.buf.get(self.start..self.end).unwrap_or(&[])
    }

    fn consume(&mut self, n: usize) {
        self.start = self.start.saturating_add(n).min(self.end);
    }

    /// Refill from `r` once everything buffered has been consumed.
    /// Returns `false` at end of stream.
    fn refill<R: Read>(&mut self, r: &mut R) -> io::Result<bool> {
        // Read before touching the cursors, so an error (`Interrupted`,
        // `WouldBlock`, ...) leaves the buffer as it was for a retry.
        let n = r.read(&mut self.buf)?;
        self.start = 0;
        self.end = n.min(self.buf.len());
        Ok(n > 0)
    }
}

/// Streaming BCJ2 decoder over four [`Read`] sources (`std` feature).
///
/// Reads the main, call, jump and rc streams on demand through small fixed
/// buffers (16 KiB for main, 4 KiB for each of the others), so memory use
/// does not depend on the output length. Produces exactly `out_len` bytes,
/// then reports end of file. A stream that ends before the output is
/// complete is an error ([`Error::UnexpectedEnd`](crate::Error), converted
/// to `std::io::Error`), not short output; so is corrupt data.
///
/// The sources are read independently, so in a 7z reader each can be a
/// separate decompressor ([`DecoderReader`](crate::io::DecoderReader)) over
/// its packed stream.
///
/// ```
/// use std::io::Read;
/// use compcol::bcj2::{self, Bcj2Reader};
///
/// let input: Vec<u8> = (0..500u32).flat_map(|i| [0xE8, i as u8, 0, 0, 0, 0x90]).collect();
/// let (main, call, jump, rc) = bcj2::encode(&input);
///
/// let mut r = Bcj2Reader::new(&main[..], &call[..], &jump[..], &rc[..], input.len() as u64);
/// let mut out = Vec::new();
/// r.read_to_end(&mut out)?;
/// assert_eq!(out, input);
/// # Ok::<(), std::io::Error>(())
/// ```
pub struct Bcj2Reader<M, C, J, R> {
    main: M,
    call: C,
    jump: J,
    rc: R,
    dec: Bcj2Decoder,
    bufs: [InBuf; 4],
}

impl<M: Read, C: Read, J: Read, R: Read> Bcj2Reader<M, C, J, R> {
    /// Wrap the four BCJ2 streams; `out_len` is the exact output length
    /// (the 7z coder's unpack size).
    pub fn new(main: M, call: C, jump: J, rc: R, out_len: u64) -> Self {
        Self {
            main,
            call,
            jump,
            rc,
            dec: Bcj2Decoder::new(out_len),
            bufs: [
                InBuf::new(MAIN_BUF),
                InBuf::new(SIDE_BUF),
                InBuf::new(SIDE_BUF),
                InBuf::new(SIDE_BUF),
            ],
        }
    }

    /// The underlying decoder, e.g. for [`Bcj2Decoder::position`].
    pub fn decoder(&self) -> &Bcj2Decoder {
        &self.dec
    }

    /// Return the four sources `(main, call, jump, rc)`. Bytes already read
    /// from them into the internal buffers are lost.
    pub fn into_inner(self) -> (M, C, J, R) {
        (self.main, self.call, self.jump, self.rc)
    }

    fn refill(&mut self, stream: Bcj2Stream) -> io::Result<()> {
        let [bm, bc, bj, br] = &mut self.bufs;
        let more = match stream {
            Bcj2Stream::Main => bm.refill(&mut self.main)?,
            Bcj2Stream::Call => bc.refill(&mut self.call)?,
            Bcj2Stream::Jump => bj.refill(&mut self.jump)?,
            Bcj2Stream::Rc => br.refill(&mut self.rc)?,
        };
        if !more {
            self.dec.mark_end(stream);
        }
        Ok(())
    }
}

impl<M: Read, C: Read, J: Read, R: Read> Read for Bcj2Reader<M, C, J, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            let [bm, bc, bj, br] = &self.bufs;
            let (p, status) = self
                .dec
                .decode(bm.data(), bc.data(), bj.data(), br.data(), buf)?;
            let [bm, bc, bj, br] = &mut self.bufs;
            bm.consume(p.main);
            bc.consume(p.call);
            bj.consume(p.jump);
            br.consume(p.rc);
            if p.written > 0 {
                return Ok(p.written);
            }
            match status {
                Bcj2Status::StreamEnd => return Ok(0),
                // `NeedInput(s)` means the slice for `s` was used up.
                Bcj2Status::NeedInput(stream) => self.refill(stream)?,
                // Impossible with a non-empty `buf` and nothing written.
                Bcj2Status::OutputFull => {
                    return Err(io::Error::other("bcj2 decoder stalled"));
                }
            }
        }
    }
}
