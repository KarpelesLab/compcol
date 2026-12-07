#![allow(dead_code)] // some helpers are read only by tests / future encoder polish

//! MSB-first bit reader and bit writer for the bzip2 wire format.
//!
//! bzip2 packs bits **high bit first**: byte `0xAB` is the bitstring
//! `1010 1011` reading left-to-right; reading `read_bits(4)` from a
//! fresh stream that starts at `0xAB` returns `0b1010 = 0xA`.
//!
//! This is the opposite of deflate's LSB-first packing (which is why we
//! don't reuse `src/bits.rs` here — its layout is the wrong way round
//! for bzip2).
//!
//! The reader operates on an immutable input slice plus a cursor; the
//! writer accumulates into a `Vec<u8>`. Both keep an 8-bit "current
//! byte" register with a count of how many bits in it are already
//! valid; the reader fills it from the input as needed, the writer
//! flushes it to the vector once it fills up.

extern crate alloc;
use alloc::vec::Vec;

use crate::error::Error;

/// MSB-first bit reader over a borrowed input slice.
///
/// Constructed once per block-decode attempt; rewinds via the
/// borrow-checker rules (caller restarts decoding from the beginning of
/// a new input buffer when more data arrives). Tracks a position in
/// **bits**, but exposes byte-aligned reads where the wire format calls
/// for them.
pub(crate) struct BitReader<'a> {
    buf: &'a [u8],
    /// Current bit position from the start of `buf`. Bit 0 of byte 0
    /// is the MSB of `buf[0]`.
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self { buf, bit_pos: 0 }
    }

    /// Construct a reader pre-positioned at `bit_pos` bits from the
    /// start of `buf`. Used by the bzip2 decoder to resume from a
    /// snapshotted position without paying the cost of re-walking
    /// every previously-read bit.
    pub(crate) fn new_at(buf: &'a [u8], bit_pos: usize) -> Self {
        Self { buf, bit_pos }
    }

    /// Total number of bits available in the underlying buffer.
    #[inline]
    pub(crate) fn total_bits(&self) -> usize {
        self.buf.len() * 8
    }

    /// Bits remaining from the current position.
    #[inline]
    pub(crate) fn remaining(&self) -> usize {
        self.total_bits().saturating_sub(self.bit_pos)
    }

    /// Bits already consumed.
    #[inline]
    pub(crate) fn position(&self) -> usize {
        self.bit_pos
    }

    /// Number of whole bytes fully consumed so far (rounding the bit
    /// position down).
    #[inline]
    pub(crate) fn bytes_consumed(&self) -> usize {
        self.bit_pos / 8
    }

    /// Skip ahead to the next byte boundary.
    pub(crate) fn align_to_byte(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }

    /// Read a single bit. Returns the bit as 0 or 1.
    #[inline]
    pub(crate) fn read_bit(&mut self) -> Result<u32, Error> {
        if self.bit_pos >= self.total_bits() {
            return Err(Error::UnexpectedEnd);
        }
        let byte = self.buf[self.bit_pos >> 3];
        // MSB-first: bit index within byte is (7 - (bit_pos % 8)).
        let shift = 7 - (self.bit_pos & 7);
        let v = (byte >> shift) & 1;
        self.bit_pos += 1;
        Ok(v as u32)
    }

    /// Read `n` bits (1..=32), MSB-first, packed into a `u32`.
    ///
    /// The first bit read becomes the highest bit of the returned value
    /// (so `read_bits(8)` on a stream starting with byte 0xAB returns
    /// 0xAB).
    pub(crate) fn read_bits(&mut self, n: u32) -> Result<u32, Error> {
        debug_assert!(n <= 32);
        let mut v: u32 = 0;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    /// The next 32 bits, MSB-first, without consuming them, and how many
    /// of them the buffer actually holds (bits past the end read as 0).
    #[inline(always)]
    pub(crate) fn peek32(&self) -> (u32, usize) {
        let byte = self.bit_pos >> 3;
        let shift = (self.bit_pos & 7) as u32;
        if let Some(src) = self.buf.get(byte..byte + 8) {
            let mut w = [0u8; 8];
            w.copy_from_slice(src);
            return (((u64::from_be_bytes(w) << shift) >> 32) as u32, 32);
        }
        let mut w = [0u8; 8];
        let tail = self.buf.get(byte..).unwrap_or(&[]);
        w[..tail.len()].copy_from_slice(tail);
        let avail = (tail.len() * 8).saturating_sub(shift as usize).min(32);
        (((u64::from_be_bytes(w) << shift) >> 32) as u32, avail)
    }

    /// Consume `n` bits already seen through [`peek32`](Self::peek32).
    #[inline(always)]
    pub(crate) fn skip(&mut self, n: usize) {
        self.bit_pos += n;
    }

    /// Read 48 bits in MSB-first order; used for the block and stream
    /// magic numbers.
    pub(crate) fn read_bits_48(&mut self) -> Result<u64, Error> {
        let hi = self.read_bits(24)? as u64;
        let lo = self.read_bits(24)? as u64;
        Ok((hi << 24) | lo)
    }
}

/// MSB-first bit writer accumulating into an output `Vec<u8>`.
///
/// Bits gather in a 64-bit accumulator and leave it 32 at a time.
pub(crate) struct BitWriter {
    out: Vec<u8>,
    /// The `nbits` (0..=31 between writes) bits not yet in `out`, in the
    /// low end; the bits above them are stale.
    acc: u64,
    nbits: u32,
    /// Width of the most recent write; see [`take_settled`](Self::take_settled).
    last_n: u32,
}

impl BitWriter {
    pub(crate) fn new() -> Self {
        Self {
            out: Vec::new(),
            acc: 0,
            nbits: 0,
            last_n: 0,
        }
    }

    /// Write a single bit (0 or 1).
    #[inline]
    pub(crate) fn write_bit(&mut self, b: u32) {
        self.write_bits(1, b);
    }

    /// Write `n` bits (1..=32) of `v`, MSB-first.
    #[inline(always)]
    pub(crate) fn write_bits(&mut self, n: u32, v: u32) {
        debug_assert!((1..=32).contains(&n));
        self.put(n, v as u64 & ((1u64 << n) - 1));
    }

    /// Write the `n` (1..=32) bits of `v`, which has no bits above them.
    #[inline(always)]
    pub(crate) fn put(&mut self, n: u32, v: u64) {
        debug_assert!(v >> n == 0);
        self.acc = (self.acc << n) | v;
        self.nbits += n;
        if self.nbits >= 32 {
            self.nbits -= 32;
            let word = (self.acc >> self.nbits) as u32;
            self.out.extend_from_slice(&word.to_be_bytes());
        }
        self.last_n = n;
    }

    /// Write the codes of `symbols`, `codes[s]` for symbol `s` holding
    /// its length in the top byte and the code below.
    ///
    /// Branch-free: after each code, the eight bytes at the output
    /// position are overwritten with the pending bits and the position
    /// moves past the whole bytes among them.
    pub(crate) fn write_codes(&mut self, codes: &[u32], symbols: &[u16]) {
        let Some(&last) = symbols.last() else {
            return;
        };
        self.spill();
        let start = self.out.len();
        // At most 24 bits a code, and 8 bytes written past the end.
        self.out.resize(start + symbols.len() * 3 + 8, 0);
        let buf = &mut self.out[start..];
        let (mut acc, mut nbits, mut pos) = (self.acc, self.nbits, 0usize);
        for &s in symbols {
            let e = codes[s as usize];
            let n = e >> 24;
            debug_assert!((1..=24).contains(&n));
            acc = (acc << n) | u64::from(e & 0x00FF_FFFF);
            // 1..=31 bits pending.
            nbits += n;
            let top = acc << (64 - nbits);
            buf[pos..pos + 8].copy_from_slice(&top.to_be_bytes());
            pos += (nbits >> 3) as usize;
            nbits &= 7;
        }
        self.out.truncate(start + pos);
        (self.acc, self.nbits) = (acc, nbits);
        self.last_n = codes[last as usize] >> 24;
    }

    /// Move the whole bytes of the accumulator to `out`.
    fn spill(&mut self) {
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.out.push((self.acc >> self.nbits) as u8);
        }
    }

    /// Write a 48-bit field (used for the bzip2 block and stream magic
    /// numbers).
    pub(crate) fn write_bits_48(&mut self, v: u64) {
        // Top 24 bits first, then low 24 bits.
        let hi = ((v >> 24) & 0x00FF_FFFF) as u32;
        let lo = (v & 0x00FF_FFFF) as u32;
        self.write_bits(24, hi);
        self.write_bits(24, lo);
    }

    /// Flush any in-flight bits, padding the final byte with zeros at
    /// the LSB end (as bzip2 specifies for its end-of-stream alignment).
    pub(crate) fn align_to_byte(&mut self) {
        self.spill();
        if self.nbits > 0 {
            self.out.push((self.acc << (8 - self.nbits)) as u8);
            self.acc = 0;
            self.nbits = 0;
        }
    }

    /// Move to `dst` the bytes libbzip2 would have handed out by now,
    /// keeping the rest. libbzip2's `bsW` drains whole bytes *before*
    /// adding a write's bits, so the bits of the most recent write stay
    /// buffered even where they complete a byte: of `T` bits written it
    /// has output `(T - last_n) / 8` bytes. Holding back the same lets
    /// each block and flush hand out exactly the bytes libbzip2 does.
    pub(crate) fn take_settled(&mut self, dst: &mut Vec<u8>) {
        self.spill();
        let pending = self.out.len() * 8 + self.nbits as usize;
        let settled = pending.saturating_sub(self.last_n as usize) / 8;
        dst.extend_from_slice(&self.out[..settled]);
        self.out.drain(..settled);
    }

    /// Move every whole byte to `dst` (after `align_to_byte`, all of them).
    pub(crate) fn take_all(&mut self, dst: &mut Vec<u8>) {
        self.spill();
        dst.append(&mut self.out);
    }

    /// Consume the writer, returning the assembled bytes, the final
    /// partial byte zero-padded.
    #[cfg(test)]
    pub(crate) fn into_bytes(mut self) -> Vec<u8> {
        self.align_to_byte();
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn round_trip_msb_first() {
        // Write 0xAB byte = 1010 1011 as 8 bits, read back, get 0xAB.
        let mut w = BitWriter::new();
        w.write_bits(8, 0xAB);
        let bytes = w.into_bytes();
        assert_eq!(bytes, vec![0xAB]);
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read_bits(8).unwrap(), 0xAB);
    }

    #[test]
    fn nibble_split() {
        // Top nibble is read first.
        let mut w = BitWriter::new();
        w.write_bits(4, 0xA);
        w.write_bits(4, 0xB);
        let bytes = w.into_bytes();
        assert_eq!(bytes, vec![0xAB]);
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read_bits(4).unwrap(), 0xA);
        assert_eq!(r.read_bits(4).unwrap(), 0xB);
    }

    #[test]
    fn cross_byte_field() {
        // A 12-bit field spanning a byte boundary should preserve order.
        let mut w = BitWriter::new();
        w.write_bits(12, 0xABC);
        w.write_bits(4, 0xD);
        let bytes = w.into_bytes();
        assert_eq!(bytes, vec![0xAB, 0xCD]);
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read_bits(12).unwrap(), 0xABC);
        assert_eq!(r.read_bits(4).unwrap(), 0xD);
    }

    #[test]
    fn magic_48() {
        // bzip2 block magic = 0x31_4159_2653_59.
        let mut w = BitWriter::new();
        w.write_bits_48(0x3141_5926_5359);
        let bytes = w.into_bytes();
        assert_eq!(bytes, vec![0x31, 0x41, 0x59, 0x26, 0x53, 0x59]);
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read_bits_48().unwrap(), 0x3141_5926_5359);
    }

    #[test]
    fn unexpected_end() {
        let buf = [0u8; 0];
        let mut r = BitReader::new(&buf);
        assert!(r.read_bit().is_err());
    }
}
