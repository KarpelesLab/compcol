//! MSB-first bit reader / writer for the LZS payload.
//!
//! LZS packs bits high-bit-first within each byte (the same order as
//! bzip2's container — but the bit field semantics are independent). We
//! keep a small dedicated reader/writer here rather than pulling in
//! `crate::bzip2::bits` so the `lzs` feature stays decoupled from
//! `bzip2`.

extern crate alloc;
use alloc::vec::Vec;

/// MSB-first bit reader streaming over an internal `Vec<u8>` buffer.
///
/// The decoder accumulates compressed bytes into this reader as the
/// caller feeds input slices. `position()` is in **bits** from the start
/// of the buffer; the head is compacted periodically to keep memory
/// bounded.
#[derive(Debug, Default)]
pub(crate) struct BitReader {
    buf: Vec<u8>,
    /// Bit cursor: bit 0 of byte 0 is the MSB of `buf[0]`.
    bit_pos: usize,
    /// Test-only instrumentation: total bits handed out by `read_bits`
    /// (including bits re-read after a `restore`).
    #[cfg(test)]
    pub(crate) bits_read: u64,
    /// Test-only instrumentation: total live bytes shifted down by
    /// `compact`.
    #[cfg(test)]
    pub(crate) bytes_moved: u64,
}

impl BitReader {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Append raw bytes to the read window.
    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Total bits available from the current read position onward.
    #[inline]
    pub(crate) fn remaining(&self) -> usize {
        (self.buf.len() * 8).saturating_sub(self.bit_pos)
    }

    /// Save the current bit cursor for `restore()`. Used when a token
    /// can't be fully decoded with the bytes currently buffered.
    #[inline]
    pub(crate) fn snapshot(&self) -> usize {
        self.bit_pos
    }

    /// Roll back to a previous `snapshot`.
    #[inline]
    pub(crate) fn restore(&mut self, snap: usize) {
        self.bit_pos = snap;
    }

    /// Try to read `n` bits (1..=16). Returns `None` if fewer than `n`
    /// bits are buffered.
    pub(crate) fn read_bits(&mut self, n: u32) -> Option<u32> {
        debug_assert!(n <= 16);
        if self.remaining() < n as usize {
            return None;
        }
        // The field spans at most 3 bytes (16 bits at bit offset <= 7);
        // bytes past the end read as zero and are shifted out below.
        let i = self.bit_pos >> 3;
        let byte = |k: usize| self.buf.get(i + k).copied().unwrap_or(0) as u32;
        let w = (byte(0) << 16) | (byte(1) << 8) | byte(2);
        let v = ((w << (self.bit_pos & 7)) & 0x00FF_FFFF) >> (24 - n);
        self.bit_pos += n as usize;
        #[cfg(test)]
        {
            self.bits_read += n as u64;
        }
        Some(v)
    }

    /// Compact the buffer: discard fully-consumed bytes so memory stays
    /// bounded on long streams. Should be called after a token has
    /// committed.
    ///
    /// Discarding the prefix shifts the live remainder down, so it is
    /// only done once the consumed prefix is at least as large as that
    /// remainder: each compaction then moves no more bytes than it frees
    /// and the total work is linear in the bytes consumed. (Compacting
    /// every 4 KiB regardless made decoding a large input slice quadratic
    /// in its size.) The dead prefix never exceeds the live data it sits
    /// in front of, so the buffer stays within the size of what the
    /// caller pushed.
    /// The next 57 (or more) unread bits, MSB-aligned, or `None` when
    /// fewer than 8 whole bytes remain from the cursor's byte.
    #[inline]
    pub(crate) fn peek57(&self) -> Option<u64> {
        let i = self.bit_pos >> 3;
        let b = self.buf.get(i..i + 8)?;
        let w = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        Some(w << (self.bit_pos & 7))
    }

    /// Consume `n` bits already examined through [`peek57`](Self::peek57).
    #[inline]
    pub(crate) fn skip(&mut self, n: u32) {
        self.bit_pos += n as usize;
        #[cfg(test)]
        {
            self.bits_read += n as u64;
        }
    }

    pub(crate) fn compact(&mut self) {
        let drop = self.bit_pos / 8;
        if drop >= 4096 && drop >= self.buf.len() - drop {
            #[cfg(test)]
            {
                self.bytes_moved += (self.buf.len() - drop) as u64;
            }
            self.buf.drain(..drop);
            self.bit_pos -= drop * 8;
        }
    }

    /// Bytes currently held in the buffer (consumed or not).
    #[cfg(test)]
    pub(crate) fn buffered_bytes(&self) -> usize {
        self.buf.len()
    }

    /// Drop all buffered state.
    pub(crate) fn clear(&mut self) {
        self.buf.clear();
        self.bit_pos = 0;
    }
}

/// MSB-first bit writer accumulating into an output `Vec<u8>`.
#[derive(Debug, Default)]
pub(crate) struct BitWriter {
    out: Vec<u8>,
    /// Pending bits, the newest in the low `nbits` bits (`nbits < 32`
    /// between calls; higher bits are stale).
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    pub(crate) fn new() -> Self {
        Self {
            out: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }

    /// Append the low `n` bits of `v` (`n <= 32`), MSB first.
    #[inline]
    pub(crate) fn write_bits(&mut self, n: u32, v: u32) {
        debug_assert!(n <= 32);
        let mask = ((1u64 << n) - 1) as u32;
        self.acc = (self.acc << n) | (v & mask) as u64;
        self.nbits += n;
        if self.nbits >= 32 {
            self.nbits -= 32;
            let word = (self.acc >> self.nbits) as u32;
            self.out.extend_from_slice(&word.to_be_bytes());
        }
    }

    pub(crate) fn pad_with_ones_to_byte(&mut self) {
        let pad = (8 - self.nbits % 8) % 8;
        self.write_bits(pad, 0xFF);
    }

    /// The bytes written so far; a trailing partial byte is dropped.
    pub(crate) fn into_bytes(mut self) -> Vec<u8> {
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.out.push((self.acc >> self.nbits) as u8);
        }
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate alloc;
    use alloc::vec;

    #[test]
    fn round_trip_msb_first() {
        let mut w = BitWriter::new();
        w.write_bits(8, 0xAB);
        let bytes = w.into_bytes();
        assert_eq!(bytes, vec![0xAB]);
        let mut r = BitReader::new();
        r.push_bytes(&bytes);
        assert_eq!(r.read_bits(8), Some(0xAB));
    }

    #[test]
    fn cross_byte_field() {
        let mut w = BitWriter::new();
        w.write_bits(12, 0xABC);
        w.write_bits(4, 0xD);
        let bytes = w.into_bytes();
        assert_eq!(bytes, vec![0xAB, 0xCD]);
        let mut r = BitReader::new();
        r.push_bytes(&bytes);
        assert_eq!(r.read_bits(12), Some(0xABC));
        assert_eq!(r.read_bits(4), Some(0xD));
    }

    #[test]
    fn pad_with_ones() {
        let mut w = BitWriter::new();
        // 9 bits: end-of-stream marker.
        w.write_bits(9, 0b1_1000_0000);
        w.pad_with_ones_to_byte();
        let bytes = w.into_bytes();
        // First byte: 1100 0000 = 0xC0; second byte starts with the
        // final bit of the marker (0) then 7 padding 1s = 0x7F.
        assert_eq!(bytes, vec![0xC0, 0x7F]);
    }

    /// Compacting a large buffer as it is consumed must move each byte a
    /// bounded number of times, not once per 4 KiB consumed.
    #[test]
    fn compact_is_amortised_linear() {
        let len = 1usize << 20;
        let mut r = BitReader::new();
        r.push_bytes(&vec![0xA5; len]);
        let mut peak_dead = 0usize;
        for _ in 0..len {
            assert_eq!(r.read_bits(8), Some(0xA5));
            r.compact();
            peak_dead = peak_dead.max(r.bit_pos / 8);
        }
        assert_eq!(r.read_bits(1), None);
        assert!(
            r.bytes_moved <= len as u64,
            "moved {} bytes compacting a {len}-byte buffer",
            r.bytes_moved
        );
        // The consumed prefix is never larger than what was live when it
        // was last compacted, so the buffer stays within the input size.
        assert!(peak_dead <= len / 2 + 4096);

        // Small trickles still compact, so a long stream fed in small
        // pieces keeps a small buffer.
        let mut r = BitReader::new();
        for _ in 0..10_000 {
            r.push_bytes(&[0x5A; 16]);
            for _ in 0..16 {
                assert_eq!(r.read_bits(8), Some(0x5A));
                r.compact();
            }
            assert!(r.buffered_bytes() <= 4096 + 16);
        }
    }

    #[test]
    fn snapshot_restore() {
        let mut r = BitReader::new();
        r.push_bytes(&[0xAB, 0xCD]);
        let snap = r.snapshot();
        assert_eq!(r.read_bits(4), Some(0xA));
        r.restore(snap);
        assert_eq!(r.read_bits(8), Some(0xAB));
    }
}
