//! Huffman decoder for Zstandard literals (RFC 8478 §4.2).
//!
//! Zstd Huffman codes are canonical, MSB-first, indexed by a *weight* per
//! symbol. The weight array is decoded from a tree description (either direct
//! nibble-packed or FSE-compressed) and then the standard canonical-code
//! construction yields (length, code) for every literal byte symbol (0..256).
//!
//! Streams are read backward MSB-first via [`RevBitReader`]. A lookup table
//! sized to the maximum code length is built to decode one byte per call in
//! O(1) — index the table by the next `max_length` bits, read off the symbol
//! and its actual length.

use alloc::vec::Vec;

use crate::error::Error;
use crate::huff0::bitreader::{BackBits, RevBitReader};
use crate::huff0::fse::FseTable;

/// Maximum number of bits used by any single Huffman code (per RFC 8478 §4.2).
pub const HUF_MAX_BITS: u8 = 11;

/// Width of the lookup index: every table is laid out for [`HUF_MAX_BITS`]
/// bits whatever its own longest code, so the hot loops index it with a
/// constant shift and the index provably fits the fixed-size table.
const LOOKUP_BITS: u32 = HUF_MAX_BITS as u32;
/// Entries in a lookup table.
const LOOKUP_SIZE: usize = 1 << LOOKUP_BITS;
/// Shift taking the next [`LOOKUP_BITS`] bits from the top of a 64-bit word.
const LOOKUP_SHIFT: u32 = 64 - LOOKUP_BITS;
/// Symbols each stream decodes between two reloads in the fast loops: with at
/// most 7 bits used after a reload, 5 codes of up to 11 bits end at bit 62,
/// inside the 64-bit window.
const SYMS_PER_RELOAD: usize = 5;

/// Built Huffman table ready for streaming decode.
pub struct HuffTable {
    /// Longest code length of the table.
    pub max_bits: u8,
    /// Indexed by the next [`HUF_MAX_BITS`] bits of the stream (MSB-first):
    /// `code_length | symbol << 8`. The code is complete, so every entry is
    /// filled with a length in `1..=max_bits`.
    lookup: alloc::boxed::Box<[u16; LOOKUP_SIZE]>,
}

impl HuffTable {
    /// `(symbol, length)` of the entry at `index` (test hook).
    #[cfg(test)]
    pub(crate) fn entry(&self, index: usize) -> (u8, u8) {
        let e = self.lookup[index];
        ((e >> 8) as u8, e as u8)
    }

    /// Decode one symbol from `br`, consuming exactly its bit length.
    ///
    /// Fast path: peek the next 11 bits (without consuming), index the lookup
    /// table, then consume only the matched code's actual length.
    #[inline]
    pub fn decode(&self, br: &mut RevBitReader<'_>) -> Result<u8, Error> {
        let (raw, avail) = br.peek_bits(LOOKUP_BITS);
        if avail == 0 {
            return Err(Error::Corrupt);
        }
        let e = self.lookup[(raw as usize) & (LOOKUP_SIZE - 1)];
        let len = u32::from(e as u8);
        if len == 0 || len > avail {
            return Err(Error::Corrupt);
        }
        br.consume(len);
        Ok((e >> 8) as u8)
    }

    /// One symbol in a fast loop: the caller guarantees `b.used < 64` and
    /// that the code's bits are in the window.
    #[inline(always)]
    fn step_fast(&self, b: &mut BackBits<'_>) -> u8 {
        let e = self.lookup[(b.window.wrapping_shl(b.used) >> LOOKUP_SHIFT) as usize];
        b.used += u32::from(e as u8);
        (e >> 8) as u8
    }

    /// One symbol in [`Self::decode_4streams`]'s rounds.
    #[inline(always)]
    fn step_lane(&self, l: &mut Lane) -> u8 {
        let e = self.lookup[(l.bits >> LOOKUP_SHIFT) as usize];
        l.bits <<= e & 63;
        (e >> 8) as u8
    }

    /// One symbol anywhere in a stream: reloads first, and fails once the
    /// stream is overread.
    #[inline(always)]
    fn step_checked(&self, b: &mut BackBits<'_>) -> Result<u8, Error> {
        if !b.reload() {
            return Err(Error::Corrupt);
        }
        let e = self.lookup[(b.top() >> LOOKUP_SHIFT) as usize];
        b.used = b.used.saturating_add(u32::from(e as u8));
        Ok((e >> 8) as u8)
    }

    /// Decode exactly `out.len()` symbols from the single Huffman bitstream
    /// `data` into `out`.
    ///
    /// The stream must be well-formed (non-empty, start marker in its last
    /// byte) and hold exactly the bits of those symbols: bits left over after
    /// the last symbol are as much a corruption as running out early. This
    /// also covers a stream that carries no symbols at all, which must still
    /// be a bare start marker.
    pub fn decode_stream(&self, data: &[u8], out: &mut [u8]) -> Result<(), Error> {
        let mut b = BackBits::new(data)?;
        let (chunks, rest) = out.as_chunks_mut::<SYMS_PER_RELOAD>();
        for chunk in chunks {
            if b.pos < 8 {
                // Near the start of the stream: finish symbol by symbol.
                for o in chunk.iter_mut() {
                    *o = self.step_checked(&mut b)?;
                }
                continue;
            }
            b.reload_fast();
            for o in chunk.iter_mut() {
                *o = self.step_fast(&mut b);
            }
        }
        for o in rest {
            *o = self.step_checked(&mut b)?;
        }
        if !b.finished() {
            return Err(Error::Corrupt);
        }
        Ok(())
    }

    /// Decode a 4-stream Huffman payload: a jump table of three
    /// little-endian `u16` stream sizes, then four bitstreams, the first three
    /// regenerating `ceil(n / 4)` bytes each and the fourth the rest, where
    /// `n = out.len()`. Each stream must hold exactly its symbols (see
    /// [`Self::decode_stream`]).
    ///
    /// The four streams are independent, so they are decoded interleaved: a
    /// round reloads each and takes five symbols from each, which keeps four
    /// table lookups in flight instead of one.
    pub fn decode_4streams(&self, src: &[u8], out: &mut [u8]) -> Result<(), Error> {
        if src.len() < 6 {
            return Err(Error::Corrupt);
        }
        let l1 = usize::from(u16::from_le_bytes([src[0], src[1]]));
        let l2 = usize::from(u16::from_le_bytes([src[2], src[3]]));
        let l3 = usize::from(u16::from_le_bytes([src[4], src[5]]));
        let streams = &src[6..];
        if l1 + l2 + l3 > streams.len() {
            return Err(Error::Corrupt);
        }
        let (s1, rest) = streams.split_at(l1);
        let (s2, rest) = rest.split_at(l2);
        let (s3, s4) = rest.split_at(l3);

        let n = out.len();
        let per = n.div_ceil(4);
        let last = n.checked_sub(3 * per).ok_or(Error::Corrupt)?;
        let (o1, rest) = out.split_at_mut(per);
        let (o2, rest) = rest.split_at_mut(per);
        let (o3, o4) = rest.split_at_mut(per);

        let mut b1 = BackBits::new(s1)?;
        let mut b2 = BackBits::new(s2)?;
        let mut b3 = BackBits::new(s3)?;
        let mut b4 = BackBits::new(s4)?;

        // Interleaved rounds while every stream has a full window ahead and
        // every output has room for a round (the fourth is the shortest).
        let mut i = 0usize;
        if i + SYMS_PER_RELOAD <= last && b1.pos >= 8 && b2.pos >= 8 && b3.pos >= 8 && b4.pos >= 8 {
            let mut l = [
                Lane::new(&b1),
                Lane::new(&b2),
                Lane::new(&b3),
                Lane::new(&b4),
            ];
            loop {
                for (lane, b) in l.iter_mut().zip([&b1, &b2, &b3, &b4]) {
                    lane.reload(b.data);
                }
                let end = i + SYMS_PER_RELOAD;
                for (lane, o) in l.iter_mut().zip([
                    &mut o1[i..end],
                    &mut o2[i..end],
                    &mut o3[i..end],
                    &mut o4[i..end],
                ]) {
                    for x in o.iter_mut() {
                        *x = self.step_lane(lane);
                    }
                }
                i = end;
                if !(i + SYMS_PER_RELOAD <= last && l.iter().all(|lane| lane.pos >= 8)) {
                    break;
                }
            }
            for (lane, b) in l.iter().zip([&mut b1, &mut b2, &mut b3, &mut b4]) {
                lane.store(b);
            }
        }

        // Each stream finishes on its own.
        for (b, o) in [(b1, o1), (b2, o2), (b3, o3), (b4, o4)] {
            let mut b = b;
            for x in &mut o[i..] {
                *x = self.step_checked(&mut b)?;
            }
            if !b.finished() {
                return Err(Error::Corrupt);
            }
        }
        Ok(())
    }
}

/// A stream in [`HuffTable::decode_4streams`]'s rounds: the unread bits of
/// its window, MSB-aligned, followed by a marker bit and zeros. The marker
/// moves up with every bit read, so its position tells how many were read
/// without a counter to keep: with `used` bits of the window read, it is
/// bit `used - 1`. `used` is kept in `1..=8` after a reload, which leaves
/// room for a round of [`SYMS_PER_RELOAD`] codes of up to 11 bits.
struct Lane {
    /// Start of the window in the stream.
    pos: usize,
    bits: u64,
}

impl Lane {
    /// A lane from `b` (`b.used` in `1..=8`, as [`BackBits::new`] leaves it).
    fn new(b: &BackBits<'_>) -> Self {
        Self {
            pos: b.pos,
            bits: Self::mark(b.window, b.used),
        }
    }

    /// `window` with its first `used` bits (`1..=64`) read.
    #[inline(always)]
    fn mark(window: u64, used: u32) -> u64 {
        ((window << 1) | 1) << (used - 1)
    }

    /// Bits of the window read so far, `1..=64`.
    #[inline(always)]
    fn used(&self) -> u32 {
        self.bits.trailing_zeros() + 1
    }

    /// Slide the window down by whole bytes read, keeping at least one bit
    /// read. The caller keeps `pos >= 8`, so the window stays in `data`.
    #[inline(always)]
    fn reload(&mut self, data: &[u8]) {
        let used = self.used();
        let back = (used - 1) >> 3;
        self.pos -= back as usize;
        let mut w = [0u8; 8];
        w.copy_from_slice(&data[self.pos..self.pos + 8]);
        self.bits = Self::mark(u64::from_le_bytes(w), used - 8 * back);
    }

    /// Hand the stream's position back to `b`, whose window is the one at
    /// `self.pos`.
    fn store(&self, b: &mut BackBits<'_>) {
        let mut w = [0u8; 8];
        w.copy_from_slice(&b.data[self.pos..self.pos + 8]);
        b.pos = self.pos;
        b.window = u64::from_le_bytes(w);
        b.used = self.used();
    }
}

/// Build a `HuffTable` from per-symbol bit lengths using **zstd's canonical
/// code ordering** (RFC 8478 §4.2.1.3): longest codes get the lowest code
/// values. `lengths[sym]==0` means the symbol is not present.
#[cfg(test)]
fn table_from_lengths(lengths: &[u8]) -> Result<HuffTable, Error> {
    // Weights from lengths: `weight = max_bits + 1 - length`, which is what
    // `fill` turns back into lengths.
    let max_bits = lengths.iter().copied().max().unwrap_or(0);
    if max_bits == 0 || max_bits > HUF_MAX_BITS || lengths.len() > 256 {
        return Err(Error::Corrupt);
    }
    let mut weights = [0u8; 256];
    for (w, &l) in weights.iter_mut().zip(lengths) {
        if l > 0 {
            *w = max_bits + 1 - l;
        }
    }
    let mut t = HuffTable::new();
    t.fill(&weights[..lengths.len()], max_bits)?;
    Ok(t)
}

impl HuffTable {
    /// A table to [`Self::read_tree`] into; it decodes nothing before that.
    pub fn new() -> Self {
        Self {
            max_bits: 0,
            lookup: alloc::boxed::Box::new([0u16; LOOKUP_SIZE]),
        }
    }

    /// Rebuild the table from the Huffman tree description at the start of
    /// `data` (RFC 8878 §4.2.1), reusing its allocation, and return the
    /// description's size in bytes. On error the table is left unusable.
    ///
    /// `data[0]` is the `Header_Byte`: `0..=127` is the size of the
    /// FSE-compressed weights that follow, `128..=255` announces
    /// `Header_Byte - 127` weights packed in nibbles. The last symbol's
    /// weight is implicit: the one that completes the tree.
    pub fn read_tree(&mut self, data: &[u8]) -> Result<usize, Error> {
        let mut weights = [0u8; 256];
        let (count, consumed) = read_weights(data, &mut weights)?;
        // Σ 2^(weight - 1) over the explicit weights; the implicit last
        // weight completes it to the next power of two strictly above,
        // `2^max_bits`.
        let mut sum = 0u32;
        for &w in &weights[..count] {
            if w > HUF_MAX_BITS {
                return Err(Error::Corrupt);
            }
            sum += (1u32 << w) >> 1;
        }
        if sum == 0 || count >= 256 {
            return Err(Error::Corrupt);
        }
        let max_bits = (32 - sum.leading_zeros()) as u8;
        if max_bits > HUF_MAX_BITS {
            return Err(Error::Corrupt);
        }
        let left_over = (1u32 << max_bits) - sum;
        if !left_over.is_power_of_two() {
            return Err(Error::Corrupt);
        }
        weights[count] = left_over.trailing_zeros() as u8 + 1;
        self.fill(&weights[..=count], max_bits).map(|()| consumed)
    }

    /// Fill the lookup table from per-symbol weights (0 = absent) of a
    /// complete code whose longest codes are `max_bits` long: a symbol of
    /// weight `w` has a code of `max_bits + 1 - w` bits.
    ///
    /// Codes go longest first, and by ascending symbol within a length, so
    /// in the lookup table each weight's codes take one run of entries,
    /// those of weight 1 first.
    fn fill(&mut self, weights: &[u8], max_bits: u8) -> Result<(), Error> {
        // Entries per symbol of each weight, and the start of each
        // weight's run.
        let mut start = [0usize; HUF_MAX_BITS as usize + 2];
        let mut total = 0usize;
        let mut ranks = [0usize; HUF_MAX_BITS as usize + 2];
        let mut min_weight = u8::MAX;
        for &w in weights {
            if w > max_bits {
                return Err(Error::Corrupt);
            }
            ranks[usize::from(w)] += 1;
            if w > 0 {
                min_weight = min_weight.min(w);
            }
        }
        for w in 1..=usize::from(max_bits) {
            start[w] = total;
            total += ranks[w] << (w - 1) << (LOOKUP_BITS - u32::from(max_bits));
        }
        // A complete code fills the table exactly.
        if total != LOOKUP_SIZE {
            return Err(Error::Corrupt);
        }
        let lookup = &mut *self.lookup;
        for (sym, &w) in weights.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let w = usize::from(w);
            let len = usize::from(max_bits) + 1 - w;
            let n = 1usize << (LOOKUP_BITS as usize - len);
            let pos = start[w];
            start[w] = pos + n;
            let entry = len as u16 | (sym as u16) << 8;
            let run = lookup.get_mut(pos..pos + n).ok_or(Error::Corrupt)?;
            if n >= 8 {
                for c in run.as_chunks_mut::<8>().0 {
                    *c = [entry; 8];
                }
            } else {
                run.fill(entry);
            }
        }
        // The longest code present.
        self.max_bits = max_bits + 1 - min_weight;
        Ok(())
    }
}

impl Default for HuffTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Decode the Huffman tree description (RFC 8478 §4.2.1) from `data`.
///
/// Returns `(table, header_bytes_consumed)`; see [`HuffTable::read_tree`].
pub fn decode_huffman_tree(data: &[u8]) -> Result<(HuffTable, usize), Error> {
    let mut t = HuffTable::new();
    let used = t.read_tree(data)?;
    Ok((t, used))
}

/// Read the explicit weights of a tree description into `weights`; returns
/// how many there are and the description's size in bytes.
fn read_weights(data: &[u8], weights: &mut [u8; 256]) -> Result<(usize, usize), Error> {
    let hb = usize::from(*data.first().ok_or(Error::Corrupt)?);
    if hb >= 128 {
        // Direct encoding: 4 bits per weight, the first in the high nibble.
        let count = hb - 127;
        let bytes = count.div_ceil(2);
        let packed = data.get(1..1 + bytes).ok_or(Error::Corrupt)?;
        for (pair, &b) in weights.as_chunks_mut::<2>().0.iter_mut().zip(packed) {
            *pair = [b >> 4, b & 15];
        }
        Ok((count, 1 + bytes))
    } else {
        // FSE-compressed weights: `hb` bytes.
        let payload = data.get(1..1 + hb).ok_or(Error::Corrupt)?;
        let count = decode_fse_weights(payload, weights)?;
        Ok((count, 1 + hb))
    }
}

/// Test hook: decode the weights from a Huffman tree description.
pub(crate) fn decode_huffman_tree_weights_for_test(data: &[u8]) -> Result<Vec<u8>, Error> {
    let mut weights = [0u8; 256];
    let (count, _) = read_weights(data, &mut weights)?;
    Ok(weights[..count].to_vec())
}

/// Decode the FSE-compressed weight array used when Header_Byte < 128 into
/// `weights`; returns the number of weights.
///
/// Format (RFC 8478 §4.2.1.2): an FSE table header followed by two
/// interleaved FSE states reading one backward bitstream; decoding stops
/// when the next state update would read past the start of the stream, and
/// the other state's symbol is the last weight.
fn decode_fse_weights(payload: &[u8], weights: &mut [u8; 256]) -> Result<usize, Error> {
    // Accuracy log at most 6 for weights, which are at most HUF_MAX_BITS.
    let (counts, header_bytes) =
        crate::huff0::fse::read_counts(payload, 6, u16::from(HUF_MAX_BITS))?;
    let table = FseTable::from_normalized(counts.counts(), counts.accuracy_log)?;
    let bitstream = payload.get(header_bytes..).ok_or(Error::Corrupt)?;
    let mut br = BackBits::new(bitstream)?;
    let al = u32::from(table.accuracy_log);
    let t = &table.entries;
    let size = t.len();
    // Bits of the stream not read yet (BackBits keeps `used <= limit` while
    // reading within the stream).
    let left = |b: &BackBits<'_>| b.left();
    // Read `n <= 6` bits, which the caller has checked are there.
    let read = |b: &mut BackBits<'_>, n: u32| -> u32 {
        b.reload();
        b.read(n)
    };
    if left(&br) < 2 * al as usize {
        return Err(Error::Corrupt);
    }
    let mut s = [read(&mut br, al) as usize, read(&mut br, al) as usize];
    // A weight array describes at most 255 explicit symbols. A table whose
    // reachable states read no bits never runs out of stream, so the count
    // bounds the loop.
    let mut n = 0usize;
    let mut k = 0usize;
    loop {
        let e = *t.get(s[k]).ok_or(Error::Corrupt)?;
        *weights.get_mut(n).ok_or(Error::Corrupt)? = e.symbol as u8;
        n += 1;
        if left(&br) < usize::from(e.num_bits) {
            // This state cannot advance: the other one's symbol ends it.
            let o = t.get(s[k ^ 1]).ok_or(Error::Corrupt)?;
            *weights.get_mut(n).ok_or(Error::Corrupt)? = o.symbol as u8;
            n += 1;
            break;
        }
        s[k] = usize::from(e.base_state) + read(&mut br, u32::from(e.num_bits)) as usize;
        if s[k] >= size {
            return Err(Error::Corrupt);
        }
        if n >= 255 {
            return Err(Error::Corrupt);
        }
        k ^= 1;
    }
    Ok(n)
}
#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn table_from_simple_lengths() {
        // 4 symbols, all length-2 → complete binary tree.
        let lengths = {
            let mut v = vec![0u8; 256];
            v[0] = 2;
            v[1] = 2;
            v[2] = 2;
            v[3] = 2;
            v
        };
        let t = table_from_lengths(&lengths).unwrap();
        assert_eq!(t.max_bits, 2);
        // Codes: sym0=00, sym1=01, sym2=10, sym3=11, each spanning 2^9
        // entries of the 11-bit index.
        assert_eq!(t.entry(0), (0, 2));
        assert_eq!(t.entry(1 << 9), (1, 2));
        assert_eq!(t.entry(2 << 9), (2, 2));
        assert_eq!(t.entry((3 << 9) + 511), (3, 2));
    }
}
