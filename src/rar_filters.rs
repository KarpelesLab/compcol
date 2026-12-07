//! Byte transforms for RAR's *standard* post-decompression filters, shared
//! by the RAR3 (in-band RarVM programs, main symbol 257) and RAR5 (filter
//! descriptors after main symbol 256) decoders.
//!
//! RAR compressors optionally pre-process content before LZ compression so
//! it compresses better (relative call targets in executables, interleaved
//! channel data in bitmaps/audio). The decoder undoes the transform over a
//! declared `(start, length)` window of the unpacked stream after
//! decompressing it. Both container generations use the same two transforms
//! implemented here:
//!
//! - **x86 E8 / E8E9** call(/jump) translation, [`x86_e8_decode`].
//! - **Delta** channel de-interleave + integrate, [`delta_decode`].
//!
//! ## Provenance
//!
//! Semantics derived from public format documentation and validated
//! byte-for-byte against WinRAR-produced archives (differential harness vs
//! `UnRAR.exe` 7.23: RAR4 delta ch=2/3/12 and E8 windows, RAR5 E8/E8E9).
//! Structure cross-checked against libarchive (BSD); no code copied from
//! RARLAB's unRAR or The Unarchiver.

#[cfg(any(test, feature = "rar5"))]
use alloc::vec::Vec;

/// x86 call/jump filter, decode direction. Operates on a 16 MiB virtual
/// file-size window; the encoder rewrote each `E8` (and, for the extended
/// variant, `E9`) opcode's 4-byte relative target into absolute form, and
/// this pass restores the original relative value.
///
/// `start` is the absolute position of `buf[0]` in the unpacked stream
/// (file-relative for both generations). When `also_e9` is true the filter
/// fires on `0xE8` *and* `0xE9`; when false only on `0xE8`.
///
/// `wrap_16m` selects the position-base arithmetic, where the two container
/// generations differ: RAR5 reduces the position modulo the 16 MiB virtual
/// file size (validated against real WinRAR archives in the differential
/// harness), while RAR3's VM filter uses the unmasked 32-bit position (per
/// libarchive's RAR3 reader; the two agree below 16 MiB, so windows past
/// 16 MiB of a large executable are where masking would corrupt RAR3
/// output).
pub(crate) fn x86_e8_decode(start: u64, buf: &mut [u8], also_e9: bool, wrap_16m: bool) {
    const FILE_SIZE: u32 = 0x0100_0000;
    if buf.len() < 5 {
        // No room for a [opcode][4-byte rel] sequence.
        return;
    }
    let last = buf.len() - 4;
    let mut i = 0;
    loop {
        i = find_x86_opcode(buf, i, last, also_e9);
        if i >= last {
            break;
        }
        // 4-byte little-endian relative target sitting at buf[i+1..i+5].
        let rel = u32::from_le_bytes([buf[i + 1], buf[i + 2], buf[i + 3], buf[i + 4]]);
        // The offset is computed *after* the opcode byte has been consumed,
        // so the relevant absolute position is start + i + 1.
        let mut off = (start + i as u64 + 1) as u32;
        if wrap_16m {
            off &= FILE_SIZE - 1;
        }
        // Decode direction. The two range checks are NESTED on the sign of
        // `rel`, exactly as in unrar/libarchive:
        //
        //   if (addr < 0)          { if (addr + off >= 0)   addr += FILE_SIZE; }
        //   else                   { if (addr < FILE_SIZE)  addr -= off;       }
        //
        // Flattening the second check into an `else if` is a bug: a
        // negative `rel` that stays negative after adding `off` (a byte
        // pattern the encoder never rewrote — e.g. a stray 0xE8 inside a
        // ModRM/displacement sequence followed by high bytes) also passes
        // `(rel - FILE_SIZE) & 0x8000_0000 != 0` and would be wrongly
        // rewritten, corrupting real x86 code on decode.
        let new = if (rel & 0x8000_0000) != 0 {
            if (rel.wrapping_add(off) & 0x8000_0000) == 0 {
                rel.wrapping_add(FILE_SIZE)
            } else {
                rel
            }
        } else if (rel.wrapping_sub(FILE_SIZE) & 0x8000_0000) != 0 {
            rel.wrapping_sub(off)
        } else {
            rel
        };
        let nb = new.to_le_bytes();
        buf[i + 1] = nb[0];
        buf[i + 2] = nb[1];
        buf[i + 3] = nb[2];
        buf[i + 4] = nb[3];
        i += 5;
    }
}

/// Index of the first x86 CALL opcode (`0xE8`, or also `0xE9` when
/// `also_e9`) in `buf[from..end]`, or `end` when there is none (also when
/// `from >= end`). `end` must not exceed `buf.len()`.
///
/// Looks at eight bytes at a time: a byte of `w ^ E8…` is zero exactly where
/// `w` holds 0xE8, and 0x01 where it holds 0xE9, so clearing bit 0 of every
/// byte folds the two opcodes together. The lowest byte flagged by the
/// has-zero-byte test is always a true zero (false positives only appear
/// above a true one), so the first hit is exact. The tail shorter than a
/// word is scanned bytewise.
#[inline]
pub(crate) fn find_x86_opcode(buf: &[u8], from: usize, end: usize, also_e9: bool) -> usize {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIGHS: u64 = 0x8080_8080_8080_8080;
    let fold = if also_e9 { !ONES } else { !0 };
    let low = if also_e9 { 0xFE } else { 0xFF };
    let end = end.min(buf.len());
    let mut i = from;
    if i >= end {
        return end;
    }
    let (words, tail) = buf[i..end].as_chunks::<8>();
    for w in words {
        let x = (u64::from_le_bytes(*w) ^ (0xE8 * ONES)) & fold;
        let hit = x.wrapping_sub(ONES) & !x & HIGHS;
        if hit != 0 {
            return i + (hit.trailing_zeros() / 8) as usize;
        }
        i += 8;
    }
    for &b in tail {
        if b & low == 0xE8 {
            return i;
        }
        i += 1;
    }
    end
}

/// Delta filter, decode direction. The encoder de-interleaved the region
/// into `channels` planes of successive byte differences; this pass
/// re-interleaves and integrates them: each output byte is the previous
/// output byte of the same channel *minus* the next source byte.
///
/// `channels == 0` is a caller error and leaves the buffer untouched
/// (callers validate the channel count when parsing the declaration).
#[cfg(any(test, feature = "rar5"))]
pub(crate) fn delta_decode(channels: usize, data: &mut [u8]) {
    debug_assert!(channels >= 1);
    if channels == 0 || data.is_empty() {
        return;
    }
    // The source (planar deltas) is consumed sequentially while the
    // destination is written strided, so a scratch copy of the source is
    // needed.
    let src: Vec<u8> = data.to_vec();
    delta_decode_into(channels, &src, data);
}

/// [`delta_decode`] reading the planar source from `src` and writing the
/// interleaved result to `dst` (which must be the same length; on a
/// mismatch only the common prefix is decoded, as if both were that long).
/// Needs no scratch copy.
pub(crate) fn delta_decode_into(channels: usize, src: &[u8], dst: &mut [u8]) {
    debug_assert!(channels >= 1);
    debug_assert_eq!(src.len(), dst.len());
    let len = src.len().min(dst.len());
    let (src, dst) = (&src[..len], &mut dst[..len]);
    match channels {
        0 => {}
        1 => delta_one(src, dst),
        2 => delta_rows::<2>(src, dst),
        3 => delta_rows::<3>(src, dst),
        4 => delta_rows::<4>(src, dst),
        _ => delta_wide(channels, src, dst),
    }
}

/// Delta decode for a single channel: `dst` is the negated running sum of
/// `src`, computed eight bytes at a time so that the only serial dependency
/// is one add per word.
///
/// Each word's even and odd bytes go into 16-bit lanes as `256 - byte`
/// (congruent to the negated byte mod 256). Multiplying by
/// `0x0001_0001_0001_0001` leaves in lane `j` the sum of lanes `0..=j`; the
/// even and odd sums then interleave into the prefix sum at every byte, and
/// the carried total of the earlier words is added to every lane. No lane
/// exceeds `4 · 256 + 3 · 256 + 255 < 2^16`, so lanes never carry into one
/// another, and the low byte of each is the output byte.
fn delta_one(src: &[u8], dst: &mut [u8]) {
    const LO: u64 = 0x00FF_00FF_00FF_00FF;
    const LANES: u64 = 0x0001_0001_0001_0001;
    const BIAS: u64 = 0x0100 * LANES;
    let len = src.len().min(dst.len());
    let (src, dst) = (&src[..len], &mut dst[..len]);
    let (src_words, src_tail) = src.as_chunks::<8>();
    let (dst_words, dst_tail) = dst.as_chunks_mut::<8>();
    // Negated sum of every byte so far; only its low byte matters. It grows
    // by at most 2048 per word, so it cannot overflow.
    let mut total: u64 = 0;
    for (s, d) in src_words.iter().zip(dst_words.iter_mut()) {
        let x = u64::from_le_bytes(*s);
        let even = (BIAS - (x & LO)).wrapping_mul(LANES);
        let odd = (BIAS - ((x >> 8) & LO)).wrapping_mul(LANES);
        let both = even + odd;
        let carry = (total & 0xFF) * LANES;
        // Byte 2j sums even lanes 0..=j and odd lanes 0..j; byte 2j+1 sums
        // the lanes 0..=j of both.
        let at_even = even + (odd << 16) + carry;
        let at_odd = both + carry;
        *d = ((at_even & LO) | ((at_odd & LO) << 8)).to_le_bytes();
        total += both >> 48;
    }
    let mut prev = total as u8;
    for (d, &s) in dst_tail.iter_mut().zip(src_tail) {
        prev = prev.wrapping_sub(s);
        *d = prev;
    }
}

/// Delta decode for any channel count: one channel at a time, reading its
/// plane sequentially and writing every `channels`-th byte.
fn delta_wide(channels: usize, src: &[u8], data: &mut [u8]) {
    let mut sp = 0usize;
    for ch in 0..channels {
        let mut prev = 0u8;
        let mut i = ch;
        while i < data.len() {
            prev = prev.wrapping_sub(src[sp]);
            data[i] = prev;
            sp += 1;
            i += channels;
        }
    }
}

/// Delta decode for a small fixed channel count `N`: walk the output row by
/// row (one byte per channel), so the `N` running values are independent
/// dependency chains and the writes stay sequential.
#[inline]
fn delta_rows<const N: usize>(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    let rows = len / N;
    let tail = len % N;
    // Channel c's plane holds rows + (c < tail) bytes.
    let mut planes: [&[u8]; N] = [&[]; N];
    let mut rest = src;
    for (c, p) in planes.iter_mut().enumerate() {
        let n = rows + usize::from(c < tail);
        let (plane, r) = rest.split_at(n.min(rest.len()));
        *p = plane;
        rest = r;
    }
    let mut prev = [0u8; N];
    let (body, last) = dst.as_chunks_mut::<N>();
    let full: [&[u8]; N] = planes.map(|p| &p[..rows.min(p.len())]);
    for (r, row) in body.iter_mut().enumerate() {
        for c in 0..N {
            if let Some(&s) = full[c].get(r) {
                prev[c] = prev[c].wrapping_sub(s);
            }
            row[c] = prev[c];
        }
    }
    for (c, d) in last.iter_mut().enumerate() {
        if let Some(&s) = planes[c].get(rows) {
            *d = prev[c].wrapping_sub(s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec;

    /// Straightforward strided reference for the delta transform.
    fn delta_reference(channels: usize, data: &mut [u8]) {
        let src = data.to_vec();
        let mut sp = 0usize;
        for ch in 0..channels {
            let mut prev = 0u8;
            let mut i = ch;
            while i < data.len() {
                prev = prev.wrapping_sub(src[sp]);
                data[i] = prev;
                sp += 1;
                i += channels;
            }
        }
    }

    fn pseudo_random(n: usize, seed: u32) -> std::vec::Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn delta_matches_reference_for_all_widths() {
        for channels in [1usize, 2, 3, 4, 5, 7, 12, 32, 1024] {
            for len in [0usize, 1, 2, 3, 4, 5, 9, 31, 64, 100, 1000, 1027] {
                let src = pseudo_random(len, (channels * 7919 + len) as u32);
                let mut want = src.clone();
                delta_reference(channels, &mut want);
                let mut got = src.clone();
                delta_decode(channels, &mut got);
                assert_eq!(got, want, "channels={channels} len={len}");
                let mut out = vec![0u8; len];
                delta_decode_into(channels, &src, &mut out);
                assert_eq!(out, want, "into: channels={channels} len={len}");
            }
        }
    }

    #[test]
    fn find_x86_opcode_matches_a_bytewise_scan() {
        let mut s = 0x1234_5678u32;
        for round in 0..400 {
            let n = 1 + round % 70;
            let buf: std::vec::Vec<u8> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    // Mostly bytes near the opcodes (0xE7..0xEA, 0x68,
                    // 0x69, 0xE0) to stress the folded comparison.
                    match (s >> 24) % 9 {
                        0 => 0xE8,
                        1 => 0xE9,
                        2 => 0xE7,
                        3 => 0xEA,
                        4 => 0x68,
                        5 => 0x69,
                        6 => 0xE0,
                        7 => 0x01,
                        _ => (s >> 16) as u8,
                    }
                })
                .collect();
            for also_e9 in [false, true] {
                for from in 0..=n {
                    for end in [from, (from + 3).min(n), n, n + 4] {
                        let want = (from..end.min(n))
                            .find(|&i| buf[i] == 0xE8 || (also_e9 && buf[i] == 0xE9))
                            .unwrap_or(end.min(n));
                        assert_eq!(
                            find_x86_opcode(&buf, from, end, also_e9),
                            want,
                            "buf={buf:?} from={from} end={end} e9={also_e9}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn delta_two_channels_hand_computed() {
        // Two channels, planar source: channel 0 deltas [1, 2], channel 1
        // deltas [3, 4]. Integration is prev - delta starting from 0.
        // ch0: 0-1=0xFF, 0xFF-2=0xFD ; ch1: 0-3=0xFD, 0xFD-4=0xF9.
        let mut data = vec![1u8, 2, 3, 4];
        delta_decode(2, &mut data);
        assert_eq!(data, [0xFF, 0xFD, 0xFD, 0xF9]);
    }

    #[test]
    fn delta_single_channel_is_running_negated_sum() {
        let mut data = vec![0u8, 0xFF, 0xFF];
        delta_decode(1, &mut data);
        assert_eq!(data, [0, 1, 2]);
    }

    #[test]
    fn delta_single_channel_extreme_bytes() {
        // Saturated inputs push the word-at-a-time lanes to their largest
        // values.
        for fill in [0x00u8, 0x01, 0x7F, 0x80, 0xFF] {
            for len in [8usize, 15, 64, 1027] {
                let src = vec![fill; len];
                let mut want = src.clone();
                delta_reference(1, &mut want);
                let mut got = vec![0u8; len];
                delta_decode_into(1, &src, &mut got);
                assert_eq!(got, want, "fill {fill:#x} len {len}");
            }
        }
    }

    #[test]
    fn delta_length_not_divisible_by_channels() {
        // 5 bytes, 2 channels: channel 0 covers indices 0,2,4 (3 source
        // bytes), channel 1 covers 1,3 (2 source bytes) — source is planar
        // in that order.
        let mut data = vec![1u8, 1, 1, 2, 2];
        delta_decode(2, &mut data);
        // ch0 deltas [1,1,1] -> FF,FE,FD at 0,2,4; ch1 deltas [2,2] -> FE,FC.
        assert_eq!(data, [0xFF, 0xFE, 0xFE, 0xFC, 0xFD]);
    }

    #[test]
    fn e8_rewrites_call_target() {
        let mut buf = vec![0x00, 0x00, 0xE8, 0x10, 0x00, 0x00, 0x00, 0x90, 0x90];
        x86_e8_decode(0, &mut buf, false, true);
        // off = 2 + 1 = 3; rel = 0x10 in 0..FILE_SIZE => rel - off.
        let expected = 0x10u32.wrapping_sub(3).to_le_bytes();
        assert_eq!(&buf[3..7], &expected);
    }

    #[test]
    fn e8_ignores_e9_unless_extended() {
        let mut buf = vec![0xE9, 0x10, 0x00, 0x00, 0x00];
        let orig = buf.clone();
        x86_e8_decode(0, &mut buf, false, true);
        assert_eq!(buf, orig);
        x86_e8_decode(0, &mut buf, true, true);
        assert_ne!(buf, orig);
    }

    /// RAR3 (unmasked) and RAR5 (16 MiB-wrapped) position bases agree below
    /// 16 MiB and diverge above — a >16 MiB window must subtract the full
    /// offset on the RAR3 path.
    #[test]
    fn e8_base_masking_diverges_past_16mib() {
        const START: u64 = 0x0100_0000; // exactly 16 MiB
        let src = vec![0xE8, 0x10, 0x00, 0x00, 0x00];

        let mut unmasked = src.clone();
        x86_e8_decode(START, &mut unmasked, false, false);
        // off = 16 MiB + 1; rel = 0x10 < FILE_SIZE => rel - off (wrapping).
        let want = 0x10u32.wrapping_sub(0x0100_0001).to_le_bytes();
        assert_eq!(&unmasked[1..5], &want);

        let mut masked = src.clone();
        x86_e8_decode(START, &mut masked, false, true);
        // off wraps to 1 => rel - 1.
        assert_eq!(&masked[1..5], &0x0Fu32.to_le_bytes());
    }
}
