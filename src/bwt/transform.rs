//! The BWT forward and inverse transforms for a single block.
//!
//! Kept separate from the streaming/framing wrapper in `mod.rs` so the core
//! permutation logic can be unit-tested in isolation.

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;

use super::lanes::{LANE_ROWS, LaneBufs, lanes, lanes_wide, tagged_mark};

/// Forward BWT of a single non-empty block.
///
/// Returns `(last_column, primary_index)` where `last_column.len() ==
/// block.len()` and `primary_index < block.len()`.
///
/// # Panics
///
/// Never panics for `block.len() >= 1`. Callers must not pass an empty block
/// (the encoder never produces zero-length blocks); an empty block would yield
/// an empty column and a meaningless primary index.
pub(super) fn forward(block: &[u8]) -> (Vec<u8>, usize) {
    let n = block.len();
    debug_assert!(n >= 1);

    // `sa[r]` = starting offset of the cyclic rotation ranked `r`.
    let sa = sort_rotations(block);

    // Last column: the byte just before the rotation's start, cyclically.
    // L[r] = block[(sa[r] + n - 1) mod n].
    let mut last_col = vec![0u8; n];
    let mut primary = 0usize;
    for (r, &start) in sa.iter().enumerate() {
        let start = start as usize;
        // (start + n - 1) % n, computed without underflow.
        let prev = if start == 0 { n - 1 } else { start - 1 };
        last_col[r] = block[prev];
        if start == 0 {
            primary = r;
        }
    }
    (last_col, primary)
}

/// Sort the `n` cyclic rotations of `block` and return their starting offsets
/// in sorted order (`sa[r]` = offset of the rotation ranked `r`), equal
/// rotations by ascending offset.
///
/// A primitive block is sorted by [`super::sais::sort_rotations`] in
/// linear time. A periodic one, `U^k` with `U` primitive, has `k` copies
/// of each rotation of `U`: rotation `r` of `U` is rotation `r + t|U|` of
/// the block for every `t < k`, so sorting `U`'s rotations and listing
/// each one's `k` offsets in ascending order gives the stable order.
fn sort_rotations(block: &[u8]) -> Vec<u32> {
    match super::sais::sort_rotations(block) {
        Ok(order) => order,
        Err(p) => {
            // `p` is the smallest period, so `block[..p]` is primitive
            // (the recursion is a single level deep).
            let base = sort_rotations(&block[..p]);
            let k = block.len() / p;
            let mut order = Vec::with_capacity(block.len());
            for &r in &base {
                for t in 0..k {
                    order.push(r + (t * p) as u32);
                }
            }
            order
        }
    }
}

/// Working memory for [`inverse`], kept from block to block: fresh
/// multi-megabyte buffers would be zero-filled (and page-faulted in)
/// again on every block.
#[derive(Debug, Default)]
pub(super) struct InverseBufs {
    links: Vec<u32>,
    lanes: LaneBufs,
}

/// `v[..n]`, growing `v` if needed. The contents are left as they are:
/// the callers write every entry before reading it.
fn at_least(v: &mut Vec<u32>, n: usize) -> &mut [u32] {
    if v.len() < n {
        v.resize(n, 0);
    }
    &mut v[..n]
}

/// Inverse BWT: reconstruct the original block from its last column and
/// primary index, appending the result to `out`, with `bufs` as working
/// memory.
///
/// `last_col.len()` is the block length `n`; `primary < n` is guaranteed by
/// the caller (the framing layer validates it). Uses the standard LF-mapping
/// walk.
pub(super) fn inverse(
    last_col: &[u8],
    primary: usize,
    out: &mut Vec<u8>,
    bufs: &mut InverseBufs,
) -> Result<(), Error> {
    let n = last_col.len();
    // Defensive: the framing layer already checks these, but the transform
    // must be safe in isolation and never panic on bad arguments.
    if n == 0 || primary >= n {
        return Err(Error::Corrupt);
    }

    // Count occurrences of each byte value in the last column.
    let mut counts = [0usize; 256];
    for &b in last_col {
        counts[b as usize] += 1;
    }
    // `start[c]` = index in the (sorted) first column where value `c` begins.
    let mut start = [0usize; 256];
    let mut acc = 0usize;
    for c in 0..256 {
        start[c] = acc;
        acc += counts[c];
    }

    // The walk is a chain of dependent random loads, a cache miss each
    // on a large block, so it runs as several independent chains for the
    // memory parallelism: as many as `lanes` keeps going for most blocks,
    // two (`psi` forwards from the first byte and LF backwards from the
    // last) for small ones. Not worth it for a column of a few runs (a
    // block of one repeated byte, say): a single plain walk then goes
    // through memory in order, the hardware prefetches both arrays, and
    // the critical path is shorter without the bookkeeping.
    let runs = !few_runs(last_col);
    let many = n >= LANES_MIN && runs;
    let two_way = !many && runs;
    let base = out.len();
    out.resize(base + n, 0);
    let out = &mut out[base..];
    // Keep the current byte's cursor in a register through a run of it,
    // instead of each step waiting on the previous one's store.
    let mut cursor = start;
    let mut cur_b = last_col[0];
    let mut cur = cursor[cur_b as usize];
    if many {
        // `links[i]` is `LF(i)`, with `l[i]` in its top byte when the
        // rows leave room for it.
        let tagged = n <= LANE_ROWS;
        let links = at_least(&mut bufs.links, n);
        for (t, &b) in links.iter_mut().zip(last_col) {
            if b != cur_b {
                cursor[cur_b as usize] = cur;
                cur_b = b;
                cur = cursor[b as usize];
            }
            *t = if tagged {
                cur as u32 | (b as u32) << 24
            } else {
                cur as u32
            };
            cur += 1;
        }
        if tagged {
            let mark = tagged_mark(counts[0], n);
            lanes(links, mark, primary, &mut bufs.lanes, out);
        } else {
            lanes_wide(links, last_col, primary, &mut bufs.lanes, out);
        }
        return Ok(());
    }
    if two_way {
        // Short blocks only (`n < LANES_MIN`): each link carries the
        // byte to emit in its top 8 bits.
        const M: u32 = 0x00FF_FFFF;
        let mut next = vec![0u32; n];
        let mut lf = vec![0u32; n];
        for (i, (t, &b)) in lf.iter_mut().zip(last_col).enumerate() {
            if b != cur_b {
                cursor[cur_b as usize] = cur;
                cur_b = b;
                cur = cursor[b as usize];
            }
            let tag = (b as u32) << 24;
            next[cur] = i as u32 | tag;
            *t = cur as u32 | tag;
            cur += 1;
        }
        let half = n / 2;
        let (front, back) = out.split_at_mut(half);
        let back_len = back.len();
        let mut f = next[primary];
        let mut r = primary as u32;
        for (k, o) in front.iter_mut().enumerate() {
            *o = (f >> 24) as u8;
            f = next[(f & M) as usize];
            let v = lf[r as usize];
            back[back_len - 1 - k] = (v >> 24) as u8;
            r = v & M;
        }
        if back_len > half {
            back[0] = (lf[r as usize] >> 24) as u8;
        }
    } else {
        // `next[r]` links row `r` to the row of the rotation one byte
        // further into the block (`psi`, the inverse of the LF mapping).
        // Walking it from the primary row yields the block in order.
        let next = at_least(&mut bufs.links, n);
        for (i, &b) in last_col.iter().enumerate() {
            if b != cur_b {
                cursor[cur_b as usize] = cur;
                cur_b = b;
                cur = cursor[b as usize];
            }
            next[cur] = i as u32;
            cur += 1;
        }
        let mut p = next[primary] as usize;
        for o in out.iter_mut() {
            *o = last_col[p];
            p = next[p] as usize;
        }
    }
    Ok(())
}

/// Blocks at least this long take the [`lanes`] walk, unless their
/// column has only a few runs.
const LANES_MIN: usize = 4096;

/// Whether `col` has at most 16 runs of equal bytes (stops early).
/// Inside a run, eight bytes are checked at a time.
fn few_runs(col: &[u8]) -> bool {
    let mut runs = 1usize;
    let mut prev = col[0];
    let (chunks, rest) = col.as_chunks::<8>();
    for c in chunks {
        if u64::from_ne_bytes(*c) == u64::from_ne_bytes([prev; 8]) {
            continue;
        }
        for &b in c {
            if b != prev {
                runs += 1;
                prev = b;
            }
        }
        if runs > 16 {
            return false;
        }
    }
    for &b in rest {
        if b != prev {
            runs += 1;
            prev = b;
        }
    }
    runs <= 16
}

#[cfg(test)]
mod transform_tests {
    use super::*;
    use alloc::vec::Vec;

    /// Reference O(n² log n) rotation sort, used to cross-check the fast
    /// prefix-doubling sort. Builds every rotation explicitly and sorts.
    fn reference_forward(block: &[u8]) -> (Vec<u8>, usize) {
        let n = block.len();
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| {
            for off in 0..n {
                let ca = block[(a + off) % n];
                let cb = block[(b + off) % n];
                if ca != cb {
                    return ca.cmp(&cb);
                }
            }
            core::cmp::Ordering::Equal
        });
        let mut last = Vec::with_capacity(n);
        let mut primary = 0;
        for (r, &start) in idx.iter().enumerate() {
            let prev = if start == 0 { n - 1 } else { start - 1 };
            last.push(block[prev]);
            if start == 0 {
                primary = r;
            }
        }
        (last, primary)
    }

    fn roundtrip(block: &[u8]) {
        let (l, p) = forward(block);
        assert_eq!(l.len(), block.len());
        let mut out = Vec::new();
        inverse(&l, p, &mut out, &mut InverseBufs::default()).unwrap();
        assert_eq!(out, block, "roundtrip mismatch for {block:?}");
    }

    #[test]
    fn forward_matches_reference() {
        let cases: &[&[u8]] = &[
            b"banana",
            b"mississippi",
            b"abracadabra",
            b"aaaaaa",
            b"a",
            b"ab",
            b"ba",
            b"the quick brown fox jumps over the lazy dog",
            &[0, 0, 0, 1, 0, 0],
            &[255, 0, 255, 0, 255],
        ];
        for &c in cases {
            let fast = forward(c);
            let reference = reference_forward(c);
            assert_eq!(fast, reference, "forward mismatch for {c:?}");
            roundtrip(c);
        }
    }

    #[test]
    fn single_byte() {
        let (l, p) = forward(b"Z");
        assert_eq!(l, b"Z");
        assert_eq!(p, 0);
        roundtrip(b"Z");
    }

    #[test]
    fn all_same_byte() {
        let block = [7u8; 64];
        let (l, p) = forward(&block);
        // Every rotation is identical, so the last column is all 7s and the
        // primary index is well-defined (the stable sort keeps offset 0 first
        // among equal rotations, so primary == 0).
        assert_eq!(l, block);
        assert_eq!(p, 0);
        roundtrip(&block);
    }

    #[test]
    fn two_way_walk_periodic() {
        // Periodic blocks (equal rotations) and odd lengths through the
        // two-chain inverse walk.
        let unit = b"the quick brown fox jumps over the lazy dog 0123456789";
        for len in [unit.len() * 40, unit.len() * 40 + 1, 4097, 4096] {
            let block: Vec<u8> = unit.iter().cycle().take(len).copied().collect();
            assert!(!few_runs(&forward(&block).0));
            roundtrip(&block);
        }
    }

    #[test]
    fn few_and_many_runs() {
        // Both inverse walks: columns of a few runs and of many.
        let mut block = vec![b'x'; 5000];
        block[1234] = b'y';
        block[4000] = b'a';
        roundtrip(&block);
        assert!(few_runs(&forward(&block).0));
        let block: Vec<u8> = (0..5000u32).map(|i| (i * 7 % 13) as u8).collect();
        roundtrip(&block);
        let varied: Vec<u8> = (0..5000u32).map(|i| (i * i % 251) as u8).collect();
        assert!(!few_runs(&forward(&varied).0));
        roundtrip(&varied);
    }

    /// The links of `lanes` (tagged) and `lanes_wide` for column `l`.
    fn both_links(l: &[u8]) -> (Vec<u32>, Vec<u32>) {
        let mut count = [0u32; 256];
        for &b in l {
            count[b as usize] += 1;
        }
        let mut cursor = [0u32; 256];
        let mut acc = 0;
        for (slot, &c) in cursor.iter_mut().zip(&count) {
            *slot = acc;
            acc += c;
        }
        let mut tagged = Vec::new();
        let mut wide = Vec::new();
        for &b in l {
            let r = cursor[b as usize];
            cursor[b as usize] += 1;
            tagged.push(r | (b as u32) << 24);
            wide.push(r);
        }
        (tagged, wide)
    }

    /// The wide walk gives what the tagged one gives, on genuine columns
    /// and on arbitrary (corrupt) ones of several cycles, with the
    /// buffers reused from call to call and chains that fill several
    /// chunks of the lane buffer.
    #[test]
    fn wide_lanes_match_tagged() {
        use super::super::lanes::{LaneBufs, lanes, lanes_wide, tagged_mark};
        let mut x = 0x2545_F491u32;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let (mut b1, mut b2) = (LaneBufs::default(), LaneBufs::default());
        let mut columns: Vec<(Vec<u8>, usize, Option<Vec<u8>>)> = Vec::new();
        for (len, alpha) in [
            (4096usize, 256u32),
            (5000, 2),
            (5000, 1),
            (70_001, 40),
            (200_000, 256),
        ] {
            let l: Vec<u8> = (0..len).map(|_| (rnd() % alpha) as u8).collect();
            let origin = rnd() as usize % len;
            columns.push((l, origin, None));
        }
        let data: Vec<u8> = (0..100_000u32)
            .map(|i| (i % 251 * (i % 251) % 251) as u8)
            .collect();
        let (l, p) = forward(&data);
        columns.push((l, p, Some(data)));
        for (l, origin, want) in &columns {
            let (mut tagged, mut wide) = both_links(l);
            let mut o1 = vec![0u8; l.len()];
            let mut o2 = vec![1u8; l.len()];
            let zeros = l.iter().filter(|&&b| b == 0).count();
            lanes(
                &mut tagged,
                tagged_mark(zeros, l.len()),
                *origin,
                &mut b1,
                &mut o1,
            );
            lanes_wide(&mut wide, l, *origin, &mut b2, &mut o2);
            assert_eq!(o1, o2, "len {}", l.len());
            if let Some(w) = want {
                assert_eq!(&o1, w);
            }
        }
    }

    /// A block too long for the tagged links goes through the wide walk.
    #[test]
    fn inverse_wide_block() {
        let n = LANE_ROWS + 4097;
        let mut s = 7u32;
        let block: Vec<u8> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 24) as u8
            })
            .collect();
        // Not the block's BWT, but any column has an inverse; check it
        // against the plain single walk.
        let primary = n / 3;
        let mut got = vec![9u8];
        inverse(&block, primary, &mut got, &mut InverseBufs::default()).unwrap();
        let mut want = vec![9u8];
        want.resize(n + 1, 0);
        let (_, wide) = both_links(&block);
        // A random column's LF has several cycles: lay out the cycle
        // through `primary` the way `lanes` does.
        let mut cycle = Vec::new();
        let mut r = primary;
        loop {
            cycle.push(block[r]);
            r = wide[r] as usize;
            if r == primary {
                break;
            }
        }
        let len = cycle.len();
        let out = &mut want[1..];
        if len == n {
            for (o, &b) in out.iter_mut().rev().zip(&cycle) {
                *o = b;
            }
        } else {
            let half = n / 2;
            for (k, o) in out[half..].iter_mut().rev().enumerate() {
                *o = cycle[k % len];
            }
            for (k, o) in out[..half].iter_mut().enumerate() {
                *o = cycle[len - 1 - k % len];
            }
        }
        assert!(got == want);
    }

    #[test]
    fn inverse_rejects_bad_primary() {
        let mut out = Vec::new();
        assert_eq!(
            inverse(b"abc", 3, &mut out, &mut InverseBufs::default()),
            Err(Error::Corrupt)
        );
        assert_eq!(
            inverse(b"", 0, &mut out, &mut InverseBufs::default()),
            Err(Error::Corrupt)
        );
    }

    #[test]
    fn banana_known_last_column() {
        // Classic worked example. Rotations of "banana" sorted:
        //   abanan, anaban, ananab, banana, nabana, nanaba
        // last column = "nnbaaa", primary index of "banana" is row 3.
        let (l, p) = forward(b"banana");
        assert_eq!(l, b"nnbaaa");
        assert_eq!(p, 3);
    }
}
