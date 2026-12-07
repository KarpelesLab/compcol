//! The BWT forward and inverse transforms for a single block.
//!
//! Kept separate from the streaming/framing wrapper in `mod.rs` so the core
//! permutation logic can be unit-tested in isolation.

extern crate alloc;
use alloc::vec::Vec;

use crate::error::Error;

use super::lanes::{LaneBufs, lanes};
use super::sais::{Workspace, sort_rotations_in};

/// Working memory of [`forward`], kept from block to block.
#[derive(Debug, Default)]
pub(super) struct ForwardBufs {
    ws: Workspace,
}

/// Forward BWT of a single non-empty block into `out` (`block.len()`
/// bytes): `out` receives the last column, and the primary index is
/// returned (`< block.len()`).
///
/// The rotations are sorted in their cyclic order with equal rotations
/// by ascending offset, the last column is `L[r] = block[(sa[r] + n - 1)
/// mod n]` for the rotation ranked `r` starting at `sa[r]`, and the
/// primary index is the rank of the rotation starting at offset 0.
///
/// A primitive block is sorted by [`super::sais::sort_rotations_in`] in
/// linear time. A periodic one, `U^k` with `U` primitive, has `k` copies
/// of each rotation of `U`: rotation `r` of `U` is rotation `r + t|U|` of
/// the block for every `t < k`, all with the same last byte, so each of
/// `U`'s ranks stands for `k` equal bytes of the column, the one of
/// offset 0 (`t = 0`) first.
pub(super) fn forward(block: &[u8], bufs: &mut ForwardBufs, out: &mut [u8]) -> usize {
    let n = block.len();
    debug_assert!(n >= 1 && out.len() == n);
    let ws = &mut bufs.ws;
    match sort_rotations_in(block, ws) {
        Ok(m) => {
            // Offsets are into the block rotated left by `m`, so the
            // block's offset 0 is `n - m` there.
            let (w, sa) = ws.rotated(n);
            let origin = if m == 0 { 0 } else { (n - m) as u32 };
            last_column(w, sa, out);
            rank_of(sa, origin)
        }
        Err(p) => {
            // `p` is the smallest period, so `block[..p]` is primitive.
            let k = n / p;
            let m = sort_rotations_in(&block[..p], ws).unwrap_or(0);
            let (w, sa) = ws.rotated(p);
            let origin = if m == 0 { 0 } else { (p - m) as u32 };
            for (&s, chunk) in sa.iter().zip(out.chunks_exact_mut(k)) {
                let s = s as usize;
                chunk.fill(w[if s == 0 { p - 1 } else { s - 1 }]);
            }
            rank_of(sa, origin) * k
        }
    }
}

/// `out[r] = w[(sa[r] + n - 1) mod n]`: the byte before each rotation.
fn last_column(w: &[u8], sa: &[u32], out: &mut [u8]) {
    let n = w.len();
    for (o, &s) in out.iter_mut().zip(sa) {
        let s = s as usize;
        *o = w[if s == 0 { n - 1 } else { s - 1 }];
    }
}

/// The rank of the rotation starting at `origin` (which is in `sa`).
fn rank_of(sa: &[u32], origin: u32) -> usize {
    sa.iter().position(|&s| s == origin).unwrap_or(0)
}

/// Working memory for [`inverse`], kept from block to block: fresh
/// multi-megabyte buffers would be zero-filled (and page-faulted in)
/// again on every block.
#[derive(Debug, Default)]
pub(super) struct InverseBufs {
    links: Vec<u32>,
    /// The LF mapping, for the two-way walk.
    lf: Vec<u32>,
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
/// primary index into `out` (as long as the column), with `bufs` as
/// working memory.
///
/// `last_col.len()` is the block length `n`; `primary < n` is guaranteed by
/// the caller (the framing layer validates it). Uses the standard LF-mapping
/// walk.
pub(super) fn inverse(
    last_col: &[u8],
    primary: usize,
    out: &mut [u8],
    bufs: &mut InverseBufs,
) -> Result<(), Error> {
    let n = last_col.len();
    // Defensive: the framing layer already checks these, but the transform
    // must be safe in isolation and never panic on bad arguments.
    if n == 0 || primary >= n || out.len() != n {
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
    let many = (LANES_MIN..=u32::MAX as usize).contains(&n) && runs;
    let two_way = !many && runs;
    // Keep the current byte's cursor in a register through a run of it,
    // instead of each step waiting on the previous one's store.
    let mut cursor = start;
    let mut cur_b = last_col[0];
    let mut cur = cursor[cur_b as usize];
    if many {
        // `n` came from a `u32` field, so the rows fit one.
        let start = start.map(|s| s as u32);
        lanes(last_col, &start, primary, &mut bufs.lanes, out);
        return Ok(());
    }
    if two_way {
        // Short blocks only (`n < LANES_MIN`): each link carries the
        // byte to emit in its top 8 bits.
        const M: u32 = 0x00FF_FFFF;
        let next = at_least(&mut bufs.links, n);
        let lf = at_least(&mut bufs.lf, n);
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
    use alloc::vec;
    use alloc::vec::Vec;

    /// [`super::inverse`], appending to `out`.
    fn inverse(
        last_col: &[u8],
        primary: usize,
        out: &mut Vec<u8>,
        bufs: &mut InverseBufs,
    ) -> Result<(), Error> {
        let base = out.len();
        out.resize(base + last_col.len(), 0);
        let r = super::inverse(last_col, primary, &mut out[base..], bufs);
        if r.is_err() {
            out.truncate(base);
        }
        r
    }

    fn forward(block: &[u8]) -> (Vec<u8>, usize) {
        let mut out = vec![0u8; block.len()];
        let p = super::forward(block, &mut ForwardBufs::default(), &mut out);
        (out, p)
    }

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

    /// A block too long for tagged links (more than 2^24 rows) goes
    /// through the wide walk, and a genuine column of one comes back.
    #[test]
    fn inverse_wide_block() {
        let n = (1 << 24) + 4097;
        let mut s = 7u32;
        let block: Vec<u8> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 24) as u8
            })
            .collect();
        // Not the block's BWT, but any column has an inverse; check it
        // against the single walk round the origin's cycle.
        let primary = n / 3;
        let mut got = vec![9u8];
        inverse(&block, primary, &mut got, &mut InverseBufs::default()).unwrap();
        assert_eq!(got.len(), n + 1);
        assert_eq!(got[0], 9);
        let mut count = [0usize; 256];
        for &b in &block {
            count[b as usize] += 1;
        }
        let mut cursor = [0usize; 256];
        let mut acc = 0;
        for (c, k) in cursor.iter_mut().zip(count) {
            *c = acc;
            acc += k;
        }
        let lf: Vec<u32> = block
            .iter()
            .map(|&b| {
                cursor[b as usize] += 1;
                (cursor[b as usize] - 1) as u32
            })
            .collect();
        let mut cycle = Vec::new();
        let mut r = primary;
        loop {
            cycle.push(block[r]);
            r = lf[r] as usize;
            if r == primary {
                break;
            }
        }
        let len = cycle.len();
        let out = &got[1..];
        if len == n {
            assert!(out.iter().rev().eq(cycle.iter()));
        } else {
            let half = n / 2;
            assert!(
                out[half..]
                    .iter()
                    .rev()
                    .enumerate()
                    .all(|(k, &o)| o == cycle[k % len])
            );
            assert!(
                out[..half]
                    .iter()
                    .enumerate()
                    .all(|(k, &o)| o == cycle[len - 1 - k % len])
            );
        }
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
