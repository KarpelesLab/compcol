//! Cyclic-rotation sort for the Burrows–Wheeler transform, built on a
//! suffix array (SA-IS: Nong, Zhang & Chan, "Two Efficient Algorithms
//! for Linear Time Suffix Array Construction", IEEE TC 2009).
//!
//! Shared by the standalone `bwt` codec and the bzip2 encoder (which
//! includes this file with `#[path]`, so either can be built alone).
//!
//! ## From suffixes to rotations
//!
//! Sorting the cyclic rotations of a block `T` is not the same problem
//! as sorting its suffixes, but it becomes one after a rotation: let `W`
//! be the lexicographically least rotation of `T`. If `T` is primitive
//! (not a repetition `U^k` with `k >= 2`), `W` is a Lyndon word, and for
//! a Lyndon word the order of the suffixes (a proper prefix sorting
//! first) equals the order of the rotations starting at the same
//! offsets: two suffixes either differ inside the shorter one, deciding
//! both orders the same way, or the shorter one `u` is a prefix of the
//! longer `u·x`; the rotations then continue with `W…` and `x·W…`
//! respectively, and since `x` is a proper suffix of the Lyndon word
//! `W`, `W < x` with the difference inside `x` (a Lyndon word has no
//! border), so the rotation order agrees too.
//!
//! So one `O(n)` suffix sort of `W`, with no doubling of the text,
//! gives the rotation order of `T`. Whether `T` was primitive falls out
//! of it for free: `W` is a Lyndon word exactly when it is smaller than
//! all its proper suffixes, i.e. when the suffix array starts with 0;
//! if `W = U^k`, the smallest suffix is the last `U`, at `n - |U|`.

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

/// Sort the cyclic rotations of `block` (`1 <= len <= i32::MAX`).
///
/// Returns `Ok(order)`, the start offset of each rotation in ascending
/// order, when the block is primitive (all its rotations are distinct,
/// so the order is unique). For a periodic block, `U^k` with `k >= 2`,
/// returns `Err(p)` with `p = |U|`, its smallest period.
pub(crate) fn sort_rotations(block: &[u8]) -> Result<Vec<u32>, usize> {
    let n = block.len();
    // `sais` keeps a flag in the top bit of each entry.
    assert!(n >= 1 && n <= i32::MAX as usize);
    let m = least_rotation(block);
    let mut w = Vec::with_capacity(n);
    w.extend_from_slice(&block[m..]);
    w.extend_from_slice(&block[..m]);
    let mut sa = vec![0u32; n];
    sais(&w[..], &mut sa, 256);
    drop(w);
    if sa[0] != 0 {
        return Err(n - sa[0] as usize);
    }
    // Rotation `r` of `W` is rotation `(m + r) mod n` of the block.
    let m = m as u32;
    let n32 = n as u32;
    for v in sa.iter_mut() {
        let x = *v + m;
        *v = if x >= n32 { x - n32 } else { x };
    }
    Ok(sa)
}

/// Start of a lexicographically least rotation of `s` (any of them, if
/// several are equal). Linear: the classic two-candidate scan, where a
/// mismatch after `k` equal bytes rules out the `k + 1` starts of the
/// losing candidate in one step.
fn least_rotation(s: &[u8]) -> usize {
    let n = s.len();
    let (mut i, mut j, mut k) = (0usize, 1usize, 0usize);
    while i < n && j < n && k < n {
        // Compare eight bytes at a time while neither side wraps: as
        // big-endian words, the numeric order is the byte order.
        let (x, y) = (i + k, j + k);
        let gt = if x + 8 <= n && y + 8 <= n {
            let a = load_be(s, x);
            let b = load_be(s, y);
            if a == b {
                k += 8;
                continue;
            }
            k += ((a ^ b).leading_zeros() / 8) as usize;
            a > b
        } else {
            let a = s[wrap(x, n)];
            let b = s[wrap(y, n)];
            if a == b {
                k += 1;
                continue;
            }
            a > b
        };
        // The losing candidate and the k starts after it are out.
        let step = k + 1;
        i += if gt { step } else { 0 };
        j += if gt { 0 } else { step };
        j += usize::from(i == j);
        k = 0;
    }
    i.min(j)
}

#[inline(always)]
fn load_be(s: &[u8], at: usize) -> u64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&s[at..at + 8]);
    u64::from_be_bytes(w)
}

#[inline(always)]
fn wrap(x: usize, n: usize) -> usize {
    if x >= n { x - n } else { x }
}

// ─── SA-IS ───────────────────────────────────────────────────────────────

/// Marks a free slot while naming.
const EMPTY: u32 = u32::MAX;

/// A text symbol: bytes at the top level, names in the recursion.
trait Sym: Copy {
    fn ix(self) -> usize;
}
impl Sym for u8 {
    #[inline(always)]
    fn ix(self) -> usize {
        self as usize
    }
}
impl Sym for u32 {
    #[inline(always)]
    fn ix(self) -> usize {
        self as usize
    }
}

/// S/L suffix types, one bit per position (set = S-type).
struct Types(Vec<u64>);

impl Types {
    #[inline(always)]
    fn s(&self, i: usize) -> bool {
        (self.0[i >> 6] >> (i & 63)) & 1 != 0
    }
    /// Leftmost S-type of a run: S-type with an L-type left neighbour.
    #[inline(always)]
    fn lms(&self, i: usize) -> bool {
        i > 0 && self.s(i) && !self.s(i - 1)
    }
}

/// Suffix array of `t` into `sa` (same length), every symbol `< k`.
///
/// The text has an implicit end sentinel smaller than every symbol,
/// which is not part of the output: a proper prefix sorts first.
fn sais<T: Sym>(t: &[T], sa: &mut [u32], k: usize) {
    let n = t.len();
    debug_assert_eq!(sa.len(), n);
    if n == 0 {
        return;
    }
    if n == 1 {
        sa[0] = 0;
        return;
    }

    // Suffix types. The last suffix is L-type (the sentinel follows).
    let mut bits = vec![0u64; n.div_ceil(64)];
    let mut next_s = false;
    let mut next_c = t[n - 1].ix();
    for i in (0..n - 1).rev() {
        let c = t[i].ix();
        let s = c < next_c || (c == next_c && next_s);
        if s {
            bits[i >> 6] |= 1 << (i & 63);
        }
        next_s = s;
        next_c = c;
    }
    let ty = Types(bits);

    let mut counts = vec![0u32; k];
    for &c in t {
        counts[c.ix()] += 1;
    }
    let mut bkt = vec![0u32; k];

    // Stage 1: sort the LMS substrings by inducing from the LMS
    // positions dropped at their bucket ends in text order.
    sa.fill(0);
    bucket_ends(&counts, &mut bkt);
    let mut n1 = 0usize;
    for (i, c) in t.iter().enumerate().skip(1) {
        if ty.lms(i) {
            let c = c.ix();
            bkt[c] -= 1;
            sa[bkt[c] as usize] = i as u32;
            n1 += 1;
        }
    }
    induce(t, sa, &counts, &mut bkt);

    // Gather the sorted LMS positions at the front.
    let mut j = 0usize;
    for i in 0..n {
        let p = sa[i];
        if ty.lms(p as usize) {
            sa[j] = p;
            j += 1;
        }
    }
    debug_assert_eq!(j, n1);

    // Name the LMS substrings in sorted order; equal substrings share a
    // name. Each substring's length is parked first, then its name, at
    // `n1 + p / 2` (LMS positions are at least two apart, so these never
    // collide); the names are then packed to the end. Two substrings are
    // equal when their lengths and bytes are: both end at an LMS (S-type)
    // position, so equal bytes give equal types. The last one, which
    // runs into the sentinel, gets length 0: unique.
    sa[n1..].fill(EMPTY);
    let mut next_lms = n;
    for i in (1..n).rev() {
        if ty.lms(i) {
            let len = if next_lms == n { 0 } else { next_lms - i + 1 };
            sa[n1 + i / 2] = len as u32;
            next_lms = i;
        }
    }
    let mut names = 0u32;
    let (mut prev, mut prev_len) = (0usize, 0u32);
    for i in 0..n1 {
        let p = sa[i] as usize;
        let len = sa[n1 + p / 2];
        let same = i > 0 && len != 0 && len == prev_len && {
            let (a, b) = (&t[prev..prev + len as usize], &t[p..p + len as usize]);
            a.iter().zip(b).all(|(x, y)| x.ix() == y.ix())
        };
        if !same {
            names += 1;
        }
        (prev, prev_len) = (p, len);
        sa[n1 + p / 2] = names - 1;
    }
    let mut j = n;
    for i in (n1..n).rev() {
        if sa[i] != EMPTY {
            j -= 1;
            sa[j] = sa[i];
        }
    }

    // Stage 2: order the LMS suffixes, recursing while names repeat.
    {
        let (sa1, s1) = sa.split_at_mut(n - n1);
        let sa1 = &mut sa1[..n1];
        if (names as usize) < n1 {
            sais(&s1[..], sa1, names as usize);
        } else {
            for (i, &c) in s1.iter().enumerate() {
                sa1[c as usize] = i as u32;
            }
        }
        // Reuse `s1` for the LMS positions in text order and map the
        // ranks back to positions.
        let mut j = 0usize;
        for i in 1..n {
            if ty.lms(i) {
                s1[j] = i as u32;
                j += 1;
            }
        }
        for v in sa1.iter_mut() {
            *v = s1[*v as usize];
        }
    }

    // Stage 3: drop the sorted LMS suffixes at their bucket ends (from
    // the largest down, so none is overwritten before it moves) and
    // induce the full order from them.
    sa[n1..].fill(0);
    bucket_ends(&counts, &mut bkt);
    for i in (0..n1).rev() {
        let p = sa[i];
        sa[i] = 0;
        let c = t[p as usize].ix();
        bkt[c] -= 1;
        sa[bkt[c] as usize] = p;
    }
    induce(t, sa, &counts, &mut bkt);
}

fn bucket_starts(counts: &[u32], bkt: &mut [u32]) {
    let mut acc = 0u32;
    for (b, &c) in bkt.iter_mut().zip(counts) {
        *b = acc;
        acc += c;
    }
}

fn bucket_ends(counts: &[u32], bkt: &mut [u32]) {
    let mut acc = 0u32;
    for (b, &c) in bkt.iter_mut().zip(counts) {
        acc += c;
        *b = acc;
    }
}

/// Induce the order of all suffixes from the LMS suffixes already at
/// their bucket ends (other slots 0): L-type suffixes left to right,
/// then S-type right to left.
///
/// No type lookups: an entry is stored complemented (`!j`, "negative")
/// when its left neighbour must not be induced in the current pass.
/// For an L-type `j`, `j - 1` is S-type exactly when `t[j - 1] < t[j]`;
/// for an S-type `j`, `j - 1` is L-type exactly when `t[j - 1] > t[j]`.
/// The L pass flips every entry it scans, so afterwards the positive
/// ones are the L-type suffixes with an S-type neighbour, the seeds of
/// the S pass, which flips the rest back. The bucket cursor of the
/// current symbol is kept in a local (`b`) while consecutive inductions
/// hit the same bucket.
fn induce<T: Sym>(t: &[T], sa: &mut [u32], counts: &[u32], bkt: &mut [u32]) {
    #[inline(always)]
    fn pos(p: u32) -> bool {
        (p as i32) > 0
    }
    let n = t.len();
    bucket_starts(counts, bkt);
    // The sentinel comes first and induces the last suffix (L-type).
    let j = n - 1;
    let mut c1 = t[j].ix();
    let mut b = bkt[c1] as usize;
    sa[b] = if j > 0 && t[j - 1].ix() < c1 {
        !(j as u32)
    } else {
        j as u32
    };
    b += 1;
    for i in 0..n {
        let p = sa[i];
        sa[i] = !p;
        if pos(p) {
            let j = p as usize - 1;
            let c0 = t[j].ix();
            if c0 != c1 {
                bkt[c1] = b as u32;
                c1 = c0;
                b = bkt[c1] as usize;
            }
            sa[b] = if j > 0 && t[j - 1].ix() < c1 {
                !(j as u32)
            } else {
                j as u32
            };
            b += 1;
        }
    }
    bucket_ends(counts, bkt);
    let mut c1 = 0usize;
    let mut b = bkt[0] as usize;
    for i in (0..n).rev() {
        let p = sa[i];
        if pos(p) {
            let j = p as usize - 1;
            let c0 = t[j].ix();
            if c0 != c1 {
                bkt[c1] = b as u32;
                c1 = c0;
                b = bkt[c1] as usize;
            }
            b -= 1;
            sa[b] = if j == 0 || t[j - 1].ix() > c1 {
                !(j as u32)
            } else {
                j as u32
            };
        } else {
            sa[i] = !p;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_rotations(b: &[u8]) -> Vec<u32> {
        let n = b.len();
        let mut v: Vec<u32> = (0..n as u32).collect();
        v.sort_by(|&x, &y| {
            (0..n)
                .map(|d| b[(x as usize + d) % n])
                .cmp((0..n).map(|d| b[(y as usize + d) % n]))
                .then(x.cmp(&y))
        });
        v
    }

    fn naive_sa(t: &[u8]) -> Vec<u32> {
        let mut v: Vec<u32> = (0..t.len() as u32).collect();
        v.sort_by(|&x, &y| t[x as usize..].cmp(&t[y as usize..]));
        v
    }

    fn smallest_period(b: &[u8]) -> usize {
        let n = b.len();
        (1..=n)
            .find(|&p| n.is_multiple_of(p) && (p..n).all(|i| b[i] == b[i - p]))
            .unwrap()
    }

    fn check(b: &[u8]) {
        let mut sa = vec![0u32; b.len()];
        sais(b, &mut sa, 256);
        assert_eq!(sa, naive_sa(b), "suffix array of {b:?}");
        let p = smallest_period(b);
        match sort_rotations(b) {
            Ok(order) => {
                assert_eq!(p, b.len(), "{b:?} is periodic");
                assert_eq!(order, naive_rotations(b), "rotations of {b:?}");
            }
            Err(q) => assert_eq!(q, p, "period of {b:?}"),
        }
    }

    #[test]
    fn matches_naive() {
        let cases: &[&[u8]] = &[
            b"a",
            b"ab",
            b"ba",
            b"aa",
            b"banana",
            b"mississippi",
            b"abracadabra",
            b"aaaaab",
            b"baaaaa",
            b"abab",
            b"abcabcabc",
            b"abaabaab",
            b"the quick brown fox jumps over the lazy dog",
            &[0, 0, 0, 1, 0, 0],
            &[255, 0, 255, 0, 255],
        ];
        for c in cases {
            check(c);
        }
    }

    #[test]
    fn matches_naive_exhaustive_small() {
        // Every string over {0, 1, 2} up to length 8.
        for len in 1..=8u32 {
            for mut x in 0..3u32.pow(len) {
                let mut b = Vec::new();
                for _ in 0..len {
                    b.push((x % 3) as u8);
                    x /= 3;
                }
                check(&b);
            }
        }
    }

    #[test]
    fn matches_naive_pseudo_random() {
        let mut s = 0x1234_5678u32;
        for round in 0..200 {
            let len = 1 + (round * 7) % 300;
            let alpha = [2u32, 3, 4, 256][round % 4];
            let mut b = Vec::with_capacity(len);
            for _ in 0..len {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                b.push(((s >> 16) % alpha) as u8);
            }
            check(&b);
            // And a periodic block built from it.
            let mut rep = b[..len.min(17)].to_vec().repeat(3);
            check(&rep);
            rep.push(0);
            check(&rep);
        }
    }
}
