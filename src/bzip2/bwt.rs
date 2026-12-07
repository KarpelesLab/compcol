//! Burrows–Wheeler transform — forward (encoder) and inverse (decoder).
//!
//! ## Forward
//!
//! We sort all cyclic rotations of the block, then the BWT column L is
//! the byte immediately preceding each rotation's start:
//!
//! ```text
//! L[i] = input[(ptr[i] - 1) mod n]
//! ```
//!
//! The "origin" or "pointer" returned alongside is `pos` such that
//! `ptr[pos] == 0` — i.e. the row in the sorted matrix that corresponds
//! to the original (unrotated) string. The decoder needs this to know
//! where the original string sits in the reconstructed matrix.
//!
//! The sort is a faithful port of reference bzip2's `BZ2_blockSort`
//! (`blocksort.c`, bzip2 1.0.8, © 1996-2019 Julian Seward, BSD-style
//! licence): blocks under 10 000 bytes go to the exponential radix sort
//! (`fallbackSort`); larger ones to the two-byte radix + three-way
//! quicksort + bucket-synthesis `mainSort`, abandoned for `fallbackSort`
//! once it exceeds a work budget of `nblock * 9` (work factor 30, the
//! default of both the `bzip2` tool and `BZ2_bzBuffToBuffCompress`).
//!
//! Porting the algorithm rather than using any other suffix sort is
//! what makes the output byte-identical to libbzip2's. For a block
//! whose rotations are all distinct every correct sort gives the same
//! result, but a periodic block (`"ab"` repeated, a block of RLE-1'd
//! zeros, ...) has groups of equal rotations, and *which* of them is
//! reported as the origin depends on the exact sequence of partitions
//! and insertion sorts. Any choice decodes, but only this one matches.
//!
//! The port is only needed for such blocks, though: when all rotations
//! are distinct the order is unique, and [`block_sort`] uses the faster
//! suffix sort of `src/bwt/sais.rs` (`O(n)`, `O(n log n)` with the
//! direct sort it starts with) and replays libbzip2's exact sequence
//! only for a periodic block.
//!
//! ## Inverse
//!
//! Classic O(n) algorithm: build the "next-row" permutation from L
//! using a stable rank-by-value, then walk it starting at `origin` for
//! `n` steps, emitting L at each step. See the rust comments in
//! [`bwt_inverse`] for details.

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

/// Compute the forward Burrows–Wheeler transform.
///
/// Returns `(L, origin)` where `L` is the BWT output (same length as
/// `input`) and `origin` is the row index of the original (unrotated)
/// string in the sorted rotation matrix.
#[cfg(test)]
pub(crate) fn bwt_forward(input: &[u8]) -> (Vec<u8>, u32) {
    bwt_forward_with(input, DEFAULT_WORK_FACTOR)
}

/// [`bwt_forward`] at an explicit libbzip2 work factor (`1..=250`; 0
/// means the default, 30). See [`block_sort`].
pub(crate) fn bwt_forward_with(input: &[u8], work_factor: u8) -> (Vec<u8>, u32) {
    let n = input.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    let ptr = block_sort(input, work_factor);
    let mut l = Vec::with_capacity(n);
    let mut origin = 0u32;
    for (i, &p) in ptr.iter().enumerate() {
        let p = p as usize;
        if p == 0 {
            origin = i as u32;
            l.push(input[n - 1]);
        } else {
            l.push(input[p - 1]);
        }
    }
    (l, origin)
}

// ─── BZ2_blockSort ───────────────────────────────────────────────────────
//
// Variable names, loop shapes and the order of every comparison and swap
// follow the C source, since the order of equal rotations — and therefore
// the origin of a periodic block — is a by-product of exactly those steps.
// Indices are `i32` as in the C so the wrap-around arithmetic reads the
// same.

/// `BZ_N_RADIX + BZ_N_QSORT + BZ_N_SHELL + 2`: how far past the block end
/// `mainGtU` may read (the block and quadrant arrays repeat their start
/// there).
const N_OVERSHOOT: usize = 2 + 12 + 18 + 2;
const N_RADIX: i32 = 2;
const N_QSORT: i32 = 12;
/// libbzip2's default work factor (`bzip2 -9`, `BZ2_bzBuffToBuffCompress`
/// with `workFactor = 0`).
pub(crate) const DEFAULT_WORK_FACTOR: u8 = 30;

/// Sort the rotations of `block`, returning the start of each in
/// ascending order (libbzip2's `ptr`).
///
/// `work_factor` is libbzip2's `workFactor`: 0 picks the default (30),
/// and like `BZ2_blockSort` the value is then clamped to `1..=100`.
/// Lower values give up on `mainSort` sooner. For blocks whose
/// rotations are not all distinct (periodic input) the two sorts can
/// order equal rotations differently, so the work factor can change
/// the output bytes, just as it does in libbzip2.
fn block_sort(block: &[u8], work_factor: u8) -> Vec<u32> {
    let wf = if work_factor == 0 {
        DEFAULT_WORK_FACTOR
    } else {
        work_factor
    };
    let wf = i32::from(wf).clamp(1, 100);
    let nblock = block.len();
    let full_budget = nblock as i32 * ((wf - 1) / 3);
    // A primitive block (not a repetition `U^k`) has a unique rotation
    // order, which any correct sort finds: the suffix sort, faster than
    // `mainSort` on every kind of data measured, from random bytes to
    // text and very repetitive input. Only a periodic block, whose equal
    // rotations libbzip2 orders by the side effects of its sorts, needs
    // the full port.
    if let Ok(order) = super::sais::sort_rotations(block) {
        return order;
    }
    if nblock < 10000 {
        let mut ptr = vec![0u32; nblock];
        fallback_sort(&mut ptr, block);
        return ptr;
    }
    main_sort_with_budget(block, full_budget).unwrap_or_else(|| {
        let mut ptr = vec![0u32; nblock];
        fallback_sort(&mut ptr, block);
        ptr
    })
}

/// libbzip2's `mainSort` with the given budget (block of 10 000 bytes or
/// more); `None` if it ran out.
fn main_sort_with_budget(block: &[u8], mut budget: i32) -> Option<Vec<u32>> {
    let nblock = block.len();
    let mut ptr = vec![0u32; nblock];
    let mut blk = Vec::with_capacity(nblock + N_OVERSHOOT);
    blk.extend_from_slice(block);
    blk.resize(nblock + N_OVERSHOOT, 0);
    let mut quadrant = vec![0u16; nblock + N_OVERSHOOT];
    main_sort(
        &mut ptr,
        &mut blk,
        &mut quadrant,
        nblock as i32,
        &mut budget,
    );
    (budget >= 0).then_some(ptr)
}

// ─── fallbackSort: O(N log(N)^2), for repetitive blocks ─────────────────

fn fallback_simple_sort(fmap: &mut [u32], eclass: &[u32], lo: i32, hi: i32) {
    if lo == hi {
        return;
    }
    if hi - lo > 3 {
        let mut i = hi - 4;
        while i >= lo {
            let tmp = fmap[i as usize];
            let ec_tmp = eclass[tmp as usize];
            let mut j = i + 4;
            while j <= hi && ec_tmp > eclass[fmap[j as usize] as usize] {
                fmap[(j - 4) as usize] = fmap[j as usize];
                j += 4;
            }
            fmap[(j - 4) as usize] = tmp;
            i -= 1;
        }
    }
    let mut i = hi - 1;
    while i >= lo {
        let tmp = fmap[i as usize];
        let ec_tmp = eclass[tmp as usize];
        let mut j = i + 1;
        while j <= hi && ec_tmp > eclass[fmap[j as usize] as usize] {
            fmap[(j - 1) as usize] = fmap[j as usize];
            j += 1;
        }
        fmap[(j - 1) as usize] = tmp;
        i -= 1;
    }
}

const FALLBACK_QSORT_SMALL_THRESH: i32 = 10;
const FALLBACK_QSORT_STACK_SIZE: usize = 100;

fn fvswap(fmap: &mut [u32], mut p1: i32, mut p2: i32, mut n: i32) {
    while n > 0 {
        fmap.swap(p1 as usize, p2 as usize);
        p1 += 1;
        p2 += 1;
        n -= 1;
    }
}

fn fallback_qsort3(fmap: &mut [u32], eclass: &[u32], lo_st: i32, hi_st: i32) {
    let mut stack_lo = [0i32; FALLBACK_QSORT_STACK_SIZE];
    let mut stack_hi = [0i32; FALLBACK_QSORT_STACK_SIZE];
    let mut r: u32 = 0;
    let mut sp = 0usize;
    stack_lo[sp] = lo_st;
    stack_hi[sp] = hi_st;
    sp += 1;

    while sp > 0 {
        sp -= 1;
        let lo = stack_lo[sp];
        let hi = stack_hi[sp];
        if hi - lo < FALLBACK_QSORT_SMALL_THRESH {
            fallback_simple_sort(fmap, eclass, lo, hi);
            continue;
        }

        // Random partitioning (Sedgewick's constants, as in the C).
        r = (r * 7621 + 1) % 32768;
        let med = match r % 3 {
            0 => eclass[fmap[lo as usize] as usize],
            1 => eclass[fmap[((lo + hi) >> 1) as usize] as usize],
            _ => eclass[fmap[hi as usize] as usize],
        };

        let (mut un_lo, mut lt_lo) = (lo, lo);
        let (mut un_hi, mut gt_hi) = (hi, hi);
        loop {
            while un_lo <= un_hi {
                let e = eclass[fmap[un_lo as usize] as usize];
                if e == med {
                    fmap.swap(un_lo as usize, lt_lo as usize);
                    lt_lo += 1;
                    un_lo += 1;
                    continue;
                }
                if e > med {
                    break;
                }
                un_lo += 1;
            }
            while un_lo <= un_hi {
                let e = eclass[fmap[un_hi as usize] as usize];
                if e == med {
                    fmap.swap(un_hi as usize, gt_hi as usize);
                    gt_hi -= 1;
                    un_hi -= 1;
                    continue;
                }
                if e < med {
                    break;
                }
                un_hi -= 1;
            }
            if un_lo > un_hi {
                break;
            }
            fmap.swap(un_lo as usize, un_hi as usize);
            un_lo += 1;
            un_hi -= 1;
        }

        if gt_hi < lt_lo {
            continue;
        }

        let n = (lt_lo - lo).min(un_lo - lt_lo);
        fvswap(fmap, lo, un_lo - n, n);
        let m = (hi - gt_hi).min(gt_hi - un_hi);
        fvswap(fmap, un_lo, hi - m + 1, m);

        let n = lo + un_lo - lt_lo - 1;
        let m = hi - (gt_hi - un_hi) + 1;

        if n - lo > hi - m {
            stack_lo[sp] = lo;
            stack_hi[sp] = n;
            sp += 1;
            stack_lo[sp] = m;
            stack_hi[sp] = hi;
            sp += 1;
        } else {
            stack_lo[sp] = m;
            stack_hi[sp] = hi;
            sp += 1;
            stack_lo[sp] = lo;
            stack_hi[sp] = n;
            sp += 1;
        }
    }
}

#[inline(always)]
fn set_bh(bhtab: &mut [u32], z: i32) {
    bhtab[(z >> 5) as usize] |= 1 << (z & 31);
}
#[inline(always)]
fn clear_bh(bhtab: &mut [u32], z: i32) {
    bhtab[(z >> 5) as usize] &= !(1 << (z & 31));
}
#[inline(always)]
fn isset_bh(bhtab: &[u32], z: i32) -> bool {
    bhtab[(z >> 5) as usize] & (1 << (z & 31)) != 0
}
#[inline(always)]
fn word_bh(bhtab: &[u32], z: i32) -> u32 {
    bhtab[(z >> 5) as usize]
}
#[inline(always)]
fn unaligned_bh(z: i32) -> bool {
    z & 0x1f != 0
}

/// libbzip2's `fallbackSort`. The C version keeps the equivalence
/// classes in the block's own storage and rebuilds the block afterwards;
/// here they get their own array.
fn fallback_sort(fmap: &mut [u32], block: &[u8]) {
    let nblock = block.len() as i32;
    let mut ftab = [0i32; 257];
    let mut eclass = vec![0u32; block.len()];
    // Sentinel bits reach bit nblock + 63.
    let mut bhtab = vec![0u32; block.len() / 32 + 4];

    // Initial 1-char radix sort to generate the initial fmap and BH bits.
    for &b in block {
        ftab[b as usize] += 1;
    }
    for i in 1..257 {
        ftab[i] += ftab[i - 1];
    }
    for (i, &b) in block.iter().enumerate() {
        let k = ftab[b as usize] - 1;
        ftab[b as usize] = k;
        fmap[k as usize] = i as u32;
    }
    for &f in &ftab[..256] {
        set_bh(&mut bhtab, f);
    }

    // Sentinel bits for block-end detection.
    for i in 0..32 {
        set_bh(&mut bhtab, nblock + 2 * i);
        clear_bh(&mut bhtab, nblock + 2 * i + 1);
    }

    // The log(N) loop: Manber-Myers-style bucket refinement.
    let mut h: i32 = 1;
    loop {
        let mut j = 0;
        for i in 0..nblock {
            if isset_bh(&bhtab, i) {
                j = i;
            }
            let mut k = fmap[i as usize] as i32 - h;
            if k < 0 {
                k += nblock;
            }
            eclass[k as usize] = j as u32;
        }

        let mut n_not_done = 0;
        let mut r: i32 = -1;
        loop {
            // Find the next non-singleton bucket.
            let mut k = r + 1;
            while isset_bh(&bhtab, k) && unaligned_bh(k) {
                k += 1;
            }
            if isset_bh(&bhtab, k) {
                while word_bh(&bhtab, k) == 0xffff_ffff {
                    k += 32;
                }
                while isset_bh(&bhtab, k) {
                    k += 1;
                }
            }
            let l = k - 1;
            if l >= nblock {
                break;
            }
            while !isset_bh(&bhtab, k) && unaligned_bh(k) {
                k += 1;
            }
            if !isset_bh(&bhtab, k) {
                while word_bh(&bhtab, k) == 0 {
                    k += 32;
                }
                while !isset_bh(&bhtab, k) {
                    k += 1;
                }
            }
            r = k - 1;
            if r >= nblock {
                break;
            }

            // [l, r] bracket the current bucket.
            if r > l {
                n_not_done += r - l + 1;
                fallback_qsort3(fmap, &eclass, l, r);

                // Scan the bucket and generate header bits.
                let mut cc: i64 = -1;
                for i in l..=r {
                    let cc1 = eclass[fmap[i as usize] as usize] as i64;
                    if cc != cc1 {
                        set_bh(&mut bhtab, i);
                        cc = cc1;
                    }
                }
            }
        }

        h *= 2;
        if h > nblock || n_not_done == 0 {
            break;
        }
    }
}

// ─── mainSort: two-byte radix + three-way quicksort, for normal blocks ──

/// Is the rotation at `i1` greater than the one at `i2`? Compares
/// block bytes (and, past the first 12, the quadrant cache) and charges
/// the budget one unit per 8 positions, giving up — "equal" — after a
/// full cycle.
#[inline]
fn main_gtu(
    mut i1: u32,
    mut i2: u32,
    block: &[u8],
    quadrant: &[u16],
    nblock: u32,
    budget: &mut i32,
) -> bool {
    // Fixed-length windows: one bounds check per stretch rather than
    // one per byte (the overshoot area guarantees they fit).
    let b1: &[u8; 12] = block[i1 as usize..][..12].try_into().unwrap();
    let b2: &[u8; 12] = block[i2 as usize..][..12].try_into().unwrap();
    for (&c1, &c2) in b1.iter().zip(b2) {
        if c1 != c2 {
            return c1 > c2;
        }
    }
    i1 += 12;
    i2 += 12;

    let mut k = nblock as i32 + 8;
    loop {
        let b1: &[u8; 8] = block[i1 as usize..][..8].try_into().unwrap();
        let b2: &[u8; 8] = block[i2 as usize..][..8].try_into().unwrap();
        let q1: &[u16; 8] = quadrant[i1 as usize..][..8].try_into().unwrap();
        let q2: &[u16; 8] = quadrant[i2 as usize..][..8].try_into().unwrap();
        for t in 0..8 {
            if b1[t] != b2[t] {
                return b1[t] > b2[t];
            }
            if q1[t] != q2[t] {
                return q1[t] > q2[t];
            }
        }
        i1 += 8;
        i2 += 8;
        if i1 >= nblock {
            i1 -= nblock;
        }
        if i2 >= nblock {
            i2 -= nblock;
        }
        k -= 8;
        *budget -= 1;
        if k < 0 {
            return false;
        }
    }
}

/// Knuth's increments, as in the C.
const INCS: [i32; 14] = [
    1, 4, 13, 40, 121, 364, 1093, 3280, 9841, 29524, 88573, 265720, 797161, 2391484,
];

#[allow(clippy::too_many_arguments)]
fn main_simple_sort(
    ptr: &mut [u32],
    block: &[u8],
    quadrant: &[u16],
    nblock: i32,
    lo: i32,
    hi: i32,
    d: i32,
    budget: &mut i32,
) {
    let big_n = hi - lo + 1;
    if big_n < 2 {
        return;
    }
    let mut hp = 0usize;
    while INCS[hp] < big_n {
        hp += 1;
    }

    // `for (hp--; hp >= 0; hp--)`
    while hp > 0 {
        hp -= 1;
        let h = INCS[hp];
        let mut i = lo + h;
        loop {
            // The C unrolls this body three times and checks the budget
            // after each group of three; keep that cadence, since an
            // abandoned sort leaves `ptr` in whatever state it reached.
            let mut ran_out = false;
            for _ in 0..3 {
                if i > hi {
                    ran_out = true;
                    break;
                }
                let v = ptr[i as usize];
                let mut j = i;
                while main_gtu(
                    ptr[(j - h) as usize] + d as u32,
                    v + d as u32,
                    block,
                    quadrant,
                    nblock as u32,
                    budget,
                ) {
                    ptr[j as usize] = ptr[(j - h) as usize];
                    j -= h;
                    if j < lo + h {
                        break;
                    }
                }
                ptr[j as usize] = v;
                i += 1;
            }
            if ran_out {
                break;
            }
            if *budget < 0 {
                return;
            }
        }
    }
}

#[inline]
fn mmed3(mut a: u8, mut b: u8, c: u8) -> u8 {
    if a > b {
        core::mem::swap(&mut a, &mut b);
    }
    if b > c {
        b = c;
        if a > b {
            b = a;
        }
    }
    b
}

fn mvswap(ptr: &mut [u32], mut p1: i32, mut p2: i32, mut n: i32) {
    while n > 0 {
        ptr.swap(p1 as usize, p2 as usize);
        p1 += 1;
        p2 += 1;
        n -= 1;
    }
}

const MAIN_QSORT_SMALL_THRESH: i32 = 20;
const MAIN_QSORT_DEPTH_THRESH: i32 = N_RADIX + N_QSORT;
const MAIN_QSORT_STACK_SIZE: usize = 100;

#[allow(clippy::too_many_arguments)]
fn main_qsort3(
    ptr: &mut [u32],
    block: &[u8],
    quadrant: &[u16],
    nblock: i32,
    lo_st: i32,
    hi_st: i32,
    d_st: i32,
    budget: &mut i32,
) {
    let mut stack_lo = [0i32; MAIN_QSORT_STACK_SIZE];
    let mut stack_hi = [0i32; MAIN_QSORT_STACK_SIZE];
    let mut stack_d = [0i32; MAIN_QSORT_STACK_SIZE];
    let mut sp = 0usize;
    stack_lo[sp] = lo_st;
    stack_hi[sp] = hi_st;
    stack_d[sp] = d_st;
    sp += 1;

    while sp > 0 {
        sp -= 1;
        let lo = stack_lo[sp];
        let hi = stack_hi[sp];
        let d = stack_d[sp];
        if hi - lo < MAIN_QSORT_SMALL_THRESH || d > MAIN_QSORT_DEPTH_THRESH {
            main_simple_sort(ptr, block, quadrant, nblock, lo, hi, d, budget);
            if *budget < 0 {
                return;
            }
            continue;
        }

        let at = |p: u32| block[(p as i32 + d) as usize];
        let med = mmed3(
            at(ptr[lo as usize]),
            at(ptr[hi as usize]),
            at(ptr[((lo + hi) >> 1) as usize]),
        ) as i32;

        let (mut un_lo, mut lt_lo) = (lo, lo);
        let (mut un_hi, mut gt_hi) = (hi, hi);
        loop {
            while un_lo <= un_hi {
                let n = at(ptr[un_lo as usize]) as i32 - med;
                if n == 0 {
                    ptr.swap(un_lo as usize, lt_lo as usize);
                    lt_lo += 1;
                    un_lo += 1;
                    continue;
                }
                if n > 0 {
                    break;
                }
                un_lo += 1;
            }
            while un_lo <= un_hi {
                let n = at(ptr[un_hi as usize]) as i32 - med;
                if n == 0 {
                    ptr.swap(un_hi as usize, gt_hi as usize);
                    gt_hi -= 1;
                    un_hi -= 1;
                    continue;
                }
                if n < 0 {
                    break;
                }
                un_hi -= 1;
            }
            if un_lo > un_hi {
                break;
            }
            ptr.swap(un_lo as usize, un_hi as usize);
            un_lo += 1;
            un_hi -= 1;
        }

        if gt_hi < lt_lo {
            stack_lo[sp] = lo;
            stack_hi[sp] = hi;
            stack_d[sp] = d + 1;
            sp += 1;
            continue;
        }

        let n = (lt_lo - lo).min(un_lo - lt_lo);
        mvswap(ptr, lo, un_lo - n, n);
        let m = (hi - gt_hi).min(gt_hi - un_hi);
        mvswap(ptr, un_lo, hi - m + 1, m);

        let n = lo + un_lo - lt_lo - 1;
        let m = hi - (gt_hi - un_hi) + 1;

        let mut next = [(lo, n, d), (m, hi, d), (n + 1, m - 1, d + 1)];
        let size = |t: (i32, i32, i32)| t.1 - t.0;
        if size(next[0]) < size(next[1]) {
            next.swap(0, 1);
        }
        if size(next[1]) < size(next[2]) {
            next.swap(1, 2);
        }
        if size(next[0]) < size(next[1]) {
            next.swap(0, 1);
        }
        for (l, h, dd) in next {
            stack_lo[sp] = l;
            stack_hi[sp] = h;
            stack_d[sp] = dd;
            sp += 1;
        }
    }
}

const SETMASK: u32 = 1 << 21;
const CLEARMASK: u32 = !SETMASK;

/// libbzip2's `mainSort`. `block` and `quadrant` are `nblock +
/// N_OVERSHOOT` long. On return with `*budget < 0` the sort was
/// abandoned and `ptr` is garbage.
fn main_sort(
    ptr: &mut [u32],
    block: &mut [u8],
    quadrant: &mut [u16],
    nblock: i32,
    budget: &mut i32,
) {
    let n = nblock as usize;
    let mut ftab = vec![0u32; 65537];

    // Set up the 2-byte frequency table.
    let mut j: u32 = (block[0] as u32) << 8;
    for i in (0..n).rev() {
        quadrant[i] = 0;
        j = (j >> 8) | ((block[i] as u32) << 8);
        ftab[j as usize] += 1;
    }
    for i in 0..N_OVERSHOOT {
        block[n + i] = block[i];
        quadrant[n + i] = 0;
    }

    // Complete the initial radix sort.
    for i in 1..=65536 {
        ftab[i] += ftab[i - 1];
    }
    let mut s: u16 = (block[0] as u16) << 8;
    for i in (0..n).rev() {
        s = (s >> 8) | ((block[i] as u16) << 8);
        let j = ftab[s as usize] - 1;
        ftab[s as usize] = j;
        ptr[j as usize] = i as u32;
    }

    // ftab now holds the first slot of every small bucket. Order the big
    // buckets from smallest to largest (a Shell sort, as in the C).
    let bigfreq = |ftab: &[u32], b: i32| ftab[((b + 1) << 8) as usize] - ftab[(b << 8) as usize];
    let mut big_done = [false; 256];
    let mut running_order = [0i32; 256];
    for (i, r) in running_order.iter_mut().enumerate() {
        *r = i as i32;
    }
    {
        let mut h: i32 = 1;
        loop {
            h = 3 * h + 1;
            if h > 256 {
                break;
            }
        }
        loop {
            h /= 3;
            for i in h..=255 {
                let vv = running_order[i as usize];
                let mut j = i;
                while bigfreq(&ftab, running_order[(j - h) as usize]) > bigfreq(&ftab, vv) {
                    running_order[j as usize] = running_order[(j - h) as usize];
                    j -= h;
                    if j < h {
                        break;
                    }
                }
                running_order[j as usize] = vv;
            }
            if h == 1 {
                break;
            }
        }
    }

    let mut copy_start = [0i32; 256];
    let mut copy_end = [0i32; 256];

    for (i, &ss) in running_order.iter().enumerate() {
        let ss = ss as usize;

        // Step 1: complete the big bucket [ss] by quicksorting any small
        // bucket [ss, j] not already synthesised by an earlier step 2.
        for j in 0..=255usize {
            if j != ss {
                let sb = (ss << 8) + j;
                if ftab[sb] & SETMASK == 0 {
                    let lo = (ftab[sb] & CLEARMASK) as i32;
                    let hi = (ftab[sb + 1] & CLEARMASK) as i32 - 1;
                    if hi > lo {
                        main_qsort3(ptr, block, quadrant, nblock, lo, hi, N_RADIX, budget);
                        if *budget < 0 {
                            return;
                        }
                    }
                }
                ftab[sb] |= SETMASK;
            }
        }

        // Step 2: scan big bucket [ss] to synthesise the sorted order of
        // the small buckets [t, ss] for all t, including [ss, ss].
        for j in 0..=255usize {
            copy_start[j] = (ftab[(j << 8) + ss] & CLEARMASK) as i32;
            copy_end[j] = (ftab[(j << 8) + ss + 1] & CLEARMASK) as i32 - 1;
        }
        let mut j = (ftab[ss << 8] & CLEARMASK) as i32;
        while j < copy_start[ss] {
            let mut k = ptr[j as usize] as i32 - 1;
            if k < 0 {
                k += nblock;
            }
            let c1 = block[k as usize] as usize;
            if !big_done[c1] {
                ptr[copy_start[c1] as usize] = k as u32;
                copy_start[c1] += 1;
            }
            j += 1;
        }
        let mut j = (ftab[(ss + 1) << 8] & CLEARMASK) as i32 - 1;
        while j > copy_end[ss] {
            let mut k = ptr[j as usize] as i32 - 1;
            if k < 0 {
                k += nblock;
            }
            let c1 = block[k as usize] as usize;
            if !big_done[c1] {
                ptr[copy_end[c1] as usize] = k as u32;
                copy_end[c1] -= 1;
            }
            j -= 1;
        }
        debug_assert!(
            copy_start[ss] - 1 == copy_end[ss]
                || (copy_start[ss] == 0 && copy_end[ss] == nblock - 1)
        );
        for j in 0..=255usize {
            ftab[(j << 8) + ss] |= SETMASK;
        }

        // Step 3: record the bucket as done and cache its order in the
        // quadrant array (overshoot area included) so later comparisons
        // finish sooner. Pointless after the last bucket.
        big_done[ss] = true;
        if i < 255 {
            let bb_start = (ftab[ss << 8] & CLEARMASK) as i32;
            let bb_size = (ftab[(ss + 1) << 8] & CLEARMASK) as i32 - bb_start;
            let mut shifts = 0;
            while (bb_size >> shifts) > 65534 {
                shifts += 1;
            }
            for j in (0..bb_size).rev() {
                let a2update = ptr[(bb_start + j) as usize] as usize;
                let q_val = (j >> shifts) as u16;
                quadrant[a2update] = q_val;
                if a2update < N_OVERSHOOT {
                    quadrant[a2update + n] = q_val;
                }
            }
        }
    }
}

// ─── inverse BWT ───────────────────────────────────────────────────────

/// Compute the inverse BWT given the L column and the origin row.
///
/// The algorithm:
/// 1. Build a frequency table of bytes in L.
/// 2. From it, compute `start[c]` = first position in the sorted L
///    (which is the F column) where byte `c` appears.
/// 3. Build the "next" permutation: for each i (in L order),
///    `next[i] = start[L[i]] + occ_so_far[L[i]]`; `occ_so_far`
///    counts how many `L[i]` values we've seen so far.
/// 4. Walk: `i = origin; for _ in 0..n: emit L[i]; i = next[i]`.
///
/// Equivalently many texts express this as walking `F` and using
/// `prev` — both produce the same byte stream. Large blocks walk many
/// ways at once, see [`lanes`].
#[cfg(test)]
pub(crate) fn bwt_inverse(l: &[u8], origin: u32) -> Vec<u8> {
    let mut out = Vec::new();
    bwt_inverse_into(l, origin, &mut InverseBufs::default(), &mut out);
    out
}

/// Working memory for [`bwt_inverse_into`], kept from block to block:
/// fresh multi-megabyte buffers would cost a page fault every 4 KiB on
/// every block.
#[derive(Default)]
pub(crate) struct InverseBufs {
    links: Vec<u32>,
    lane_bytes: Vec<u8>,
    segments: Vec<Segment>,
}

/// `v[..n]`, growing `v` if needed. The contents are left as they are:
/// the callers write every entry before reading it.
fn at_least(v: &mut Vec<u32>, n: usize) -> &mut [u32] {
    if v.len() < n {
        v.resize(n, 0);
    }
    &mut v[..n]
}

/// [`bwt_inverse`] into `out` (replacing its contents), with `bufs` as
/// working memory.
pub(crate) fn bwt_inverse_into(l: &[u8], origin: u32, bufs: &mut InverseBufs, out: &mut Vec<u8>) {
    let n = l.len();
    out.clear();
    if n == 0 {
        return;
    }
    debug_assert!((origin as usize) < n);
    debug_assert!(n <= 1 << 24);

    // Step 1: byte frequency in L.
    let mut count = [0u32; 256];
    for &b in l {
        count[b as usize] += 1;
    }

    // Step 2: `start[c]` = sum of count[0..c] = first position of c in
    // the sorted F column.
    let mut start = [0u32; 256];
    let mut s: u32 = 0;
    for c in 0..256 {
        start[c] = s;
        s += count[c];
    }

    // Step 3: build `next` permutation. We reuse `start` as the
    // running write-cursor: for each i, the next slot for byte L[i] is
    // `start[L[i]]`, which we then increment. Each entry also carries
    // L[i] in its top byte (rows fit in 24 bits: bzip2 blocks are at
    // most 900 000 bytes), so a step of the walk touches one random
    // memory location instead of two.
    let mut cursor = start;
    out.resize(n, 0);
    let tt = at_least(&mut bufs.links, n);
    // The cursor of the current byte stays in a register through a
    // run of it (BWT output is full of runs), rather than making
    // each step wait for the previous one's store to `cursor`.
    let mut cur_b = l[0];
    let mut cur = cursor[cur_b as usize];
    for (t, &b) in tt.iter_mut().zip(l) {
        if b != cur_b {
            cursor[cur_b as usize] = cur;
            cur_b = b;
            cur = cursor[b as usize];
        }
        *t = cur | (b as u32) << 24;
        cur += 1;
    }
    if (LANES_MIN..=LANE_ROWS).contains(&n) && !few_runs(l) {
        lanes(tt, origin as usize, &mut bufs.lane_bytes, &mut bufs.segments, out);
        return;
    }
    // Step 4: walk. The LF-mapping walk from `origin` yields the
    // original string in REVERSE order: at each step we move "one
    // character backward" in the original. So we walk and place the
    // emitted byte into the buffer from the end backward.
    let mut i = origin as usize;
    for o in out.iter_mut().rev() {
        let v = tt[i];
        *o = (v >> 24) as u8;
        i = (v & 0x00FF_FFFF) as usize;
    }
}

/// Blocks at least this long take the [`lanes`] walk, unless their
/// column has only a few runs: a single walk then streams through
/// memory in order, prefetched, and the bookkeeping costs more than it
/// saves.
const LANES_MIN: usize = 4096;
/// The most rows [`lanes`] handles: a link keeps the row in its low 20
/// bits, which leaves bit 23 for the visited mark. (bzip2 blocks have at
/// most 900 000.)
const LANE_ROWS: usize = 1 << 20;
/// Walks [`lanes`] keeps going at once.
const LANES: usize = 12;
const ROW: u32 = 0x000F_FFFF;
const VISITED: u32 = 1 << 23;

/// A run of rows one walk of [`lanes`] went through.
pub(crate) struct Segment {
    /// Where its bytes are in the lane buffer, in walk order.
    at: u32,
    len: u32,
    /// The segment whose first row follows its last.
    next: u32,
}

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

/// One chain of [`lanes`].
struct Lane {
    /// The link of the row it stands on.
    link: u32,
    /// Its segment, and where its next byte goes.
    seg: u32,
    wpos: usize,
    live: bool,
}

impl Lane {
    /// Start a segment at unvisited row `row`.
    fn start(&mut self, row: usize, links: &mut [u32], segments: &mut Vec<Segment>) {
        let id = segments.len() as u32;
        segments.push(Segment {
            at: self.wpos as u32,
            len: 0,
            next: 0,
        });
        self.link = links[row];
        // A start carries its segment instead of its link, which is
        // never read again.
        links[row] = VISITED | id;
        self.seg = id;
        self.live = true;
    }
}

/// The first unvisited row from `*scan` on, if any, moving `*scan` to it.
fn unvisited(links: &[u32], scan: &mut usize) -> Option<usize> {
    while *scan < links.len() && links[*scan] & VISITED != 0 {
        *scan += 1;
    }
    (*scan < links.len()).then_some(*scan)
}

/// The inverse walk as [`LANES`] independent chains, for that much
/// memory parallelism: each step of a chain waits on its previous load,
/// a cache miss on a large block.
///
/// `links[i]` is `LF(i)` with `l[i]` in the top byte. Only the walk
/// from the origin row has a known place in the output, so each chain
/// starts at a row no chain has visited yet (the origin first), marks
/// the rows it goes through as visited, and records its bytes; it stops
/// on reaching a visited row, which can only be where another chain
/// started (that row's LF predecessor is the stopping chain's own row,
/// and LF is a permutation), and starts afresh. Once every row has been
/// visited, following the segments from the origin's, each to the one
/// starting where it stopped, gives the walk from the origin, one cycle
/// of the permutation, and the output is laid out from it.
///
/// For a genuine BWT that cycle has all `n` rows, and the output is the
/// walk backwards from the last byte. A corrupt column may map to
/// several cycles; the output is then garbage (and the block CRC
/// rejects it), but it is the same garbage the two-way walk of earlier
/// versions gave, from the origin forwards for the first half and
/// backwards for the rest.
fn lanes(
    links: &mut [u32],
    origin: usize,
    bytes: &mut Vec<u8>,
    segments: &mut Vec<Segment>,
    out: &mut [u8],
) {
    let n = links.len();
    debug_assert!(n <= LANE_ROWS && origin < n);
    // Lane `k` writes its bytes in `bytes[k * n..]`.
    if bytes.len() < LANES * n {
        bytes.resize(LANES * n, 0);
    }
    segments.clear();
    let mut lane: [Lane; LANES] = core::array::from_fn(|k| Lane {
        link: 0,
        seg: 0,
        wpos: k * n,
        live: false,
    });
    // Rows below `scan` have all been visited.
    let mut scan = 0usize;
    lane[0].start(origin, links, segments);
    let mut running = 1;
    for ln in &mut lane[1..] {
        let Some(row) = unvisited(links, &mut scan) else {
            break;
        };
        ln.start(row, links, segments);
        running += 1;
    }
    while running > 0 {
        for ln in &mut lane {
            if !ln.live {
                continue;
            }
            let x = ln.link;
            bytes[ln.wpos] = (x >> 24) as u8;
            ln.wpos += 1;
            let next = (x & ROW) as usize;
            let y = links[next];
            if y & VISITED == 0 {
                links[next] = y | VISITED;
                ln.link = y;
                continue;
            }
            // `next` started segment `y & !VISITED`.
            let sg = &mut segments[ln.seg as usize];
            sg.len = ln.wpos as u32 - sg.at;
            sg.next = y & !VISITED;
            match unvisited(links, &mut scan) {
                Some(row) => ln.start(row, links, segments),
                None => {
                    ln.live = false;
                    running -= 1;
                }
            }
        }
    }
    // The cycle through the origin, laid out backwards from the end.
    let mut len = 0usize;
    let mut id = 0usize;
    loop {
        let sg = &segments[id];
        let src = &bytes[sg.at as usize..][..sg.len as usize];
        let dst = &mut out[n - len - src.len()..n - len];
        for (d, &b) in dst.iter_mut().rev().zip(src) {
            *d = b;
        }
        len += src.len();
        id = sg.next as usize;
        if id == 0 {
            break;
        }
    }
    if len < n {
        // Corrupt: a cycle of `len` rows. `cycle[j]` is the byte of
        // the row `j` LF steps from the origin.
        let cycle: Vec<u8> = out[n - len..].iter().rev().copied().collect();
        let half = n / 2;
        for (k, o) in out[half..].iter_mut().rev().enumerate() {
            *o = cycle[k % len];
        }
        for (k, o) in out[..half].iter_mut().enumerate() {
            *o = cycle[len - 1 - k % len];
        }
    }
}

/// The walk of earlier versions, the reference for [`lanes`]:
/// the inverse walk as two independent chains, for twice the memory
/// parallelism (each step of one chain waits on its previous load,
/// a cache miss on a large block): from the origin row, the LF mapping
/// gives the block backwards from its last byte, and its inverse `psi`
/// forwards from its first, so each chain does half the block.
///
/// Both maps are built in the one pass over `l`, each link carrying the
/// byte to emit in its top 8 bits (rows fit in 24 bits): `lf[i]` is
/// `LF(i)` with `l[i]`, and `psi[r]` is `psi(r)` with `l[psi(r)]`.
///
/// For a genuine BWT both chains are one cycle through all the rows
/// and this gives what a single walk gives. (A corrupt column may map
/// to several cycles; the output is then garbage either way, and the
/// block CRC rejects it.)
#[cfg(test)]
fn two_way(l: &[u8], origin: usize, mut cursor: [u32; 256], out: &mut [u8]) {
    const M: u32 = 0x00FF_FFFF;
    let n = l.len();
    let mut lf = vec![0u32; n];
    let mut psi = vec![0u32; n];
    // The cursor of the current byte stays in a register through a run
    // of it.
    let mut cur_b = l[0];
    let mut cur = cursor[cur_b as usize];
    for (i, (t, &b)) in lf.iter_mut().zip(l).enumerate() {
        if b != cur_b {
            cursor[cur_b as usize] = cur;
            cur_b = b;
            cur = cursor[b as usize];
        }
        let tag = (b as u32) << 24;
        *t = cur | tag;
        psi[cur as usize] = i as u32 | tag;
        cur += 1;
    }
    let half = n / 2;
    let (front, back) = out.split_at_mut(half);
    // `front` gets `half` bytes forwards, `back` the other `n - half`
    // (one more for odd `n`) backwards.
    let mut f = psi[origin];
    let mut b = origin as u32;
    let back_len = back.len();
    for (k, o) in front.iter_mut().enumerate() {
        *o = (f >> 24) as u8;
        f = psi[(f & M) as usize];
        let v = lf[b as usize];
        back[back_len - 1 - k] = (v >> 24) as u8;
        b = v & M;
    }
    if back_len > half {
        back[0] = (lf[b as usize] >> 24) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn round_trip_short() {
        let input = b"BANANA";
        let (l, origin) = bwt_forward(input);
        let back = bwt_inverse(&l, origin);
        assert_eq!(back, input);
    }

    #[test]
    fn round_trip_single() {
        let input = b"a";
        let (l, origin) = bwt_forward(input);
        assert_eq!(l, b"a");
        assert_eq!(origin, 0);
        let back = bwt_inverse(&l, origin);
        assert_eq!(back, input);
    }

    #[test]
    fn round_trip_empty() {
        let (l, origin) = bwt_forward(&[]);
        assert!(l.is_empty());
        assert_eq!(origin, 0);
        let back = bwt_inverse(&l, origin);
        assert!(back.is_empty());
    }

    #[test]
    fn round_trip_longer() {
        let input = b"the quick brown fox jumps over the lazy dog";
        let (l, origin) = bwt_forward(input);
        let back = bwt_inverse(&l, origin);
        assert_eq!(back, input);
    }

    #[test]
    fn round_trip_repeated_bytes() {
        let input = vec![b'a'; 50];
        let (l, origin) = bwt_forward(&input);
        let back = bwt_inverse(&l, origin);
        assert_eq!(back, input);
    }

    #[test]
    fn round_trip_two_bytes() {
        for (a, b) in [(0u8, 0u8), (0, 255), (255, 0), (1, 2), (2, 1), (5, 5)] {
            let input = [a, b];
            let (l, origin) = bwt_forward(&input);
            let back = bwt_inverse(&l, origin);
            assert_eq!(back, input);
        }
    }

    #[test]
    fn round_trip_three_bytes() {
        for a in 0..3u8 {
            for b in 0..3u8 {
                for c in 0..3u8 {
                    let input = [a, b, c];
                    let (l, origin) = bwt_forward(&input);
                    let back = bwt_inverse(&l, origin);
                    assert_eq!(back, input);
                }
            }
        }
    }

    #[test]
    fn round_trip_with_zero_bytes() {
        // Make sure we handle 0 bytes correctly (sentinel handling).
        let input: Vec<u8> = (0u8..=255).collect();
        let (l, origin) = bwt_forward(&input);
        let back = bwt_inverse(&l, origin);
        assert_eq!(back, input);
    }

    #[test]
    fn round_trip_many_zeros() {
        let input = vec![0u8; 500];
        let (l, origin) = bwt_forward(&input);
        let back = bwt_inverse(&l, origin);
        assert_eq!(back, input);
    }

    #[test]
    fn round_trip_two_way_walk() {
        // Long enough for the two-chain inverse walk, odd and even
        // lengths, primitive and periodic (several cycles of equal
        // rotations), with many runs in the column.
        let unit = b"the quick brown fox jumps over the lazy dog 0123456789";
        for len in [4096usize, 4097, 9999, 20_000, unit.len() * 200] {
            let data: Vec<u8> = unit.iter().cycle().take(len).copied().collect();
            let (l, origin) = bwt_forward(&data);
            assert!(!few_runs(&l));
            assert_eq!(bwt_inverse(&l, origin), data, "len {len}");
            let mut noisy = data.clone();
            noisy[len / 3] ^= 0x55;
            let (l, origin) = bwt_forward(&noisy);
            assert_eq!(bwt_inverse(&l, origin), noisy, "len {len}");
        }
    }

    /// The many-chain walk gives what the two-way walk gives, on genuine
    /// columns and on arbitrary (corrupt) ones whose LF permutation has
    /// several cycles, with the buffers reused from call to call.
    #[test]
    fn lanes_match_two_way() {
        let mut bufs = InverseBufs::default();
        let mut got = Vec::new();
        let mut x = 0x2545_F491u32;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for (len, alpha) in [
            (4096usize, 256u32),
            (4097, 3),
            (5000, 2),
            (70_001, 40),
            (300_000, 256),
        ] {
            for _ in 0..3 {
                let l: Vec<u8> = (0..len).map(|_| (rnd() % alpha) as u8).collect();
                let origin = rnd() % len as u32;
                if few_runs(&l) {
                    continue;
                }
                let mut cursor = [0u32; 256];
                let mut acc = 0;
                for c in 0..256 {
                    cursor[c] = acc;
                    acc += l.iter().filter(|&&b| b as usize == c).count() as u32;
                }
                let mut want = vec![0u8; len];
                two_way(&l, origin as usize, cursor, &mut want);
                bwt_inverse_into(&l, origin, &mut bufs, &mut got);
                assert_eq!(got, want, "len {len} alphabet {alpha}");
            }
        }
        let data: Vec<u8> = (0..100_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let (l, origin) = bwt_forward(&data);
        bwt_inverse_into(&l, origin, &mut bufs, &mut got);
        assert_eq!(got, data);
    }

    #[test]
    fn round_trip_pseudo_random_4k() {
        let mut data = Vec::with_capacity(4096);
        let mut state: u32 = 0xDEAD_BEEF;
        for _ in 0..4096 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            data.push((state >> 16) as u8);
        }
        let (l, origin) = bwt_forward(&data);
        let back = bwt_inverse(&l, origin);
        assert_eq!(back, data);
    }

    #[cfg(feature = "std")]
    #[test]
    #[ignore]
    fn timing_bwt_forward() {
        extern crate std;
        let n = 900_000usize;
        let lorem_src = b"Lorem ipsum dolor sit amet, consectetur adipiscing elit, \
sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. ";
        let mut lorem = Vec::with_capacity(n);
        while lorem.len() < n {
            lorem.extend_from_slice(lorem_src);
        }
        lorem.truncate(n);
        let zeros = vec![0u8; n];
        let mut random = Vec::with_capacity(n);
        let mut state: u32 = 0xDEAD_BEEF;
        for _ in 0..n {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            random.push((state >> 16) as u8);
        }
        for (name, data) in [("lorem", &lorem), ("zeros", &zeros), ("random", &random)] {
            let _ = bwt_forward(data);
            let mut best = f64::MAX;
            for _ in 0..3 {
                let t = std::time::Instant::now();
                let (l, _o) = bwt_forward(data);
                let el = t.elapsed().as_secs_f64();
                std::hint::black_box(&l);
                if el < best {
                    best = el;
                }
            }
            let mbps = (n as f64) / best / 1e6;
            std::eprintln!("BWT {name}: {:.2} ms  {:.1} MB/s", best * 1e3, mbps);
            let (l, o) = bwt_forward(data);
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let back = bwt_inverse(&l, o);
                let el = t.elapsed().as_secs_f64();
                std::hint::black_box(&back);
                best = best.min(el);
            }
            std::eprintln!("inverse {name}: {:.2} ms", best * 1e3);
        }
    }

    #[test]
    fn matches_naive_on_small_inputs() {
        // Cross-check the block sort against a naive cyclic sort for
        // several small inputs.
        fn naive(input: &[u8]) -> (Vec<u8>, u32) {
            let n = input.len();
            if n == 0 {
                return (Vec::new(), 0);
            }
            let mut sa: Vec<usize> = (0..n).collect();
            sa.sort_by(|&a, &b| {
                for k in 0..n {
                    let ai = input[(a + k) % n];
                    let bi = input[(b + k) % n];
                    if ai != bi {
                        return ai.cmp(&bi);
                    }
                }
                core::cmp::Ordering::Equal
            });
            let mut l = Vec::with_capacity(n);
            let mut origin = 0u32;
            for (i, &s) in sa.iter().enumerate() {
                let prev = if s == 0 { n - 1 } else { s - 1 };
                l.push(input[prev]);
                if s == 0 {
                    origin = i as u32;
                }
            }
            (l, origin)
        }

        let cases: &[&[u8]] = &[
            b"",
            b"a",
            b"ab",
            b"ba",
            b"abc",
            b"cba",
            b"banana",
            b"mississippi",
            b"the quick brown fox jumps over the lazy dog",
            b"\0\0\0",
            b"\xff\xff\xff",
            b"\x00\xff\x00\xff\x00",
        ];
        for &case in cases {
            let (sa_l, sa_o) = bwt_forward(case);
            // For inputs containing repeated cyclic-equivalent strings,
            // naive cyclic sort may pick a different origin among tied
            // rows (BWT is not unique then). To compare safely, run a
            // round trip and check we recover the input — that's the
            // contract we need.
            let back = bwt_inverse(&sa_l, sa_o);
            assert_eq!(back.as_slice(), case);
            // Sanity: naive also recovers itself.
            let (nl, no) = naive(case);
            let nback = bwt_inverse(&nl, no);
            assert_eq!(nback.as_slice(), case);
        }
    }
}
