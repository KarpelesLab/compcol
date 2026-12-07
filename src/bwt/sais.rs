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
#[allow(dead_code)] // the bwt codec uses `sort_rotations_in` directly
pub(crate) fn sort_rotations(block: &[u8]) -> Result<Vec<u32>, usize> {
    let mut ws = Workspace::default();
    let m = sort_rotations_in(block, &mut ws)?;
    let mut sa = core::mem::take(&mut ws.sa);
    sa.truncate(block.len());
    // Rotation `r` of `W` is rotation `(m + r) mod n` of the block.
    let m = m as u32;
    let n32 = block.len() as u32;
    for v in sa.iter_mut() {
        let x = *v + m;
        *v = if x >= n32 { x - n32 } else { x };
    }
    Ok(sa)
}

/// Working memory of [`sort_rotations_in`], kept from block to block
/// so that each block does not allocate (and zero, and fault in) it all
/// again.
#[derive(Debug, Default)]
pub(crate) struct Workspace {
    /// The block from its least rotation `m`, plus its first 8 bytes
    /// again.
    w: Vec<u8>,
    /// The suffix order of `w[..n]`.
    sa: Vec<u32>,
    scratch: Scratch,
}

impl Workspace {
    /// After [`sort_rotations_in`] returned `Ok(m)` for a block of `n`
    /// bytes: the block rotated left by `m` (`n` bytes), and the start
    /// offsets of its rotations in ascending order, as offsets into that
    /// rotated block.
    #[allow(dead_code)] // the bzip2 encoder only takes the order
    pub(crate) fn rotated(&self, n: usize) -> (&[u8], &[u32]) {
        (&self.w[..n], &self.sa[..n])
    }
}

/// Like [`sort_rotations`], with `ws` as working memory. On `Ok(m)`,
/// `m` is the start of the least rotation, and the order of the block's
/// rotations is in `ws` relative to it (see [`Workspace::rotated`]):
/// rotation `r` of the rotated block is rotation `(m + r) mod n` of
/// `block`.
pub(crate) fn sort_rotations_in(block: &[u8], ws: &mut Workspace) -> Result<usize, usize> {
    let n = block.len();
    // `sais` keeps a flag in the top bit of each entry.
    assert!(n >= 1 && n <= i32::MAX as usize);
    let (m, equal) = least_rotation(block);
    if equal {
        // Two distinct rotations are equal: the block is periodic.
        let p = smallest_period(block);
        if p < n {
            return Err(p);
        }
    }
    cyclic_from(block, m, &mut ws.w);
    // Every entry is written before it is read.
    if ws.sa.len() < n {
        ws.sa.resize(n, 0);
    }
    let sa = &mut ws.sa[..n];
    sais_in(
        &ws.w[..n],
        sa,
        256,
        (n >= DIRECT_MIN).then_some((&ws.w[..], DEEP_PCT)),
        &mut ws.scratch,
    );
    if sa[0] != 0 {
        return Err(n - sa[0] as usize);
    }
    Ok(m)
}

/// The rotation of `block` starting at `m`, followed by its first 8
/// bytes (cyclically, for a block shorter than that), into `w`.
fn cyclic_from(block: &[u8], m: usize, w: &mut Vec<u8>) {
    let n = block.len();
    w.clear();
    w.reserve(n + 8);
    w.extend_from_slice(&block[m..]);
    w.extend_from_slice(&block[..m]);
    for i in 0..8 {
        w.push(w[i % n]);
    }
}

/// Start of a lexicographically least rotation of `s` (any of them, if
/// several are equal). Linear: the classic two-candidate scan, where a
/// mismatch after `k` equal bytes rules out the `k + 1` starts of the
/// losing candidate in one step. A start whose byte is not the smallest
/// in the block is ruled out too, so a candidate moves on to the next
/// occurrence of that byte, found eight bytes at a time.
///
/// Also tells whether two distinct rotations were found equal, which
/// happens (not always) when the block is periodic.
fn least_rotation(s: &[u8]) -> (usize, bool) {
    let n = s.len();
    let lo = s.iter().fold(u8::MAX, |a, &b| a.min(b));
    let next = |p: usize| next_byte(s, lo, p);
    let mut i = next(0);
    let mut j = next(i + 1);
    let mut k = 0usize;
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
        if gt {
            i = next(i + step);
        } else {
            j = next(j + step);
        }
        if i == j {
            j = next(j + 1);
        }
        k = 0;
    }
    (i.min(j), k >= n)
}

/// The smallest `p` such that `s` is `s[..p]` repeated (`s.len()` if
/// none), from the prefix function.
fn smallest_period(s: &[u8]) -> usize {
    let n = s.len();
    let mut pi = vec![0u32; n];
    for i in 1..n {
        let mut k = pi[i - 1] as usize;
        while k > 0 && s[i] != s[k] {
            k = pi[k - 1] as usize;
        }
        if s[i] == s[k] {
            k += 1;
        }
        pi[i] = k as u32;
    }
    let p = n - pi[n - 1] as usize;
    if n.is_multiple_of(p) { p } else { n }
}

/// The first position `>= p` holding `b`, or `s.len()` if none.
#[inline(always)]
fn next_byte(s: &[u8], b: u8, mut p: usize) -> usize {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let pat = LO * u64::from(b);
    while p + 8 <= s.len() {
        let mut w = [0u8; 8];
        w.copy_from_slice(&s[p..p + 8]);
        let x = u64::from_le_bytes(w) ^ pat;
        // Zero bytes of `x` are matches; the lowest flagged one is exact
        // (borrows only run upwards from a real zero byte).
        let z = x.wrapping_sub(LO) & !x & HI;
        if z != 0 {
            return p + (z.trailing_zeros() / 8) as usize;
        }
        p += 8;
    }
    while p < s.len() && s[p] != b {
        p += 1;
    }
    p.min(s.len())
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

/// 64 flag bytes (each 0 or 1) as the bits of a word, byte `k` to bit
/// `k`. The multiply gathers a group's eight flags into its top byte:
/// flag `i` (bit `8 i`) times the constant's bit `7 (7 - i)` lands on
/// bit `56 + i`, and no other product reaches the top byte or carries.
#[inline(always)]
fn pack_flags(f: &[u8; 64]) -> u64 {
    let mut r = 0u64;
    for (i, c) in f.as_chunks::<8>().0.iter().enumerate() {
        r |= (u64::from_le_bytes(*c).wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * i);
    }
    r
}

/// S/L suffix types, one bit per position (set = S-type).
struct Types(Vec<u64>);

impl Types {
    /// Types of the suffixes of `t` (`n >= 1`). The last suffix is
    /// L-type (the sentinel follows). Built a word at a time, from the
    /// end.
    ///
    /// Suffix `k` is S-type if `t[k] < t[k + 1]`, L-type if `t[k] >
    /// t[k + 1]`, and of the type of suffix `k + 1` if they are equal:
    /// a carry chain running down the positions, which "less" sets,
    /// "equal" passes on and "greater" stops. With the word's bits
    /// reversed it runs upwards, as an addition's carries do, so one
    /// add resolves a whole word instead of a dependent step per byte.
    fn new<T: Sym>(t: &[T], mut bits: Vec<u64>) -> Self {
        let n = t.len();
        bits.clear();
        bits.resize(n.div_ceil(64), 0);
        // Type of the first suffix of the word above (the last suffix,
        // and anything past it, is L-type).
        let mut carry = 0u64;
        for (w, word) in bits.iter_mut().enumerate().rev() {
            let lo = w << 6;
            let (mut lt, mut eq) = (0u64, 0u64);
            if lo + 64 < n {
                // One flag byte per position (a loop the compiler can
                // vectorise), then packed eight at a time.
                let s = &t[lo..lo + 65];
                let (mut ltb, mut eqb) = ([0u8; 64], [0u8; 64]);
                for k in 0..64 {
                    let (x, y) = (s[k].ix(), s[k + 1].ix());
                    ltb[k] = u8::from(x < y);
                    eqb[k] = u8::from(x == y);
                }
                lt = pack_flags(&ltb);
                eq = pack_flags(&eqb);
            } else {
                for k in lo..n - 1 {
                    let (x, y) = (t[k].ix(), t[k + 1].ix());
                    lt |= u64::from(x < y) << (k - lo);
                    eq |= u64::from(x == y) << (k - lo);
                }
            }
            // Reversed, bit `j` is position `lo + 63 - j`: an add of
            // `lt | eq` and `lt` generates a carry out of each "less"
            // bit, passes one through each "equal" bit and absorbs it
            // at each "greater" bit.
            let (g, p) = (lt.reverse_bits(), eq.reverse_bits());
            let a = g | p;
            let (sum, c1) = a.overflowing_add(g);
            let (sum, c2) = sum.overflowing_add(carry);
            // Carries into each bit; the type is the carry out of it.
            let into = sum ^ a ^ g;
            let s = (into >> 1) | (u64::from(c1 | c2) << 63);
            *word = s.reverse_bits();
            carry = *word & 1;
        }
        Types(bits)
    }
    /// The LMS positions in bits `64 w ..`.
    #[inline(always)]
    fn lms_word(&self, w: usize) -> u64 {
        let cur = self.0[w];
        let carry = if w == 0 { 1 } else { self.0[w - 1] >> 63 };
        cur & !(cur << 1 | carry)
    }
    /// The LMS positions, ascending.
    fn lms_positions(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.0.len()).flat_map(move |w| {
            let mut m = self.lms_word(w);
            core::iter::from_fn(move || {
                (m != 0).then(|| {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    w << 6 | b
                })
            })
        })
    }
    /// How many LMS positions.
    fn lms_count(&self) -> usize {
        (0..self.0.len())
            .map(|w| self.lms_word(w).count_ones() as usize)
            .sum()
    }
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
#[cfg(test)]
fn sais<T: Sym>(t: &[T], sa: &mut [u32], k: usize, direct: Option<(&[u8], usize)>) {
    sais_in(t, sa, k, direct, &mut Scratch::default());
}

/// Working memory of [`sais_in`], kept from call to call. The
/// recursion, on a text half as long at most, uses what the top level
/// is not holding at the time.
#[derive(Debug, Default)]
struct Scratch {
    types: Vec<u64>,
    counts: Vec<u32>,
    bkt: Vec<u32>,
    /// Radix buckets of the direct LMS sort.
    radix: Vec<u32>,
    stack: Vec<(u32, u32, u32)>,
    keys: Vec<(u64, u32)>,
    deep: Vec<(u32, u32, u32)>,
    next: Vec<(u32, u32, u32)>,
    depth: Vec<u32>,
}

/// [`sais`] with `sc` as working memory.
fn sais_in<T: Sym>(
    t: &[T],
    sa: &mut [u32],
    k: usize,
    direct: Option<(&[u8], usize)>,
    sc: &mut Scratch,
) {
    let n = t.len();
    debug_assert_eq!(sa.len(), n);
    if n == 0 {
        return;
    }
    if n == 1 {
        sa[0] = 0;
        return;
    }

    let ty = Types::new(t, core::mem::take(&mut sc.types));
    let mut counts = core::mem::take(&mut sc.counts);
    counts.clear();
    counts.resize(k, 0);
    for &c in t {
        counts[c.ix()] += 1;
    }
    let mut bkt = core::mem::take(&mut sc.bkt);
    bkt.clear();
    bkt.resize(k, 0);
    sais_body(t, sa, direct, sc, &ty, &counts, &mut bkt);
    sc.types = ty.0;
    sc.counts = counts;
    sc.bkt = bkt;
}

/// [`sais_in`] once the types and symbol counts are known.
fn sais_body<T: Sym>(
    t: &[T],
    sa: &mut [u32],
    direct: Option<(&[u8], usize)>,
    sc: &mut Scratch,
    ty: &Types,
    counts: &[u32],
    bkt: &mut [u32],
) {
    let n = t.len();

    // Fast path at the top level: sort the LMS suffixes outright by
    // comparing their bytes, on a work budget; when they share long
    // prefixes it runs out, and the induced sorting below takes over.
    if let Some((cyc, deep_pct)) = direct
        && let Some(n1) = sort_lms_direct(
            cyc,
            n,
            ty,
            sa,
            deep_pct,
            &mut (n as isize * DIRECT_BUDGET),
            sc,
        )
    {
        // Branch-free induction pays off on varied data, which has
        // plenty of LMS positions; runs make them rare.
        stage3(t, sa, n1, counts, bkt, n1 >= n / 8);
        return;
    }

    // Stage 1: sort the LMS substrings by inducing from the LMS
    // positions dropped at their bucket ends in text order.
    sa.fill(0);
    bucket_ends(counts, bkt);
    let mut n1 = 0usize;
    for i in ty.lms_positions() {
        let c = t[i].ix();
        bkt[c] -= 1;
        sa[bkt[c] as usize] = i as u32;
        n1 += 1;
    }
    induce(t, sa, counts, bkt, false);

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
    let mut prev_lms = None;
    for i in ty.lms_positions() {
        if let Some(q) = prev_lms {
            sa[n1 + q / 2] = (i - q + 1) as u32;
        }
        prev_lms = Some(i);
    }
    if let Some(q) = prev_lms {
        sa[n1 + q / 2] = 0;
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
            sais_in(&s1[..], sa1, names as usize, None, sc);
        } else {
            for (i, &c) in s1.iter().enumerate() {
                sa1[c as usize] = i as u32;
            }
        }
        // Reuse `s1` for the LMS positions in text order and map the
        // ranks back to positions.
        for (slot, i) in s1.iter_mut().zip(ty.lms_positions()) {
            *slot = i as u32;
        }
        for v in sa1.iter_mut() {
            *v = s1[*v as usize];
        }
    }

    stage3(t, sa, n1, counts, bkt, false);
}

/// Stage 3: drop the sorted LMS suffixes (`sa[..n1]`) at their bucket
/// ends (from the largest down, so none is overwritten before it moves)
/// and induce the full order from them.
fn stage3<T: Sym>(t: &[T], sa: &mut [u32], n1: usize, counts: &[u32], bkt: &mut [u32], flat: bool) {
    sa[n1..].fill(0);
    bucket_ends(counts, bkt);
    for i in (0..n1).rev() {
        let p = sa[i];
        sa[i] = 0;
        let c = t[p as usize].ix();
        bkt[c] -= 1;
        sa[bkt[c] as usize] = p;
    }
    induce(t, sa, counts, bkt, flat);
}

// ─── Direct LMS sort ─────────────────────────────────────────────────────

/// Smallest text the direct LMS sort is tried on: below it the radix
/// table costs more than it saves.
const DIRECT_MIN: usize = 1 << 14;

/// Work allowed for [`sort_lms_direct`], per byte of text, counted
/// roughly in suffixes handled; the worst inputs found need about 9.
const DIRECT_BUDGET: isize = 16;

/// Groups this small are insertion-sorted.
const INSERTION_MAX: usize = 16;

/// Byte comparisons stop at this depth; groups still tied there are
/// left to rank doubling.
const DEPTH_CAP: usize = 32;

/// Rank doubling is used when at most this percentage of the LMS
/// suffixes are tied at [`DEPTH_CAP`] bytes; with more, the text is
/// repetitive enough that induced sorting is faster.
const DEEP_PCT: usize = 60;

/// Sort the LMS suffixes of the text into `sa[..n1]` and return `n1`,
/// or `None` if this route is not worth it (or the budget, counted in
/// suffixes handled, runs out); `sa` is then garbage.
///
/// `cyc` is the text (`n` bytes) followed by its first 8 bytes again,
/// and suffixes are compared as rotations, cyclically: for a Lyndon
/// word the two orders agree (see the module notes), and the rotations
/// of a primitive text are all distinct, so they all come apart. (A
/// periodic text never does and runs out of budget instead.)
///
/// 1. A radix pass on the first two bytes.
/// 2. Each bucket is sorted on the next 8 bytes (big-endian, so numeric
///    order is byte order), then the groups still tied on the next 8,
///    and so on, up to [`DEPTH_CAP`] bytes; groups of a few are
///    insertion-sorted.
/// 3. Groups still tied are equal on at least `d >= DEPTH_CAP` bytes,
///    which makes the order of two members `p`, `q` that of `p + h`
///    and `q + h` for any `h <= d`. With `h` chosen so that every
///    `p + h` is an LMS position too, a group is sorted on the current
///    rank of `p + h` (Larsson–Sadakane style: a rank is the end of the
///    position's group, so it only ever gets finer), and as `h` is close
///    to `d` the depth known for each group about doubles per round.
fn sort_lms_direct(
    cyc: &[u8],
    n: usize,
    ty: &Types,
    sa: &mut [u32],
    deep_pct: usize,
    budget: &mut isize,
    sc: &mut Scratch,
) -> Option<usize> {
    let mut st = Direct {
        cyc,
        n,
        budget: *budget,
        stack: core::mem::take(&mut sc.stack),
        keys: core::mem::take(&mut sc.keys),
        deep: core::mem::take(&mut sc.deep),
        deep_count: 0,
        next: core::mem::take(&mut sc.next),
        depth: core::mem::take(&mut sc.depth),
    };
    st.stack.clear();
    st.deep.clear();
    let mut radix = core::mem::take(&mut sc.radix);
    let r = direct_sort(&mut st, ty, sa, deep_pct, &mut radix);
    *budget = st.budget;
    sc.radix = radix;
    sc.stack = st.stack;
    sc.keys = st.keys;
    sc.deep = st.deep;
    sc.next = st.next;
    sc.depth = st.depth;
    r
}

/// The body of [`sort_lms_direct`], with `radix` for its buckets.
fn direct_sort(
    st: &mut Direct<'_>,
    ty: &Types,
    sa: &mut [u32],
    deep_pct: usize,
    radix: &mut Vec<u32>,
) -> Option<usize> {
    let (cyc, n) = (st.cyc, st.n);
    debug_assert_eq!(cyc.len(), n + 8);
    // LMS positions, in text order, at the end of `sa`.
    let n1 = ty.lms_count();
    let j = n - n1;
    for (slot, i) in sa[j..].iter_mut().zip(ty.lms_positions()) {
        *slot = i as u32;
    }
    radix.clear();
    radix.resize(1 << 16, 0);
    let bkt = &mut radix[..];
    for &p in &sa[j..] {
        bkt[key2(cyc, p as usize)] += 1;
    }
    let mut acc = 0u32;
    for b in bkt.iter_mut() {
        let c = *b;
        *b = acc;
        acc += c;
    }
    // Scatter to the front. LMS positions are at least two apart, so
    // `n1 <= n / 2 <= j` and no source entry is overwritten unread.
    debug_assert!(j >= n1);
    for i in j..n {
        let p = sa[i];
        let k = key2(cyc, p as usize);
        sa[bkt[k] as usize] = p;
        bkt[k] += 1;
    }
    // `bkt[k]` is now the end of bucket `k`.
    // Buckets in a scrambled order, so that the share of suffixes tied
    // at the depth cap among those done so far is a fair sample: past a
    // sixteenth of them, give up as soon as it is too large.
    let mut done = 0usize;
    for k in 0..1usize << 16 {
        let k = k.wrapping_mul(0x9e37) & 0xffff;
        let start = if k == 0 { 0 } else { bkt[k - 1] as usize };
        let end = bkt[k] as usize;
        if end - start > 1 {
            st.stack.push((start as u32, end as u32, 2));
            if !st.sort_groups(sa) {
                return None;
            }
        }
        done += end - start;
        if done >= n1 / 16 && st.deep_count * 100 > done * deep_pct {
            return None;
        }
    }
    let deep = st.deep_count;
    let ok = deep == 0 || st.resolve_deep(ty, sa, n1);
    ok.then_some(n1)
}

#[inline(always)]
fn key2(cyc: &[u8], p: usize) -> usize {
    (cyc[p] as usize) << 8 | cyc[p + 1] as usize
}

/// The 8 bytes of the cyclic text from `p + d`, big-endian.
#[inline(always)]
fn chunk(cyc: &[u8], n: usize, p: usize, d: usize) -> u64 {
    let mut s = p + d;
    if s >= n {
        s %= n;
    }
    load_be(cyc, s)
}

/// State of [`sort_lms_direct`]. Groups are `(lo, hi, d)`: `sa[lo..hi]`
/// holds rotations equal on their first `d` bytes.
struct Direct<'a> {
    cyc: &'a [u8],
    n: usize,
    budget: isize,
    stack: Vec<(u32, u32, u32)>,
    keys: Vec<(u64, u32)>,
    /// Groups tied at [`DEPTH_CAP`] bytes.
    deep: Vec<(u32, u32, u32)>,
    /// How many suffixes they hold.
    deep_count: usize,
    /// Working memory of [`Direct::resolve_deep`].
    next: Vec<(u32, u32, u32)>,
    depth: Vec<u32>,
}

impl Direct<'_> {
    /// Sort the groups on the stack by bytes. `false` if the budget ran
    /// out.
    fn sort_groups(&mut self, sa: &mut [u32]) -> bool {
        while let Some((lo, hi, d)) = self.stack.pop() {
            let (lo, hi, d) = (lo as usize, hi as usize, d as usize);
            let m = hi - lo;
            self.budget -= m as isize;
            if self.budget < 0 {
                return false;
            }
            if m <= INSERTION_MAX && self.insertion(&mut sa[lo..hi], d) {
                continue;
            }
            let (cyc, n) = (self.cyc, self.n);
            self.fill_keys(&sa[lo..hi], |p| chunk(cyc, n, p as usize, d));
            let dd = d + 8;
            let deep = dd >= DEPTH_CAP;
            let (stack, deep_list) = (&mut self.stack, &mut self.deep);
            let deep_count = &mut self.deep_count;
            split_runs(&self.keys, &mut sa[lo..hi], |a, b, _| {
                let g = ((lo + a) as u32, (lo + b) as u32, dd as u32);
                if deep {
                    deep_list.push(g);
                    *deep_count += b - a;
                } else {
                    stack.push(g);
                }
            });
        }
        true
    }

    /// Sort `sa` by the keys `key(p)` of its entries into `self.keys`.
    #[inline(always)]
    fn fill_keys(&mut self, sa: &[u32], key: impl Fn(u32) -> u64) {
        self.keys.clear();
        self.keys.extend(sa.iter().map(|&p| (key(p), p)));
        self.keys.sort_unstable_by_key(|k| k.0);
    }

    /// Insertion sort of a small group of rotations equal on `d` bytes,
    /// comparing up to [`DEPTH_CAP`] bytes. `false` (with `a` permuted)
    /// if two of them are equal that far.
    fn insertion(&mut self, a: &mut [u32], d: usize) -> bool {
        for i in 1..a.len() {
            let v = a[i];
            let mut j = i;
            while j > 0 {
                match self.rotation_less(v as usize, a[j - 1] as usize, d) {
                    Some(true) => {
                        a[j] = a[j - 1];
                        j -= 1;
                    }
                    Some(false) => break,
                    None => {
                        a[j] = v;
                        return false;
                    }
                }
            }
            a[j] = v;
        }
        true
    }

    /// Whether the rotation at `x` sorts before the one at `y` (equal on
    /// their first `d` bytes); `None` if they are equal up to
    /// [`DEPTH_CAP`].
    #[inline(always)]
    fn rotation_less(&mut self, x: usize, y: usize, mut d: usize) -> Option<bool> {
        while d < DEPTH_CAP {
            let (a, b) = (chunk(self.cyc, self.n, x, d), chunk(self.cyc, self.n, y, d));
            if a != b {
                return Some(a < b);
            }
            self.budget -= 1;
            d += 8;
        }
        None
    }

    /// Sort the deep groups by rank doubling (see [`sort_lms_direct`]).
    /// `false` if the budget ran out.
    fn resolve_deep(&mut self, ty: &Types, sa: &mut [u32], n1: usize) -> bool {
        // `rank[p / 2]` for each LMS position `p` (two apart at least);
        // `sa[n1..]` has room: `n - n1 >= n / 2 > (n - 1) / 2`.
        let (head, rank) = sa.split_at_mut(n1);
        for (i, &p) in head.iter().enumerate() {
            rank[p as usize >> 1] = i as u32;
        }
        // Depth of each tied group, at the group's end.
        let mut depth = core::mem::take(&mut self.depth);
        depth.clear();
        depth.resize(n1, 0);
        let mut groups = core::mem::take(&mut self.deep);
        for &(lo, hi, d) in &groups {
            for &p in &head[lo as usize..hi as usize] {
                rank[p as usize >> 1] = hi - 1;
            }
            depth[hi as usize - 1] = d;
        }
        let mut next = core::mem::take(&mut self.next);
        next.clear();
        let ok = self.deepen(ty, head, rank, &mut groups, &mut next, &mut depth);
        self.deep = groups;
        self.next = next;
        self.depth = depth;
        ok
    }

    /// The rounds of [`Direct::resolve_deep`]. `false` if the budget ran
    /// out.
    fn deepen(
        &mut self,
        ty: &Types,
        head: &mut [u32],
        rank: &mut [u32],
        groups: &mut Vec<(u32, u32, u32)>,
        next: &mut Vec<(u32, u32, u32)>,
        depth: &mut [u32],
    ) -> bool {
        let n = self.n;
        while !groups.is_empty() {
            for &(lo, hi, d) in groups.iter() {
                let (lo, hi, d) = (lo as usize, hi as usize, d as usize);
                self.budget -= (hi - lo) as isize;
                if self.budget < 0 {
                    return false;
                }
                let members = &mut head[lo..hi];
                let shift = find_shift(ty, members, d, n, &mut self.budget);
                match shift {
                    Some(h) => {
                        let rank = &*rank;
                        self.fill_keys(members, |p| {
                            let q = p as usize + h;
                            let q = if q >= n { q - n } else { q };
                            u64::from(rank[q >> 1])
                        });
                    }
                    None => {
                        // No common LMS shift: one more step on bytes.
                        let cyc = self.cyc;
                        self.fill_keys(members, |p| chunk(cyc, n, p as usize, d));
                    }
                }
                for (slot, k) in members.iter_mut().zip(&self.keys) {
                    *slot = k.1;
                }
                // New ranks and depths. The keys were all read first: a
                // key in this group is its end, which only the last
                // subgroup rewrites, after reading it.
                let mut a = 0usize;
                while a < self.keys.len() {
                    let key = self.keys[a].0;
                    let mut b = a + 1;
                    while b < self.keys.len() && self.keys[b].0 == key {
                        b += 1;
                    }
                    let (ga, gb) = (lo + a, lo + b);
                    if gb - ga == 1 {
                        rank[head[ga] as usize >> 1] = ga as u32;
                    } else {
                        let nd = match shift {
                            Some(h) => (h + depth[key as usize] as usize).max(d).min(1 << 31),
                            None => d + 8,
                        };
                        for &p in &head[ga..gb] {
                            rank[p as usize >> 1] = gb as u32 - 1;
                        }
                        depth[gb - 1] = nd as u32;
                        next.push((ga as u32, gb as u32, nd as u32));
                    }
                    a = b;
                }
            }
            core::mem::swap(groups, next);
            next.clear();
        }
        true
    }
}

/// Write the positions of the sorted `keys` to `out` and call `f(a, b,
/// key)` for each run `out[a..b]` of two or more equal keys.
#[inline(always)]
fn split_runs(keys: &[(u64, u32)], out: &mut [u32], mut f: impl FnMut(usize, usize, u64)) {
    let m = keys.len();
    let mut run = 0usize;
    for i in 0..m {
        out[i] = keys[i].1;
        if i + 1 == m || keys[i + 1].0 != keys[i].0 {
            if i > run {
                f(run, i + 1, keys[i].0);
            }
            run = i + 1;
        }
    }
}

/// A shift `h` in `1..=d` taking every member of a group (rotations
/// equal on `d` bytes) to an LMS position, preferring the largest; the
/// largest few LMS positions in reach of the first member are tried.
/// The work done is taken off `budget`.
fn find_shift(
    ty: &Types,
    members: &[u32],
    d: usize,
    n: usize,
    budget: &mut isize,
) -> Option<usize> {
    let p0 = members[0] as usize;
    let mut x = (p0 + d).min(n - 1);
    for _ in 0..4 {
        let q = prev_lms(ty, x, p0 + 1, budget)?;
        let h = q - p0;
        *budget -= members.len() as isize;
        if members.iter().all(|&p| {
            let r = p as usize + h;
            ty.lms(if r >= n { r - n } else { r })
        }) {
            return Some(h);
        }
        x = q - 1;
    }
    None
}

/// The largest LMS position in `lo..=x`, taking the words scanned off
/// `budget`.
fn prev_lms(ty: &Types, x: usize, lo: usize, budget: &mut isize) -> Option<usize> {
    if x < lo {
        return None;
    }
    let mut w = x >> 6;
    let mut mask = ty.lms_word(w) & (u64::MAX >> (63 - (x & 63)));
    loop {
        if mask != 0 {
            let q = w << 6 | (63 - mask.leading_zeros() as usize);
            return (q >= lo).then_some(q);
        }
        if w << 6 <= lo {
            return None;
        }
        *budget -= 1;
        w -= 1;
        mask = ty.lms_word(w);
    }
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
/// the S pass, which flips the rest back.
///
/// Two ways to run the passes:
///
/// * `flat`, for varied data, where whether an entry induces anything
///   is a coin toss: the loops do not branch on it. Every step makes
///   one store, the induced entry at its bucket cursor or the flipped
///   entry back in place (an induced entry always lands past the scan
///   point, ahead in the L pass and behind in the S pass), and moves
///   the cursor by 0 or 1.
/// * Otherwise, for repetitive data, where those branches follow the
///   text's repeats and predict well, and runs of inductions go to the
///   same bucket: the cursor of that bucket stays in a register instead
///   of each step waiting on the previous one's store.
fn induce<T: Sym>(t: &[T], sa: &mut [u32], counts: &[u32], bkt: &mut [u32], flat: bool) {
    if flat {
        return induce_flat(t, sa, counts, bkt);
    }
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

/// [`induce`] without branching on whether an entry induces.
fn induce_flat<T: Sym>(t: &[T], sa: &mut [u32], counts: &[u32], bkt: &mut [u32]) {
    let n = t.len();
    bucket_starts(counts, bkt);
    let j = n - 1;
    let c = t[j].ix();
    let b = bkt[c] as usize;
    sa[b] = if j > 0 && t[j - 1].ix() < c {
        !(j as u32)
    } else {
        j as u32
    };
    bkt[c] += 1;
    for i in 0..n {
        let p = sa[i];
        let ok = (p as i32) > 0;
        let j = if ok { p as usize - 1 } else { 0 };
        let c0 = t[j].ix();
        let cp = t[j.saturating_sub(1)].ix();
        let v = if j > 0 && cp < c0 {
            !(j as u32)
        } else {
            j as u32
        };
        let b = bkt[c0] as usize;
        let (at, v) = if ok { (b, v) } else { (i, !p) };
        sa[i] = !p;
        sa[at] = v;
        bkt[c0] = (b + usize::from(ok)) as u32;
    }
    bucket_ends(counts, bkt);
    for i in (0..n).rev() {
        let p = sa[i];
        let ok = (p as i32) > 0;
        let j = if ok { p as usize - 1 } else { 0 };
        let c0 = t[j].ix();
        let cp = t[j.saturating_sub(1)].ix();
        let v = if j == 0 || cp > c0 {
            !(j as u32)
        } else {
            j as u32
        };
        let b = bkt[c0] as usize - usize::from(ok);
        let (at, v) = if ok { (b, v) } else { (i, !p) };
        sa[at] = v;
        bkt[c0] = b as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cyclic_from(b: &[u8], m: usize) -> Vec<u8> {
        let mut w = Vec::new();
        super::cyclic_from(b, m, &mut w);
        w
    }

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

    fn naive_period(b: &[u8]) -> usize {
        let n = b.len();
        (1..=n)
            .find(|&p| n.is_multiple_of(p) && (p..n).all(|i| b[i] == b[i - p]))
            .unwrap()
    }

    fn check(b: &[u8]) {
        let mut sa = vec![0u32; b.len()];
        sais(b, &mut sa, 256, None);
        assert_eq!(sa, naive_sa(b), "suffix array of {b:?}");
        // The direct LMS sort, on a block's least rotation.
        let m = least_rotation(b).0;
        let n = b.len();
        let rot = |r: usize| (0..n).map(move |d| b[(r + d) % n]);
        assert!((0..n).all(|r| rot(m).le(rot(r))), "least rotation of {b:?}");
        assert_eq!(smallest_period(b), naive_period(b), "period of {b:?}");
        let w = cyclic_from(b, m);
        let mut sa = vec![0u32; n];
        sais(&w[..n], &mut sa, 256, Some((&w[..], 100)));
        assert_eq!(sa, naive_sa(&w[..n]), "suffix array of {:?}", &w[..n]);
        let p = naive_period(b);
        match sort_rotations(b) {
            Ok(order) => {
                assert_eq!(p, b.len(), "{b:?} is periodic");
                assert_eq!(order, naive_rotations(b), "rotations of {b:?}");
            }
            Err(q) => assert_eq!(q, p, "period of {b:?}"),
        }
    }

    /// `SAIS_PROBE=file1:file2 cargo test --release probe -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn probe() {
        extern crate std;
        use std::println;
        let files = std::env::var("SAIS_PROBE").unwrap();
        let bs: usize = std::env::var("SAIS_BS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(900_000);
        for f in files.split(':') {
            let data = std::fs::read(f).unwrap();
            for blk in data.chunks(bs).take(4) {
                let n = blk.len();
                let m = least_rotation(blk).0;
                let w = cyclic_from(blk, m);
                let mut sa = vec![0u32; n];
                let share: usize = std::env::var("SAIS_SHARE")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(DEEP_PCT);
                let t0 = std::time::Instant::now();
                sais(&w[..n], &mut sa, 256, Some((&w[..], share)));
                let t1 = t0.elapsed();
                let t0 = std::time::Instant::now();
                sais(&w[..n], &mut sa, 256, None);
                let t2 = t0.elapsed();
                println!("{f} n={n} direct={t1:?} sais={t2:?}");
            }
        }
    }

    #[test]
    fn types_match_naive() {
        let mut s = 0x2545_f491u32;
        for n in (1..200).chain([255, 256, 257, 1000]) {
            for alpha in [1u32, 2, 3, 256] {
                let t: Vec<u8> = (0..n)
                    .map(|_| {
                        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        ((s >> 16) % alpha) as u8
                    })
                    .collect();
                let ty = Types::new(&t, vec![7; 3]);
                let mut want = vec![false; n];
                for k in (0..n.saturating_sub(1)).rev() {
                    want[k] = t[k] < t[k + 1] || (t[k] == t[k + 1] && want[k + 1]);
                }
                assert!((0..n).all(|k| ty.s(k) == want[k]), "types of {t:?}");
                // Nothing past the end.
                assert_eq!(ty.0.len(), n.div_ceil(64));
                if n % 64 != 0 {
                    assert_eq!(ty.0[n / 64] >> (n % 64), 0);
                }
                let t32: Vec<u32> = t.iter().map(|&b| u32::from(b) * 1000).collect();
                assert!(Types::new(&t32, Vec::new()).0 == ty.0);
            }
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

    /// Direct LMS sort (with the doubling step) against plain SA-IS on
    /// larger, repetitive blocks.
    #[test]
    fn direct_matches_sais() {
        let mut s = 0x9e37_79b9u32;
        let mut rnd = |m: u32| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) % m
        };
        let mut blocks: Vec<Vec<u8>> = Vec::new();
        // Fibonacci string.
        let (mut a, mut b) = (b"a".to_vec(), b"ab".to_vec());
        while b.len() < 30_000 {
            let c = [b.clone(), a].concat();
            (a, b) = (b, c);
        }
        blocks.push(b.clone());
        blocks.push(b[..b.len() - 1].to_vec());
        // Near-periodic: a period with sparse mutations, and runs.
        for period in [1usize, 2, 3, 7, 64, 100, 1000] {
            let unit: Vec<u8> = (0..period).map(|_| rnd(4) as u8 + b'a').collect();
            let mut v: Vec<u8> = unit.iter().cycle().take(40_000).copied().collect();
            for _ in 0..3 {
                let at = rnd(40_000) as usize;
                v[at] = v[at].wrapping_add(1);
            }
            blocks.push(v);
        }
        // Random text with repeated pieces pasted in.
        for alpha in [2u32, 4, 26, 256] {
            let mut v: Vec<u8> = (0..30_000).map(|_| rnd(alpha) as u8).collect();
            for _ in 0..20 {
                let len = 1 + rnd(2000) as usize;
                let from = rnd((v.len() - len) as u32) as usize;
                let to = rnd((v.len() - len) as u32) as usize;
                let piece = v[from..from + len].to_vec();
                v[to..to + len].copy_from_slice(&piece);
            }
            blocks.push(v);
        }
        // Runs of one byte, with a few others.
        let mut v = vec![0u8; 50_000];
        for i in (0..v.len()).step_by(997) {
            v[i] = 1;
        }
        blocks.push(v);
        for blk in &blocks {
            let n = blk.len();
            let w = cyclic_from(blk, least_rotation(blk).0);
            let mut want = vec![0u32; n];
            sais(&w[..n], &mut want, 256, None);
            let mut got = vec![0u32; n];
            sais(&w[..n], &mut got, 256, Some((&w[..], 100)));
            assert!(want == got, "direct sort differs, block of {n}");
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
