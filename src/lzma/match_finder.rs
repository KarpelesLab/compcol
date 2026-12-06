//! Match finders shared by the `.lzma` encoder and the LZMA2 chunk encoder
//! (the `xz` and raw `lzma2` codecs).
//!
//! - [`HashChain`]: a 3-byte hash chain, walked nearest-first. Cheap per
//!   position; the greedy (fast) levels use it.
//! - [`BinTree`]: a binary-tree finder rooted in a 4-byte hash, with a
//!   3-byte side table for the shortest matches. Each 4-byte bucket holds a binary
//!   search tree of the earlier positions sharing the hash, ordered by the
//!   strings that start there; the newest position becomes the root, and the
//!   search for its matches is the same walk that inserts it. Walking down the
//!   tree visits candidates in order of increasing common prefix, so a handful
//!   of steps finds the longest match where a hash chain may walk hundreds of
//!   links over a repetitive input. The optimal-parse levels use it.
//!
//! Positions are absolute stream offsets (`u64`); tables store them truncated
//! to 32 bits **plus one**, so that `0` means "empty" and the tables can be
//! allocated zeroed (the allocator hands out untouched zero pages, instead of
//! filling tens of MiB with a sentinel for every encoder). Distances are
//! recovered modulo 2^32, which is exact for every distance below 2^32 — far
//! beyond any dictionary — and anything that does not land inside the
//! dictionary (stale, or before the window's base) ends the walk.
//!
//! Byte reads go through the sliding window `win`, whose first byte is the
//! absolute offset `base`. Every match reported is backed by an actual byte
//! comparison.

use alloc::vec;
use alloc::vec::Vec;

use super::MATCH_LEN_MIN;

/// Longest match LZMA can encode: 2 + 8 + 8 + 255.
pub(crate) const MAX_MATCH_LEN: u32 = 273;

/// Length of the common prefix of `win[ci..]` and `win[pi..]`, up to `max_len`
/// bytes. Compares eight bytes at a time; the first differing byte is the
/// lowest set byte of the XOR. Callers guarantee `ci < pi` and `pi + max_len
/// <= win.len()`.
#[inline]
pub(crate) fn match_len_at(win: &[u8], ci: usize, pi: usize, max_len: usize) -> u32 {
    match_len_from(win, ci, pi, 0, max_len)
}

/// [`match_len_at`] knowing the first `from` bytes already match.
#[inline]
fn match_len_from(win: &[u8], ci: usize, pi: usize, from: usize, max_len: usize) -> u32 {
    let (Some(a), Some(b)) = (
        win.get(ci + from..ci + max_len),
        win.get(pi + from..pi + max_len),
    ) else {
        return from as u32;
    };
    let (wa, ta) = a.as_chunks::<8>();
    let (wb, tb) = b.as_chunks::<8>();
    let mut i = from;
    for (x, y) in wa.iter().zip(wb) {
        let d = u64::from_le_bytes(*x) ^ u64::from_le_bytes(*y);
        if d != 0 {
            return (i + (d.trailing_zeros() >> 3) as usize) as u32;
        }
        i += 8;
    }
    for (x, y) in ta.iter().zip(tb) {
        if x != y {
            break;
        }
        i += 1;
    }
    i as u32
}

/// Push `(len, dist)` onto a match list kept in strictly increasing length
/// order, where each entry's distance serves every length since the previous
/// entry. An entry whose distance is no shorter than the new one's is
/// dominated (the new, longer match covers its lengths at least as cheaply)
/// and is dropped.
#[inline]
fn push_match(out: &mut Vec<(u32, u32)>, len: u32, dist: u32) {
    while let Some(&(_, d)) = out.last() {
        if d >= dist {
            out.pop();
        } else {
            break;
        }
    }
    out.push((len, dist));
}

/// The stored form of absolute position `pos`.
#[inline]
fn stored(pos: u64) -> u32 {
    (pos as u32).wrapping_add(1)
}

/// Distance from the position whose stored form is `cur` back to the one
/// stored as `s`, or `None` when `s` is empty or not within `1..=max_dist`.
#[inline]
fn delta(cur: u32, s: u32, max_dist: usize) -> Option<usize> {
    if s == 0 {
        return None;
    }
    let d = cur.wrapping_sub(s) as usize;
    if d == 0 || d > max_dist {
        None
    } else {
        Some(d)
    }
}

const HASH_MUL: u32 = 0x9E37_79B1;

// ─── hash chain ───────────────────────────────────────────────────────────

/// Bucket count floor for [`HashChain`].
const HC_HASH_MIN_BITS: u32 = 14;

/// Sliding-window 3-byte hash-chain match finder.
///
/// `prev` is a ring of `prev.len()` slots indexed `pos & prev_mask`, sized
/// larger than `dict_size + MAX_MATCH_LEN` so every legally reachable link
/// (distance ≤ `dict_size`) is still intact. The bucket table is sized to the
/// same window so chains stay short on incompressible input.
pub(crate) struct HashChain {
    head: Vec<u32>,
    head_mask: usize,
    prev: Vec<u32>,
    prev_mask: usize,
}

impl HashChain {
    /// A finder covering `dict_size` (capped by `cap_hint` when the total
    /// input is known to be smaller).
    pub(crate) fn new(dict_size: u32, cap_hint: usize) -> Self {
        let needed = (dict_size as usize)
            .saturating_add(MAX_MATCH_LEN as usize)
            .saturating_add(2);
        let want = needed.min(cap_hint.max(1));
        let cap = want.max(1).next_power_of_two();
        let head_bits = cap.trailing_zeros().clamp(HC_HASH_MIN_BITS, 24);
        Self {
            head: vec![0; 1 << head_bits],
            head_mask: (1 << head_bits) - 1,
            prev: vec![0; cap],
            prev_mask: cap - 1,
        }
    }

    #[inline]
    fn hash(&self, win: &[u8], i: usize) -> usize {
        let h = (win[i] as u32).wrapping_mul(2_654_435_761)
            ^ (win[i + 1] as u32).wrapping_mul(2_246_822_519)
            ^ (win[i + 2] as u32).wrapping_mul(3_266_489_917);
        h as usize & self.head_mask
    }

    /// Splice absolute position `pos` into its chain. No-op if fewer than
    /// three bytes follow in the window.
    pub(crate) fn insert(&mut self, win: &[u8], base: u64, pos: u64) {
        let i = (pos - base) as usize;
        if i + 3 > win.len() {
            return;
        }
        let h = self.hash(win, i);
        self.prev[pos as usize & self.prev_mask] = self.head[h];
        self.head[h] = stored(pos);
    }

    /// The longest match at `pos` (greedy use): `(len, dist0based)`.
    pub(crate) fn find_longest(
        &self,
        win: &[u8],
        base: u64,
        pos: u64,
        dict_size: u32,
        max_chain: usize,
        nice_match: u32,
    ) -> Option<(u32, u32)> {
        let pi = (pos - base) as usize;
        if pi + 3 > win.len() {
            return None;
        }
        let max_len = MAX_MATCH_LEN.min((win.len() - pi) as u32);
        let max_dist = (dict_size as usize).min(pi);
        let cur_s = stored(pos);
        let mut best_len: u32 = 0;
        let mut best_dist: u32 = 0;
        let mut s = self.head[self.hash(win, pi)];
        let mut steps = 0usize;
        while steps < max_chain {
            let Some(dist) = delta(cur_s, s, max_dist) else {
                break;
            };
            let ci = pi - dist;
            if best_len < max_len && win[ci + best_len as usize] == win[pi + best_len as usize] {
                let len = match_len_at(win, ci, pi, max_len as usize);
                if len >= MATCH_LEN_MIN && len > best_len {
                    best_len = len;
                    best_dist = (dist - 1) as u32;
                    if len >= nice_match || len >= max_len {
                        break;
                    }
                }
            }
            s = self.prev[(pos - dist as u64) as usize & self.prev_mask];
            steps += 1;
        }
        (best_len >= MATCH_LEN_MIN).then_some((best_len, best_dist))
    }
}

// ─── binary tree ──────────────────────────────────────────────────────────

const HASH3_BITS: u32 = 16;

/// Binary-tree match finder (see the module docs).
///
/// `son` holds two links per position in a ring of `cyc_size` slots, the
/// position's left (smaller strings) and right (larger strings) subtrees;
/// `cyc_size` exceeds the dictionary so every reachable node is intact.
/// Positions must be fed in order: [`find`](Self::find) and
/// [`skip_to`](Self::skip_to) insert every position up to the one asked for.
pub(crate) struct BinTree {
    hash3: Vec<u32>,
    hash4: Vec<u32>,
    hash4_shift: u32,
    son: Vec<u32>,
    cyc_size: usize,
    /// Ring slot of `next`.
    cyc_pos: usize,
    /// Absolute position the next insertion is for.
    next: u64,
    /// Tree nodes visited per search.
    depth: u32,
    /// Compare no further than this (the longest match found is then
    /// extended to `MAX_MATCH_LEN`).
    nice: u32,
    /// See [`thin_skips`](Self::thin_skips).
    skip_keep: Option<u64>,
}

impl BinTree {
    /// A finder for distances up to `dict_size` (capped by `cap_hint` when
    /// the total input is known to be smaller), visiting at most `depth`
    /// tree nodes per position and comparing up to `nice` bytes.
    pub(crate) fn new(dict_size: u32, cap_hint: usize, depth: u32, nice: u32) -> Self {
        let span = (dict_size as usize).min(cap_hint.max(1));
        let cyc_size = span + 1;
        let bits4 = (span.next_power_of_two().trailing_zeros().saturating_sub(1)).clamp(16, 24);
        Self {
            hash3: vec![0; 1 << HASH3_BITS],
            hash4: vec![0; 1 << bits4],
            hash4_shift: 32 - bits4,
            son: vec![0; 2 * cyc_size],
            cyc_size,
            cyc_pos: 0,
            next: 0,
            depth: depth.max(1),
            nice: nice.clamp(MATCH_LEN_MIN + 2, MAX_MATCH_LEN),
            skip_keep: None,
        }
    }

    /// When [`skip_to`](Self::skip_to) passes over more than `4 * keep`
    /// positions — the inside of a long match the parser has taken — insert
    /// only the first and last `keep` of them. On long repeats that is most
    /// of the tree work, and the positions left out are copies of strings the
    /// tree already holds; leaving positions out never makes a reported
    /// match wrong, it can only miss one.
    pub(crate) fn thin_skips(mut self, keep: Option<u64>) -> Self {
        self.skip_keep = keep;
        self
    }

    /// Insert every position before `pos` not yet inserted (only those
    /// inside the window; anything older is skipped outright).
    pub(crate) fn skip_to(&mut self, win: &[u8], base: u64, pos: u64) {
        if self.next < base {
            self.next = base;
            self.cyc_pos = (base % self.cyc_size as u64) as usize;
        }
        if let Some(keep) = self.skip_keep
            && pos.saturating_sub(self.next) > 4 * keep
        {
            let head_end = self.next + keep;
            while self.next < head_end {
                let p = self.next;
                self.step(win, base, p, false, &mut Vec::new());
            }
            let tail = pos - keep;
            self.next = tail;
            self.cyc_pos = (tail % self.cyc_size as u64) as usize;
        }
        while self.next < pos {
            let p = self.next;
            self.step(win, base, p, false, &mut Vec::new());
        }
    }

    /// Insert `pos` (and anything before it not yet inserted) and collect
    /// its matches into `out`, as `(len, dist0based)` in increasing length
    /// order, each distance serving every length since the previous entry.
    /// Returns the longest length (0 if none). Positions already inserted
    /// yield no matches.
    pub(crate) fn find(
        &mut self,
        win: &[u8],
        base: u64,
        pos: u64,
        out: &mut Vec<(u32, u32)>,
    ) -> u32 {
        out.clear();
        self.skip_to(win, base, pos);
        if self.next != pos {
            return 0;
        }
        self.step(win, base, pos, true, out)
    }

    /// Insert `pos == self.next`, collecting matches when `collect`.
    fn step(
        &mut self,
        win: &[u8],
        base: u64,
        pos: u64,
        collect: bool,
        out: &mut Vec<(u32, u32)>,
    ) -> u32 {
        let pi = (pos - base) as usize;
        let cyc_pos = self.cyc_pos;
        self.next += 1;
        self.cyc_pos += 1;
        if self.cyc_pos == self.cyc_size {
            self.cyc_pos = 0;
        }
        let avail = win.len().saturating_sub(pi);
        if avail < 4 {
            return 0;
        }
        let Some(head) = win.get(pi..pi + 4) else {
            return 0;
        };
        let v = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
        let h3 = ((v & 0xFF_FFFF).wrapping_mul(HASH_MUL) >> (32 - HASH3_BITS)) as usize;
        let h4 = (v.wrapping_mul(HASH_MUL) >> self.hash4_shift) as usize;

        let cur_s = stored(pos);
        // The ring holds `cyc_size - 1` positions behind this one.
        let max_dist = pi.min(self.cyc_size - 1);
        let max_len = (MAX_MATCH_LEN as usize).min(avail);
        let len_limit = (self.nice as usize).min(max_len);

        let s3 = core::mem::replace(&mut self.hash3[h3], cur_s);
        let root = core::mem::replace(&mut self.hash4[h4], cur_s);

        let mut best = 0usize;
        // The nearest position sharing the first three bytes: the tree only
        // holds four-byte matches. (Two-byte matches are not looked for; at
        // any real distance they cost about as much as the two literals.)
        if collect && let Some(d) = delta(cur_s, s3, max_dist) {
            let l = match_len_at(win, pi - d, pi, len_limit) as usize;
            if l >= 3 {
                best = l;
                push_match(out, l as u32, (d - 1) as u32);
            }
        }

        // The tree walk: inserts `pos` as the new root of bucket `h4`,
        // splitting the old tree into the strings below and above it.
        let mut ptr1 = 2 * cyc_pos; // where the next smaller node hangs
        let mut ptr0 = 2 * cyc_pos + 1; // where the next larger node hangs
        let mut len0 = 0usize; // common prefix with the larger bound
        let mut len1 = 0usize; // common prefix with the smaller bound
        let mut s = root;
        let mut depth = self.depth;
        loop {
            let Some(d) = delta(cur_s, s, max_dist).filter(|_| depth > 0) else {
                self.son[ptr0] = 0;
                self.son[ptr1] = 0;
                break;
            };
            depth -= 1;
            let pair = 2 * if d <= cyc_pos {
                cyc_pos - d
            } else {
                cyc_pos + self.cyc_size - d
            };
            let ci = pi - d;
            let mut len = len0.min(len1);
            if win[ci + len] == win[pi + len] {
                len = match_len_from(win, ci, pi, len + 1, len_limit) as usize;
                if collect && len > best && len >= 3 {
                    best = len;
                    push_match(out, len as u32, (d - 1) as u32);
                }
                if len >= len_limit {
                    // Same string as far as we look: `pos` takes over the
                    // node's place (and subtrees) in the tree.
                    self.son[ptr1] = self.son[pair];
                    self.son[ptr0] = self.son[pair + 1];
                    break;
                }
            }
            if win[ci + len] < win[pi + len] {
                self.son[ptr1] = s;
                ptr1 = pair + 1;
                s = self.son[ptr1];
                len1 = len;
            } else {
                self.son[ptr0] = s;
                ptr0 = pair;
                s = self.son[ptr0];
                len0 = len;
            }
        }

        if !collect {
            return 0;
        }
        // Compared no further than `nice`: carry the longest match on to the
        // most LZMA can encode.
        if best == len_limit
            && best < max_len
            && let Some(last) = out.last_mut()
        {
            let d = last.1 as usize + 1;
            let l = match_len_from(win, pi - d, pi, best, max_len);
            last.0 = l;
            best = l as usize;
        }
        best as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hash chain stores positions as `u32`; past 4 GiB of input the
    /// truncated links used to look ~4 GiB away, so every probe broke out
    /// as "beyond the dictionary" and the encoder stopped finding matches.
    #[test]
    fn match_finder_works_past_4gib() {
        let base = (1u64 << 32) - 100;
        let mut win = Vec::new();
        while win.len() < 400 {
            win.extend_from_slice(b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMN");
        }
        let mut hc = HashChain::new(1 << 20, 1 << 12);
        let probe = base + 200; // past the 4 GiB boundary
        for p in base..probe {
            hc.insert(&win, base, p);
        }
        let (len, dist) = hc
            .find_longest(&win, base, probe, 1 << 20, 64, 273)
            .expect("match");
        assert!(len >= 50, "len {len}");
        assert_eq!(dist, 49);
        let mut bt = BinTree::new(1 << 20, 1 << 12, 32, 64);
        let mut out = Vec::new();
        bt.skip_to(&win, base, probe);
        assert!(bt.find(&win, base, probe, &mut out) >= 50);
        assert_eq!(out.last().map(|m| m.1), Some(49));
    }

    fn data(n: usize) -> Vec<u8> {
        let words: [&[u8]; 6] = [b"alpha ", b"beta ", b"gamma ", b"delta\n", b"(", b")"];
        let mut s = 0x2545_F491u32;
        let mut d = Vec::new();
        while d.len() < n {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if s >> 28 == 0 {
                d.push((s >> 16) as u8);
            } else {
                d.extend_from_slice(words[(s >> 20) as usize % words.len()]);
            }
        }
        d.truncate(n);
        d
    }

    /// Every reported match is real, lengths strictly increase, distances
    /// strictly increase, and the longest one is at least what a full
    /// brute-force search within the nearest candidates would see for short
    /// windows.
    #[test]
    fn bintree_matches_are_real() {
        let win = data(1 << 16);
        for nice in [8u32, 32, 273] {
            let mut bt = BinTree::new(1 << 12, win.len(), 64, nice);
            let mut out = Vec::new();
            for pos in 0..win.len() as u64 {
                let longest = bt.find(&win, 0, pos, &mut out);
                let pi = pos as usize;
                let mut prev = (0u32, 0u32);
                for (k, &(len, dist)) in out.iter().enumerate() {
                    let d = dist as usize + 1;
                    assert!(d <= pi && d <= 1 << 12);
                    assert!((3..=MAX_MATCH_LEN).contains(&len));
                    assert!(pi + len as usize <= win.len());
                    assert_eq!(
                        win[pi - d..pi - d + len as usize],
                        win[pi..pi + len as usize]
                    );
                    if k > 0 {
                        assert!(len > prev.0 && dist > prev.1);
                    }
                    prev = (len, dist);
                }
                assert_eq!(longest, out.last().map_or(0, |m| m.0));
                // The brute-force longest within the window, capped at `nice`:
                // the tree must find at least 4-byte matches it reports.
                if pos % 97 == 0 && pi + 4 <= win.len() {
                    let max_len = (win.len() - pi).min(MAX_MATCH_LEN as usize);
                    let mut bf = 0;
                    for d in 1..=pi.min(1 << 12) {
                        bf = bf.max(match_len_at(&win, pi - d, pi, max_len));
                    }
                    if bf >= 4 {
                        assert!(
                            longest >= bf.min(nice).min(8),
                            "pos {pos}: {longest} < {bf}"
                        );
                    }
                }
            }
        }
    }

    /// With thinned skips, positions jumped over in long spans are left out
    /// of the tree; what is found must still be real.
    #[test]
    fn bintree_thinned_skips_stay_real() {
        let win = data(1 << 16);
        let mut bt = BinTree::new(1 << 14, win.len(), 32, 64).thin_skips(Some(4));
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut s = 7u32;
        let mut found = 0;
        while pos < win.len() {
            let longest = bt.find(&win, 0, pos as u64, &mut out);
            for &(len, dist) in &out {
                let d = dist as usize + 1;
                assert!(d <= pos);
                assert_eq!(
                    win[pos - d..pos - d + len as usize],
                    win[pos..pos + len as usize]
                );
            }
            found += (longest > 0) as usize;
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            pos += 1 + (s >> 26) as usize;
        }
        assert!(found > 100, "found {found}");
    }

    #[test]
    fn bintree_runs_and_skips() {
        let win = vec![0u8; 5000];
        let mut bt = BinTree::new(1 << 16, win.len(), 32, 273);
        let mut out = Vec::new();
        assert_eq!(bt.find(&win, 0, 0, &mut out), 0);
        assert_eq!(bt.find(&win, 0, 1, &mut out), 273);
        assert_eq!(out, [(273, 0)]);
        bt.skip_to(&win, 0, 3000);
        assert_eq!(bt.find(&win, 0, 3000, &mut out), 273);
        assert_eq!(out, [(273, 0)]);
        // Near the end the length is capped by what is left.
        bt.skip_to(&win, 0, 4990);
        assert_eq!(bt.find(&win, 0, 4990, &mut out), 10);
    }
}
