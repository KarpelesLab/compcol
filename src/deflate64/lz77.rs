//! Hash-chain LZ77 match finder used by the deflate64 encoder.
//!
//! The hash chains link positions by their first *four* bytes, so a chain
//! walk spends its budget on candidates that can give a match of four
//! bytes or more; with deflate64's 64 KiB window, chains keyed on three
//! bytes grow long with candidates good for three bytes only, most of them
//! too far away to be worth taking. Three-byte matches come from a
//! separate table holding the latest position of each three-byte hash,
//! taken only within [`MAX_DIST3`] bytes (farther, a three-byte match costs
//! more bits than its three literals). The `prev` ring is sized to the
//! window so any in-window absolute position maps uniquely.

use alloc::boxed::Box;

use super::tables::{MAX_MATCH, MIN_MATCH, WINDOW_SIZE};

/// Bits of the hash of four bytes that indexes the chain heads.
pub const HASH_BITS: u32 = 16;
pub const HASH_SIZE: usize = 1 << HASH_BITS;

/// Bits of the hash of three bytes that indexes the three-byte table.
const HASH3_BITS: u32 = 14;
const HASH3_SIZE: usize = 1 << HASH3_BITS;

/// The farthest a three-byte match is taken from (zlib's `TOO_FAR`).
const MAX_DIST3: u32 = 4096;

/// Sentinel value meaning "no entry".
pub(crate) const NIL: u32 = u32::MAX;

/// Size of the `prev` ring buffer. Must be a power of two ≥ WINDOW_SIZE so
/// any in-window absolute position maps uniquely.
pub const PREV_SIZE: usize = WINDOW_SIZE;
const PREV_MASK: usize = PREV_SIZE - 1;

/// Multiplicative hash of the low three bytes of `v` (its top byte is
/// shifted out), indexing the three-byte table.
#[inline(always)]
fn hash24(v: u32) -> usize {
    ((v << 8).wrapping_mul(0x9E37_79B1) >> (32 - HASH3_BITS)) as usize & (HASH3_SIZE - 1)
}

/// Multiplicative hash of the four bytes of `v`, indexing the chain heads.
#[inline(always)]
fn hash32(v: u32) -> usize {
    (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize & (HASH_SIZE - 1)
}

/// The three bytes at `window[rel..]`, little-endian; the caller
/// guarantees `rel + 3 <= window.len()`.
#[inline(always)]
fn load3(window: &[u8], rel: usize) -> u32 {
    u32::from(window[rel]) | (u32::from(window[rel + 1]) << 8) | (u32::from(window[rel + 2]) << 16)
}

/// Length of the common prefix of `a` and `b`, eight bytes at a time.
#[inline(always)]
fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut len = 0usize;
    for (ca, cb) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
        if diff != 0 {
            return len + (diff.trailing_zeros() / 8) as usize;
        }
        len += 8;
    }
    while len < n && a[len] == b[len] {
        len += 1;
    }
    len
}

/// Offset and mask of the quick-reject window for a current best of
/// `best_len` bytes: the four bytes ending at offset `best_len`, or the
/// first three while nothing has been found yet.
#[inline(always)]
fn scan_window(best_len: usize) -> (usize, u32) {
    if best_len >= 3 {
        (best_len - 3, u32::MAX)
    } else {
        (0, 0x00FF_FFFF)
    }
}

/// Little-endian `u32` at `s[i..i + 4]`, or 0 past the end (callers mask
/// such reads away).
#[inline(always)]
fn load4(s: &[u8], i: usize) -> u32 {
    match s.get(i..i + 4) {
        Some(b) => u32::from_le_bytes(b.try_into().unwrap()),
        None => 0,
    }
}

pub struct MatchFinder {
    /// `head[hash32]`: the latest position whose next four bytes have this
    /// hash, or NIL.
    head: Box<[u32; HASH_SIZE]>,
    /// `prev[pos & PREV_MASK]`: the position before `pos` on its chain.
    prev: Box<[u32; PREV_SIZE]>,
    /// `head3[hash24]`: the latest position whose next three bytes have
    /// this hash, or NIL.
    head3: Box<[u32; HASH3_SIZE]>,
}

impl MatchFinder {
    pub fn new() -> Self {
        Self {
            head: Box::new([NIL; HASH_SIZE]),
            prev: Box::new([NIL; PREV_SIZE]),
            head3: Box::new([NIL; HASH3_SIZE]),
        }
    }

    pub fn reset(&mut self) {
        self.head.fill(NIL);
        self.prev.fill(NIL);
        self.head3.fill(NIL);
    }

    /// Record a position from its first three bytes. The chains are keyed
    /// on four bytes, so this only feeds the three-byte table; use
    /// [`insert_range`](Self::insert_range), which sees the window.
    #[deprecated(note = "internal to the deflate64 encoder; use `insert_range`")]
    #[inline]
    pub fn insert(&mut self, abs_pos: u32, b0: u8, b1: u8, b2: u8) {
        let v = u32::from(b0) | (u32::from(b1) << 8) | (u32::from(b2) << 16);
        self.head3[hash24(v)] = abs_pos;
    }

    /// Splice `abs_pos` into the chain of `idx`; returns the old head.
    #[inline(always)]
    fn link(&mut self, idx: usize, abs_pos: u32) -> u32 {
        let old = self.head[idx];
        self.prev[(abs_pos as usize) & PREV_MASK] = old;
        self.head[idx] = abs_pos;
        old
    }

    /// Record the position `abs_pos` of `window[rel..]` (`rel + 3 <=
    /// window.len()`) and return the previous latest positions with the
    /// same hashes: of its four bytes (the chain head; NIL when only three
    /// bytes are left, which go on no chain) and of its three bytes.
    #[inline(always)]
    pub(crate) fn insert_at(&mut self, window: &[u8], rel: usize, abs_pos: u32) -> (u32, u32) {
        match window.get(rel..rel + 4) {
            Some(s) => {
                let v = u32::from_le_bytes(s.try_into().unwrap());
                let cand3 = core::mem::replace(&mut self.head3[hash24(v)], abs_pos);
                (self.link(hash32(v), abs_pos), cand3)
            }
            None => {
                let v = load3(window, rel);
                (NIL, core::mem::replace(&mut self.head3[hash24(v)], abs_pos))
            }
        }
    }

    /// Insert every position in `window[from..to]` that has three bytes
    /// available; `abs_base` is the absolute position of `window[0]`.
    #[inline]
    pub fn insert_range(&mut self, window: &[u8], from: usize, to: usize, abs_base: u64) {
        let to = to.min(window.len().saturating_sub(2));
        if from >= to {
            return;
        }
        let mut abs = (abs_base + from as u64) as u32;
        // Positions with four bytes available: one load each.
        let fast_end = to.min(window.len() - 3);
        if from < fast_end {
            for w in window[from..fast_end + 3].windows(4) {
                let v = u32::from_le_bytes(w.try_into().unwrap());
                self.head3[hash24(v)] = abs;
                self.link(hash32(v), abs);
                abs = abs.wrapping_add(1);
            }
        }
        for k in fast_end.max(from)..to {
            self.insert_at(window, k, abs);
            abs = abs.wrapping_add(1);
        }
    }

    /// Find the longest prior match for `window[rel..]`. Returns
    /// `Some((length, distance))` with `length ≥ MIN_MATCH`. The length is
    /// returned as `u32` because deflate64 matches can be up to 65538 bytes.
    ///
    /// Kept with its original signature only so this accidentally public
    /// item stays semver-compatible; the encoder uses `best_match`.
    #[deprecated(note = "internal to the deflate64 encoder; will become private")]
    #[inline]
    pub fn find_match(
        &self,
        window: &[u8],
        rel: usize,
        abs_pos: u32,
        have_good: bool,
        max_chain: usize,
        nice_match: usize,
    ) -> Option<(u32, u32)> {
        if rel + MIN_MATCH > window.len() {
            return None;
        }
        let (mut cand, cand3) = match window.get(rel..rel + 4) {
            Some(s) => {
                let v = u32::from_le_bytes(s.try_into().unwrap());
                (self.head[hash32(v)], self.head3[hash24(v)])
            }
            None => (NIL, self.head3[hash24(load3(window, rel))]),
        };
        if cand == abs_pos {
            // The caller inserted this position already.
            cand = self.prev[abs_pos as usize & PREV_MASK];
        }
        let cand3 = if cand3 == abs_pos { NIL } else { cand3 };
        let chain = if have_good { max_chain / 4 } else { max_chain };
        let (len, dist) = self.best_match(window, rel, abs_pos, cand, cand3, 0, chain, nice_match);
        (len != 0).then_some((len as u32, dist as u32))
    }

    /// Find the longest match for `window[rel..]` (absolute position
    /// `abs_pos`, `rel + MIN_MATCH <= window.len()`) longer than `floor`:
    /// the three-byte candidate `cand3` while nothing is pending (`floor`
    /// below [`MIN_MATCH`]) and it lies within [`MAX_DIST3`], then at most
    /// `max_chain` links of the chain from `cand` (both as returned by
    /// [`insert_at`](Self::insert_at)). The search stops at a match of
    /// `nice_match` bytes. Returns `(length, distance)`, `(0, 0)` when
    /// nothing longer than `floor` (and at least `MIN_MATCH`) was found.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn best_match(
        &self,
        window: &[u8],
        rel: usize,
        abs_pos: u32,
        cand: u32,
        cand3: u32,
        floor: usize,
        max_chain: usize,
        nice_match: usize,
    ) -> (usize, usize) {
        let mut best = (0, 0);
        let mut floor = floor;
        if floor < MIN_MATCH {
            // NIL and positions not behind `rel` give a distance of 0 or
            // one beyond the limit. The window keeps the history behind
            // `rel` the finder can reach, so `rel` bounds the distance.
            let dist = abs_pos.wrapping_sub(cand3);
            if dist.wrapping_sub(1) < MAX_DIST3.min(rel as u32) {
                let cpos = rel - dist as usize;
                let max_len = MAX_MATCH.min(window.len() - rel);
                let len = common_prefix(&window[cpos..cpos + max_len], &window[rel..rel + max_len]);
                if len >= MIN_MATCH {
                    if len >= nice_match.min(max_len) {
                        return (len, dist as usize);
                    }
                    best = (len, dist as usize);
                    floor = len;
                }
            }
        }
        // The chains find four bytes or more.
        let max_dist = WINDOW_SIZE.min(abs_pos as usize) as u32;
        if abs_pos.wrapping_sub(cand).wrapping_sub(1) < max_dist {
            let (len, dist) = self.longest_from(
                window,
                rel,
                abs_pos,
                cand,
                floor.max(MIN_MATCH),
                max_chain,
                nice_match,
            );
            if len != 0 {
                best = (len, dist);
            }
        }
        best
    }

    /// Find the longest match for `window[rel..]` (absolute position
    /// `abs_pos`, `rel + MIN_MATCH <= window.len()`) longer than `floor`,
    /// walking at most `max_chain` links of the hash chain from `cand`.
    /// The search stops at a match of `nice_match` bytes. Returns
    /// `(length, distance)`, `(0, 0)` when nothing longer than `floor` (and
    /// at least `MIN_MATCH`) was found.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn longest_from(
        &self,
        window: &[u8],
        rel: usize,
        abs_pos: u32,
        mut cand: u32,
        floor: usize,
        max_chain: usize,
        nice_match: usize,
    ) -> (usize, usize) {
        // The window keeps the full history behind `rel` the finder can
        // reach, so `rel` bounds the distance as well.
        let max_dist = WINDOW_SIZE.min(abs_pos as usize).min(rel) as u32;
        let max_len = MAX_MATCH.min(window.len() - rel);
        let nice = nice_match.min(max_len);
        let cur_bytes = &window[rel..rel + max_len];

        // Only a match longer than `floor` is of use to the caller.
        let mut best_len: usize = floor.max(MIN_MATCH - 1);
        if best_len >= max_len {
            return (0, 0);
        }
        let mut best_dist: usize = 0;
        let mut chain_left = max_chain;
        // Quick reject: a candidate can only beat the current best if the
        // four bytes ending at offset `best_len` match too (the first
        // three while nothing has been found; a window too short for a
        // fourth byte compares nothing).
        let (mut scan_off, mut scan_mask) = scan_window(best_len);
        if max_len < 4 {
            scan_mask = 0;
        }
        let mut scan_end = load4(window, rel + scan_off) & scan_mask;

        while chain_left > 0 {
            // NIL and not-yet-behind-us entries give a distance of 0 or one
            // beyond `max_dist`, ending the walk like a too-far one.
            let dist = abs_pos.wrapping_sub(cand);
            if dist.wrapping_sub(1) >= max_dist {
                break;
            }
            let next = self.prev[cand as usize & PREV_MASK];
            let cpos = rel - dist as usize;
            if load4(window, cpos + scan_off) & scan_mask == scan_end {
                let len = common_prefix(&window[cpos..cpos + max_len], cur_bytes);
                if len > best_len {
                    best_len = len;
                    best_dist = dist as usize;
                    if len >= nice {
                        break;
                    }
                    (scan_off, scan_mask) = scan_window(best_len);
                    scan_end = load4(window, rel + scan_off) & scan_mask;
                }
            }
            chain_left -= 1;
            cand = next;
        }

        if best_dist != 0 {
            (best_len, best_dist)
        } else {
            (0, 0)
        }
    }
}

impl Default for MatchFinder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    /// `seq`, then `gap - seq.len()` bytes with the top bit set (so none
    /// is part of a match of `seq`), then `seq` again but its last byte;
    /// and the position of that second copy.
    fn two_copies(seq: &[u8], gap: usize) -> (Vec<u8>, usize) {
        let mut w = seq.to_vec();
        w.extend((seq.len()..gap).map(|i| 0x80 | (i as u32).wrapping_mul(2_654_435_761) as u8));
        let rel = w.len();
        w.extend_from_slice(&seq[..seq.len() - 1]);
        w.push(b'#');
        (w, rel)
    }

    /// Insert everything before `rel`, then search at `rel` as the encoder
    /// does.
    fn search(w: &[u8], rel: usize) -> (usize, usize) {
        let mut mf = MatchFinder::new();
        mf.insert_range(w, 0, rel, 0);
        let (cand, cand3) = mf.insert_at(w, rel, rel as u32);
        mf.best_match(w, rel, rel as u32, cand, cand3, 0, 128, 128)
    }

    #[test]
    fn three_byte_matches_only_near() {
        for (gap, want) in [(100usize, (3, 100)), (4096, (3, 4096)), (4097, (0, 0))] {
            let (w, rel) = two_copies(b"xyzA", gap);
            assert_eq!(search(&w, rel), want, "gap {gap}");
        }
    }

    #[test]
    fn longer_matches_across_the_window() {
        for (gap, want) in [
            (100usize, (4, 100)),
            (40_000, (4, 40_000)),
            (65_536, (4, 65_536)),
        ] {
            let (w, rel) = two_copies(b"wxyzA", gap);
            assert_eq!(search(&w, rel), want, "gap {gap}");
        }
        let (w, rel) = two_copies(b"wxyzA", 65_537);
        assert_eq!(search(&w, rel), (0, 0));
    }
}
