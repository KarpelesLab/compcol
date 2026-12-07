//! Hash-chain LZ77 match finder used by the deflate64 encoder.
//!
//! Structurally identical to the deflate match finder, but parameterised
//! to deflate64's 64 KiB window and 65538-byte maximum match. The `prev`
//! ring is sized to the window so any in-window absolute position maps
//! uniquely.

use alloc::boxed::Box;

use super::tables::{MAX_MATCH, MIN_MATCH, WINDOW_SIZE};

pub const HASH_BITS: u32 = 16;
pub const HASH_SIZE: usize = 1 << HASH_BITS;

/// Sentinel value meaning "no entry".
pub(crate) const NIL: u32 = u32::MAX;

/// Size of the `prev` ring buffer. Must be a power of two ≥ WINDOW_SIZE so
/// any in-window absolute position maps uniquely.
pub const PREV_SIZE: usize = WINDOW_SIZE;
const PREV_MASK: usize = PREV_SIZE - 1;

/// Multiplicative hash of three bytes, spread over the top `HASH_BITS`
/// bits (like the deflate match finder's).
#[inline(always)]
fn hash3(b0: u8, b1: u8, b2: u8) -> u32 {
    let v = (b0 as u32) | (b1 as u32) << 8 | (b2 as u32) << 16;
    hash24(v) as u32
}

/// [`hash3`] of the low three bytes of `v` (its top byte is shifted out).
#[inline(always)]
fn hash24(v: u32) -> usize {
    ((v << 8).wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize & (HASH_SIZE - 1)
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
    head: Box<[u32; HASH_SIZE]>,
    prev: Box<[u32; PREV_SIZE]>,
}

impl MatchFinder {
    pub fn new() -> Self {
        Self {
            head: Box::new([NIL; HASH_SIZE]),
            prev: Box::new([NIL; PREV_SIZE]),
        }
    }

    pub fn reset(&mut self) {
        for h in self.head.iter_mut() {
            *h = NIL;
        }
        for p in self.prev.iter_mut() {
            *p = NIL;
        }
    }

    #[inline]
    pub fn insert(&mut self, abs_pos: u32, b0: u8, b1: u8, b2: u8) {
        let h = hash3(b0, b1, b2);
        let idx = (h as usize) & (HASH_SIZE - 1);
        self.prev[(abs_pos as usize) & PREV_MASK] = self.head[idx];
        self.head[idx] = abs_pos;
    }

    /// Hash of the three bytes at `window[rel..]` (the same as [`hash3`]
    /// of them); the caller guarantees `rel + 3 <= window.len()`.
    #[inline(always)]
    fn hash_at(window: &[u8], rel: usize) -> usize {
        let v = match window.get(rel..rel + 4) {
            Some(s) => u32::from_le_bytes(s.try_into().unwrap()),
            None => {
                u32::from(window[rel])
                    | (u32::from(window[rel + 1]) << 8)
                    | (u32::from(window[rel + 2]) << 16)
            }
        };
        hash24(v)
    }

    /// Splice `abs_pos` into the chain of `idx`; returns the old head.
    #[inline(always)]
    fn link(&mut self, idx: usize, abs_pos: u32) -> u32 {
        let old = self.head[idx];
        self.prev[(abs_pos as usize) & PREV_MASK] = old;
        self.head[idx] = abs_pos;
        old
    }

    /// Like [`insert`](Self::insert) for the three bytes at `window[rel..]`
    /// (`rel + 3 <= window.len()`), returning the previous chain head: the
    /// most recent earlier position with the same hash, or NIL.
    #[inline(always)]
    pub(crate) fn insert_at(&mut self, window: &[u8], rel: usize, abs_pos: u32) -> u32 {
        let idx = Self::hash_at(window, rel);
        self.link(idx, abs_pos)
    }

    /// Insert every position in `window[from..to]` that has three bytes
    /// available; `abs_base` is the absolute position of `window[0]`. The
    /// same as calling [`insert`](Self::insert) for each in turn.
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
                let idx = hash24(u32::from_le_bytes(w.try_into().unwrap()));
                self.link(idx, abs);
                abs = abs.wrapping_add(1);
            }
        }
        for k in fast_end.max(from)..to {
            self.insert_at(window, k, abs);
            abs = abs.wrapping_add(1);
        }
    }

    /// Whether the chain head `cand` returned by
    /// [`insert_at`](Self::insert_at) for `abs_pos` is a usable candidate:
    /// not NIL and within the window. [`longest_from`](Self::longest_from)
    /// stops at the first link out of reach, so it finds nothing otherwise.
    #[inline(always)]
    pub(crate) fn in_reach(abs_pos: u32, cand: u32) -> bool {
        let max_dist = WINDOW_SIZE.min(abs_pos as usize) as u32;
        abs_pos.wrapping_sub(cand).wrapping_sub(1) < max_dist
    }

    /// Find the longest prior match for `window[rel..]`. Returns
    /// `Some((length, distance))` with `length ≥ MIN_MATCH`. The length is
    /// returned as `u32` because deflate64 matches can be up to 65538 bytes.
    ///
    /// Kept with its original signature only so this accidentally public
    /// item stays semver-compatible; the encoder uses `longest_from`.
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
        let mut cand = self.head[Self::hash_at(window, rel)];
        if cand == abs_pos {
            // The caller inserted this position already.
            cand = self.prev[abs_pos as usize & PREV_MASK];
        }
        let chain = if have_good { max_chain / 4 } else { max_chain };
        let (len, dist) = self.longest_from(window, rel, abs_pos, cand, 0, chain, nice_match);
        (len != 0).then_some((len as u32, dist as u32))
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
