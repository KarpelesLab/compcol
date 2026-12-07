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

/// The hash of [`HashChain`], before masking.
#[inline(always)]
fn hash3(b0: u8, b1: u8, b2: u8) -> usize {
    ((b0 as u32).wrapping_mul(2_654_435_761)
        ^ (b1 as u32).wrapping_mul(2_246_822_519)
        ^ (b2 as u32).wrapping_mul(3_266_489_917)) as usize
}

// ─── hash chain ───────────────────────────────────────────────────────────

/// Bucket count floor for [`HashChain`].
const HC_HASH_MIN_BITS: u32 = 14;

/// Fewest buckets of a [`HashChain`] head table sized to its input.
const HC_HEAD_MIN_BITS: u32 = 12;

/// Sliding-window 3-byte hash-chain match finder.
///
/// `prev` is a ring of `prev.len()` slots indexed `pos & prev_mask`, sized
/// larger than `dict_size + MAX_MATCH_LEN` so every legally reachable link
/// (distance ≤ `dict_size`) is still intact. The hash is sized to the same
/// window (`hash_mask`) so chains stay short on incompressible input.
///
/// A finder made for an input known to be small ([`Self::new_sized`]) has a
/// head table sized to that input rather than to the hash, so that it
/// touches a few pages rather than tens of MiB of buckets scattered by the
/// hash. Such a table buckets by the hash's low bits, so its chains are
/// supersets of the full-size table's, in the same (newest first) order,
/// and a walk skips (without counting them) the links to another full
/// hash: every walk visits exactly the candidates the full-size table
/// gives, and the output does not depend on the table's size. Should more
/// input come than expected, the table grows to the full size, each chain
/// split into those of the buckets it becomes.
pub(crate) struct HashChain {
    head: Vec<u32>,
    head_mask: usize,
    /// Mask of the full hash (and of the full-size head table).
    hash_mask: usize,
    /// Inserting this position (or a later one) grows the head table to
    /// the full size (`u64::MAX` once it is).
    grow_at: u64,
    prev: Vec<u32>,
    prev_mask: usize,
}

impl HashChain {
    /// A finder covering `dict_size` (capped by `cap_hint` when the total
    /// input is known to be smaller).
    pub(crate) fn new(dict_size: u32, cap_hint: usize) -> Self {
        Self::new_sized(dict_size, cap_hint, usize::MAX)
    }

    /// [`Self::new`] (the same hash, so the same matches), for an input
    /// expected to have about `len` positions: the head table is no larger
    /// than twice that.
    pub(crate) fn new_sized(dict_size: u32, cap_hint: usize, len: usize) -> Self {
        let needed = (dict_size as usize)
            .saturating_add(MAX_MATCH_LEN as usize)
            .saturating_add(2);
        let want = needed.min(cap_hint.max(1));
        let cap = want.max(1).next_power_of_two();
        let hash_bits = cap.trailing_zeros().clamp(HC_HASH_MIN_BITS, 24);
        let len_bits = len
            .checked_next_power_of_two()
            .map_or(usize::BITS, |n| n.trailing_zeros());
        let head_bits = (len_bits + 1).clamp(HC_HEAD_MIN_BITS, hash_bits);
        Self {
            head: vec![0; 1 << head_bits],
            head_mask: (1 << head_bits) - 1,
            hash_mask: (1 << hash_bits) - 1,
            grow_at: if head_bits == hash_bits {
                u64::MAX
            } else {
                1 << head_bits
            },
            prev: vec![0; cap],
            prev_mask: cap - 1,
        }
    }

    /// The full hash of the three bytes at `win[i..]`.
    #[inline]
    fn hash(&self, win: &[u8], i: usize) -> usize {
        hash3(win[i], win[i + 1], win[i + 2]) & self.hash_mask
    }

    /// Splice absolute position `pos` into its chain. No-op if fewer than
    /// three bytes follow in the window.
    #[inline]
    pub(crate) fn insert(&mut self, win: &[u8], base: u64, pos: u64) {
        let i = (pos - base) as usize;
        let Some(&[b0, b1, b2]) = win.get(i..).and_then(|t| t.first_chunk()) else {
            return;
        };
        if pos >= self.grow_at {
            self.grow(win, base, pos);
        }
        let b = hash3(b0, b1, b2) & self.head_mask;
        self.prev[pos as usize & self.prev_mask] = self.head[b];
        self.head[b] = stored(pos);
    }

    /// Replace the head table by the full-size one before `pos` is
    /// inserted, splitting every chain of the old one into those of the
    /// buckets it becomes (old bucket `b` becomes the buckets
    /// `b + k * old_len`). Positions before the window or further back than
    /// the ring, out of any walk's reach, are left out.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, win: &[u8], base: u64, pos: u64) {
        let old_bits = (self.head_mask + 1).trailing_zeros();
        let mask = self.hash_mask;
        let old = core::mem::replace(&mut self.head, vec![0u32; mask + 1]);
        let cur_s = stored(pos);
        let reach = (self.prev.len() as u64).min(pos - base);
        let parts = (mask + 1) >> old_bits;
        // The newest and oldest (so far) position of each part, stored.
        let mut first = vec![0u32; parts];
        let mut last = vec![0u32; parts];
        // A lightly loaded table: skip runs of empty buckets wholesale.
        for (c, chunk) in old.chunks(16).enumerate() {
            if chunk.iter().fold(0, |a, &x| a | x) == 0 {
                continue;
            }
            for (j, &h) in chunk.iter().enumerate() {
                if h == 0 {
                    continue;
                }
                let b = c * 16 + j;
                let mut s = h;
                let mut prev_d = 0u64;
                while s != 0 {
                    let d = cur_s.wrapping_sub(s) as u64;
                    // Distances grow along a chain; anything else is stale.
                    if d <= prev_d || d > reach {
                        break;
                    }
                    prev_d = d;
                    let p = pos - d;
                    let slot = p as usize & self.prev_mask;
                    let next = self.prev[slot];
                    let i = (p - base) as usize;
                    let Some(&[b0, b1, b2]) = win.get(i..).and_then(|t| t.first_chunk()) else {
                        break;
                    };
                    let k = (hash3(b0, b1, b2) & mask) >> old_bits;
                    if last[k] == 0 {
                        first[k] = s;
                    } else {
                        self.prev[(last[k] as usize).wrapping_sub(1) & self.prev_mask] = s;
                    }
                    last[k] = s;
                    s = next;
                }
                for k in 0..parts {
                    if last[k] != 0 {
                        self.head[b + (k << old_bits)] = first[k];
                        self.prev[(last[k] as usize).wrapping_sub(1) & self.prev_mask] = 0;
                        last[k] = 0;
                    }
                }
            }
        }
        self.head_mask = mask;
        self.grow_at = u64::MAX;
    }

    /// The longest match at `pos` (greedy use): `(len, dist0based)`.
    #[inline]
    pub(crate) fn find_longest(
        &self,
        win: &[u8],
        base: u64,
        pos: u64,
        dict_size: u32,
        max_chain: usize,
        nice_match: u32,
    ) -> Option<(u32, u32)> {
        if self.head_mask != self.hash_mask {
            self.find_longest_in::<false>(win, base, pos, dict_size, max_chain, nice_match)
        } else {
            self.find_longest_in::<true>(win, base, pos, dict_size, max_chain, nice_match)
        }
    }

    /// [`Self::find_longest`]; `EXACT`: the head table is full-size.
    fn find_longest_in<const EXACT: bool>(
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
        let h = self.hash(win, pi);
        let mut s = self.head[h & self.head_mask];
        let mut steps = 0usize;
        while steps < max_chain {
            let Some(dist) = delta(cur_s, s, max_dist) else {
                break;
            };
            let ci = pi - dist;
            if !EXACT && self.hash(win, ci) != h {
                // A link of a smaller table's chain to another full hash:
                // not a candidate the full-size table would give.
                s = self.prev[(pos - dist as u64) as usize & self.prev_mask];
                continue;
            }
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
/// `son` holds two links per position in a ring of `cyc_mask + 1` slots (a
/// power of two; a position's slot is the low bits of its stored form, see
/// [`stored`]): the position's left (smaller strings) and right (larger
/// strings) subtrees. Matches reach at most `max_back` bytes back, less than
/// the ring size, so every reachable node is intact. Positions must be fed
/// in order: [`find`](Self::find) and
/// [`skip_to`](Self::skip_to) insert every position up to the one asked for.
pub(crate) struct BinTree {
    hash3: Vec<u32>,
    hash4: Vec<u32>,
    hash4_shift: u32,
    /// `2 * (cyc_mask + 1)` links.
    son: Vec<u32>,
    cyc_mask: usize,
    /// Longest distance looked at: below the ring size and the dictionary.
    max_back: usize,
    /// Absolute position the next insertion is for.
    next: u64,
    /// Tree nodes visited per search.
    depth: u32,
    /// Compare no further than this (the longest match found is then
    /// extended to `MAX_MATCH_LEN`).
    nice: u32,
    /// See [`thin_skips`](Self::thin_skips).
    skip_keep: Option<u64>,
    /// Walks so far; every [`SAMPLE_EVERY`]th is a sampling one.
    walks: u32,
    /// Over the sampling walks since the walk kind was last chosen: nodes
    /// passed, and those passed on the same side as the one before.
    sample_nodes: u32,
    sample_same: u32,
    /// Walk with branches (see [`Self::walk_fast`]).
    branchy: bool,
}

/// One walk in this many is a sampling one (see [`BinTree::walk_fast`]).
const SAMPLE_EVERY: u32 = 64;

/// Nodes the sampling walks pass before the walk kind is chosen again.
const SAMPLE_NODES: u32 = 4096;

/// [`BinTree::walk_fast`] kinds.
const WALK_SELECT: u8 = 0;
const WALK_BRANCHY: u8 = 1;
const WALK_SAMPLE: u8 = 2;

/// Offsets the tree walk compares at are below `MAX_MATCH_LEN`, so masking
/// them with this (a power of two above it, less one) changes none of them.
const OFFSET_MASK: usize = 511;

/// Bytes of a string the tree walk reads (from its start): an eight-byte
/// word at any masked offset.
const RUN: usize = OFFSET_MASK + 1 + 8;

/// The eight bytes of `s` from `i` (masked, so in bounds without a check),
/// as a big-endian word.
#[inline(always)]
fn word(s: &[u8; RUN], i: usize) -> u64 {
    let i = i & OFFSET_MASK;
    let mut b = [0u8; 8];
    b.copy_from_slice(&s[i..i + 8]);
    u64::from_be_bytes(b)
}

impl BinTree {
    /// A finder for distances up to `dict_size` (capped by `cap_hint` when
    /// the total input is known to be smaller), visiting at most `depth`
    /// tree nodes per position and comparing up to `nice` bytes.
    pub(crate) fn new(dict_size: u32, cap_hint: usize, depth: u32, nice: u32) -> Self {
        let span = (dict_size as usize).min(cap_hint.max(1));
        // The ring: the span rounded up to a power of two (the dictionary
        // sizes of the presets are powers of two already). A slot is only
        // touched when a position lands on it.
        let cyc = span.next_power_of_two();
        let bits4 = (span.next_power_of_two().trailing_zeros().saturating_sub(1)).clamp(16, 24);
        Self {
            hash3: vec![0; 1 << HASH3_BITS],
            hash4: vec![0; 1 << bits4],
            hash4_shift: 32 - bits4,
            son: vec![0; 2 * cyc],
            cyc_mask: cyc - 1,
            max_back: (cyc - 1).min(dict_size as usize),
            next: 0,
            depth: depth.max(1),
            nice: nice.clamp(MATCH_LEN_MIN + 2, MAX_MATCH_LEN),
            skip_keep: None,
            walks: 0,
            sample_nodes: 0,
            sample_same: 0,
            branchy: false,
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
        }
        if let Some(keep) = self.skip_keep
            && pos.saturating_sub(self.next) > 4 * keep
        {
            let head_end = self.next + keep;
            while self.next < head_end {
                let p = self.next;
                self.step::<false>(win, base, p, &mut Vec::new());
            }
            self.next = pos - keep;
        }
        while self.next < pos {
            let p = self.next;
            self.step::<false>(win, base, p, &mut Vec::new());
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
        self.step::<true>(win, base, pos, out)
    }

    /// Insert `pos == self.next`, collecting matches when `COLLECT`.
    #[inline(always)]
    fn step<const COLLECT: bool>(
        &mut self,
        win: &[u8],
        base: u64,
        pos: u64,
        out: &mut Vec<(u32, u32)>,
    ) -> u32 {
        let pi = (pos - base) as usize;
        self.next += 1;
        let avail = win.len().saturating_sub(pi);
        let Some(head) = win.get(pi..).and_then(|w| w.first_chunk::<4>()) else {
            return 0;
        };
        let v = u32::from_le_bytes(*head);
        let h3 = ((v & 0xFF_FFFF).wrapping_mul(HASH_MUL) >> (32 - HASH3_BITS)) as usize;
        let h4 = (v.wrapping_mul(HASH_MUL) >> self.hash4_shift) as usize;

        let cur_s = stored(pos);
        let max_dist = pi.min(self.max_back);
        let max_len = (MAX_MATCH_LEN as usize).min(avail);
        let len_limit = (self.nice as usize).min(max_len);

        let s3 = core::mem::replace(&mut self.hash3[h3], cur_s);
        let root = core::mem::replace(&mut self.hash4[h4], cur_s);

        let mut best = 0usize;
        // The nearest position sharing the first three bytes: the tree only
        // holds four-byte matches. (Two-byte matches are not looked for; at
        // any real distance they cost about as much as the two literals.)
        if COLLECT && let Some(d) = delta(cur_s, s3, max_dist) {
            let l = match_len_at(win, pi - d, pi, len_limit) as usize;
            if l >= 3 {
                best = l;
                push_match(out, l as u32, (d - 1) as u32);
            }
        }

        let walk = Walk {
            pi,
            cur_s,
            max_dist,
            len_limit,
            root,
            depth: self.depth,
        };
        if let Some(cur) = win.get(pi..).and_then(|w| w.first_chunk::<RUN>()) {
            // (A match must be 3 bytes long at least; `best` is 0 or that.)
            let best0 = best.max(2);
            self.walks = self.walks.wrapping_add(1);
            let longest = if self.walks.is_multiple_of(SAMPLE_EVERY) {
                self.walk_fast::<COLLECT, WALK_SAMPLE>(win, cur, &walk, best0, out)
            } else if self.branchy {
                self.walk_fast::<COLLECT, WALK_BRANCHY>(win, cur, &walk, best0, out)
            } else {
                self.walk_fast::<COLLECT, WALK_SELECT>(win, cur, &walk, best0, out)
            };
            if longest > 2 {
                best = longest;
            }
        } else {
            best = self.walk_tail::<COLLECT>(win, &walk, best, out);
        }

        if !COLLECT {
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

    /// The tree walk: inserts the position as the new root of its bucket,
    /// splitting the old tree into the strings below and above it, and
    /// reports the matches met on the way (longer than `best`).
    ///
    /// `cur` is the position's string, [`RUN`] bytes of it; every string
    /// compared to it starts earlier in `win`, so has as many. The common
    /// prefix is measured eight bytes at a time, as big-endian words, so
    /// the first differing word also orders the strings.
    ///
    /// Three kinds of walk, all with the same outcome:
    /// - [`WALK_SELECT`] applies the side a node goes to with selects: on
    ///   most data it is a coin toss, which a branch would mispredict, and
    ///   the stalls on the serialised loads cost less;
    /// - [`WALK_BRANCHY`] first compares the byte at the bounds' common
    ///   prefix and branches on the side: on some data (XML, for one) the
    ///   strings mostly part right there and the side mostly repeats, a
    ///   branch is mostly right, and the walk runs ahead of its loads;
    /// - [`WALK_SAMPLE`] is the first one counting how often the side
    ///   repeats, from which the other walks are chosen between.
    #[inline(never)]
    fn walk_fast<const COLLECT: bool, const KIND: u8>(
        &mut self,
        win: &[u8],
        cur: &[u8; RUN],
        w: &Walk,
        mut best: usize,
        out: &mut Vec<(u32, u32)>,
    ) -> usize {
        let son = &mut self.son[..];
        let cyc_mask = self.cyc_mask;
        let (pi, cur_s, len_limit, max_dist) = (w.pi, w.cur_s, w.len_limit, w.max_dist);
        // Where the next smaller / larger node hangs.
        let mut ptr1 = 2 * (cur_s as usize & cyc_mask);
        let mut ptr0 = ptr1 + 1;
        // Common prefix with the larger / smaller bound so far.
        let mut len0 = 0usize;
        let mut len1 = 0usize;
        let mut s = w.root;
        let mut depth = w.depth;
        // (`WALK_SAMPLE`.)
        let (mut nodes, mut same, mut last) = (0u32, 0u32, false);
        let result = loop {
            let d = cur_s.wrapping_sub(s) as usize;
            // `s` empty, or not within `1..=max_dist`, or out of steps.
            if (s == 0) | (d.wrapping_sub(1) >= max_dist) | (depth == 0) {
                son[ptr0] = 0;
                son[ptr1] = 0;
                break best;
            }
            depth -= 1;
            let pair = 2 * (s as usize & cyc_mask);
            // The node's links, read before the compare that picks one.
            let (lo, hi) = (son[pair], son[pair + 1]);
            let Some(theirs) = win.get(pi - d..).and_then(|w| w.first_chunk::<RUN>()) else {
                // (Unreachable: the node's string starts before `cur`.)
                son[ptr0] = 0;
                son[ptr1] = 0;
                break best;
            };
            // Both bounds share the first `min` bytes with the node (which
            // lies between them), and both are below `len_limit`: compare
            // from there.
            let mut len = len0.min(len1);
            if KIND == WALK_BRANCHY {
                let (tb, cb) = (theirs[len & OFFSET_MASK], cur[len & OFFSET_MASK]);
                if tb != cb {
                    // Parting right there, the node's prefix is no longer
                    // than a bound's: no match.
                    if tb < cb {
                        son[ptr1] = s;
                        ptr1 = pair + 1;
                        len1 = len;
                        s = hi;
                    } else {
                        son[ptr0] = s;
                        ptr0 = pair;
                        len0 = len;
                        s = lo;
                    }
                    continue;
                }
            }
            let (mut a, mut b);
            loop {
                (a, b) = (word(theirs, len), word(cur, len));
                if a != b {
                    break;
                }
                len += 8;
                if len >= len_limit {
                    break;
                }
            }
            let k = (a ^ b).leading_zeros() as usize;
            // (With `a == b`, `len` is past `len_limit` already.)
            len = (len + (k >> 3)).min(len_limit);
            if COLLECT && len > best {
                best = len;
                push_match(out, len as u32, (d - 1) as u32);
            }
            if len == len_limit {
                // Same string as far as we look: the position takes over the
                // node's place (and subtrees) in the tree.
                son[ptr1] = lo;
                son[ptr0] = hi;
                break best;
            }
            // Hang the node on the side its string is on, and go on into
            // its subtree towards the position's string.
            let lt = a < b;
            if KIND == WALK_BRANCHY {
                if lt {
                    son[ptr1] = s;
                    ptr1 = pair + 1;
                    len1 = len;
                    s = hi;
                } else {
                    son[ptr0] = s;
                    ptr0 = pair;
                    len0 = len;
                    s = lo;
                }
                continue;
            }
            if KIND == WALK_SAMPLE {
                nodes += 1;
                same += (lt == last) as u32;
                last = lt;
            }
            son[if lt { ptr1 } else { ptr0 }] = s;
            let next = pair + lt as usize;
            ptr1 = if lt { next } else { ptr1 };
            ptr0 = if lt { ptr0 } else { next };
            len1 = if lt { len } else { len1 };
            len0 = if lt { len0 } else { len };
            s = if lt { hi } else { lo };
        };
        if KIND == WALK_SAMPLE {
            self.sample(nodes, same);
        }
        result
    }

    /// Count a sampling walk's nodes, and once enough are in, choose the
    /// walk: branches when the side repeats often enough to be guessed.
    #[cold]
    fn sample(&mut self, nodes: u32, same: u32) {
        self.sample_nodes += nodes;
        self.sample_same += same;
        if self.sample_nodes >= SAMPLE_NODES {
            // (Around 0.8 on XML; 0.5-0.65 on code, text and binaries.)
            self.branchy = self.sample_same as u64 * 4 > self.sample_nodes as u64 * 3;
            self.sample_nodes = 0;
            self.sample_same = 0;
        }
    }

    /// [`Self::walk_fast`] near the end of `win`, comparing byte by byte.
    #[inline(never)]
    fn walk_tail<const COLLECT: bool>(
        &mut self,
        win: &[u8],
        w: &Walk,
        mut best: usize,
        out: &mut Vec<(u32, u32)>,
    ) -> usize {
        let son = &mut self.son[..];
        let cyc_mask = self.cyc_mask;
        let (pi, len_limit) = (w.pi, w.len_limit);
        let mut ptr1 = 2 * (w.cur_s as usize & cyc_mask);
        let mut ptr0 = ptr1 + 1;
        let mut len0 = 0usize;
        let mut len1 = 0usize;
        let mut s = w.root;
        let mut depth = w.depth;
        loop {
            let Some(d) = delta(w.cur_s, s, w.max_dist).filter(|_| depth > 0) else {
                son[ptr0] = 0;
                son[ptr1] = 0;
                return best;
            };
            depth -= 1;
            let pair = 2 * (s as usize & cyc_mask);
            let ci = pi - d;
            let mut len = len0.min(len1);
            if win[ci + len] == win[pi + len] {
                len = match_len_from(win, ci, pi, len + 1, len_limit) as usize;
                if COLLECT && len > best && len >= 3 {
                    best = len;
                    push_match(out, len as u32, (d - 1) as u32);
                }
                if len >= len_limit {
                    son[ptr1] = son[pair];
                    son[ptr0] = son[pair + 1];
                    return best;
                }
            }
            if win[ci + len] < win[pi + len] {
                son[ptr1] = s;
                ptr1 = pair + 1;
                s = son[ptr1];
                len1 = len;
            } else {
                son[ptr0] = s;
                ptr0 = pair;
                s = son[ptr0];
                len0 = len;
            }
        }
    }
}

/// What a tree walk needs to know about the position it inserts.
struct Walk {
    /// Its index in the window.
    pi: usize,
    /// Its stored form.
    cur_s: u32,
    /// Longest distance to look at.
    max_dist: usize,
    /// Compare no further.
    len_limit: usize,
    /// The bucket's previous root.
    root: u32,
    /// Nodes to visit at most.
    depth: u32,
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

    /// A hash chain sized for a small input finds exactly what the
    /// full-size one does, before and after it grows (fed far more than it
    /// was sized for), through a sliding window.
    #[test]
    fn sized_hash_chain_matches_full_size() {
        let mut win = data(300_000);
        // Some incompressible stretches, for long superset chains.
        let mut r = 1u32;
        for b in &mut win[100_000..140_000] {
            r = r.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (r >> 24) as u8;
        }
        for (dict, len) in [(1u32 << 16, 1000usize), (1 << 20, 5000), (1 << 22, 70_000)] {
            let cap_hint = dict as usize + 1_000_000;
            let mut full = HashChain::new(dict, cap_hint);
            let mut small = HashChain::new_sized(dict, cap_hint, len);
            assert!(small.head.len() < full.head.len());
            // The window keeps the last 2 * dict bytes or so, like the
            // encoders do.
            let mut base = 0u64;
            for pos in 0..win.len() as u64 {
                if pos - base > 2 * dict as u64 + 1000 {
                    base = pos - dict as u64 - 500;
                }
                let w = &win[base as usize..];
                for chain in [1usize, 4, 48] {
                    assert_eq!(
                        full.find_longest(w, base, pos, dict, chain, 64),
                        small.find_longest(w, base, pos, dict, chain, 64),
                        "dict {dict} len {len} pos {pos} chain {chain}"
                    );
                }
                full.insert(w, base, pos);
                small.insert(w, base, pos);
            }
            assert_eq!(small.head.len(), full.head.len());
        }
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
