//! LZ77 match finders used by the brotli encoder: hash chains
//! ([`MatchFinder`]) for the low tiers and the optimal parse, and small
//! fixed-size hash buckets ([`BucketFinder`]) for the middle tiers.
//!
//! Same shape as the deflate encoder's match finder
//! (`crate::deflate::lz77`) but parameterised for brotli: minimum match
//! length 4 (deflate uses 3 to stay competitive at small windows;
//! brotli's minimum copy code is `2`, but back-references below 4 bytes
//! rarely beat encoding them as literals so we set our floor at 4),
//! and the maximum match length is capped by the largest representable
//! copy length 2118 + 2^24 — well above anything we'd find in a 16 KiB
//! search window.
//!
//! The window size is fixed at 64 KiB (WBITS=16, max-back-distance =
//! 65520) to match the encoder's choice of stream header.
//!
//! The match-finder's `MAX_CHAIN` (chain depth) and `NICE_MATCH` (early
//! exit threshold) are not compile-time constants — they're supplied by
//! the caller as a `FinderParams` and ultimately driven by the encoder's
//! quality knob.

use alloc::boxed::Box;

/// Minimum match length we'll consider — anything shorter is cheaper
/// as literals.
pub(crate) const MIN_MATCH: usize = 4;

/// Maximum match length we'll search for. Capped well below the
/// largest representable copy length (`COPY_BASE[23] + 2^24 ≈ 16M`)
/// to keep the inner loop fast on long matches; in practice 4096 is
/// plenty for our window size.
pub(crate) const MAX_MATCH: usize = 4096;

/// Maximum back-distance the encoder will consider (matches WBITS=16
/// less the 16-byte safety margin from §9.1).
pub(crate) const WINDOW_SIZE: usize = 65_520;

const HASH_BITS: u32 = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const NIL: u32 = u32::MAX;

/// Per-block buffer size — at most this many positions are tracked at
/// once. The encoder feeds a fresh `MatchFinder` per meta-block.
pub(crate) const BUFFER_SIZE: usize = 65_536;

/// Tuning knobs for the hash-chain probe. Lower numbers go faster and
/// produce larger output; higher numbers walk deeper and find longer
/// matches at higher cost.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FinderParams {
    /// Maximum number of hash-chain links the finder walks per probe.
    pub max_chain: usize,
    /// Length at which the finder stops looking for a longer candidate.
    pub nice_match: usize,
    /// When `true`, the encoder selects matches by [`find_match_cost`]
    /// (maximise bit gain — prefer closer/cheaper distances) instead of
    /// [`find_match`] (longest match). Distance coding dominates our
    /// output, so cost-aware selection meaningfully cuts distance extra
    /// bits at higher qualities.
    pub cost_match: bool,
    /// When non-zero, the greedy parser finds matches with a
    /// [`BucketFinder`] of this many ways (rounded up to a power of two)
    /// instead of the hash chains; `max_chain` is then unused.
    pub bucket_ways: usize,
}

pub(crate) struct MatchFinder {
    head: Box<[u32; HASH_SIZE]>,
    prev: Box<[u32; BUFFER_SIZE]>,
}

impl MatchFinder {
    pub(crate) fn new() -> Self {
        Self {
            head: Box::new([NIL; HASH_SIZE]),
            prev: Box::new([NIL; BUFFER_SIZE]),
        }
    }

    /// Reset the hash chains in place — cheaper than re-allocating a
    /// fresh `MatchFinder` between meta-blocks. (Only `head` needs to
    /// be cleared; `prev[pos]` is written before it is read.)
    pub(crate) fn reset(&mut self) {
        // Zeroing 32K * 4 = 128 KiB through `fill` lowers to a tight
        // memset; cheaper than re-allocating the boxes.
        self.head.fill(NIL);
    }

    /// Quick greedy LZ77 pass over `buffer` with a single candidate per
    /// hash bucket: returns whether the matches it finds cover more than
    /// `limit` bytes. Used to rule out incompressible blocks cheaply; it
    /// leaves the finder reset.
    pub(crate) fn match_bytes_exceed(&mut self, buffer: &[u8], limit: usize) -> bool {
        self.reset();
        let n = buffer.len();
        let mut covered = 0usize;
        let mut pos = 0usize;
        let mut exceeded = false;
        while pos + 8 <= n.min(BUFFER_SIZE) {
            let idx = hash4_at(buffer, pos) as usize & (HASH_SIZE - 1);
            let cand = self.head[idx];
            self.head[idx] = pos as u32;
            if cand != NIL && pos - cand as usize <= WINDOW_SIZE {
                let len = match_len_at(buffer, pos, pos - cand as usize);
                if len >= MIN_MATCH {
                    covered += len;
                    if covered > limit {
                        exceeded = true;
                        break;
                    }
                    pos += len;
                    continue;
                }
            }
            pos += 1;
        }
        self.reset();
        exceeded
    }

    /// Splice position `pos` into the hash chain for the 4 bytes at
    /// `buffer[pos..pos+4]`.
    #[inline]
    pub(crate) fn insert(&mut self, buffer: &[u8], pos: usize) {
        if pos + 4 > buffer.len() || pos >= BUFFER_SIZE {
            return;
        }
        let h = hash4_at(buffer, pos);
        let idx = (h as usize) & (HASH_SIZE - 1);
        self.prev[pos] = self.head[idx];
        self.head[idx] = pos as u32;
    }

    /// Collect distinct match candidates at `pos` for the optimal parse.
    ///
    /// Walks the hash chain and records every candidate that is *strictly
    /// longer* than all previous ones, pushing `(length, distance)` into
    /// `out`. The result is therefore a set of length/distance pairs with
    /// strictly increasing length; for any target length the shortest
    /// (hence usually closest) sufficient distance among them can be
    /// recovered by the caller. Returns the number of candidates written
    /// (capped at `out.len()`).
    ///
    /// Unlike [`find_match`] this keeps the chain entries that a
    /// longest-only search would discard — exactly the closer, cheaper
    /// distances the DP wants to price against the cost model.
    ///
    /// `prev_found` is what this returned for `pos - 1` (empty if
    /// unknown). It only saves work: a match of length `L` at distance `d`
    /// from `pos - 1` means the first `L - 1` bytes at distance `d` from
    /// `pos` are equal, so the comparison starts there. On runs and
    /// periodic data that turns a compare of up to `MAX_MATCH` bytes per
    /// position into a compare of one or two.
    pub(crate) fn find_matches(
        &self,
        buffer: &[u8],
        pos: usize,
        params: FinderParams,
        prev_found: &[(u32, u32)],
        out: &mut [(u32, u32)],
    ) -> usize {
        if out.is_empty() {
            return 0;
        }
        let buf_len = buffer.len();
        if pos + MIN_MATCH > buf_len {
            return 0;
        }
        let h = hash4_at(buffer, pos);
        let idx = (h as usize) & (HASH_SIZE - 1);
        let max_dist = WINDOW_SIZE.min(pos);
        let max_len = MAX_MATCH.min(buf_len - pos);
        if max_len < MIN_MATCH {
            return 0;
        }
        let nice = params.nice_match.min(max_len);
        let chain_cap = params.max_chain;
        let target = &buffer[pos..pos + max_len];

        let mut best_len: usize = MIN_MATCH - 1;
        let mut count = 0usize;

        let prev = &self.prev[..];
        let head = &self.head[..];
        let mut cur = head[idx];
        let mut steps = 0usize;
        while cur != NIL && steps < chain_cap {
            let cur_pos = cur as usize;
            if cur_pos >= pos {
                cur = prev[cur_pos];
                steps += 1;
                continue;
            }
            let dist = pos - cur_pos;
            if dist > max_dist {
                break;
            }
            // Only bother if this candidate could extend past best_len.
            if buffer[cur_pos + best_len] == target[best_len] {
                let cand = &buffer[cur_pos..cur_pos + max_len];
                let mut len = prev_found
                    .iter()
                    .find(|&&(_, d)| d as usize == dist)
                    .map_or(0, |&(l, _)| (l as usize).saturating_sub(1))
                    .min(max_len);
                while len + 8 <= max_len {
                    let a = u64::from_le_bytes([
                        cand[len],
                        cand[len + 1],
                        cand[len + 2],
                        cand[len + 3],
                        cand[len + 4],
                        cand[len + 5],
                        cand[len + 6],
                        cand[len + 7],
                    ]);
                    let b = u64::from_le_bytes([
                        target[len],
                        target[len + 1],
                        target[len + 2],
                        target[len + 3],
                        target[len + 4],
                        target[len + 5],
                        target[len + 6],
                        target[len + 7],
                    ]);
                    let diff = a ^ b;
                    if diff != 0 {
                        len += (diff.trailing_zeros() / 8) as usize;
                        break;
                    }
                    len += 8;
                }
                while len < max_len && cand[len] == target[len] {
                    len += 1;
                }
                if len > best_len {
                    best_len = len;
                    out[count] = (len as u32, dist as u32);
                    count += 1;
                    if count == out.len() || len >= nice {
                        break;
                    }
                }
            }
            cur = prev[cur_pos];
            steps += 1;
        }
        count
    }

    /// Find the longest prior occurrence of the bytes starting at `pos`.
    /// Returns Some((length, distance)) with length ≥ MIN_MATCH, or None.
    pub(crate) fn find_match(
        &self,
        buffer: &[u8],
        pos: usize,
        params: FinderParams,
    ) -> Option<(usize, usize)> {
        let buf_len = buffer.len();
        if pos + MIN_MATCH > buf_len {
            return None;
        }
        let h = hash4_at(buffer, pos);
        let idx = (h as usize) & (HASH_SIZE - 1);

        let max_dist = WINDOW_SIZE.min(pos);
        let max_len = MAX_MATCH.min(buf_len - pos);
        if max_len < MIN_MATCH {
            return None;
        }
        // Cap nice_match so the inner compare loop bails at the slice
        // end without needing a per-iteration bounds check on the tail.
        let nice = params.nice_match.min(max_len);
        let chain_cap = params.max_chain;
        // Slice view starting at `pos` — lets LLVM hoist a single
        // bounds check covering the whole comparison loop.
        let target = &buffer[pos..pos + max_len];

        let mut best_len: usize = 0;
        let mut best_dist: usize = 0;

        // Track the byte at `target[best_len]` separately so the
        // "tail byte mismatch" fast path is a single byte compare with
        // no slice indexing.
        let mut best_tail: u8 = 0;

        let prev = &self.prev[..];
        let head = &self.head[..];
        let mut cur = head[idx];
        let mut steps = 0usize;
        while cur != NIL && steps < chain_cap {
            let cur_pos = cur as usize;
            if cur_pos >= pos {
                // Stale chain entry (overran us); just keep walking.
                cur = prev[cur_pos];
                steps += 1;
                continue;
            }
            let dist = pos - cur_pos;
            if dist > max_dist {
                break;
            }

            // Fast reject: if we already have a match of length `best_len`,
            // the new candidate must match at least `target[best_len]` to
            // be a longer match.
            if best_len > 0 && buffer[cur_pos + best_len] != best_tail {
                cur = prev[cur_pos];
                steps += 1;
                continue;
            }

            // Compare candidate (`buffer[cur_pos..]`) against `target`.
            // `target` has length `max_len`, and the worst-case read is
            // `cur_pos + max_len - 1` < `pos + max_len` ≤ `buf_len`
            // so the candidate slice is also in-bounds.
            let cand = &buffer[cur_pos..cur_pos + max_len];
            let mut len = 0usize;
            // Unrolled 4-byte compare: hot text strides 4 bytes per
            // iteration on average. Each `<8>` LLVM lowers to a single
            // 64-bit load + xor + tzcnt on x86-64; well beyond a
            // bytewise compare's reach.
            while len + 8 <= max_len {
                // Read 8 bytes from each side; xor; first mismatch byte
                // is `tz/8`. We rely on slice access here so LLVM can
                // emit unaligned loads without an unsafe cast.
                let a = u64::from_le_bytes([
                    cand[len],
                    cand[len + 1],
                    cand[len + 2],
                    cand[len + 3],
                    cand[len + 4],
                    cand[len + 5],
                    cand[len + 6],
                    cand[len + 7],
                ]);
                let b = u64::from_le_bytes([
                    target[len],
                    target[len + 1],
                    target[len + 2],
                    target[len + 3],
                    target[len + 4],
                    target[len + 5],
                    target[len + 6],
                    target[len + 7],
                ]);
                let diff = a ^ b;
                if diff != 0 {
                    len += (diff.trailing_zeros() / 8) as usize;
                    break;
                }
                len += 8;
            }
            // Tail (< 8 bytes remaining).
            while len < max_len && cand[len] == target[len] {
                len += 1;
            }

            if len >= MIN_MATCH && len > best_len {
                best_len = len;
                best_dist = dist;
                if best_len >= nice {
                    break;
                }
                // Refresh the tail byte for the next iteration's fast
                // reject. `best_len < max_len` here because nice ≤ max_len
                // and we would have broken otherwise.
                if best_len < max_len {
                    best_tail = target[best_len];
                }
            }
            cur = prev[cur_pos];
            steps += 1;
        }

        if best_len >= MIN_MATCH {
            Some((best_len, best_dist))
        } else {
            None
        }
    }

    /// Cost-aware variant of [`find_match`]. Instead of returning the
    /// strictly longest match, it returns the match that maximises an
    /// approximate bit *gain*:
    ///
    /// ```text
    /// gain(len, dist) = len * VALUE_PER_BYTE - distance_cost(dist)
    /// ```
    ///
    /// where `distance_cost ≈ floor(log2(dist))` charges far distances for
    /// their extra bits. This makes the finder prefer a slightly shorter
    /// but much closer match when the closer distance is cheaper to code —
    /// the dominant cost in our output is distance extra bits, so trading a
    /// byte of length for a far smaller distance is frequently a net win.
    ///
    /// `VALUE_PER_BYTE` is tuned so a one-byte length sacrifice is accepted
    /// only when it saves at least that many distance bits.
    pub(crate) fn find_match_cost(
        &self,
        buffer: &[u8],
        pos: usize,
        params: FinderParams,
    ) -> Option<(usize, usize)> {
        const VALUE_PER_BYTE: i64 = 3;
        let buf_len = buffer.len();
        if pos + MIN_MATCH > buf_len {
            return None;
        }
        let h = hash4_at(buffer, pos);
        let idx = (h as usize) & (HASH_SIZE - 1);

        let max_dist = WINDOW_SIZE.min(pos);
        let max_len = MAX_MATCH.min(buf_len - pos);
        if max_len < MIN_MATCH {
            return None;
        }
        let nice = params.nice_match.min(max_len);
        let chain_cap = params.max_chain;
        let target = &buffer[pos..pos + max_len];

        let mut best_len: usize = 0;
        let mut best_dist: usize = 0;
        let mut best_gain: i64 = i64::MIN;

        let prev = &self.prev[..];
        let head = &self.head[..];
        let mut cur = head[idx];
        let mut steps = 0usize;
        while cur != NIL && steps < chain_cap {
            let cur_pos = cur as usize;
            if cur_pos >= pos {
                cur = prev[cur_pos];
                steps += 1;
                continue;
            }
            let dist = pos - cur_pos;
            if dist > max_dist {
                break;
            }
            // Cheap reject: the chain runs newest first, so this candidate
            // is no closer than the incumbent and costs at least as many
            // distance bits; it can only have a higher gain by being
            // longer, i.e. by matching the byte at `best_len`.
            if best_len > 0 {
                if best_len >= max_len {
                    break;
                }
                if buffer[cur_pos + best_len] != target[best_len] {
                    cur = prev[cur_pos];
                    steps += 1;
                    continue;
                }
            }
            let cand = &buffer[cur_pos..cur_pos + max_len];
            let mut len = 0usize;
            while len + 8 <= max_len {
                let a = u64::from_le_bytes([
                    cand[len],
                    cand[len + 1],
                    cand[len + 2],
                    cand[len + 3],
                    cand[len + 4],
                    cand[len + 5],
                    cand[len + 6],
                    cand[len + 7],
                ]);
                let b = u64::from_le_bytes([
                    target[len],
                    target[len + 1],
                    target[len + 2],
                    target[len + 3],
                    target[len + 4],
                    target[len + 5],
                    target[len + 6],
                    target[len + 7],
                ]);
                let diff = a ^ b;
                if diff != 0 {
                    len += (diff.trailing_zeros() / 8) as usize;
                    break;
                }
                len += 8;
            }
            while len < max_len && cand[len] == target[len] {
                len += 1;
            }

            if len >= MIN_MATCH {
                let dist_cost = 32 - (dist as u32).leading_zeros(); // ≈ log2(dist)+1
                let gain = len as i64 * VALUE_PER_BYTE - dist_cost as i64;
                if gain > best_gain {
                    best_gain = gain;
                    best_len = len;
                    best_dist = dist;
                    // Stop once we have a long-enough match at this (closest
                    // so far) distance; deeper chain entries are strictly
                    // farther, so they can only win with extra length, which
                    // is rare past `nice`.
                    if len >= nice {
                        break;
                    }
                }
            }
            cur = prev[cur_pos];
            steps += 1;
        }

        if best_len >= MIN_MATCH {
            Some((best_len, best_dist))
        } else {
            None
        }
    }
}

/// log2 of the number of buckets in a [`BucketFinder`].
const BUCKET_BITS: u32 = 12;
const BUCKETS: usize = 1 << BUCKET_BITS;

/// Match finder for the middle qualities: each hash bucket keeps the
/// positions of its last `ways` insertions in a small ring, so a probe
/// reads one short contiguous run of candidates (newest first) instead of
/// chasing a linked chain through memory.
///
/// Positions are stored as `u16`: a block holds at most [`BUFFER_SIZE`]
/// (= 2^16) positions.
pub(crate) struct BucketFinder {
    /// `BUCKETS * ways` positions; bucket `b` is `slots[b * ways..][..ways]`.
    slots: Box<[u16]>,
    /// Insertions into each bucket since the last reset (wrapping; only
    /// `min(count, ways)` and `count % ways` matter).
    count: Box<[u32]>,
    ways: usize,
}

impl BucketFinder {
    /// `ways` is rounded up to a power of two in `1..=128`.
    pub(crate) fn new(ways: usize) -> Self {
        let ways = ways.clamp(1, 128).next_power_of_two();
        Self {
            slots: alloc::vec![0u16; BUCKETS * ways].into_boxed_slice(),
            count: alloc::vec![0u32; BUCKETS].into_boxed_slice(),
            ways,
        }
    }

    pub(crate) fn ways(&self) -> usize {
        self.ways
    }

    /// Forget every position (stale slots are never read: `count` says how
    /// many of a bucket's slots are live).
    pub(crate) fn reset(&mut self) {
        self.count.fill(0);
    }

    #[inline(always)]
    fn bucket(buffer: &[u8], pos: usize) -> usize {
        let b = &buffer[pos..pos + 4];
        let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        (v.wrapping_mul(0x1E35_A7BD) >> (32 - BUCKET_BITS)) as usize
    }

    /// Record position `pos` (no-op too close to the end to hash).
    #[inline]
    pub(crate) fn insert(&mut self, buffer: &[u8], pos: usize) {
        if pos + 4 > buffer.len() || pos >= BUFFER_SIZE {
            return;
        }
        let b = Self::bucket(buffer, pos);
        let n = self.count[b];
        self.count[b] = n.wrapping_add(1);
        self.slots[b * self.ways + (n as usize & (self.ways - 1))] = pos as u16;
    }

    /// Same selection as [`MatchFinder::find_match_cost`] — the match with
    /// the highest `3 · len − (bit length of the distance)`, earlier (closer)
    /// candidates winning ties — over this bucket's candidates. `pos` must
    /// have been inserted already.
    pub(crate) fn find_match_cost(
        &self,
        buffer: &[u8],
        pos: usize,
        params: FinderParams,
    ) -> Option<(usize, usize)> {
        const VALUE_PER_BYTE: i64 = 3;
        let buf_len = buffer.len();
        if pos + MIN_MATCH > buf_len || pos >= BUFFER_SIZE {
            return None;
        }
        let max_len = MAX_MATCH.min(buf_len - pos);
        let nice = params.nice_match.min(max_len);
        let target = &buffer[pos..pos + max_len];
        let b = Self::bucket(buffer, pos);
        let n = self.count[b] as usize;
        let ways = self.ways;
        let bucket = &self.slots[b * ways..(b + 1) * ways];
        // The newest entry is `pos` itself; walk the older ones newest
        // first, so distances only grow.
        let live = n.min(ways);
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let mut best_gain = i64::MIN;
        for i in 1..live {
            let cand = bucket[(n - 1 - i) & (ways - 1)] as usize;
            if cand >= pos {
                continue;
            }
            let dist = pos - cand;
            if dist > WINDOW_SIZE {
                break;
            }
            // No closer than the incumbent, so it must be longer to win.
            if best_len > 0 && buffer[cand + best_len] != target[best_len] {
                continue;
            }
            let len = common_prefix(&buffer[cand..cand + max_len], target);
            if len >= MIN_MATCH {
                let gain =
                    len as i64 * VALUE_PER_BYTE - (32 - (dist as u32).leading_zeros()) as i64;
                if gain > best_gain {
                    best_gain = gain;
                    best_len = len;
                    best_dist = dist;
                    if len >= nice {
                        break;
                    }
                }
            }
        }
        (best_len >= MIN_MATCH).then_some((best_len, best_dist))
    }
}

/// Length of the common prefix of `a` and `b` (`a.len() == b.len()`).
#[inline(always)]
fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut len = 0usize;
    while len + 8 <= n {
        let x = u64::from_le_bytes(a[len..len + 8].try_into().expect("8 bytes"));
        let y = u64::from_le_bytes(b[len..len + 8].try_into().expect("8 bytes"));
        let diff = x ^ y;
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

impl Default for MatchFinder {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute the match length at a *specific* back-distance `dist` starting
/// at `pos`. Returns the number of bytes that match (capped at
/// [`MAX_MATCH`] and the slice tail), or 0 when `dist` is out of range.
///
/// Used by the encoder's repeat-distance preference: a match reachable at
/// a recently-used distance costs only a 2–6 bit short code instead of a
/// full distance symbol plus up to 24 extra bits, so even a somewhat
/// shorter repeat-distance match can win on total bits.
pub(crate) fn match_len_at(buffer: &[u8], pos: usize, dist: usize) -> usize {
    if dist == 0 || dist > pos {
        return 0;
    }
    let buf_len = buffer.len();
    let max_len = MAX_MATCH.min(buf_len - pos);
    if max_len == 0 {
        return 0;
    }
    let src = pos - dist;
    let cand = &buffer[src..src + max_len];
    let target = &buffer[pos..pos + max_len];
    let mut len = 0usize;
    while len + 8 <= max_len {
        let a = u64::from_le_bytes([
            cand[len],
            cand[len + 1],
            cand[len + 2],
            cand[len + 3],
            cand[len + 4],
            cand[len + 5],
            cand[len + 6],
            cand[len + 7],
        ]);
        let b = u64::from_le_bytes([
            target[len],
            target[len + 1],
            target[len + 2],
            target[len + 3],
            target[len + 4],
            target[len + 5],
            target[len + 6],
            target[len + 7],
        ]);
        let diff = a ^ b;
        if diff != 0 {
            len += (diff.trailing_zeros() / 8) as usize;
            return len;
        }
        len += 8;
    }
    while len < max_len && cand[len] == target[len] {
        len += 1;
    }
    len
}

/// Hash four bytes into a 15-bit bucket.
#[inline]
fn hash4_at(buffer: &[u8], pos: usize) -> u32 {
    debug_assert!(pos + 4 <= buffer.len());
    // Read 4 bytes via slice access so LLVM can emit a single
    // unaligned 32-bit load; per-byte hash dispatch is dead.
    let b = &buffer[pos..pos + 4];
    let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    // Knuth multiplicative hash, then take top HASH_BITS.
    v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bucket finder picks what the cost-aware chain finder picks
    /// when both see every earlier position (few enough of them to fit
    /// the buckets and the chain budget).
    #[test]
    fn bucket_finder_agrees_with_chain_finder() {
        let mut s: u32 = 0xC0FF_EE11;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            s >> 8
        };
        let words: [&[u8]; 6] = [b"alpha ", b"beta ", b"gamma ", b"delta, ", b"(x) ", b"\n"];
        let mut data = alloc::vec::Vec::new();
        while data.len() < 4000 {
            data.extend_from_slice(words[next() as usize % words.len()]);
            if next() % 5 == 0 {
                data.push(next() as u8);
            }
        }
        let params = FinderParams {
            max_chain: 1 << 20,
            nice_match: 1 << 20,
            cost_match: true,
            bucket_ways: 128,
        };
        let mut mf = MatchFinder::new();
        let mut bf = BucketFinder::new(128);
        let mut found = 0;
        for pos in 0..data.len() {
            mf.insert(&data, pos);
            bf.insert(&data, pos);
            if pos + MIN_MATCH > data.len() {
                continue;
            }
            let want = mf.find_match_cost(&data, pos, params);
            let got = bf.find_match_cost(&data, pos, params);
            // Buckets only hold the last 128 hits; compare while they
            // still cover everything.
            if pos < 2000 {
                assert_eq!(got, want, "pos {pos}");
            }
            if let Some((len, dist)) = got {
                assert!(len >= MIN_MATCH && dist >= 1 && dist <= pos);
                assert_eq!(data[pos..pos + len], data[pos - dist..pos - dist + len]);
                found += 1;
            }
        }
        assert!(found > 1000);
    }
}
