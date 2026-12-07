//! LZ77 match finders used by the brotli encoder: hash chains
//! ([`MatchFinder`]) for the low tiers, small fixed-size hash buckets
//! ([`BucketFinder`]) for the middle tiers, and a binary tree
//! ([`TreeFinder`]) for the optimal parse of the top tiers.
//!
//! The minimum match length is 4: brotli's shortest copy is 2 bytes, but
//! back-references below 4 bytes rarely beat coding them as literals.
//!
//! # Positions and the window
//!
//! The encoder keeps the bytes it has already compressed — as much of
//! them as the window (`WBITS`, RFC 7932 §9.1) lets a copy reach — in
//! front of the block it is compressing, in one buffer, and hands every
//! finder that buffer and a position in it. The finders persist across
//! meta-blocks, so a match can reach into earlier ones.
//!
//! Every so often the encoder drops the front of the buffer. So that this
//! costs nothing, the finders record *stream positions* — the buffer
//! position plus `base`, the number of bytes dropped so far — as `u32`,
//! and turn a recorded position into a distance by subtracting it from
//! the current stream position. A recorded position that has left the
//! buffer, an empty slot ([`NIL`]) and one farther back than the window
//! allows all come out farther than the current buffer position or the
//! window, and are ignored, so nothing has to be rewritten when the buffer
//! moves. `base` stays below 2^31 (the finder forgets everything when it
//! would pass that, once per 2 GiB of input), so the subtraction never
//! wraps around onto a live position.

use alloc::boxed::Box;

/// Minimum match length we'll consider — anything shorter is cheaper
/// as literals.
pub(crate) const MIN_MATCH: usize = 4;

/// Maximum match length we'll search for, well below the largest
/// representable copy length (`COPY_BASE[23] + 2^24 ≈ 16M`). Every copy
/// longer than 2117 bytes costs the same (its length takes 24 extra
/// bits), so runs are best covered in as few copies as possible; the
/// finders get through a long match in time linear in its length.
pub(crate) const MAX_MATCH: usize = 1 << 16;

/// Empty slot of a hash head, chain link or tree child.
const NIL: u32 = u32::MAX;

/// `base` is not allowed to reach this: see the module docs.
const BASE_LIMIT: usize = 1 << 31;

/// Longest distance a copy may have in a stream whose header says
/// `wbits` (RFC 7932 §9.1: the window size less 16).
pub(crate) const fn max_distance(wbits: u32) -> usize {
    (1usize << wbits) - 16
}

/// Distance from the stream position `sp` back to the recorded stream
/// position `rec`, if that is a valid copy source for buffer position
/// `pos`: at least 1 and at most `limit` (the window) and `pos` (the
/// buffer start) back.
#[inline(always)]
fn distance(sp: u32, rec: u32, pos: usize, limit: usize) -> Option<usize> {
    let dist = sp.wrapping_sub(rec) as usize;
    (dist.wrapping_sub(1) < limit.min(pos)).then_some(dist)
}

/// Tuning knobs for the hash-chain probe. Lower numbers go faster and
/// produce larger output; higher numbers walk deeper and find longer
/// matches at higher cost.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FinderParams {
    /// Maximum number of hash-chain links the finder walks per probe.
    pub max_chain: usize,
    /// Length at which the finder stops looking for a longer candidate.
    pub nice_match: usize,
    /// When `true`, the encoder selects matches by [`MatchFinder::find_match_cost`]
    /// (maximise bit gain — prefer closer/cheaper distances) instead of
    /// [`MatchFinder::find_match`] (longest match). Distance coding dominates our
    /// output, so cost-aware selection meaningfully cuts distance extra
    /// bits at higher qualities.
    pub cost_match: bool,
    /// When non-zero, the greedy parser finds matches with a
    /// [`BucketFinder`] of this many ways (rounded up to a power of two)
    /// instead of the hash chains; `max_chain` is then unused.
    pub bucket_ways: usize,
}

/// Hash chains: a head per hash of four bytes, and a link per position to
/// the previous position with the same hash. The links live in a ring of
/// `2^chain_bits` entries indexed by stream position, so a chain can only
/// be followed back that far; that bounds the reach of this finder to
/// `min(window, ring)`, with memory proportional to the ring.
pub(crate) struct MatchFinder {
    head: Box<[u32]>,
    prev: Box<[u32]>,
    hash_shift: u32,
    /// `prev.len() - 1`.
    mask: usize,
    /// Farthest distance reported: the window, or less than the ring.
    max_dist: usize,
    base: u32,
}

impl MatchFinder {
    /// A finder reaching at most `max_dist` back, with `2^hash_bits`
    /// hash heads and `2^chain_bits` chain links.
    pub(crate) fn new(max_dist: usize, hash_bits: u32, chain_bits: u32) -> Self {
        let ring = 1usize << chain_bits;
        Self {
            head: alloc::vec![NIL; 1 << hash_bits].into_boxed_slice(),
            // Zeros, not NIL: a link is written before it is followed, and
            // zeroed memory comes from the allocator untouched (a large
            // table costs only the pages used).
            prev: alloc::vec![0; ring].into_boxed_slice(),
            hash_shift: 32 - hash_bits,
            mask: ring - 1,
            max_dist: max_dist.min(ring - 1),
            base: 0,
        }
    }

    /// Forget every position. (Only the heads need clearing: a link is
    /// written before it can be reached.)
    pub(crate) fn reset(&mut self) {
        self.head.fill(NIL);
    }

    /// The caller dropped the first `n` bytes of the buffer.
    pub(crate) fn advance(&mut self, n: usize) {
        match advance_base(self.base, n) {
            Some(b) => self.base = b,
            None => {
                self.reset();
                self.base = 0;
            }
        }
    }

    #[inline(always)]
    fn hash(&self, buffer: &[u8], pos: usize) -> usize {
        let b = &buffer[pos..pos + 4];
        let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        (v.wrapping_mul(0x9E37_79B1) >> self.hash_shift) as usize
    }

    /// Splice position `pos` into the hash chain for the 4 bytes at
    /// `buffer[pos..pos+4]`.
    #[inline]
    pub(crate) fn insert(&mut self, buffer: &[u8], pos: usize) {
        if pos + 4 > buffer.len() {
            return;
        }
        let idx = self.hash(buffer, pos);
        let sp = pos as u32 + self.base;
        self.prev[sp as usize & self.mask] = self.head[idx];
        self.head[idx] = sp;
    }

    /// The first candidate of `pos`'s chain, past `pos` itself.
    #[inline(always)]
    fn chain_start(&self, buffer: &[u8], pos: usize, sp: u32) -> u32 {
        let cur = self.head[self.hash(buffer, pos)];
        if cur == sp {
            self.prev[sp as usize & self.mask]
        } else {
            cur
        }
    }

    /// Length of the longest match at `pos` among the first `steps`
    /// candidates of its chain, without recording `pos`.
    pub(crate) fn probe(&self, buffer: &[u8], pos: usize, steps: usize) -> usize {
        if pos + MIN_MATCH > buffer.len() {
            return 0;
        }
        let max_len = MAX_MATCH.min(buffer.len() - pos);
        let sp = pos as u32 + self.base;
        let mut cur = self.chain_start(buffer, pos, sp);
        let mut best = 0;
        for _ in 0..steps {
            let Some(dist) = distance(sp, cur, pos, self.max_dist) else {
                break;
            };
            let c = pos - dist;
            best = best.max(common_prefix(
                &buffer[c..c + max_len],
                &buffer[pos..pos + max_len],
            ));
            cur = self.prev[cur as usize & self.mask];
        }
        best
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
        let max_len = MAX_MATCH.min(buf_len - pos);
        let nice = params.nice_match.min(max_len);
        let target = &buffer[pos..pos + max_len];
        let sp = pos as u32 + self.base;

        let mut best_len: usize = 0;
        let mut best_dist: usize = 0;
        let mut cur = self.chain_start(buffer, pos, sp);
        let mut steps = 0usize;
        while steps < params.max_chain {
            let Some(dist) = distance(sp, cur, pos, self.max_dist) else {
                break;
            };
            let cand_pos = pos - dist;
            // A longer match must match the byte at `best_len` too.
            if best_len == 0 || buffer[cand_pos + best_len] == target[best_len] {
                let len = common_prefix(&buffer[cand_pos..cand_pos + max_len], target);
                if len >= MIN_MATCH && len > best_len {
                    best_len = len;
                    best_dist = dist;
                    if best_len >= nice {
                        break;
                    }
                }
            }
            cur = self.prev[cur as usize & self.mask];
            steps += 1;
        }
        (best_len >= MIN_MATCH).then_some((best_len, best_dist))
    }

    /// Cost-aware variant of [`Self::find_match`]. Instead of returning the
    /// strictly longest match, it returns the match that maximises an
    /// approximate bit *gain*:
    ///
    /// ```text
    /// gain(len, dist) = len * VALUE_PER_BYTE - distance_cost(dist)
    /// ```
    ///
    /// where `distance_cost ≈ floor(log2(dist))` charges far distances for
    /// their extra bits. This makes the finder prefer a slightly shorter
    /// but much closer match when the closer distance is cheaper to code.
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
        let max_len = MAX_MATCH.min(buf_len - pos);
        let nice = params.nice_match.min(max_len);
        let target = &buffer[pos..pos + max_len];
        let sp = pos as u32 + self.base;

        let mut best_len: usize = 0;
        let mut best_dist: usize = 0;
        let mut best_gain: i64 = i64::MIN;
        let mut cur = self.chain_start(buffer, pos, sp);
        let mut steps = 0usize;
        while steps < params.max_chain {
            let Some(dist) = distance(sp, cur, pos, self.max_dist) else {
                break;
            };
            let cand_pos = pos - dist;
            // The chain runs newest first, so this candidate is no closer
            // than the incumbent: it can only win by being longer.
            if best_len >= max_len {
                break;
            }
            if best_len == 0 || buffer[cand_pos + best_len] == target[best_len] {
                let len = common_prefix(&buffer[cand_pos..cand_pos + max_len], target);
                if len >= MIN_MATCH {
                    let gain = len as i64 * VALUE_PER_BYTE - dist_bits(dist);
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
            cur = self.prev[cur as usize & self.mask];
            steps += 1;
        }
        (best_len >= MIN_MATCH).then_some((best_len, best_dist))
    }
}

/// `base + n`, or `None` when that reaches [`BASE_LIMIT`] and the finder
/// has to start over.
#[inline]
fn advance_base(base: u32, n: usize) -> Option<u32> {
    let b = base as usize + n;
    (b < BASE_LIMIT).then_some(b as u32)
}

/// Bit length of `dist`, ≈ the extra bits of its distance code.
#[inline(always)]
fn dist_bits(dist: usize) -> i64 {
    (usize::BITS - dist.leading_zeros()) as i64
}

/// Quick greedy LZ77 pass over `block` alone with a single candidate per
/// hash bucket (`table`, `2^15` entries, overwritten): whether the matches
/// it finds cover more than `limit` bytes. Used to rule out incompressible
/// blocks cheaply.
pub(crate) fn block_match_bytes_exceed(block: &[u8], limit: usize, table: &mut [u32]) -> bool {
    const BITS: u32 = 15;
    debug_assert_eq!(table.len(), 1 << BITS);
    table.fill(NIL);
    let n = block.len();
    let mut covered = 0usize;
    let mut pos = 0usize;
    while pos + 8 <= n {
        let b = &block[pos..pos + 4];
        let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let idx = (v.wrapping_mul(0x9E37_79B1) >> (32 - BITS)) as usize;
        let cand = table[idx];
        table[idx] = pos as u32;
        if cand != NIL {
            let len = match_len_at(block, pos, pos - cand as usize);
            if len >= MIN_MATCH {
                covered += len;
                if covered > limit {
                    return true;
                }
                pos += len;
                continue;
            }
        }
        pos += 1;
    }
    false
}

/// Match finder for the middle qualities: each hash bucket keeps the
/// positions of its last `ways` insertions in a small ring, so a probe
/// reads one short contiguous run of candidates (newest first) instead of
/// chasing a linked chain through memory.
pub(crate) struct BucketFinder {
    /// `2^bits * ways` stream positions; bucket `b` is
    /// `slots[b * ways..][..ways]`.
    slots: Box<[u32]>,
    /// Insertions into each bucket since the last reset (wrapping; only
    /// `min(count, ways)` and `count % ways` matter).
    count: Box<[u32]>,
    ways: usize,
    shift: u32,
    max_dist: usize,
    base: u32,
}

impl BucketFinder {
    /// `ways` is rounded up to a power of two in `1..=128`; there are
    /// `2^bits` buckets; matches reach at most `max_dist` back.
    pub(crate) fn new(ways: usize, bits: u32, max_dist: usize) -> Self {
        let ways = ways.clamp(1, 128).next_power_of_two();
        Self {
            // Only the `count` live slots of a bucket are read; zeroed
            // memory costs only the pages used.
            slots: alloc::vec![0; ways << bits].into_boxed_slice(),
            count: alloc::vec![0u32; 1 << bits].into_boxed_slice(),
            ways,
            shift: 32 - bits,
            max_dist,
            base: 0,
        }
    }

    /// Whether this finder has the given shape (else the caller builds a
    /// new one).
    pub(crate) fn fits(&self, ways: usize, bits: u32, max_dist: usize) -> bool {
        self.ways == ways.clamp(1, 128).next_power_of_two()
            && self.shift == 32 - bits
            && self.max_dist == max_dist
    }

    /// Forget every position (stale slots are never read: `count` says how
    /// many of a bucket's slots are live).
    pub(crate) fn reset(&mut self) {
        self.count.fill(0);
    }

    /// The caller dropped the first `n` bytes of the buffer.
    pub(crate) fn advance(&mut self, n: usize) {
        match advance_base(self.base, n) {
            Some(b) => self.base = b,
            None => {
                self.reset();
                self.base = 0;
            }
        }
    }

    #[inline(always)]
    fn bucket(&self, buffer: &[u8], pos: usize) -> usize {
        let b = &buffer[pos..pos + 4];
        let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        (v.wrapping_mul(0x1E35_A7BD) >> self.shift) as usize
    }

    /// Record position `pos` (no-op too close to the end to hash).
    #[inline]
    pub(crate) fn insert(&mut self, buffer: &[u8], pos: usize) {
        if pos + 4 > buffer.len() {
            return;
        }
        let b = self.bucket(buffer, pos);
        let n = self.count[b];
        self.count[b] = n.wrapping_add(1);
        self.slots[b * self.ways + (n as usize & (self.ways - 1))] = pos as u32 + self.base;
    }

    /// Length of the longest match at `pos` among its bucket's
    /// candidates, without recording `pos`.
    pub(crate) fn probe(&self, buffer: &[u8], pos: usize) -> usize {
        if pos + MIN_MATCH > buffer.len() {
            return 0;
        }
        let max_len = MAX_MATCH.min(buffer.len() - pos);
        let b = self.bucket(buffer, pos);
        let n = self.count[b] as usize;
        let ways = self.ways;
        let sp = pos as u32 + self.base;
        let mut best = 0;
        for i in 0..n.min(ways) {
            let rec = self.slots[b * ways + ((n - 1 - i) & (ways - 1))];
            let Some(dist) = distance(sp, rec, pos, self.max_dist) else {
                break;
            };
            let c = pos - dist;
            best = best.max(common_prefix(
                &buffer[c..c + max_len],
                &buffer[pos..pos + max_len],
            ));
        }
        best
    }

    /// Same selection as [`MatchFinder::find_match_cost`] — the match with
    /// the highest `3 · len − (bit length of the distance)`, earlier (closer)
    /// candidates winning ties — over this bucket's candidates longer than
    /// `longer_than` (the caller has as good a copy up to that length),
    /// among the newest `max_cands`. `pos` must have been inserted already.
    pub(crate) fn find_match_cost(
        &self,
        buffer: &[u8],
        pos: usize,
        params: FinderParams,
        longer_than: usize,
        max_cands: usize,
    ) -> Option<(usize, usize)> {
        const VALUE_PER_BYTE: i64 = 3;
        let floor = longer_than.max(MIN_MATCH - 1);
        let max_len = MAX_MATCH.min(buffer.len().saturating_sub(pos));
        if floor >= max_len {
            return None;
        }
        let nice = params.nice_match.min(max_len);
        let target = &buffer[pos..pos + max_len];
        let b = self.bucket(buffer, pos);
        let n = self.count[b] as usize;
        let ways = self.ways;
        let bucket = &self.slots[b * ways..(b + 1) * ways];
        let sp = pos as u32 + self.base;
        // The newest entry is `pos` itself; walk the older ones newest
        // first, so distances only grow.
        let live = n.min(ways).min(max_cands.saturating_add(1));
        let lim = self.max_dist.min(pos);
        let mask = ways - 1;
        // `best_len` is what a candidate must match beyond to win: one
        // that differs at that byte is shorter or no closer.
        let mut best_len = floor;
        let mut best_byte = target[best_len];
        let mut best_dist = 0usize;
        let mut best_gain = i64::MIN;
        let mut slot = n.wrapping_sub(1);
        for _ in 1..live {
            slot = slot.wrapping_sub(1);
            let dist = sp.wrapping_sub(bucket[slot & mask]) as usize;
            if dist.wrapping_sub(1) >= lim {
                break;
            }
            let cand = pos - dist;
            if buffer[cand + best_len] != best_byte {
                continue;
            }
            let len = common_prefix(&buffer[cand..cand + max_len], target);
            if len > floor {
                let gain = len as i64 * VALUE_PER_BYTE - dist_bits(dist);
                if gain > best_gain {
                    best_gain = gain;
                    best_len = len;
                    best_dist = dist;
                    if len >= nice || len == max_len {
                        break;
                    }
                    best_byte = target[best_len];
                }
            }
        }
        (best_dist != 0).then_some((best_len, best_dist))
    }
}

/// Binary-tree match finder for the optimal parse.
///
/// All positions whose first four bytes hash alike form a binary search
/// tree ordered by the bytes that follow them, with newer positions
/// nearer the root (each insertion becomes the new root, splitting the
/// old tree around itself). Walking down from the root while inserting
/// visits, in order, ever older positions sharing ever longer prefixes
/// with the new one, so the candidates come out with strictly increasing
/// length, each close to the closest position of that length — what a
/// hash chain finds only by walking every older position. The walk is
/// bounded in depth and stops at the window edge.
///
/// The tree is ordered on the first `nice` bytes of each position (the
/// insertion of a position equal to an older one that far takes its place
/// and drops it), so every insertion has to look that far: a skipped
/// comparison of bytes the tree vouches for would be wrong otherwise. The
/// positions closer than that to the end of the data so far (the end of
/// the block) are only searched, and inserted once the next block is in.
///
/// The children of a position live in a ring of `2^wbits` pairs indexed
/// by stream position: a slot is reused only once its position is out of
/// the window, where no walk goes. Memory: `8 · 2^wbits` bytes plus the
/// heads.
pub(crate) struct TreeFinder {
    head: Box<[u32]>,
    /// `child[2 * (p & mask)]`: subtree of positions sorting below `p`;
    /// `child[2 * (p & mask) + 1]`: those sorting above.
    child: Box<[u32]>,
    mask: usize,
    head_shift: u32,
    max_dist: usize,
    base: u32,
    /// `(end, distance)` of the last match extended past `nice` (see
    /// [`Self::extend`]), in buffer positions: the bytes before `end`
    /// match those `distance` back, from where that match started.
    prev_long: (usize, usize),
    /// Bytes the tree is ordered on.
    nice: usize,
    /// Stream position of the first position not inserted for want of
    /// `nice` bytes after it, if any: it and every later one wait for the
    /// next insertion that has them.
    deferred: Option<u32>,
}

impl TreeFinder {
    /// A tree over a window of `2^wbits` bytes, with `2^head_bits` hash
    /// heads, ordered on `nice` bytes (at most [`MAX_MATCH`]).
    pub(crate) fn new(wbits: u32, head_bits: u32, nice: usize) -> Self {
        Self {
            head: alloc::vec![NIL; 1 << head_bits].into_boxed_slice(),
            // A node's children are written when it is inserted, before
            // they are read; zeroed memory costs only the pages used.
            child: alloc::vec![0; 2 << wbits].into_boxed_slice(),
            mask: (1 << wbits) - 1,
            head_shift: 32 - head_bits,
            max_dist: max_distance(wbits),
            base: 0,
            prev_long: (0, 0),
            nice: nice.clamp(MIN_MATCH, MAX_MATCH),
            deferred: None,
        }
    }

    /// Whether this finder has the given shape.
    pub(crate) fn fits(&self, wbits: u32, head_bits: u32, nice: usize) -> bool {
        self.mask == (1 << wbits) - 1
            && self.head_shift == 32 - head_bits
            && self.nice == nice.clamp(MIN_MATCH, MAX_MATCH)
    }

    /// Forget every position. (`child` entries are written when their
    /// position is inserted, before they are read.)
    pub(crate) fn reset(&mut self) {
        self.head.fill(NIL);
        self.prev_long = (0, 0);
        self.deferred = None;
    }

    /// The caller dropped the first `n` bytes of the buffer.
    pub(crate) fn advance(&mut self, n: usize) {
        self.prev_long = (0, 0);
        match advance_base(self.base, n) {
            Some(b) => self.base = b,
            None => {
                self.reset();
                self.base = 0;
            }
        }
    }

    #[inline(always)]
    fn hash(&self, buffer: &[u8], pos: usize) -> usize {
        let b = &buffer[pos..pos + 4];
        let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        (v.wrapping_mul(0x9E37_79B1) >> self.head_shift) as usize
    }

    /// Full length (up to [`MAX_MATCH`]) of a match at `pos`, distance
    /// `dist`, known to be at least `len` long. An earlier match at the
    /// same distance that ran past `pos` tells how far this one goes at
    /// least, which keeps runs and periodic data linear.
    fn extend(&mut self, buffer: &[u8], pos: usize, dist: usize, len: usize) -> usize {
        let max_len = MAX_MATCH.min(buffer.len() - pos);
        let mut from = len;
        let (end, prev_dist) = self.prev_long;
        if prev_dist == dist && end > pos {
            from = from.max(end - pos).min(max_len);
        }
        let c = pos - dist;
        let full = from
            + common_prefix(
                &buffer[c + from..c + max_len],
                &buffer[pos + from..pos + max_len],
            );
        self.prev_long = (pos + full, dist);
        full
    }

    /// Match candidates at `pos` as [`Self::insert_and_find`] reports them,
    /// found by walking the tree without inserting `pos` (or trusting it
    /// past the bytes compared at each node).
    fn search(&self, buffer: &[u8], pos: usize, depth: usize, out: &mut [(u32, u32)]) -> usize {
        let limit = MAX_MATCH.min(buffer.len() - pos);
        let target = &buffer[pos..pos + limit];
        let sp = pos as u32 + self.base;
        let mut cur = self.head[self.hash(buffer, pos)];
        let mut best = MIN_MATCH - 1;
        let mut count = 0;
        for _ in 0..depth {
            let Some(dist) = distance(sp, cur, pos, self.max_dist) else {
                break;
            };
            let c = pos - dist;
            let len = common_prefix(&buffer[c..c + limit], target);
            if len > best && !out.is_empty() {
                best = len;
                if count == out.len() {
                    count -= 1;
                }
                out[count] = (len as u32, dist as u32);
                count += 1;
            }
            if len == limit {
                break;
            }
            let cslot = 2 * (cur as usize & self.mask);
            cur = if buffer[c + len] < target[len] {
                self.child[cslot + 1]
            } else {
                self.child[cslot]
            };
        }
        count
    }

    /// Length of the longest match at `pos` the tree leads to within
    /// `depth` nodes, without inserting `pos`.
    pub(crate) fn probe(&self, buffer: &[u8], pos: usize, depth: usize) -> usize {
        if pos + MIN_MATCH > buffer.len() {
            return 0;
        }
        let limit = MAX_MATCH.min(buffer.len() - pos);
        let target = &buffer[pos..pos + limit];
        let sp = pos as u32 + self.base;
        let mut cur = self.head[self.hash(buffer, pos)];
        let mut best = 0;
        for _ in 0..depth {
            let Some(dist) = distance(sp, cur, pos, self.max_dist) else {
                break;
            };
            let c = pos - dist;
            let len = common_prefix(&buffer[c..c + limit], target);
            best = best.max(len);
            if len == limit {
                break;
            }
            let cslot = 2 * (cur as usize & self.mask);
            cur = if buffer[c + len] < target[len] {
                self.child[cslot + 1]
            } else {
                self.child[cslot]
            };
        }
        best
    }

    /// Insert `pos` (positions must come in increasing order; skipping
    /// some is fine) and write its match candidates to `out` as `(length,
    /// distance)` pairs of strictly increasing length, at least
    /// [`MIN_MATCH`] long; if there are more than `out` holds, the longest
    /// replaces the last. A candidate `nice` long ends the search, and is
    /// reported at its full length (up to [`MAX_MATCH`]). Walks at most
    /// `depth` tree nodes. Returns the number of candidates written.
    ///
    /// A position with fewer than `nice` bytes after it in `buffer` is
    /// searched but not inserted yet (see the type docs).
    pub(crate) fn insert_and_find(
        &mut self,
        buffer: &[u8],
        pos: usize,
        depth: usize,
        out: &mut [(u32, u32)],
    ) -> usize {
        if pos + MIN_MATCH > buffer.len() {
            return 0;
        }
        if buffer.len() - pos < self.nice {
            self.deferred.get_or_insert(pos as u32 + self.base);
            return self.search(buffer, pos, depth, out);
        }
        if let Some(d) = self.deferred.take() {
            // Positions dropped from the buffer meanwhile are gone.
            let from = d.checked_sub(self.base).map_or(0, |p| p as usize);
            for p in from..pos {
                self.insert_full(buffer, p, depth, &mut []);
            }
        }
        self.insert_full(buffer, pos, depth, out)
    }

    /// [`Self::insert_and_find`] for a position followed by `nice` bytes.
    fn insert_full(
        &mut self,
        buffer: &[u8],
        pos: usize,
        depth: usize,
        out: &mut [(u32, u32)],
    ) -> usize {
        let limit = self.nice;
        let target = &buffer[pos..pos + limit];
        let h = self.hash(buffer, pos);
        let sp = pos as u32 + self.base;
        let mut cur = self.head[h];
        self.head[h] = sp;

        // Where the next node sorting below / above `pos` gets linked,
        // and how many leading bytes every node on that side is known to
        // share with `target`.
        let slot = 2 * (sp as usize & self.mask);
        let mut below_slot = slot;
        let mut above_slot = slot + 1;
        let (mut below_len, mut above_len) = (0usize, 0usize);
        let mut best = MIN_MATCH - 1;
        let mut count = 0usize;
        let mut steps = 0usize;
        loop {
            let dist = match distance(sp, cur, pos, self.max_dist) {
                Some(d) if steps < depth => d,
                _ => {
                    self.child[below_slot] = NIL;
                    self.child[above_slot] = NIL;
                    return count;
                }
            };
            steps += 1;
            let c = pos - dist;
            let cslot = 2 * (cur as usize & self.mask);
            let known = below_len.min(above_len);
            let mut len = known + common_prefix(&buffer[c + known..c + limit], &target[known..]);
            let reached = len >= limit;
            if reached {
                len = self.extend(buffer, pos, dist, len);
            }
            if len > best && !out.is_empty() {
                best = len;
                // When `out` is full the longest candidate replaces the
                // last one, keeping the lengths increasing.
                if count == out.len() {
                    count -= 1;
                }
                out[count] = (len as u32, dist as u32);
                count += 1;
            }
            if reached {
                // As far as the tree looks, `c` equals `pos`: `pos` takes
                // its place and its two subtrees.
                self.child[below_slot] = self.child[cslot];
                self.child[above_slot] = self.child[cslot + 1];
                return count;
            }
            if buffer[c + len] < target[len] {
                // `c` sorts below `pos`: it hangs on the below side, and
                // the search continues among its larger descendants.
                self.child[below_slot] = cur;
                below_slot = cslot + 1;
                below_len = len;
                cur = self.child[below_slot];
            } else {
                self.child[above_slot] = cur;
                above_slot = cslot;
                above_len = len;
                cur = self.child[above_slot];
            }
        }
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

/// Compute the match length at a *specific* back-distance `dist` starting
/// at `pos`. Returns the number of bytes that match (capped at
/// [`MAX_MATCH`] and the slice tail), or 0 when `dist` is out of range.
///
/// Used by the encoder's repeat-distance preference: a match reachable at
/// a recently-used distance costs only a 2–6 bit short code instead of a
/// full distance symbol plus up to 24 extra bits, so even a somewhat
/// shorter repeat-distance match can win on total bits.
#[inline]
pub(crate) fn match_len_at(buffer: &[u8], pos: usize, dist: usize) -> usize {
    if dist == 0 || dist > pos {
        return 0;
    }
    let max_len = MAX_MATCH.min(buffer.len() - pos);
    let src = pos - dist;
    // Most probes differ within the first eight bytes.
    if max_len >= 8 {
        let a = u64::from_le_bytes(buffer[src..src + 8].try_into().expect("8 bytes"));
        let b = u64::from_le_bytes(buffer[pos..pos + 8].try_into().expect("8 bytes"));
        if a != b {
            return ((a ^ b).trailing_zeros() / 8) as usize;
        }
    }
    common_prefix(&buffer[src..src + max_len], &buffer[pos..pos + max_len])
}

/// [`match_len_at`] for the rare callers, kept out of line (inlining it
/// there too made the compiler stop inlining it into the hot ones).
#[inline(never)]
pub(crate) fn match_len_at_cold(buffer: &[u8], pos: usize, dist: usize) -> usize {
    match_len_at(buffer, pos, dist)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn params() -> FinderParams {
        FinderParams {
            max_chain: 1 << 20,
            nice_match: 1 << 20,
            cost_match: true,
            bucket_ways: 128,
        }
    }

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
        let mut data = Vec::new();
        while data.len() < 4000 {
            data.extend_from_slice(words[next() as usize % words.len()]);
            if next() % 5 == 0 {
                data.push(next() as u8);
            }
        }
        let params = params();
        let mut mf = MatchFinder::new(max_distance(16), 15, 16);
        let mut bf = BucketFinder::new(128, 12, max_distance(16));
        let mut found = 0;
        for pos in 0..data.len() {
            mf.insert(&data, pos);
            bf.insert(&data, pos);
            if pos + MIN_MATCH > data.len() {
                continue;
            }
            let want = mf.find_match_cost(&data, pos, params);
            let got = bf.find_match_cost(&data, pos, params, 0, usize::MAX);
            // Buckets only hold the last 128 hits; compare while they
            // still cover everything.
            if pos < 1000 {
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

    /// With no depth limit the tree finds, at every position, valid
    /// candidates of strictly increasing length whose longest is the
    /// longest match there is, as far as `nice` (past it, a match is
    /// reported in full).
    #[test]
    fn tree_finder_finds_the_longest_match() {
        let mut s: u32 = 0x5EED_1234;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            s >> 8
        };
        let words: [&[u8]; 5] = [b"abcab ", b"abcabc ", b"bca ", b"aaaaaaaa", b"cab "];
        let mut data = Vec::new();
        while data.len() < 3000 {
            data.extend_from_slice(words[next() as usize % words.len()]);
            if next() % 7 == 0 {
                data.push(b'a' + (next() % 3) as u8);
            }
        }
        let nice = 12;
        let mut tree = TreeFinder::new(16, 16, nice);
        let mut out = [(0u32, 0u32); 64];
        for pos in 0..data.len() {
            let cnt = tree.insert_and_find(&data, pos, usize::MAX, &mut out);
            if pos + MIN_MATCH > data.len() {
                continue;
            }
            let limit = MAX_MATCH.min(data.len() - pos);
            let longest = (1..=pos)
                .map(|d| common_prefix(&data[pos - d..pos - d + limit], &data[pos..pos + limit]))
                .max()
                .unwrap_or(0);
            let cands = &out[..cnt];
            for w in cands.windows(2) {
                assert!(w[0].0 < w[1].0, "pos {pos}: {cands:?}");
            }
            for &(len, dist) in cands {
                let (len, dist) = (len as usize, dist as usize);
                assert!(len >= MIN_MATCH && dist >= 1 && dist <= pos);
                assert_eq!(data[pos..pos + len], data[pos - dist..pos - dist + len]);
            }
            let found = cands.last().map_or(0, |c| c.0 as usize);
            if longest >= MIN_MATCH {
                // Past `nice` the tree stops at the newest candidate, so
                // a longer, older one may go unseen.
                assert_eq!(found.min(nice), longest.min(nice), "pos {pos}");
                assert!(found <= longest);
            } else {
                assert_eq!(cnt, 0, "pos {pos}");
            }
        }
    }

    /// Fed through a buffer whose front is dropped every so often (as the
    /// encoder does), with a window much smaller than the input, every
    /// finder only reports matches inside both the window and the buffer,
    /// and keeps finding the repeats a window apart, including across
    /// the point where `base` would pass its limit.
    #[test]
    fn finders_respect_the_window_across_buffer_drops() {
        let mut s: u32 = 0xABCD_0123;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 24) as u8
        };
        // Random blocks of 700 bytes, each repeated once 900 bytes later:
        // in reach of a 1 KiB window (max distance 1008), while anything
        // older is not.
        let mut data = Vec::new();
        while data.len() < 40_000 {
            let blk: Vec<u8> = (0..700).map(|_| next()).collect();
            data.extend_from_slice(&blk);
            data.extend((0..200).map(|_| next()));
            data.extend_from_slice(&blk);
        }
        let wbits = 10;
        let max_dist = max_distance(wbits);
        let p = params();
        let mut mf = MatchFinder::new(max_dist, 12, 11);
        let mut bf = BucketFinder::new(16, 10, max_dist);
        let mut tree = TreeFinder::new(wbits, 12, 32);
        for start_base in [0usize, BASE_LIMIT - 7_000] {
            mf.reset();
            bf.reset();
            tree.reset();
            mf.base = start_base as u32;
            bf.base = start_base as u32;
            tree.base = start_base as u32;
            let mut buf: Vec<u8> = Vec::new();
            let mut dropped = 0usize;
            let mut found = [0usize; 3];
            let mut out = [(0u32, 0u32); 16];
            for (i, &b) in data.iter().enumerate() {
                buf.push(b);
                // Positions are processed 40 bytes behind the input (the
                // tree inserts positions with 32 bytes after them).
                let Some(g) = i.checked_sub(40) else { continue };
                let pos = g - dropped;
                mf.insert(&buf, pos);
                bf.insert(&buf, pos);
                let check = |m: Option<(usize, usize)>, k: &mut usize| {
                    if let Some((len, dist)) = m {
                        assert!(dist <= max_dist && dist <= pos, "dist {dist} at {g}");
                        assert_eq!(buf[pos..pos + len], buf[pos - dist..pos - dist + len]);
                        *k += 1;
                    }
                };
                check(mf.find_match(&buf, pos, p), &mut found[0]);
                check(
                    bf.find_match_cost(&buf, pos, p, 0, usize::MAX),
                    &mut found[1],
                );
                let n = tree.insert_and_find(&buf, pos, 64, &mut out);
                for &(len, dist) in &out[..n] {
                    check(Some((len as usize, dist as usize)), &mut found[2]);
                }
                // Keep at most twice the window, dropping odd amounts.
                if pos > 2 * max_dist + 37 {
                    let n = pos - max_dist - 13;
                    buf.drain(..n);
                    dropped += n;
                    mf.advance(n);
                    bf.advance(n);
                    tree.advance(n);
                }
            }
            for k in found {
                assert!(k > 15_000, "{found:?}");
            }
        }
    }
}
