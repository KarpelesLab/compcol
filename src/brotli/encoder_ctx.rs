//! Literal context modeling for the brotli encoder (RFC 7932 §7.1).
//!
//! The decoder selects a literal Huffman tree per byte using a context
//! id derived from the two previous output bytes (`literal_context`),
//! then maps `context_id` → tree index through the literal context map
//! `cmapl`. The base encoder declared a single literal tree (NTREESL=1),
//! leaving the whole context-modeling lever on the table.
//!
//! This module builds, for one meta-block:
//!   1. a per-context literal histogram (64 contexts × 256 symbols),
//!   2. a clustering of those 64 contexts into a small number of trees
//!      (agglomerative, merging contexts whose distributions are close),
//!   3. the resulting context map `cmapl[0..64]` (tree index per context).
//!
//! The encoder picks the UTF8 context mode — the same default the
//! reference uses for text — and emits the map plus one literal tree per
//! cluster. Everything stays spec-compliant; only encoder choices change.

use alloc::vec::Vec;

use super::context::{self, ContextMode};

/// Number of literal contexts (context id ∈ 0..=63).
pub(crate) const NUM_CONTEXTS: usize = 64;

/// Upper bound on the number of literal trees we will emit. More trees
/// model the input more tightly but cost a full prefix-code header each;
/// 16 is a good balance and keeps the context-map alphabet small.
pub(crate) const MAX_LITERAL_TREES: usize = 16;

/// Context modes the encoder evaluates per meta-block, picking the one
/// with the lowest estimated total cost. UTF8 distinguishes UTF8 byte
/// classes (good for mixed/multibyte text); MSB6/LSB6 split on the high
/// or low six bits of the previous byte and give near-order-1 separation
/// on ASCII text and source code — which UTF8 collapses into a couple of
/// buckets. Signed helps numeric/binary-ish data.
pub(crate) const CANDIDATE_MODES: [ContextMode; 4] = [
    ContextMode::Utf8,
    ContextMode::Msb6,
    ContextMode::Lsb6,
    ContextMode::Signed,
];

/// Per-context literal histograms plus the cluster assignment.
pub(crate) struct LiteralContextModel {
    /// The context mode this model was built for.
    pub mode: ContextMode,
    /// `histograms[c][b]` = count of literal byte `b` under context `c`,
    /// folded across clusters after merging (so a cluster's representative
    /// context carries the merged histogram). Only used to derive per-tree
    /// frequencies, which are reconstructed by the caller from `cmap`, so
    /// the post-merge layout does not matter to correctness.
    pub histograms: Vec<[u32; 256]>,
    /// `cmap[c]` = tree index assigned to context `c` (0..num_trees).
    pub cmap: Vec<u8>,
    /// Number of distinct trees actually used.
    pub num_trees: u32,
    /// Estimated encoded cost of the literals under this model, in bits
    /// (data + a rough per-tree header allowance). Used to compare modes.
    pub est_cost_bits: u64,
}

/// Shannon-style bit cost of a histogram: `Σ count·log2(total/count)`.
/// Returned in fixed-point (bits × 256) to stay in integer arithmetic
/// (this is a no_std crate; `f64::log2` is unavailable without `std`).
///
/// Computed as `total·log2(total) − Σ count·log2(count)`, which is the
/// same integer as the per-symbol sum because `Σ count = total` (and
/// `log2_fixed` is monotonic, so no term of the original form is
/// negative). Every operand is an integer, so the result is exact, not an
/// approximation of the per-symbol form.
fn histogram_bits(hist: &[u32; 256], total: u32) -> u64 {
    if total == 0 {
        return 0;
    }
    let sum: u64 = hist.iter().map(|&c| count_log2(c)).sum();
    count_log2(total) - sum
}

/// `log2(x) * 256` for `x ≥ 1`, integer math. Combines an integer
/// floor-log2 with a small fractional interpolation table.
const fn log2_fixed(x: u64) -> u64 {
    debug_assert!(x >= 1);
    if x <= 1 {
        return 0;
    }
    let floor = 63 - x.leading_zeros() as u64; // floor(log2(x))
    // Fractional part via linear interpolation between 2^floor and
    // 2^(floor+1). frac = (x - 2^floor) / 2^floor, scaled to 0..256.
    let base = 1u64 << floor;
    let frac = ((x - base) << 8) / base; // 0..256
    floor * 256 + frac
}

/// Counts below this take `count · log2_fixed(count)` from [`COUNT_LOG2`].
/// Clustering evaluates thousands of 256-symbol merges per meta-block, and
/// on dense histograms (incompressible input) nearly every count is small.
const COUNT_LOG2_TABLE: usize = 1024;

/// `COUNT_LOG2[c] = c · log2_fixed(c)` (0 for `c = 0`).
static COUNT_LOG2: [u64; COUNT_LOG2_TABLE] = {
    let mut t = [0u64; COUNT_LOG2_TABLE];
    let mut c = 1;
    while c < COUNT_LOG2_TABLE {
        t[c] = c as u64 * log2_fixed(c as u64);
        c += 1;
    }
    t
};

/// `c · log2_fixed(c)`, 0 for `c = 0`.
#[inline]
fn count_log2(c: u32) -> u64 {
    match COUNT_LOG2.get(c as usize) {
        Some(&v) => v,
        None => c as u64 * log2_fixed(c as u64),
    }
}

/// Set of symbols with a non-zero count in a histogram (bit `s` of the
/// 256-bit mask is symbol `s`).
type SymMask = [u64; 4];

fn sym_mask(hist: &[u32; 256]) -> SymMask {
    let mut m = [0u64; 4];
    for (s, &c) in hist.iter().enumerate() {
        if c != 0 {
            m[s / 64] |= 1 << (s % 64);
        }
    }
    m
}

/// Combined bit cost of two histograms merged into one (same identity as
/// [`histogram_bits`]). `used` must cover every symbol non-zero in `a`
/// or `b` (e.g. the union of their [`sym_mask`]s): sparse histograms —
/// few literals spread over 64 contexts — are summed over those symbols
/// only, which gives the same integer as the full 256-symbol sum.
fn merged_bits(a: &[u32; 256], at: u32, b: &[u32; 256], bt: u32, used: &SymMask) -> u64 {
    let total = at + bt;
    if total == 0 {
        return 0;
    }
    let nused: u32 = used.iter().map(|w| w.count_ones()).sum();
    let sum: u64 = if nused > 64 {
        a.iter().zip(b).map(|(&x, &y)| count_log2(x + y)).sum()
    } else {
        let mut sum = 0u64;
        for (wi, &word) in used.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let s = wi * 64 + w.trailing_zeros() as usize;
                sum += count_log2(a[s] + b[s]);
                w &= w - 1;
            }
        }
        sum
    };
    count_log2(total) - sum
}

fn mask_union(a: &SymMask, b: &SymMask) -> SymMask {
    [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]]
}

/// Rough fixed-point (bits×256) allowance for one literal prefix-code
/// header (256-symbol complex code) plus its share of the context map.
/// Used both as the merge "bonus" and in the cross-mode cost estimate so
/// the two stay consistent.
const HEADER_COST_BITS: u64 = 140 * 256;

/// Cluster the per-context histograms (already tallied for `mode`) into
/// at most `max_trees` literal trees, then estimate the model's total
/// encoded cost so the caller can compare context modes.
///
/// The histograms are tallied over exactly the literal bytes the encoder
/// will emit (see `build_literal_context_model` in `mod.rs`). The merge
/// is agglomerative: repeatedly fuse the pair of clusters whose union
/// costs the fewest extra data bits, charging each surviving cluster a
/// fixed header allowance so similar contexts coalesce.
pub(crate) fn cluster(
    mode: ContextMode,
    mut histograms: Vec<[u32; 256]>,
    max_trees: usize,
) -> LiteralContextModel {
    debug_assert_eq!(histograms.len(), NUM_CONTEXTS);

    // Per-context totals.
    let mut totals: Vec<u32> = histograms.iter().map(|h| h.iter().sum::<u32>()).collect();

    // Cluster id per context.
    let mut cluster_of: Vec<i32> = (0..NUM_CONTEXTS as i32).collect();

    // Active cluster set: start with one cluster per non-empty context.
    let mut active: Vec<usize> = (0..NUM_CONTEXTS).filter(|&c| totals[c] > 0).collect();

    if active.is_empty() {
        return LiteralContextModel {
            mode,
            histograms,
            cmap: alloc::vec![0u8; NUM_CONTEXTS],
            num_trees: 1,
            est_cost_bits: 0,
        };
    }

    // Park empty contexts onto the first active cluster.
    let first_active = active[0];
    for c in 0..NUM_CONTEXTS {
        if totals[c] == 0 {
            cluster_of[c] = first_active as i32;
        }
    }

    // Agglomerative clustering. The naive form recomputes every pair's merge
    // delta — including each cluster's own `histogram_bits` — on every iteration,
    // which is O(active³ · 256) and blows up on dense histograms (e.g. random
    // input, where every context spans all 256 symbols). Instead cache each
    // cluster's self-cost and the pairwise deltas, keyed by stable cluster id,
    // and after each merge recompute only the merged cluster's row. The merge
    // sequence — and therefore the resulting model and compressed output — is
    // byte-for-byte identical to the naive version; only redundant work is cut.
    let mut self_bits = alloc::vec![0u64; NUM_CONTEXTS];
    for &c in &active {
        self_bits[c] = histogram_bits(&histograms[c], totals[c]);
    }
    // `delta[ci][cj]` for `ci < cj`; valid only for currently-active pairs.
    let mut delta = alloc::vec![alloc::vec![0i64; NUM_CONTEXTS]; NUM_CONTEXTS];
    let mut masks: Vec<SymMask> = histograms.iter().map(sym_mask).collect();
    let pair_delta = |ci: usize,
                      cj: usize,
                      sb: &[u64],
                      hs: &[[u32; 256]],
                      ts: &[u32],
                      ms: &[SymMask]|
     -> i64 {
        let used = mask_union(&ms[ci], &ms[cj]);
        let bm = merged_bits(&hs[ci], ts[ci], &hs[cj], ts[cj], &used);
        bm as i64 - sb[ci] as i64 - sb[cj] as i64 - HEADER_COST_BITS as i64
    };
    for ai in 0..active.len() {
        for aj in (ai + 1)..active.len() {
            let (ci, cj) = (active[ai], active[aj]);
            delta[ci][cj] = pair_delta(ci, cj, &self_bits, &histograms, &totals, &masks);
        }
    }

    while active.len() > 1 {
        let force = active.len() > max_trees;
        let mut best_i = 0usize;
        let mut best_j = 0usize;
        let mut best_delta: i64 = i64::MAX;
        // Same scan order and strict `<` tie-break as the naive loop, so the
        // chosen pair is identical — but now a cheap matrix lookup, not a
        // 256-symbol recomputation.
        for ai in 0..active.len() {
            for aj in (ai + 1)..active.len() {
                let (ci, cj) = (active[ai], active[aj]);
                let d = if ci < cj {
                    delta[ci][cj]
                } else {
                    delta[cj][ci]
                };
                if d < best_delta {
                    best_delta = d;
                    best_i = ai;
                    best_j = aj;
                }
            }
        }
        // Stop when not forced and the cheapest merge is a net loss.
        if !force && best_delta > 0 {
            break;
        }
        let ci = active[best_i];
        let cj = active[best_j];
        let src = histograms[cj];
        for (dst, s) in histograms[ci].iter_mut().zip(src.iter()) {
            *dst += *s;
        }
        totals[ci] += totals[cj];
        masks[ci] = mask_union(&masks[ci], &masks[cj]);
        for slot in cluster_of.iter_mut() {
            if *slot == cj as i32 {
                *slot = ci as i32;
            }
        }
        active.swap_remove(best_j);
        // Only the merged cluster `ci`'s costs changed; refresh its self-cost
        // and its delta against every other surviving cluster.
        self_bits[ci] = histogram_bits(&histograms[ci], totals[ci]);
        for &ck in &active {
            if ck != ci {
                let (lo, hi) = if ci < ck { (ci, ck) } else { (ck, ci) };
                delta[lo][hi] = pair_delta(lo, hi, &self_bits, &histograms, &totals, &masks);
            }
        }
    }

    // Compress cluster ids to a dense 0..num_trees range.
    let mut remap = alloc::vec![-1i32; NUM_CONTEXTS];
    let mut next = 0u8;
    let mut cmap = alloc::vec![0u8; NUM_CONTEXTS];
    for c in 0..NUM_CONTEXTS {
        let cl = cluster_of[c] as usize;
        if remap[cl] < 0 {
            remap[cl] = next as i32;
            next += 1;
        }
        cmap[c] = remap[cl] as u8;
    }
    let num_trees = next.max(1) as u32;

    // Estimate total cost: data bits across surviving clusters + a header
    // allowance per tree. `active` now holds the surviving cluster reps.
    let mut data_bits: u64 = 0;
    for &ci in &active {
        data_bits += histogram_bits(&histograms[ci], totals[ci]);
    }
    let est_cost_bits = data_bits / 256 + num_trees as u64 * (HEADER_COST_BITS / 256);

    LiteralContextModel {
        mode,
        histograms,
        cmap,
        num_trees,
        est_cost_bits,
    }
}

/// Compute the literal context id from the two preceding output bytes
/// under the given mode. `prev1`/`prev2` are the bytes at `g-1`/`g-2` in
/// the full output stream.
#[inline]
pub(crate) fn context_id(mode: ContextMode, prev1: u8, prev2: u8) -> u8 {
    context::literal_context(mode, prev1, prev2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The per-symbol form the cost helpers replaced.
    fn bits_per_symbol(hist: &[u32; 256], total: u32) -> u64 {
        if total == 0 {
            return 0;
        }
        let log_total = log2_fixed(total as u64);
        hist.iter()
            .filter(|&&c| c != 0)
            .map(|&c| c as u64 * (log_total - log2_fixed(c as u64)))
            .sum()
    }

    #[test]
    fn cost_helpers_equal_per_symbol_form() {
        let mut s: u32 = 0x9E37_79B9;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            s >> 8
        };
        for round in 0..400u32 {
            // Sparse to dense, small counts to block-sized ones, so both
            // the table and the computed path are covered.
            let scale = [3u32, 40, 1500, 70_000][round as usize % 4];
            let mut a = [0u32; 256];
            let mut b = [0u32; 256];
            for i in 0..256 {
                // Every third round is sparse (a handful of symbols),
                // which takes the masked path of `merged_bits`.
                let sparse = round % 3 == 0 && next() % 16 != 0;
                if !sparse && (next() % 4 != 0 || round % 8 < 4) {
                    a[i] = next() % scale;
                }
                if !sparse && next() % 3 == 0 {
                    b[i] = next() % scale;
                }
            }
            let (at, bt): (u32, u32) = (a.iter().sum(), b.iter().sum());
            assert_eq!(histogram_bits(&a, at), bits_per_symbol(&a, at));
            let mut m = [0u32; 256];
            for i in 0..256 {
                m[i] = a[i] + b[i];
            }
            let used = mask_union(&sym_mask(&a), &sym_mask(&b));
            assert_eq!(
                merged_bits(&a, at, &b, bt, &used),
                bits_per_symbol(&m, at + bt)
            );
        }
        for c in 0..COUNT_LOG2_TABLE as u32 + 4 {
            assert_eq!(count_log2(c), c as u64 * log2_fixed(c.max(1) as u64));
        }
    }
}
