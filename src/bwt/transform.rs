//! The BWT forward and inverse transforms for a single block.
//!
//! Kept separate from the streaming/framing wrapper in `mod.rs` so the core
//! permutation logic can be unit-tested in isolation.

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;

/// Forward BWT of a single non-empty block.
///
/// Returns `(last_column, primary_index)` where `last_column.len() ==
/// block.len()` and `primary_index < block.len()`.
///
/// # Panics
///
/// Never panics for `block.len() >= 1`. Callers must not pass an empty block
/// (the encoder never produces zero-length blocks); an empty block would yield
/// an empty column and a meaningless primary index.
pub(super) fn forward(block: &[u8]) -> (Vec<u8>, usize) {
    let n = block.len();
    debug_assert!(n >= 1);

    // `sa[r]` = starting offset of the cyclic rotation ranked `r`.
    let sa = sort_rotations(block);

    // Last column: the byte just before the rotation's start, cyclically.
    // L[r] = block[(sa[r] + n - 1) mod n].
    let mut last_col = vec![0u8; n];
    let mut primary = 0usize;
    for (r, &start) in sa.iter().enumerate() {
        let start = start as usize;
        // (start + n - 1) % n, computed without underflow.
        let prev = if start == 0 { n - 1 } else { start - 1 };
        last_col[r] = block[prev];
        if start == 0 {
            primary = r;
        }
    }
    (last_col, primary)
}

/// Sort the `n` cyclic rotations of `block` and return their starting offsets
/// in sorted order (`sa[r]` = offset of the rotation ranked `r`), equal
/// rotations by ascending offset.
///
/// A primitive block is sorted by [`super::sais::sort_rotations`] in
/// linear time. A periodic one, `U^k` with `U` primitive, has `k` copies
/// of each rotation of `U`: rotation `r` of `U` is rotation `r + t|U|` of
/// the block for every `t < k`, so sorting `U`'s rotations and listing
/// each one's `k` offsets in ascending order gives the stable order.
fn sort_rotations(block: &[u8]) -> Vec<u32> {
    match super::sais::sort_rotations(block) {
        Ok(order) => order,
        Err(p) => {
            // `p` is the smallest period, so `block[..p]` is primitive
            // (the recursion is a single level deep).
            let base = sort_rotations(&block[..p]);
            let k = block.len() / p;
            let mut order = Vec::with_capacity(block.len());
            for &r in &base {
                for t in 0..k {
                    order.push(r + (t * p) as u32);
                }
            }
            order
        }
    }
}

/// Inverse BWT: reconstruct the original block from its last column and
/// primary index, appending the result to `out`.
///
/// `last_col.len()` is the block length `n`; `primary < n` is guaranteed by
/// the caller (the framing layer validates it). Uses the standard LF-mapping
/// walk.
pub(super) fn inverse(last_col: &[u8], primary: usize, out: &mut Vec<u8>) -> Result<(), Error> {
    let n = last_col.len();
    // Defensive: the framing layer already checks these, but the transform
    // must be safe in isolation and never panic on bad arguments.
    if n == 0 || primary >= n {
        return Err(Error::Corrupt);
    }

    // Count occurrences of each byte value in the last column.
    let mut counts = [0usize; 256];
    for &b in last_col {
        counts[b as usize] += 1;
    }
    // `start[c]` = index in the (sorted) first column where value `c` begins.
    let mut start = [0usize; 256];
    let mut acc = 0usize;
    for c in 0..256 {
        start[c] = acc;
        acc += counts[c];
    }

    // `next[i]` links row `i` of the last column to the row whose first-column
    // entry is the same physical symbol. Walking `next` from the primary index
    // yields the original bytes in order.
    //
    // When rows fit in 24 bits, each row's byte can ride in the top 8 bits
    // of its link, so that a step of the walk is one random memory access.
    // Not worth it for a column of a few runs (a block of one repeated
    // byte, say): the walk then goes through memory in order, the hardware
    // prefetches both arrays, and the critical path is shorter without the
    // mask.
    let packed = n <= 1 << 24 && !few_runs(last_col);
    let tag_mask = if packed { u32::MAX } else { 0 };
    let mut next = vec![0u32; n];
    // Keep the current byte's cursor in a register through a run of it,
    // instead of each step waiting on the previous one's store.
    let mut cursor = start;
    let mut cur_b = last_col[0];
    let mut cur = cursor[cur_b as usize];
    for (i, &b) in last_col.iter().enumerate() {
        if b != cur_b {
            cursor[cur_b as usize] = cur;
            cur_b = b;
            cur = cursor[b as usize];
        }
        next[cur] = i as u32 | ((b as u32) << 24 & tag_mask);
        cur += 1;
    }
    let base = out.len();
    out.resize(base + n, 0);
    if packed {
        let mut v = next[primary];
        for o in out[base..].iter_mut() {
            *o = (v >> 24) as u8;
            v = next[(v & 0x00FF_FFFF) as usize];
        }
    } else {
        let mut p = next[primary] as usize;
        for o in out[base..].iter_mut() {
            *o = last_col[p];
            p = next[p] as usize;
        }
    }
    Ok(())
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

#[cfg(test)]
mod transform_tests {
    use super::*;
    use alloc::vec::Vec;

    /// Reference O(n² log n) rotation sort, used to cross-check the fast
    /// prefix-doubling sort. Builds every rotation explicitly and sorts.
    fn reference_forward(block: &[u8]) -> (Vec<u8>, usize) {
        let n = block.len();
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| {
            for off in 0..n {
                let ca = block[(a + off) % n];
                let cb = block[(b + off) % n];
                if ca != cb {
                    return ca.cmp(&cb);
                }
            }
            core::cmp::Ordering::Equal
        });
        let mut last = Vec::with_capacity(n);
        let mut primary = 0;
        for (r, &start) in idx.iter().enumerate() {
            let prev = if start == 0 { n - 1 } else { start - 1 };
            last.push(block[prev]);
            if start == 0 {
                primary = r;
            }
        }
        (last, primary)
    }

    fn roundtrip(block: &[u8]) {
        let (l, p) = forward(block);
        assert_eq!(l.len(), block.len());
        let mut out = Vec::new();
        inverse(&l, p, &mut out).unwrap();
        assert_eq!(out, block, "roundtrip mismatch for {block:?}");
    }

    #[test]
    fn forward_matches_reference() {
        let cases: &[&[u8]] = &[
            b"banana",
            b"mississippi",
            b"abracadabra",
            b"aaaaaa",
            b"a",
            b"ab",
            b"ba",
            b"the quick brown fox jumps over the lazy dog",
            &[0, 0, 0, 1, 0, 0],
            &[255, 0, 255, 0, 255],
        ];
        for &c in cases {
            let fast = forward(c);
            let reference = reference_forward(c);
            assert_eq!(fast, reference, "forward mismatch for {c:?}");
            roundtrip(c);
        }
    }

    #[test]
    fn single_byte() {
        let (l, p) = forward(b"Z");
        assert_eq!(l, b"Z");
        assert_eq!(p, 0);
        roundtrip(b"Z");
    }

    #[test]
    fn all_same_byte() {
        let block = [7u8; 64];
        let (l, p) = forward(&block);
        // Every rotation is identical, so the last column is all 7s and the
        // primary index is well-defined (the stable sort keeps offset 0 first
        // among equal rotations, so primary == 0).
        assert_eq!(l, block);
        assert_eq!(p, 0);
        roundtrip(&block);
    }

    #[test]
    fn few_and_many_runs() {
        // Both inverse walks: columns of a few runs and of many.
        let mut block = vec![b'x'; 5000];
        block[1234] = b'y';
        block[4000] = b'a';
        roundtrip(&block);
        assert!(few_runs(&forward(&block).0));
        let block: Vec<u8> = (0..5000u32).map(|i| (i * 7 % 13) as u8).collect();
        roundtrip(&block);
        let varied: Vec<u8> = (0..5000u32).map(|i| (i * i % 251) as u8).collect();
        assert!(!few_runs(&forward(&varied).0));
        roundtrip(&varied);
    }

    #[test]
    fn inverse_rejects_bad_primary() {
        let mut out = Vec::new();
        assert_eq!(inverse(b"abc", 3, &mut out), Err(Error::Corrupt));
        assert_eq!(inverse(b"", 0, &mut out), Err(Error::Corrupt));
    }

    #[test]
    fn banana_known_last_column() {
        // Classic worked example. Rotations of "banana" sorted:
        //   abanan, anaban, ananab, banana, nabana, nanaba
        // last column = "nnbaaa", primary index of "banana" is row 3.
        let (l, p) = forward(b"banana");
        assert_eq!(l, b"nnbaaa");
        assert_eq!(p, 3);
    }
}
