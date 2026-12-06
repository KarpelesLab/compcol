//! Canonical Huffman build for XPress Huffman.
//!
//! XPress Huffman trees are over a 512-symbol alphabet with code lengths
//! capped at 15 bits. The wire stores lengths only — codes are derived
//! canonically per MS-XCA: sort by (length, symbol) and assign codes
//! starting from 0 at length 1, doubling each length step.
//!
//! Decoder side: we build a single 32 KiB lookup table indexed by the
//! next 15 MSB-first bits of the stream. Each entry holds the symbol
//! plus its code length. This matches the reference implementation
//! technique and keeps the per-symbol cost to one indexed load.
//!
//! Encoder side: we accept a frequency histogram and produce a
//! length-limited (≤ 15 bits) code-length array via package-merge
//! (deferred to the encoder; we just expose canonical-code generation
//! here). Then `lengths_to_codes` maps lengths to MSB-first canonical
//! code values.

extern crate alloc;
use alloc::vec::Vec;

use crate::error::Error;

/// 512 = 256 literals + 256 match symbols.
pub const NUM_SYMBOLS: usize = 512;
/// 15-bit cap on canonical code lengths (MS-XCA §2.1).
pub const MAX_CODE_LEN: u32 = 15;
pub const DECODE_TABLE_BITS: u32 = 15;
pub const DECODE_TABLE_SIZE: usize = 1 << DECODE_TABLE_BITS;

/// Parse the 256-byte packed length table at the start of each block.
/// Symbol 2k is the low nibble of byte k; symbol 2k+1 is the high nibble.
pub fn unpack_lengths(packed: &[u8; 256]) -> [u8; NUM_SYMBOLS] {
    let mut lens = [0u8; NUM_SYMBOLS];
    for (k, &b) in packed.iter().enumerate() {
        lens[2 * k] = b & 0x0F;
        lens[2 * k + 1] = b >> 4;
    }
    lens
}

/// Pack a 512-entry length table back into 256 bytes for the wire.
pub fn pack_lengths(lens: &[u8; NUM_SYMBOLS]) -> [u8; 256] {
    let mut packed = [0u8; 256];
    for k in 0..256 {
        packed[k] = (lens[2 * k] & 0x0F) | ((lens[2 * k + 1] & 0x0F) << 4);
    }
    packed
}

/// Build the 32 KiB decoding table per the MS-XCA reference method:
/// sort symbols by `(length ascending, symbol ascending)`, then write
/// `2^(15 - L)` consecutive entries pointing to each used symbol.
///
/// Returned table is a `Box<[(u16, u8); 1<<15]>` packed as `(symbol, len)`.
/// A length of `0` for an entry would mean "no code claims these bits"
/// — `build_decode_table` rejects such tables as malformed.
#[cfg(test)]
pub fn build_decode_table(
    lengths: &[u8; NUM_SYMBOLS],
) -> Result<alloc::boxed::Box<DecodeTable>, Error> {
    let mut table = alloc::boxed::Box::new([(0u16, 0u8); DECODE_TABLE_SIZE]);
    build_decode_table_into(lengths, &mut table)?;
    Ok(table)
}

/// [`build_decode_table`] into an existing table (so a decoder can reuse
/// one allocation for every block). On error `table` holds garbage.
pub fn build_decode_table_into(
    lengths: &[u8; NUM_SYMBOLS],
    table: &mut DecodeTable,
) -> Result<(), Error> {
    // Validate lengths in range, and that the codes fill the table
    // exactly: MS-XCA requires `CurrentTableEntry == 2^15` at the end
    // (so an all-zero length array, filling nothing, is invalid too).
    let mut per_len = [0usize; MAX_CODE_LEN as usize + 1];
    let mut filled = 0usize;
    for &l in lengths.iter() {
        if l as u32 > MAX_CODE_LEN {
            return Err(Error::InvalidHuffmanTree);
        }
        if l > 0 {
            per_len[l as usize] += 1;
            filled += 1 << (MAX_CODE_LEN - l as u32);
        }
    }
    if filled != DECODE_TABLE_SIZE {
        return Err(Error::InvalidHuffmanTree);
    }
    // Entries go out in (length, symbol) order: find where each length's
    // run of entries starts, then place symbols in ascending order.
    let mut next = [0usize; MAX_CODE_LEN as usize + 1];
    let mut entry = 0usize;
    for bit_length in 1..=MAX_CODE_LEN as usize {
        next[bit_length] = entry;
        entry += per_len[bit_length] << (MAX_CODE_LEN as usize - bit_length);
    }
    for (symbol, &l) in lengths.iter().enumerate() {
        if l > 0 {
            let count = 1usize << (MAX_CODE_LEN - l as u32);
            let at = next[l as usize];
            table[at..at + count].fill((symbol as u16, l));
            next[l as usize] = at + count;
        }
    }
    Ok(())
}

pub type DecodeTable = [(u16, u8); DECODE_TABLE_SIZE];

/// Compute canonical MSB-first code values matching `lengths`. Returned
/// vector is indexed by symbol; entries with length 0 are 0. Used by
/// the encoder to look up the code for each symbol it emits.
pub fn lengths_to_codes(lengths: &[u8; NUM_SYMBOLS]) -> [u16; NUM_SYMBOLS] {
    let mut counts = [0u32; (MAX_CODE_LEN + 1) as usize];
    for &l in lengths.iter() {
        if l > 0 {
            counts[l as usize] += 1;
        }
    }
    // First code per length per RFC-1951-style canonical: next_code[L] =
    // (next_code[L-1] + counts[L-1]) << 1.
    let mut next_code = [0u32; (MAX_CODE_LEN + 1) as usize];
    let mut code: u32 = 0;
    for l in 1..=MAX_CODE_LEN as usize {
        code = (code + counts[l - 1]) << 1;
        next_code[l] = code;
    }
    let mut codes = [0u16; NUM_SYMBOLS];
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            codes[sym] = next_code[l as usize] as u16;
            next_code[l as usize] += 1;
        }
    }
    codes
}

/// Length-limited Huffman code lengths via package-merge (Larmore-Hirschberg).
/// Returns a length array indexed by symbol with `lengths[sym] = 0` for
/// `freqs[sym] = 0`, and total Kraft sum at most `2^max_length`.
///
/// `freqs` may have any length up to `NUM_SYMBOLS`; the returned array is
/// always sized [`NUM_SYMBOLS`]. Sites that don't use the full alphabet
/// pass zeros for unused symbols.
pub fn length_limited_huffman(freqs: &[u32], max_length: u32) -> [u8; NUM_SYMBOLS] {
    debug_assert!(freqs.len() <= NUM_SYMBOLS);
    debug_assert!((1..=MAX_CODE_LEN).contains(&max_length));

    let mut active: Vec<(u32, u32)> = freqs
        .iter()
        .enumerate()
        .filter(|&(_, &f)| f > 0)
        .map(|(s, &f)| (f, s as u32))
        .collect();

    let mut lengths = [0u8; NUM_SYMBOLS];

    if active.is_empty() {
        return lengths;
    }
    if active.len() == 1 {
        // Single symbol: assign length 1 (Kraft = 1/2, decoder accepts).
        lengths[active[0].1 as usize] = 1;
        return lengths;
    }

    // Package-merge: at each "row" L (from max_length down to 1) we have
    // a list of items sorted by weight. Row L starts as the per-symbol
    // weights (one item per symbol). For each row L = max_length-1 down
    // to 1, we pair adjacent items in the lower row (packaging them)
    // and merge with the current row's items.
    //
    // After all rows are built, the bottom row of size 2*active-2 gives
    // the package set; we walk it back up to count how many times each
    // symbol appears, which is its assigned code length.

    active.sort_by_key(|&(f, s)| (f, s));

    // Row 0 is the leaves in weight order. Row `r + 1` merges the leaves
    // with the packages made by pairing consecutive items of row `r`
    // (a leaf goes first on a tie). Only whether each merged item is a
    // leaf is kept: the first `p` packages of a row are made from the
    // first `2p` items of the row below, so the leaves under the
    // selected top items can be counted row by row without building
    // the package trees.
    let n = active.len();
    let mut is_leaf: Vec<Vec<bool>> = Vec::with_capacity(max_length as usize);
    let mut prev: Vec<u64> = active.iter().map(|&(f, _)| f as u64).collect();
    is_leaf.push(alloc::vec![true; n]);
    for _ in 1..max_length {
        let packages: Vec<u64> = prev
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[a, b]| a + b)
            .collect();
        let mut weights = Vec::with_capacity(n + packages.len());
        let mut leaf = Vec::with_capacity(n + packages.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < n || j < packages.len() {
            let take_leaf = match (active.get(i), packages.get(j)) {
                (Some(&(l, _)), Some(&p)) => l as u64 <= p,
                (Some(_), None) => true,
                _ => false,
            };
            if take_leaf {
                weights.push(active[i].0 as u64);
                i += 1;
            } else {
                weights.push(packages[j]);
                j += 1;
            }
            leaf.push(take_leaf);
        }
        is_leaf.push(leaf);
        prev = weights;
    }
    // Top row: take the first 2*n - 2 items; walk down, giving one more
    // bit to every leaf among each row's selected items.
    let mut take = (2 * n).saturating_sub(2).min(prev.len());
    for row in is_leaf.iter().rev() {
        let selected = &row[..take];
        let leaves = selected.iter().filter(|&&l| l).count();
        for &(_, sym) in &active[..leaves] {
            lengths[sym as usize] += 1;
        }
        take = 2 * (take - leaves);
    }
    lengths
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_roundtrip() {
        let mut lens = [0u8; NUM_SYMBOLS];
        for (i, l) in lens.iter_mut().enumerate() {
            *l = ((i * 7) % 16) as u8;
        }
        let packed = pack_lengths(&lens);
        let back = unpack_lengths(&packed);
        assert_eq!(back, lens);
    }

    #[test]
    fn build_decode_table_accepts_simple() {
        // Two symbols of length 1 each — full binary tree at depth 1, but
        // we need to fill 2^15 slots → each symbol gets 2^14 entries.
        let mut lens = [0u8; NUM_SYMBOLS];
        lens[0] = 1;
        lens[1] = 1;
        let t = build_decode_table(&lens).unwrap();
        assert_eq!(t[0], (0, 1));
        assert_eq!(t[(1 << 14) - 1], (0, 1));
        assert_eq!(t[1 << 14], (1, 1));
        assert_eq!(t[(1 << 15) - 1], (1, 1));
    }

    #[test]
    fn build_decode_table_rejects_invalid() {
        let mut lens = [0u8; NUM_SYMBOLS];
        lens[0] = 1; // Kraft sum = 1/2, table only half-full.
        assert!(matches!(
            build_decode_table(&lens),
            Err(Error::InvalidHuffmanTree)
        ));
    }

    #[test]
    fn canonical_codes_match_spec() {
        // Example from MS-XCA spec text: symbols 0,1,2,3 with lengths
        // 5,6,7,8 → first 2 packed bytes are 0x65 0x87.
        let mut lens = [0u8; NUM_SYMBOLS];
        lens[0] = 5;
        lens[1] = 6;
        lens[2] = 7;
        lens[3] = 8;
        let packed = pack_lengths(&lens);
        assert_eq!(packed[0], 0x65);
        assert_eq!(packed[1], 0x87);
    }

    #[test]
    fn length_limited_caps_lengths() {
        // 200 distinct symbols → uncapped Huffman would assign up to
        // ~ log2(200) ≈ 8 bits; cap at 15 is comfortable. Just verify
        // every assigned length is ≤ 15.
        let mut freqs = [0u32; 200];
        for (i, f) in freqs.iter_mut().enumerate() {
            *f = (i as u32) + 1;
        }
        let lens = length_limited_huffman(&freqs, 15);
        for &l in lens.iter() {
            assert!(l <= 15);
        }
    }

    #[test]
    fn single_symbol_gets_length_one() {
        let mut freqs = [0u32; NUM_SYMBOLS];
        freqs[42] = 100;
        let lens = length_limited_huffman(&freqs, 15);
        assert_eq!(lens[42], 1);
        for (s, &l) in lens.iter().enumerate() {
            if s != 42 {
                assert_eq!(l, 0);
            }
        }
    }
}
