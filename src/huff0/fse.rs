//! Finite State Entropy (FSE) decoder for Zstandard.
//!
//! Reference: RFC 8478 §4.1. FSE is a tabular ANS entropy coder. Each table
//! has a fixed power-of-two size `2^accuracy_log` and is built from a
//! `Normalized_Counts[]` array (one entry per symbol giving its assigned
//! probability proportion).
//!
//! Decoding a stream:
//!  1. Read `accuracy_log` bits to initialize each state.
//!  2. Repeatedly: look up `(symbol, num_bits, base_state)` in the table,
//!     emit `symbol`, then state = base_state + read(num_bits).
//!
//! Encoding is not implemented (encoder remains Raw_Block-only).

use alloc::vec::Vec;

use crate::error::Error;
use crate::huff0::bitreader::RevBitReader;

/// One decoded entry in the FSE decode table.
///
/// "Decode table" in the spec sense: indexed by *current state*, gives the
/// symbol emitted at that state and the next-state recipe.
#[derive(Clone, Copy, Debug)]
pub struct FseEntry {
    pub symbol: u16,
    pub num_bits: u8,
    pub base_state: u16,
}

/// FSE decode table built from a Normalized_Counts array.
pub struct FseTable {
    pub accuracy_log: u8,
    /// `entries[state]` — table size is `1 << accuracy_log`.
    pub entries: Vec<FseEntry>,
}

impl FseTable {
    pub fn size(&self) -> usize {
        self.entries.len()
    }

    /// Build a decode table from a normalized-count distribution.
    ///
    /// `counts[sym]` is the spec's normalized count. A value of `-1` is the
    /// "less-than-1 probability" marker which gets a dedicated state with
    /// `num_bits = accuracy_log` (so reading that state's bits gives any
    /// valid follow-up state).
    pub fn from_normalized(counts: &[i16], accuracy_log: u8) -> Result<Self, Error> {
        if accuracy_log == 0 || accuracy_log > 9 || counts.len() > 256 {
            return Err(Error::Corrupt);
        }
        let table_size = 1usize << accuracy_log;
        let mask = table_size - 1;

        // The distribution must fill the table exactly ("less-than-1"
        // symbols take one slot each); that also keeps the spreading walk
        // below finite.
        let mut sum = 0usize;
        for &c in counts {
            sum += match c {
                -1 => 1,
                c if c >= 0 => c as usize,
                _ => return Err(Error::Corrupt),
            };
        }
        if sum != table_size {
            return Err(Error::Corrupt);
        }

        // Spread symbols across the table using zstd's spreading algorithm
        // (RFC 8478 §4.1.1): "less-than-1" symbols are placed from the end
        // of the table downward, then the remaining symbols are spread by
        // walking `step = (table_size >> 1) + (table_size >> 3) + 3` with a
        // mod-table_size, skipping the slots the former took (all of them at
        // or above `high`).
        let mut symbol_at = [0u8; 512];
        // Per symbol, the "next" counter of the state construction below.
        let mut sym_next = [0u16; 256];
        let mut high = table_size;
        for (sym, &c) in counts.iter().enumerate() {
            if c == -1 {
                high -= 1;
                symbol_at[high] = sym as u8;
            } else {
                sym_next[sym] = c as u16;
            }
        }
        let step = (table_size >> 1) + (table_size >> 3) + 3;
        let mut pos = 0usize;
        for (sym, &c) in counts.iter().enumerate() {
            for _ in 0..c.max(0) {
                symbol_at[pos] = sym as u8;
                // `high >= 1` here: this symbol's own slots are below it.
                pos = (pos + step) & mask;
                while pos >= high {
                    pos = (pos + step) & mask;
                }
            }
        }

        // Now compute the transitions. Per symbol a "next" counter starts
        // at its count; for each of its states in table order, num_bits =
        // accuracy_log - floor(log2(next)), base_state = (next << num_bits)
        // - table_size, then next += 1. A "less-than-1" state reads
        // accuracy_log bits from base 0 (any state may follow).
        let mut entries = Vec::with_capacity(table_size);
        for &sym in &symbol_at[..table_size] {
            let cnt = counts[usize::from(sym)];
            let entry = if cnt == -1 {
                FseEntry {
                    symbol: u16::from(sym),
                    num_bits: accuracy_log,
                    base_state: 0,
                }
            } else {
                let next = u32::from(sym_next[usize::from(sym)]);
                sym_next[usize::from(sym)] += 1;
                // next is in count..2 * count, so 1 <= next <= table_size.
                let num_bits = u32::from(accuracy_log) - (31 - next.leading_zeros());
                let base_state = (next << num_bits) as usize - table_size;
                FseEntry {
                    symbol: u16::from(sym),
                    num_bits: num_bits as u8,
                    base_state: base_state as u16,
                }
            };
            entries.push(entry);
        }

        Ok(Self {
            accuracy_log,
            entries,
        })
    }
}

/// Most symbols an FSE table header can describe here (the largest
/// alphabet, match lengths, has 53).
pub const MAX_FSE_SYMBOLS: usize = 64;

/// Normalized counts read from an FSE table header by [`read_counts`].
pub struct NormCounts {
    /// `counts[..symbols]` are the symbols' counts, `-1` for the
    /// "less-than-1" probability; the sum (with `-1` as 1) is
    /// `1 << accuracy_log`.
    pub counts: [i16; MAX_FSE_SYMBOLS],
    pub symbols: usize,
    pub accuracy_log: u8,
}

impl NormCounts {
    /// The counts of the symbols the header described.
    pub fn counts(&self) -> &[i16] {
        &self.counts[..self.symbols]
    }
}

/// Read the standard "FSE_Table" preamble (RFC 8878 §4.1.1) at the start of
/// `data`: its accuracy log (at most `max_accuracy_log`) and the normalized
/// counts of symbols `0..=max_symbol` (`max_symbol < MAX_FSE_SYMBOLS`).
/// Returns them with the number of bytes the header takes (it is padded to
/// a whole byte). Bits past the end of `data` read as zeros; the caller
/// checks the byte count against what it has.
///
/// The header is a forward, LSB-first bit stream.
pub fn read_counts(
    data: &[u8],
    max_accuracy_log: u8,
    max_symbol: u16,
) -> Result<(NormCounts, usize), Error> {
    let max_symbol = usize::from(max_symbol);
    if max_symbol >= MAX_FSE_SYMBOLS {
        return Err(Error::Corrupt);
    }
    // The 64 bits of `data` from bit `pos` on, zeros past its end.
    let peek = |pos: usize| -> u64 {
        let i = pos >> 3;
        let mut w = [0u8; 8];
        if let Some(b) = data.get(i..i + 8) {
            w.copy_from_slice(b);
        } else if let Some(b) = data.get(i..) {
            w[..b.len()].copy_from_slice(b);
        }
        u64::from_le_bytes(w) >> (pos & 7)
    };

    let mut out = NormCounts {
        counts: [0; MAX_FSE_SYMBOLS],
        symbols: 0,
        accuracy_log: 0,
    };
    // Accuracy_Log = 5 + the first 4 bits.
    let accuracy_log = (peek(0) & 15) as u8 + 5;
    if accuracy_log > max_accuracy_log {
        return Err(Error::Corrupt);
    }
    let mut pos = 4usize;
    // The spec's running counter: one more than the probability points
    // still to hand out.
    let mut remaining = (1i32 << accuracy_log) + 1;
    let mut symbol = 0usize;
    let mut previous_is_zero = false;

    while remaining > 1 && symbol <= max_symbol {
        if previous_is_zero {
            // A run of zero-count symbols: 2-bit repeat counts, a 3
            // meaning another follows.
            let mut zeros = 0usize;
            loop {
                let v = (peek(pos) & 3) as usize;
                pos += 2;
                zeros += v;
                if v != 3 {
                    break;
                }
                if zeros > MAX_FSE_SYMBOLS {
                    return Err(Error::Corrupt);
                }
            }
            symbol += zeros;
            if symbol > max_symbol + 1 {
                return Err(Error::Corrupt);
            }
            previous_is_zero = false;
            continue;
        }
        // A value of `nb_bits` or `nb_bits - 1` bits (RFC 8878 §4.1.1),
        // `nb_bits = ceil(log2(remaining + 1))` with `remaining >= 2`.
        let rem = remaining as u32;
        let nb_bits = 32 - rem.leading_zeros();
        let threshold = (1u32 << nb_bits) - 1 - rem;
        let bits = peek(pos) as u32 & ((1u32 << nb_bits) - 1);
        let half = 1u32 << (nb_bits - 1);
        let low = bits & (half - 1);
        let value = if low < threshold {
            pos += nb_bits as usize - 1;
            low
        } else {
            pos += nb_bits as usize;
            if bits >= half { bits - threshold } else { bits }
        };
        let proba = value as i32 - 1;
        out.counts[symbol] = proba as i16;
        if proba == 0 {
            previous_is_zero = true;
        } else {
            let used = proba.abs();
            if used > remaining - 1 {
                return Err(Error::Corrupt);
            }
            remaining -= used;
        }
        symbol += 1;
    }
    if remaining != 1 {
        return Err(Error::Corrupt);
    }
    out.symbols = symbol;
    out.accuracy_log = accuracy_log;
    Ok((out, pos.div_ceil(8)))
}

/// Decode the standard "FSE_Table" preamble that precedes any FSE-compressed
/// data block (§4.1.1) and build its decoding table.
///
/// Returns `(table, bytes_consumed)`; see [`read_counts`].
pub fn decode_fse_table(
    data: &[u8],
    max_accuracy_log: u8,
    max_symbol: u16,
) -> Result<(FseTable, usize), Error> {
    let (n, consumed) = read_counts(data, max_accuracy_log, max_symbol)?;
    let table = FseTable::from_normalized(n.counts(), n.accuracy_log)?;
    Ok((table, consumed))
}

/// Active FSE decoder state. Holds a reference to a table; the bit reader is
/// passed in per call.
pub struct FseState {
    pub state: u16,
}

impl FseState {
    /// Initialize state by reading `accuracy_log` bits from the bit reader.
    pub fn init(table: &FseTable, br: &mut RevBitReader<'_>) -> Result<Self, Error> {
        let s = br.read(table.accuracy_log as u32)? as u16;
        if (s as usize) >= table.size() {
            return Err(Error::Corrupt);
        }
        Ok(Self { state: s })
    }

    /// Return the table entry for the current state. The entry carries the
    /// emitted symbol plus the `(num_bits, base_state)` recipe for the next
    /// transition; fetching it once lets a caller read the symbol and then
    /// [`Self::advance_with`] using the same load instead of re-indexing.
    #[inline]
    pub fn entry(&self, table: &FseTable) -> FseEntry {
        table.entries[self.state as usize]
    }

    /// Return the current symbol (without advancing state).
    #[inline]
    pub fn symbol(&self, table: &FseTable) -> u16 {
        table.entries[self.state as usize].symbol
    }

    /// Advance using a pre-fetched [`FseEntry`] (from [`Self::entry`]) for the
    /// *current* state, avoiding a second bounds-checked table index.
    #[inline]
    pub fn advance_with(
        &mut self,
        e: FseEntry,
        table_size: usize,
        br: &mut RevBitReader<'_>,
    ) -> Result<(), Error> {
        // Most table entries carry a non-trivial `num_bits`, but a meaningful
        // fraction are 0 (max-probability symbols); skip the bit-reader call
        // entirely in that case — `base_state` is already the next state.
        let next = if e.num_bits == 0 {
            e.base_state
        } else {
            let extra = br.read(e.num_bits as u32)? as u16;
            e.base_state.wrapping_add(extra)
        };
        if (next as usize) >= table_size {
            return Err(Error::Corrupt);
        }
        self.state = next;
        Ok(())
    }

    /// Advance: read `num_bits` from the reader and update state.
    #[inline]
    pub fn advance(&mut self, table: &FseTable, br: &mut RevBitReader<'_>) -> Result<(), Error> {
        let e = table.entries[self.state as usize];
        self.advance_with(e, table.size(), br)
    }
}

// ─── default tables (RFC 8478 §3.1.1.3.2.2.1) ─────────────────────────────

/// Predefined distributions for literal lengths.
pub fn default_ll_table() -> FseTable {
    let counts: [i16; 36] = [
        4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1,
        1, 1, -1, -1, -1, -1,
    ];
    FseTable::from_normalized(&counts, 6).unwrap()
}

/// Predefined distributions for match lengths.
pub fn default_ml_table() -> FseTable {
    // From zstd reference (ML_defaultNorm, 53 values, sum = 64).
    let counts: [i16; 53] = [
        1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
    ];
    FseTable::from_normalized(&counts, 6).unwrap()
}

/// Predefined distributions for offset codes.
pub fn default_of_table() -> FseTable {
    let counts: [i16; 29] = [
        1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
    ];
    FseTable::from_normalized(&counts, 5).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_tables_build() {
        let ll = default_ll_table();
        assert_eq!(ll.size(), 64);
        let ml = default_ml_table();
        assert_eq!(ml.size(), 64);
        let of = default_of_table();
        assert_eq!(of.size(), 32);
    }

    #[test]
    fn tiny_normalized_distribution() {
        // accuracy_log=2 → table_size=4. counts must sum to 4.
        let counts = [2i16, 2];
        let t = FseTable::from_normalized(&counts, 2).unwrap();
        assert_eq!(t.size(), 4);
        // every entry's symbol should be 0 or 1
        for e in &t.entries {
            assert!(e.symbol < 2);
        }
    }

    #[test]
    fn less_than_one_symbol() {
        // accuracy_log=2 → table_size=4. counts=[3,-1,1,-1] sums to 3+1=4
        // (-1 contributes 1 nominal slot). Wait — the spec says counts must
        // sum to table_size where -1 counts as 1 slot. So [3, 1] sum=4 works,
        // and [3, -1] would sum to 3 + (-1 → 1) → mismatched. Use [2, -1, -1]
        // → 2 + 1 + 1 = 4.
        let counts = [2i16, -1, -1];
        let t = FseTable::from_normalized(&counts, 2).unwrap();
        assert_eq!(t.size(), 4);
        // exactly two entries should have num_bits = accuracy_log (the
        // less-than-1 symbols)
        let prob1 = t.entries.iter().filter(|e| e.num_bits == 2).count();
        assert_eq!(prob1, 2);
    }
}
