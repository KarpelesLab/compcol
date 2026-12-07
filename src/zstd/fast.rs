//! Single-table "fast" match finder for level 1 and the negative levels.
//!
//! One direct-mapped table of positions keyed on a hash of the next eight
//! bytes; each probed position looks there once and checks the most recent
//! repeat offset one byte ahead. Nothing else is searched: no second table,
//! no chains, no lazy step. A miss moves on by a stride that grows with the
//! length of the current literal run (and with the acceleration of the
//! negative levels), so incompressible input is crossed quickly. Only a
//! couple of positions inside each match are recorded.
//!
//! Keying on eight bytes makes the table hold the starts of the longer
//! repeats: the matches found are fewer and longer than with a shorter key,
//! which costs little ratio (the table is the larger for it) and saves the
//! per-sequence work of the many short ones.
//!
//! This is the cheapest parse that still finds most of the repetition in
//! text; [`crate::zstd::dfast`] spends roughly twice the work per position
//! for a few percent better ratio, which levels 2 and 3 buy.

use alloc::boxed::Box;
use alloc::vec;

use crate::zstd::encoder::{SeqStore, assign_offset};
use crate::zstd::matcher::MAX_MATCH;

/// log2 of the table's entry count.
const HASH_LOG: u32 = 15;
const TABLE_LEN: usize = 1 << HASH_LOG;

const PRIME8: u64 = 0xCF1B_BCDC_B7A5_6463;

/// The position table. Entries are positions in the encoder's window
/// buffer; each is only a hint, confirmed by comparing bytes before use.
pub(crate) struct Fast {
    table: Box<[u32; TABLE_LEN]>,
}

#[inline(always)]
fn read8(b: &[u8], i: usize) -> u64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&b[i..i + 8]);
    u64::from_le_bytes(w)
}

#[inline(always)]
pub(crate) fn read16(b: &[u8], i: usize) -> u128 {
    let mut w = [0u8; 16];
    w.copy_from_slice(&b[i..i + 16]);
    u128::from_le_bytes(w)
}

#[inline(always)]
fn read4(b: &[u8], i: usize) -> u32 {
    let mut w = [0u8; 4];
    w.copy_from_slice(&b[i..i + 4]);
    u32::from_le_bytes(w)
}

/// Hash of the eight bytes of `v`; always `< TABLE_LEN`.
#[inline(always)]
fn hash8(v: u64) -> usize {
    (v.wrapping_mul(PRIME8) >> (64 - HASH_LOG)) as usize
}

impl Fast {
    pub(crate) fn new() -> Self {
        let table: Box<[u32]> = vec![0u32; TABLE_LEN].into_boxed_slice();
        Self {
            // The length is TABLE_LEN by construction.
            table: table.try_into().unwrap_or_else(|_| unreachable!()),
        }
    }

    /// Forget every position (the window was dropped).
    pub(crate) fn clear(&mut self) {
        self.table.fill(0);
    }

    /// The window lost its first `dropped` bytes: shift the recorded
    /// positions down, emptying those that pointed into the dropped part.
    pub(crate) fn rebase(&mut self, dropped: usize) {
        let d = u32::try_from(dropped).unwrap_or(u32::MAX);
        for v in self.table.iter_mut() {
            *v = v.saturating_sub(d);
        }
    }

    /// Parse `buf[start..]` (with `buf[..start]` as match history) into
    /// sequences and literals appended to `out`, updating the repeat offsets
    /// `reps` as the decoder will. No match reaches back more than
    /// `max_dist` bytes. `accel` is the acceleration of the negative levels
    /// (0 otherwise). Bytes after the last sequence are left for the caller
    /// to add as trailing literals; the return value is where they start.
    pub(crate) fn parse(
        &mut self,
        buf: &[u8],
        start: usize,
        reps: &mut [u32; 3],
        accel: usize,
        max_dist: usize,
        out: &mut SeqStore,
    ) -> usize {
        if accel == 0 {
            self.parse_with::<false>(buf, start, reps, 0, max_dist, out)
        } else {
            self.parse_with::<true>(buf, start, reps, accel, max_dist, out)
        }
    }

    /// [`Self::parse`], specialised on whether there is an acceleration.
    ///
    /// After a miss the search moves on by a stride of `1 + run / 256`
    /// bytes, times `1 + accel` at the negative levels, `run` being the
    /// length of the current literal run: one byte at a time inside text at
    /// level 1, and in growing strides across incompressible stretches.
    /// Level 1 probes two positions a stride apart per step (so the two
    /// table lookups overlap), the negative levels one.
    #[inline(always)]
    fn parse_with<const ACCEL: bool>(
        &mut self,
        buf: &[u8],
        start: usize,
        reps: &mut [u32; 3],
        accel: usize,
        max_dist: usize,
        out: &mut SeqStore,
    ) -> usize {
        let n = buf.len();
        if n < 16 || start > n - 16 {
            return start;
        }
        let step1 = 1 + accel;
        // A probe reads 8 bytes, a pair of adjacent ones 16.
        let ilimit = n - 16;
        let mut anchor = start;
        let mut ip = start;
        let mut rp = *reps;
        // The repeat offset `rp[0]` can be tried at `ip + 1` once
        // `ip >= rep_from`: it then stays inside the buffer, and it is never
        // tried if it reaches beyond the window.
        let rep_from = |r: u32| {
            let r = r as usize;
            if r <= max_dist { r - 1 } else { usize::MAX }
        };
        let mut r0_from = rep_from(rp[0]);
        // A table entry `c` read at position `p` is usable when it is behind
        // `p` and within the window.
        let usable = |c: usize, p: usize| p.wrapping_sub(c).wrapping_sub(1) < max_dist;
        let table = &mut *self.table;
        let mut sink = out.sink();

        'search: loop {
            // The match's position and its source: the repeat offset at
            // `ip + 1` (which then codes as repeat 1, the literal run being
            // non-empty), else the table's candidate(s).
            let (mut p, mut c) = if ACCEL {
                // One position per step.
                let stride = (1 + ((ip - anchor) >> 8)) * step1;
                if ip >= ilimit {
                    break;
                }
                let v0 = read8(buf, ip);
                let h0 = hash8(v0);
                let c0 = table[h0] as usize;
                table[h0] = ip as u32;
                if ip >= r0_from && read4(buf, ip + 1 - rp[0] as usize) == (v0 >> 8) as u32 {
                    (ip + 1, ip + 1 - rp[0] as usize)
                } else if usable(c0, ip) && read4(buf, c0) == v0 as u32 {
                    (ip, c0)
                } else {
                    ip += stride;
                    continue;
                }
            } else {
                // Two positions, `ip` and `ip1`, per step: both table slots
                // are read before either candidate is checked, so the two
                // lookups overlap.
                let stride = 1 + ((ip - anchor) >> 8);
                let ip1 = ip + stride;
                if ip1 >= ilimit {
                    break;
                }
                let (v0, v1) = if stride == 1 {
                    let x = read16(buf, ip);
                    (x as u64, (x >> 8) as u64)
                } else {
                    (read8(buf, ip), read8(buf, ip1))
                };
                let h0 = hash8(v0);
                let h1 = hash8(v1);
                let c0 = table[h0] as usize;
                table[h0] = ip as u32;
                let c1 = table[h1] as usize;
                table[h1] = ip1 as u32;
                if ip >= r0_from && read4(buf, ip + 1 - rp[0] as usize) == (v0 >> 8) as u32 {
                    (ip + 1, ip + 1 - rp[0] as usize)
                } else if usable(c0, ip) && read4(buf, c0) == v0 as u32 {
                    (ip, c0)
                } else if usable(c1, ip1) && read4(buf, c1) == v1 as u32 {
                    (ip1, c1)
                } else {
                    ip += 2 * stride;
                    continue;
                }
            };

            loop {
                let mut len = 4 + extend(buf, c + 4, p + 4);
                // Grow the match backwards over the pending literals (not at
                // the negative levels, whose ratio is meant to fall steadily
                // with the acceleration).
                let back = if !ACCEL {
                    extend_back(buf, p, c, (p - anchor).min(c))
                } else {
                    0
                };
                len = (len + back).min(MAX_MATCH);
                let s = p - back;
                let ll = s - anchor;
                let offset_value = assign_offset((p - c) as u32, ll as u32, &mut rp);
                sink.push(buf, anchor, ll, len, offset_value);
                ip = s + len;
                anchor = ip;
                if ip >= ilimit {
                    break 'search;
                }
                // Index a position near the start of the match and one just
                // before its end, so the next repetition of this stretch is
                // found.
                table[hash8(read8(buf, s + 2))] = (s + 2) as u32;
                table[hash8(read8(buf, ip - 2))] = (ip - 2) as u32;

                // An immediate repeat with the second offset (literal run
                // 0, so it codes as repeat 1 and swaps the first two
                // offsets) is taken straight away.
                let r1 = rp[1] as usize;
                if r1 > ip || r1 > max_dist || read4(buf, ip) != read4(buf, ip - r1) {
                    break;
                }
                p = ip;
                c = ip - r1;
            }
            r0_from = rep_from(rp[0]);
        }
        let counts = sink.finish();
        out.commit(counts);
        *reps = rp;
        anchor
    }
}

/// How many bytes before `b` agree with those before `a` (`a < b`), up to
/// `max`.
///
/// The first eight bytes are compared as one word and the count taken from
/// where they first differ, so the usual outcome (no or a few bytes) costs
/// no branch on the data.
#[inline(always)]
pub(crate) fn extend_back(buf: &[u8], b: usize, a: usize, max: usize) -> usize {
    if a >= 8 {
        // The highest byte of each word is the one just before `a` / `b`.
        let x = read8(buf, a - 8) ^ read8(buf, b - 8);
        let k = (x.leading_zeros() / 8) as usize;
        if k < 8 || max <= 8 {
            return k.min(max);
        }
    }
    let mut k = 0;
    while k < max && buf[b - k - 1] == buf[a - k - 1] {
        k += 1;
    }
    k
}

/// Length of the common run of `buf[a..]` and `buf[b..]` (`a < b`), up to
/// the end of the buffer.
///
/// The first sixteen bytes are compared at once, so matches shorter than
/// that (most of them) cost one predictable branch.
#[inline(always)]
pub(crate) fn extend(buf: &[u8], mut a: usize, mut b: usize) -> usize {
    let n = buf.len();
    let from = b;
    if b + 16 <= n {
        let x = read16(buf, a) ^ read16(buf, b);
        let l = (x.trailing_zeros() / 8) as usize;
        if l < 16 {
            return l;
        }
        a += 16;
        b += 16;
    }
    while b + 8 <= n {
        let x = read8(buf, a) ^ read8(buf, b);
        if x != 0 {
            return b - from + (x.trailing_zeros() / 8) as usize;
        }
        a += 8;
        b += 8;
    }
    while b < n && buf[a] == buf[b] {
        a += 1;
        b += 1;
    }
    b - from
}
