//! "Double fast" match finder for the low compression levels.
//!
//! Two direct-mapped hash tables of positions, no chains: a *long* table
//! keyed on the next 8 bytes and a *short* one keyed on the next 5. Each
//! position probes both once (long first: an 8-byte agreement is the better
//! bet), plus the most recent repeat offset one byte ahead; a miss moves on
//! by a step that grows with the length of the current literal run, so
//! incompressible stretches are crossed quickly. Every probed position is
//! recorded in both tables, and a few positions inside each match as well.
//! Positions are taken two at a time, the four table slots read before any
//! candidate is checked, so the lookups overlap.
//!
//! Compared with the hash-chain matcher this does a bounded, small amount of
//! work per position and touches two table slots instead of walking a chain
//! through cold memory, which is where the chain matcher spent its time on
//! text. It finds somewhat fewer and shorter matches; the levels using it
//! trade that for speed, as libzstd's `fast`/`dfast` strategies do.

use alloc::vec;
use alloc::vec::Vec;

use crate::zstd::encoder::{SeqStore, assign_offset};
use crate::zstd::fast::{extend, extend_back, read16};
use crate::zstd::matcher::MAX_MATCH;

/// Table sizes (log2 of the entry count) for one level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DfastParams {
    pub long_log: u32,
    pub short_log: u32,
}

/// The two tables. Entries are positions in the encoder's window buffer;
/// an entry is only a hint, confirmed by comparing bytes before use, so
/// stale or empty (0) entries cost a failed probe and nothing else.
pub(crate) struct DoubleFast {
    long: Vec<u32>,
    short: Vec<u32>,
    long_shift: u32,
    short_shift: u32,
}

const PRIME8: u64 = 0xCF1B_BCDC_B7A5_6463;
const PRIME5: u64 = 0x9FB2_1C65_1E98_DF25;

#[inline(always)]
fn read8(b: &[u8], i: usize) -> u64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&b[i..i + 8]);
    u64::from_le_bytes(w)
}

#[inline(always)]
fn read4(b: &[u8], i: usize) -> u32 {
    let mut w = [0u8; 4];
    w.copy_from_slice(&b[i..i + 4]);
    u32::from_le_bytes(w)
}

impl DoubleFast {
    pub(crate) fn new(p: DfastParams) -> Self {
        Self {
            long: vec![0; 1 << p.long_log],
            short: vec![0; 1 << p.short_log],
            long_shift: 64 - p.long_log,
            short_shift: 64 - p.short_log,
        }
    }

    /// Forget every position (the window was dropped).
    pub(crate) fn clear(&mut self) {
        self.long.fill(0);
        self.short.fill(0);
    }

    /// The window lost its first `dropped` bytes: shift the recorded
    /// positions down, emptying those that pointed into the dropped part.
    pub(crate) fn rebase(&mut self, dropped: usize) {
        let d = u32::try_from(dropped).unwrap_or(u32::MAX);
        for v in self.long.iter_mut().chain(self.short.iter_mut()) {
            *v = v.saturating_sub(d);
        }
    }

    /// Parse `buf[start..]` (with `buf[..start]` as match history) into
    /// sequences and literals appended to `out`, updating the repeat offsets
    /// `reps` as the decoder will. No match reaches back more than
    /// `max_dist` bytes. Returns where the trailing literals (the bytes
    /// after the last sequence) start.
    pub(crate) fn parse(
        &mut self,
        buf: &[u8],
        start: usize,
        reps: &mut [u32; 3],
        max_dist: usize,
        out: &mut SeqStore,
    ) -> usize {
        // The levels' table sizes, as constants: the hashes then shift by a
        // constant and index the tables without a bounds check.
        match (64 - self.long_shift, 64 - self.short_shift) {
            (16, 14) => self.parse_with::<16, 14>(buf, start, reps, max_dist, out),
            (17, 16) => self.parse_with::<17, 16>(buf, start, reps, max_dist, out),
            _ => self.parse_with::<0, 0>(buf, start, reps, max_dist, out),
        }
    }

    /// [`Self::parse`] with tables of `1 << LONG` and `1 << SHORT` entries,
    /// or of the sizes the matcher was built with if those are 0.
    #[inline(always)]
    fn parse_with<const LONG: u32, const SHORT: u32>(
        &mut self,
        buf: &[u8],
        start: usize,
        reps: &mut [u32; 3],
        max_dist: usize,
        out: &mut SeqStore,
    ) -> usize {
        let (long_shift, short_shift) = if LONG == 0 {
            (self.long_shift, self.short_shift)
        } else {
            (64 - LONG, 64 - SHORT)
        };
        let long = &mut self.long[..1 << (64 - long_shift)];
        let short = &mut self.short[..1 << (64 - short_shift)];
        let hl = |v: u64| (v.wrapping_mul(PRIME8) >> long_shift) as usize;
        let hs = |v: u64| ((v << 24).wrapping_mul(PRIME5) >> short_shift) as usize;
        let n = buf.len();
        if n < start + 16 {
            return start;
        }
        // A probe reads 8 bytes, a pair of adjacent ones 16.
        let ilimit = n - 16;
        let mut anchor = start;
        let mut ip = start;
        // The repeat offsets live in a local for the loop.
        let mut rp = *reps;
        let mut sink = out.sink();
        // `cand` (taken from a table at position `at`) is usable when it is
        // behind `at` and within the window.
        let in_window = |cand: usize, at: usize| cand < at && at - cand <= max_dist;
        // The repeat offset `rp[0]` can be tried at `ip + 1` once
        // `ip >= rep_from`: it then stays inside the buffer, and it is never
        // tried if it reaches beyond the window.
        let rep_from = |r: u32| {
            let r = r as usize;
            if r <= max_dist { r - 1 } else { usize::MAX }
        };
        let mut r0_from = rep_from(rp[0]);

        'search: loop {
            // Two positions, `ip` and `ip1`, per step: all four table slots
            // are read before any candidate is checked, so the lookups
            // overlap. After a miss the step moves on by two strides of
            // one byte, plus one per 256 bytes of literal run (libzstd's
            // `kSearchStrength`), so incompressible stretches are crossed
            // quickly.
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
            let (hl0, hs0) = (hl(v0), hs(v0));
            let (hl1, hs1) = (hl(v1), hs(v1));
            let cl0 = long[hl0] as usize;
            let cs0 = short[hs0] as usize;
            long[hl0] = ip as u32;
            short[hs0] = ip as u32;
            let cl1 = long[hl1] as usize;
            let cs1 = short[hs1] as usize;
            long[hl1] = ip1 as u32;
            short[hs1] = ip1 as u32;

            // The match's position, its source, and how many of its bytes
            // are known to agree. Long candidates come before short ones,
            // and a short hit at `ip` gives way to a long one at `ip1`.
            let r0 = rp[0] as usize;
            let (mut p, mut c, mut known) =
                if ip >= r0_from && read4(buf, ip + 1 - r0) == (v0 >> 8) as u32 {
                    // Repeat offset at ip + 1 (the literal run is then
                    // non-empty, so `rp[0]` codes as repeat 1).
                    (ip + 1, ip + 1 - r0, 4)
                } else if in_window(cl0, ip) && read8(buf, cl0) == v0 {
                    (ip, cl0, 8)
                } else if in_window(cs0, ip) && read4(buf, cs0) == v0 as u32 {
                    if in_window(cl1, ip1) && read8(buf, cl1) == v1 {
                        (ip1, cl1, 8)
                    } else {
                        (ip, cs0, 4)
                    }
                } else if ip1 >= r0_from && read4(buf, ip1 + 1 - r0) == (v1 >> 8) as u32 {
                    (ip1 + 1, ip1 + 1 - r0, 4)
                } else if in_window(cl1, ip1) && read8(buf, cl1) == v1 {
                    (ip1, cl1, 8)
                } else if in_window(cs1, ip1) && read4(buf, cs1) == v1 as u32 {
                    (ip1, cs1, 4)
                } else {
                    ip += 2 * stride;
                    continue;
                };

            loop {
                let mut len = known + extend(buf, c + known, p + known);
                // Grow the match backwards over the pending literals, if
                // any.
                let back = if p > anchor {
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
                // Index a couple of positions inside the match. The bytes
                // from `ip - 2` on come in one read.
                let v = read8(buf, s + 2);
                long[hl(v)] = (s + 2) as u32;
                short[hs(v)] = (s + 2) as u32;
                let x = read16(buf, ip - 2);
                let (v, v1) = (x as u64, (x >> 8) as u64);
                long[hl(v)] = (ip - 2) as u32;
                short[hs(v)] = (ip - 2) as u32;
                short[hs(v1)] = (ip - 1) as u32;

                // An immediate repeat with the second offset (literal run 0,
                // so it codes as repeat 1) is taken straight away.
                let r1 = rp[1] as usize;
                if r1 > ip || r1 > max_dist || read4(buf, ip - r1) != (x >> 16) as u32 {
                    break;
                }
                p = ip;
                c = ip - r1;
                known = 4;
            }
            r0_from = rep_from(rp[0]);
        }
        let counts = sink.finish();
        out.commit(counts);
        *reps = rp;
        anchor
    }
}
