//! "Double fast" match finder for the low compression levels.
//!
//! Two direct-mapped hash tables of positions, no chains: a *long* table
//! keyed on the next 8 bytes and a *short* one keyed on the next 5. Each
//! position probes both once (long first: an 8-byte agreement is the better
//! bet), plus the most recent repeat offset one byte ahead; a miss moves on
//! by a step that grows with the length of the current literal run, so
//! incompressible stretches are crossed quickly. Every probed position is
//! recorded in both tables, and a few positions inside each match as well.
//!
//! Compared with the hash-chain matcher this does a bounded, small amount of
//! work per position and touches two table slots instead of walking a chain
//! through cold memory, which is where the chain matcher spent its time on
//! text. It finds somewhat fewer and shorter matches; the levels using it
//! trade that for speed, as libzstd's `fast`/`dfast` strategies do.

use alloc::vec;
use alloc::vec::Vec;

use crate::zstd::encoder::{SeqStore, assign_offset};
use crate::zstd::fast::extend;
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

    #[inline(always)]
    fn hl(&self, v: u64) -> usize {
        (v.wrapping_mul(PRIME8) >> self.long_shift) as usize
    }

    #[inline(always)]
    fn hs(&self, v: u64) -> usize {
        ((v << 24).wrapping_mul(PRIME5) >> self.short_shift) as usize
    }

    /// Record position `p` (which must have 8 bytes after it) in both tables.
    #[inline(always)]
    fn insert(&mut self, buf: &[u8], p: usize) {
        let v = read8(buf, p);
        let hl = self.hl(v);
        let hs = self.hs(v);
        self.long[hl] = p as u32;
        self.short[hs] = p as u32;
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
        let n = buf.len();
        if n < start + 16 {
            return start;
        }
        // Every probe reads 8 bytes at `ip` and `ip + 1`.
        let ilimit = n - 9;
        let mut anchor = start;
        let mut ip = start;
        // The repeat offsets live in a local for the loop.
        let mut rp = *reps;
        let mut sink = out.sink();
        // `cand` (taken from a table at position `at`) is usable when it is
        // behind `at` and within the window.
        let in_window = |cand: usize, at: usize| at.wrapping_sub(cand).wrapping_sub(1) < max_dist;

        while ip < ilimit {
            let v = read8(buf, ip);
            let hl = self.hl(v);
            let hs = self.hs(v);
            let cand_l = self.long[hl] as usize;
            let cand_s = self.short[hs] as usize;
            self.long[hl] = ip as u32;
            self.short[hs] = ip as u32;

            let (mstart, mlen, dist);
            // Repeat offset at ip + 1 (the literal run is then non-empty, so
            // `rp[0]` codes as repeat 1).
            let r0 = rp[0] as usize;
            if r0 != 0
                && r0 <= ip + 1
                && r0 <= max_dist
                && read4(buf, ip + 1) == read4(buf, ip + 1 - r0)
            {
                let max = (n - (ip + 1)).min(MAX_MATCH);
                mstart = ip + 1;
                mlen = (4 + extend(buf, ip + 1 - r0 + 4, ip + 1 + 4)).min(max);
                dist = r0;
            } else if in_window(cand_l, ip) && read8(buf, cand_l) == v {
                let max = (n - ip).min(MAX_MATCH);
                let l = (8 + extend(buf, cand_l + 8, ip + 8)).min(max);
                let (s, _, l) = catch_up(buf, anchor, ip, cand_l, l);
                mstart = s;
                mlen = l;
                dist = ip - cand_l;
            } else if in_window(cand_s, ip) && read4(buf, cand_s) == v as u32 {
                // A short hit: a long match one byte on is usually better.
                let v1 = read8(buf, ip + 1);
                let hl1 = self.hl(v1);
                let cand_l1 = self.long[hl1] as usize;
                self.long[hl1] = (ip + 1) as u32;
                if in_window(cand_l1, ip + 1) && read8(buf, cand_l1) == v1 {
                    let max = (n - (ip + 1)).min(MAX_MATCH);
                    let l = (8 + extend(buf, cand_l1 + 8, ip + 1 + 8)).min(max);
                    let (s, _, l) = catch_up(buf, anchor, ip + 1, cand_l1, l);
                    mstart = s;
                    mlen = l;
                    dist = ip + 1 - cand_l1;
                } else {
                    let max = (n - ip).min(MAX_MATCH);
                    let l = (4 + extend(buf, cand_s + 4, ip + 4)).min(max);
                    let (s, _, l) = catch_up(buf, anchor, ip, cand_s, l);
                    mstart = s;
                    mlen = l;
                    dist = ip - cand_s;
                }
            } else {
                // One byte on, plus one per 256 bytes of literal run
                // (libzstd's `kSearchStrength`), so incompressible stretches
                // are crossed quickly.
                ip += 1 + ((ip - anchor) >> 8);
                continue;
            }

            let ll = mstart - anchor;
            let offset_value = assign_offset(dist as u32, ll as u32, &mut rp);
            sink.push(buf, anchor, ll, mlen, offset_value);
            ip = mstart + mlen;
            anchor = ip;

            if ip < ilimit {
                // Index a couple of positions inside the match.
                self.insert(buf, mstart + 2);
                self.insert(buf, ip - 2);
                let v = read8(buf, ip - 1);
                let hs = self.hs(v);
                self.short[hs] = (ip - 1) as u32;

                // Immediate repeat with the second offset (literal run 0, so
                // it codes as repeat 1).
                while ip < ilimit {
                    let r1 = rp[1] as usize;
                    if r1 == 0 || r1 > ip || r1 > max_dist || read4(buf, ip) != read4(buf, ip - r1)
                    {
                        break;
                    }
                    let max = (n - ip).min(MAX_MATCH);
                    let l = (4 + extend(buf, ip - r1 + 4, ip + 4)).min(max);
                    let offset_value = assign_offset(r1 as u32, 0, &mut rp);
                    sink.push(buf, ip, 0, l, offset_value);
                    self.insert(buf, ip);
                    ip += l;
                    anchor = ip;
                }
            }
        }
        let counts = sink.finish();
        out.commit(counts);
        *reps = rp;
        anchor
    }
}

/// Grow a match at `ip` against `cand` (of length `len`) backwards over the
/// pending literals while the preceding bytes agree. Returns the new start,
/// candidate and length.
#[inline(always)]
fn catch_up(
    buf: &[u8],
    anchor: usize,
    mut ip: usize,
    mut cand: usize,
    mut len: usize,
) -> (usize, usize, usize) {
    while ip > anchor && cand > 0 && len < MAX_MATCH && buf[ip - 1] == buf[cand - 1] {
        ip -= 1;
        cand -= 1;
        len += 1;
    }
    (ip, cand, len)
}
