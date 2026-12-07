//! Single-table "fast" match finder for level 1 and the negative levels.
//!
//! One direct-mapped table of positions keyed on a hash of the next six
//! bytes; each probed position looks there once and checks the most recent
//! repeat offset one byte ahead. Nothing else is searched: no second table,
//! no chains, no lazy step. A miss moves on by a stride that grows with the
//! length of the current literal run (and with the acceleration of the
//! negative levels), so incompressible input is crossed quickly. Only a
//! couple of positions inside each match are recorded.
//!
//! This is the cheapest parse that still finds most of the repetition in
//! text; [`crate::zstd::dfast`] spends roughly twice the work per position
//! for a few percent better ratio, which levels 2 and 3 buy.

use alloc::boxed::Box;
use alloc::vec;

use crate::zstd::encoder::{SeqStore, assign_offset};
use crate::zstd::matcher::MAX_MATCH;

/// log2 of the table's entry count.
const HASH_LOG: u32 = 14;
const TABLE_LEN: usize = 1 << HASH_LOG;

const PRIME6: u64 = 0xCF1B_BCDC_B7A5_6463;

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
fn read4(b: &[u8], i: usize) -> u32 {
    let mut w = [0u8; 4];
    w.copy_from_slice(&b[i..i + 4]);
    u32::from_le_bytes(w)
}

/// Hash of the low six bytes of `v`; always `< TABLE_LEN`.
#[inline(always)]
fn hash6(v: u64) -> usize {
    ((v << 16).wrapping_mul(PRIME6) >> (64 - HASH_LOG)) as usize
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

    #[inline(always)]
    fn insert(&mut self, buf: &[u8], p: usize) {
        self.table[hash6(read8(buf, p))] = p as u32;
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
        let n = buf.len();
        if n < 16 || start > n - 16 {
            return start;
        }
        // Stride after a miss is `(1 + run / 256) * step1`, `run` being the
        // length of the current literal run.
        let step1 = 1 + accel;
        // Every probe reads 8 bytes at `ip` (and 4 at `ip + 1`).
        let ilimit = n - 8;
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

        while ip < ilimit {
            let v = read8(buf, ip);
            let h = hash6(v);
            let cand = self.table[h] as usize;
            self.table[h] = ip as u32;

            let r0 = rp[0] as usize;
            let mstart;
            if ip >= r0_from && read4(buf, ip + 1) == read4(buf, ip + 1 - r0) {
                // The literal run is non-empty, so this codes as repeat 1
                // and leaves the offsets as they are.
                let m = ip + 1;
                let len = (4 + extend(buf, m - r0 + 4, m + 4)).min(MAX_MATCH);
                out.push(buf, anchor, m - anchor, len, 1);
                mstart = m;
                ip = m + len;
            } else if ip.wrapping_sub(cand).wrapping_sub(1) < max_dist
                && read4(buf, cand) == v as u32
            {
                let mut len = 4 + extend(buf, cand + 4, ip + 4);
                let (mut s, mut c) = (ip, cand);
                while accel == 0 && s > anchor && c > 0 && buf[s - 1] == buf[c - 1] {
                    s -= 1;
                    c -= 1;
                    len += 1;
                }
                let len = len.min(MAX_MATCH);
                let ll = s - anchor;
                let offset_value = assign_offset((ip - cand) as u32, ll as u32, &mut rp);
                out.push(buf, anchor, ll, len, offset_value);
                mstart = s;
                ip = s + len;
                r0_from = rep_from(rp[0]);
            } else {
                ip += (1 + ((ip - anchor) >> 8)) * step1;
                continue;
            }
            anchor = ip;
            if ip >= ilimit {
                break;
            }
            // Index a position near the start of the match and one just
            // before its end, so the next repetition of this stretch is found.
            self.insert(buf, mstart + 2);
            self.insert(buf, ip - 2);

            // Immediate repeat with the second offset (literal run 0, so it
            // codes as repeat 1 and swaps the first two offsets).
            loop {
                let r1 = rp[1] as usize;
                if r1 > ip || r1 > max_dist || read4(buf, ip) != read4(buf, ip - r1) {
                    break;
                }
                let len = (4 + extend(buf, ip - r1 + 4, ip + 4)).min(MAX_MATCH);
                rp.swap(0, 1);
                out.push(buf, ip, 0, len, 1);
                self.insert(buf, ip);
                ip += len;
                anchor = ip;
                r0_from = rep_from(rp[0]);
                if ip >= ilimit {
                    break;
                }
            }
        }
        *reps = rp;
        anchor
    }
}

/// Length of the common run of `buf[a..]` and `buf[b..]` (`a < b`), up to
/// the end of the buffer.
#[inline(always)]
pub(crate) fn extend(buf: &[u8], mut a: usize, mut b: usize) -> usize {
    let n = buf.len();
    let from = b;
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
