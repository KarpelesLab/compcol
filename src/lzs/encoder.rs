//! Streaming encoder for the RFC 1974 LZS bitstream.
//!
//! Strategy: accumulate raw input into a `Vec<u8>` during `encode`,
//! produce the compressed payload on the first `finish` call, then
//! drain the staged buffer to the caller across however many further
//! `finish` calls are needed.
//!
//! The matcher is a single-hashtable LZ77 (one hit per slot, no chain)
//! against the 2 KiB sliding window. This keeps the encoder small and
//! predictable while still giving useful ratios on data with short-
//! period repetition. The output is a conformant RFC 1974 §2 payload,
//! but the codec is not byte-for-byte compatible with reference
//! Stac/Hifn encoders (those use richer match searchers).

use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{RawEncoder, RawProgress};

use super::bits::BitWriter;
use super::{MAX_DISTANCE, MIN_MATCH};

/// LZ77 hash-table size for the 2 KiB window. 4 KiB slots are enough
/// to keep collision rates low without bloating memory.
const HASH_BITS: u32 = 12;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_EMPTY: u32 = u32::MAX;

/// Encoder phase.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EncPhase {
    Buffering,
    Draining,
    Done,
}

/// RFC 1974 LZS encoder. No tunables — the codec has no level knob.
pub struct Encoder {
    raw: Vec<u8>,
    staged: Vec<u8>,
    staged_idx: usize,
    phase: EncPhase,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    pub const fn new() -> Self {
        Self {
            raw: Vec::new(),
            staged: Vec::new(),
            staged_idx: 0,
            phase: EncPhase::Buffering,
        }
    }

    fn drain_staged(&mut self, output: &mut [u8], written: &mut usize) {
        let avail = self.staged.len() - self.staged_idx;
        let space = output.len() - *written;
        let n = avail.min(space);
        if n > 0 {
            output[*written..*written + n]
                .copy_from_slice(&self.staged[self.staged_idx..self.staged_idx + n]);
            self.staged_idx += n;
            *written += n;
        }
        if self.staged_idx == self.staged.len() {
            self.staged.clear();
            self.staged_idx = 0;
            self.phase = EncPhase::Done;
        }
    }

    /// Produce the framed payload into `self.staged`.
    fn build_stream(&mut self) {
        self.staged.clear();
        self.staged
            .extend_from_slice(&(self.raw.len() as u64).to_le_bytes());

        let mut bw = BitWriter::new();
        encode_payload(&self.raw, &mut bw);
        // End-of-stream marker: 9 bits = `11` + 7 zero bits (short
        // offset 0). Pad the final partial byte to a byte boundary with
        // 1 bits per RFC 1974 §2.
        bw.write_bits(9, 0b1_1000_0000);
        bw.pad_with_ones_to_byte();
        let payload = bw.into_bytes();
        self.staged.extend_from_slice(&payload);
    }
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        let _ = output;
        if self.phase != EncPhase::Buffering {
            return Ok(RawProgress {
                consumed: 0,
                written: 0,
                done: false,
            });
        }
        // The match finder addresses positions with `u32`, so above 4 GiB the
        // hash table truncates positions and can emit wrong-distance matches.
        // Reject a stream at that limit with a clean error rather than risk
        // silently corrupt output.
        if self.raw.len() as u64 + input.len() as u64 > u32::MAX as u64 {
            return Err(Error::Unsupported);
        }
        self.raw.extend_from_slice(input);
        Ok(RawProgress {
            consumed: input.len(),
            written: 0,
            done: false,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut written = 0usize;
        loop {
            match self.phase {
                EncPhase::Buffering => {
                    self.build_stream();
                    self.staged_idx = 0;
                    self.phase = EncPhase::Draining;
                }
                EncPhase::Draining => {
                    self.drain_staged(output, &mut written);
                    if self.phase == EncPhase::Draining {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                }
                EncPhase::Done => {
                    return Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: true,
                    });
                }
            }
        }
    }

    fn raw_reset(&mut self) {
        self.raw.clear();
        self.staged.clear();
        self.staged_idx = 0;
        self.phase = EncPhase::Buffering;
    }
}

/// 2-byte rolling hash used to seed the match-finder.
#[inline]
fn hash2(a: u8, b: u8) -> usize {
    let v = ((a as u32) << 8) | b as u32;
    (v.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize
}

/// Encode `input` as an LZS bitstream (no end marker, no padding) into
/// `bw`.
/// Count bytes matching at `input[a..]` and `input[b..]`, advancing the `a`
/// cursor up to (not reaching) `a_limit`. `b` is always behind `a`, so `b+len`
/// stays in bounds whenever `a+len` does. Compares 8 bytes per step via an LE
/// `u64` load + XOR + `trailing_zeros`; identical result to the scalar loop, so
/// the emitted match length (and the wire bytes) are unchanged.
#[inline]
fn match_forward(input: &[u8], a: usize, b: usize, a_limit: usize) -> usize {
    let mut len = 0usize;
    while a + len + 8 <= a_limit {
        let mut xa = [0u8; 8];
        let mut xb = [0u8; 8];
        xa.copy_from_slice(&input[a + len..a + len + 8]);
        xb.copy_from_slice(&input[b + len..b + len + 8]);
        let x = u64::from_le_bytes(xa) ^ u64::from_le_bytes(xb);
        if x != 0 {
            return len + (x.trailing_zeros() as usize >> 3);
        }
        len += 8;
    }
    while a + len < a_limit && input[a + len] == input[b + len] {
        len += 1;
    }
    len
}

fn encode_payload(input: &[u8], bw: &mut BitWriter) {
    if input.is_empty() {
        return;
    }

    let mut table = alloc::vec![HASH_EMPTY; HASH_SIZE];
    let mut i: usize = 0;

    while i < input.len() {
        let remaining = input.len() - i;
        let mut best_len: usize = 0;
        let mut best_dist: usize = 0;

        if remaining >= MIN_MATCH {
            let key = hash2(input[i], input[i + 1]);
            let prev = table[key];
            table[key] = i as u32;
            // A usable candidate is in the window and starts with the
            // same 2 (= MIN_MATCH) bytes. Test all of that with one
            // branch: on incompressible input the separate tests each
            // mispredict often. (`HASH_EMPTY` is never `< i`.)
            let p = (prev as usize).min(i);
            let dist = i - p;
            let head = |k: usize| u16::from_le_bytes([input[k], input[k + 1]]);
            // Nonzero unless `1 <= dist <= 2047`: `dist - 1` then has no bit
            // above the low 11, and `dist` lacks bit 11 (so 2048 is out).
            // Pure bit arithmetic keeps the compiler from splitting this
            // back into separate branches.
            const _: () = assert!(MAX_DISTANCE == 2047);
            let out_of_window = (dist.wrapping_sub(1) & !2047) | (dist & 2048);
            if (head(p) ^ head(i)) as usize | out_of_window == 0 {
                // Extend, 8 bytes at a time.
                best_len = match_forward(input, i, p, i + remaining);
                best_dist = dist;
            }
        } else if remaining == 1 {
            // Single byte left: emit as literal.
        }

        if best_len >= MIN_MATCH {
            // Emit match. Offset prefix selection:
            //   1..=127  → `11` + 7 bits
            //   128..=2047 → `10` + 11 bits
            // (Offset 0 is reserved for the end-of-stream marker.)
            if best_dist <= 127 {
                bw.write_bits(9, (0b11 << 7) | best_dist as u32);
            } else {
                bw.write_bits(13, (0b10 << 11) | best_dist as u32);
            }
            write_length(bw, best_len);

            // Update hash table for the matched span so future positions
            // benefit. The single-slot table is overwritten freely.
            // Positions more than `MAX_DISTANCE` before the match end are
            // skipped: no later position could use them, and whatever
            // older entry they would have replaced is just as unusable,
            // so the output is the same either way.
            let first = 1.max(best_len.saturating_sub(MAX_DISTANCE));
            let stop = best_len.min(input.len() - 1 - i);
            for k in first..stop {
                let h = hash2(input[i + k], input[i + k + 1]);
                table[h] = (i + k) as u32;
            }
            i += best_len;
        } else {
            // Literal byte: `0` + 8-bit byte.
            bw.write_bits(9, input[i] as u32);
            i += 1;
        }
    }
}

/// Encode a match length per RFC 1974 §2:
///
/// ```text
///   2  → 00
///   3  → 01
///   4  → 10
///   5  → 1100
///   6  → 1101
///   7  → 1110
///   8+ → 1111 (+ optional further 1111s) + final 4-bit tail
/// ```
fn write_length(bw: &mut BitWriter, len: usize) {
    debug_assert!(len >= 2);
    match len {
        2 => bw.write_bits(2, 0b00),
        3 => bw.write_bits(2, 0b01),
        4 => bw.write_bits(2, 0b10),
        5 => bw.write_bits(4, 0b1100),
        6 => bw.write_bits(4, 0b1101),
        7 => bw.write_bits(4, 0b1110),
        _ => {
            // Lengths >= 8: chains of `1111` (each adds 15) followed
            // by a final non-`1111` nibble. Length 8 → `1111 0000`,
            // length 22 → `1111 1110`, length 23 → `1111 1111 0000`, …
            let mut remaining = len - 8;
            // Eight `1111`s per write while that many are due.
            while remaining >= 8 * 15 {
                bw.write_bits(32, u32::MAX);
                remaining -= 8 * 15;
            }
            while remaining >= 15 {
                bw.write_bits(4, 0b1111);
                remaining -= 15;
            }
            bw.write_bits(8, 0b1111_0000 | remaining as u32);
        }
    }
}
