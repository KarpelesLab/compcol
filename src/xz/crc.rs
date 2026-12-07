//! The two CRCs the xz container uses: CRC-32 (IEEE, reflected
//! `0xEDB88320`) for the Stream Header/Footer, Block Header and Index, and
//! as a Block Check; CRC-64/XZ (ECMA-182, reflected `0xC96C5795D7870F42`)
//! as the Block Check `xz` writes by default.
//!
//! Both run over every uncompressed byte of a Block, so they have to keep
//! up with the LZMA2 decoder. Each is table-driven, one table lookup per
//! byte, and long inputs are *braided*: consecutive blocks (8 bytes for
//! CRC-32, 16 for CRC-64) are dealt round-robin to `BRAIDS` lanes (6 for
//! CRC-32, 3 for CRC-64), each with its own register, so the lookups of
//! one lane overlap the others' instead of all waiting on one dependency
//! chain, while the input is still read front to back. A lane's register
//! is XORed into its next block and the block's bytes are folded with
//! tables that carry each byte's contribution forward to the start of the
//! lane's following block, `WIDTH · BRAIDS` bytes later. A CRC is linear
//! over GF(2), so after the last whole round each lane's register is just
//! what the data before its pending block owes: the final round runs those
//! blocks through the ordinary eight-byte step in order, the first word of
//! each XORed with its lane's register.
//!
//! The register only mixes with the first bytes of a block: the others
//! index their tables straight from memory, which saves extracting them
//! from a register with shifts and masks — what bounds the loop rather
//! than the loads. CRC-32's register covers half of an 8-byte word;
//! CRC-64's would cover all of one, so it takes 16-byte blocks to have
//! half the bytes come from memory too, at the price of 32 KiB of tables.
//!
//! The wider crate has a `checksum::Crc32` built the same way, but it is
//! gated to other features; an `xz`-only build keeps this self-sufficient
//! copy.

macro_rules! crc_impl {
    ($name:ident, $ty:ty, $poly:expr, $fold:ident, $braid_fold:ident, $width:expr, $braids:expr) => {
        /// Independent lanes of the braided loop (what measured fastest:
        /// the 32-bit fold is lighter, so more lanes keep the loads busy).
        const BRAIDS: usize = $braids;

        /// Bytes of a lane's block in the braided loop.
        const WIDTH: usize = $width;

        /// `t[k][b]`: the register after feeding byte `b`, then `N - 1 - k`
        /// zero bytes, to a zero register (`k < K`, `N >= K`): byte `k` of
        /// a `K`-byte block carried to `N` bytes past the block's start.
        const fn slices<const N: usize, const K: usize>() -> [[$ty; 256]; K] {
            let mut byte = [0 as $ty; 256];
            let mut i = 0usize;
            while i < 256 {
                let mut c = i as $ty;
                let mut k = 0;
                while k < 8 {
                    c = if c & 1 != 0 { $poly ^ (c >> 1) } else { c >> 1 };
                    k += 1;
                }
                byte[i] = c;
                i += 1;
            }
            let mut t = [[0 as $ty; 256]; K];
            // `cur`: the byte table followed by `n` zero bytes.
            let mut cur = byte;
            let mut n = 0usize;
            while n < N {
                if n + K >= N {
                    t[N - 1 - n] = cur;
                }
                let mut j = 0usize;
                while j < 256 {
                    let p = cur[j];
                    cur[j] = (p >> 8) ^ byte[(p & 0xFF) as usize];
                    j += 1;
                }
                n += 1;
            }
            t
        }

        /// Folds a word into the register (to its end).
        static STEP: [[$ty; 256]; 8] = slices::<8, 8>();
        /// Folds a lane's block into the lane's register, carried to the
        /// lane's next block.
        static BRAID: [[$ty; 256]; WIDTH] = slices::<{ WIDTH * BRAIDS }, WIDTH>();

        #[derive(Clone, Copy)]
        pub(in crate::xz) struct $name {
            state: $ty,
        }

        impl $name {
            pub(in crate::xz) const fn new() -> Self {
                Self { state: !0 }
            }

            pub(in crate::xz) fn update(&mut self, mut data: &[u8]) {
                let mut s = self.state;
                // Two rounds at least, so that the braided loop runs.
                let (rounds, rest) = data.as_chunks::<{ WIDTH * BRAIDS }>();
                if rounds.len() >= 2
                    && let Some((last, rounds)) = rounds.split_last()
                {
                    let mut lanes = [0 as $ty; BRAIDS];
                    lanes[0] = s;
                    for round in rounds {
                        let (blocks, _) = round.as_chunks::<WIDTH>();
                        for (lane, block) in lanes.iter_mut().zip(blocks) {
                            *lane = $braid_fold(&BRAID, *lane, block);
                        }
                    }
                    s = 0;
                    let (blocks, _) = last.as_chunks::<WIDTH>();
                    for (lane, block) in lanes.iter().zip(blocks) {
                        s ^= lane;
                        let (words, _) = block.as_chunks::<8>();
                        for w in words {
                            s = $fold(&STEP, s, w);
                        }
                    }
                    data = rest;
                }
                let (words, tail) = data.as_chunks::<8>();
                for w in words {
                    s = $fold(&STEP, s, w);
                }
                for &b in tail {
                    s = (s >> 8) ^ STEP[7][((s ^ b as $ty) & 0xFF) as usize];
                }
                self.state = s;
            }

            pub(in crate::xz) const fn finalize(self) -> $ty {
                !self.state
            }
        }
    };
}

/// Fold the 8-byte word `c` into the CRC-32 register `s` with the per-byte
/// tables `t`. Only the low four bytes mix with the register; the high four
/// index their tables straight from memory, which saves extracting them
/// from a register with shifts and masks (the loop is bound by those, not
/// by the loads).
#[inline(always)]
fn fold32(t: &[[u32; 256]; 8], s: u32, c: &[u8; 8]) -> u32 {
    let x = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ s;
    t[0][(x & 0xFF) as usize]
        ^ t[1][((x >> 8) & 0xFF) as usize]
        ^ t[2][((x >> 16) & 0xFF) as usize]
        ^ t[3][(x >> 24) as usize]
        ^ t[4][c[4] as usize]
        ^ t[5][c[5] as usize]
        ^ t[6][c[6] as usize]
        ^ t[7][c[7] as usize]
}

/// [`fold32`] for CRC-64, whose register covers the whole word.
#[inline(always)]
fn fold64(t: &[[u64; 256]; 8], s: u64, c: &[u8; 8]) -> u64 {
    let x = u64::from_le_bytes(*c) ^ s;
    t[0][(x & 0xFF) as usize]
        ^ t[1][((x >> 8) & 0xFF) as usize]
        ^ t[2][((x >> 16) & 0xFF) as usize]
        ^ t[3][((x >> 24) & 0xFF) as usize]
        ^ t[4][((x >> 32) & 0xFF) as usize]
        ^ t[5][((x >> 40) & 0xFF) as usize]
        ^ t[6][((x >> 48) & 0xFF) as usize]
        ^ t[7][(x >> 56) as usize]
}

/// [`fold64`] for a 16-byte block: the register mixes with the first
/// eight bytes only, the other eight index their tables straight from
/// memory. That is one lookup per byte either way, but half the bytes need
/// no extracting from a register, which is what bounds the loop.
#[inline(always)]
fn fold64x16(t: &[[u64; 256]; 16], s: u64, c: &[u8; 16]) -> u64 {
    let hi = (t[8][c[8] as usize] ^ t[9][c[9] as usize])
        ^ (t[10][c[10] as usize] ^ t[11][c[11] as usize])
        ^ ((t[12][c[12] as usize] ^ t[13][c[13] as usize])
            ^ (t[14][c[14] as usize] ^ t[15][c[15] as usize]));
    let x = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) ^ s;
    let lo = (t[0][(x & 0xFF) as usize] ^ t[1][((x >> 8) & 0xFF) as usize])
        ^ (t[2][((x >> 16) & 0xFF) as usize] ^ t[3][((x >> 24) & 0xFF) as usize])
        ^ ((t[4][((x >> 32) & 0xFF) as usize] ^ t[5][((x >> 40) & 0xFF) as usize])
            ^ (t[6][((x >> 48) & 0xFF) as usize] ^ t[7][(x >> 56) as usize]));
    hi ^ lo
}

mod c32 {
    use super::fold32;
    crc_impl!(Crc32, u32, 0xEDB8_8320u32, fold32, fold32, 8, 6);
}

mod c64 {
    use super::{fold64, fold64x16};
    crc_impl!(
        Crc64,
        u64,
        0xC96C_5795_D787_0F42u64,
        fold64,
        fold64x16,
        16,
        3
    );
}

pub(super) use c32::Crc32;
pub(super) use c64::Crc64;

/// One-shot CRC-32.
pub(super) fn crc32(data: &[u8]) -> u32 {
    let mut c = Crc32::new();
    c.update(data);
    c.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn crc32_ref(data: &[u8]) -> u32 {
        let mut s = !0u32;
        for &b in data {
            s ^= b as u32;
            for _ in 0..8 {
                s = if s & 1 != 0 {
                    (s >> 1) ^ 0xEDB8_8320
                } else {
                    s >> 1
                };
            }
        }
        !s
    }

    fn crc64_ref(data: &[u8]) -> u64 {
        let mut s = !0u64;
        for &b in data {
            s ^= b as u64;
            for _ in 0..8 {
                s = if s & 1 != 0 {
                    (s >> 1) ^ 0xC96C_5795_D787_0F42
                } else {
                    s >> 1
                };
            }
        }
        !s
    }

    #[test]
    fn check_values() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        let mut c = Crc64::new();
        c.update(b"123456789");
        assert_eq!(c.finalize(), 0x995D_C9BB_DF19_39FA);
    }

    #[test]
    fn matches_bitwise_reference_across_lengths_and_splits() {
        let mut x = 0x1234_5678u32;
        let data: Vec<u8> = (0..4 * 2048 * 2 + 77)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 24) as u8
            })
            .collect();
        for len in [
            0,
            1,
            7,
            8,
            9,
            15,
            16,
            31,
            32,
            63,
            64,
            65,
            95,
            96,
            97,
            143,
            144,
            145,
            191,
            8191,
            data.len(),
        ] {
            let d = &data[..len];
            assert_eq!(crc32(d), crc32_ref(d), "crc32 len {len}");
            let mut c = Crc64::new();
            c.update(d);
            assert_eq!(c.finalize(), crc64_ref(d), "crc64 len {len}");
            // Split streaming equals one shot.
            for cut in [0, 1, len / 3, len / 2] {
                let cut = cut.min(len);
                let mut a = Crc32::new();
                a.update(&d[..cut]);
                a.update(&d[cut..]);
                assert_eq!(a.finalize(), crc32_ref(d));
                let mut b = Crc64::new();
                b.update(&d[..cut]);
                b.update(&d[cut..]);
                assert_eq!(b.finalize(), crc64_ref(d));
            }
        }
    }
}
