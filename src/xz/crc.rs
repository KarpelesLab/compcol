//! The two CRCs the xz container uses: CRC-32 (IEEE, reflected
//! `0xEDB88320`) for the Stream Header/Footer, Block Header and Index, and
//! as a Block Check; CRC-64/XZ (ECMA-182, reflected `0xC96C5795D7870F42`)
//! as the Block Check `xz` writes by default.
//!
//! Both run over every uncompressed byte of a Block, so they have to keep
//! up with the LZMA2 decoder. Each is slice-by-8 (eight table lookups fold
//! eight input bytes per step) and, on long inputs, runs four independent
//! slice-by-8 chains over four consecutive `LANE`-byte stretches so the
//! table loads of one chain overlap those of the others. A CRC is linear
//! over GF(2), so the stretches' registers (all but the first started from
//! zero) join by advancing a register over `LANE` zero bytes — a
//! multiplication by the constant `x^(8·LANE)` mod P — and XORing in the
//! next one.
//!
//! The wider crate has a `checksum::Crc32`, but it is gated to other
//! features; an `xz`-only build keeps this self-sufficient copy.

/// Bytes per stretch of the four-way loop (a multiple of 8).
const LANE: usize = 2048;

macro_rules! crc_impl {
    ($name:ident, $ty:ty, $poly:expr, $tables:ident, $xpow:ident, $mul:ident, $step:ident) => {
        static $tables: [[$ty; 256]; 8] = {
            let mut t = [[0 as $ty; 256]; 8];
            let mut i = 0usize;
            while i < 256 {
                let mut c = i as $ty;
                let mut k = 0;
                while k < 8 {
                    c = if c & 1 != 0 { $poly ^ (c >> 1) } else { c >> 1 };
                    k += 1;
                }
                t[0][i] = c;
                i += 1;
            }
            let mut n = 1usize;
            while n < 8 {
                let mut j = 0usize;
                while j < 256 {
                    let prev = t[n - 1][j];
                    t[n][j] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
                    j += 1;
                }
                n += 1;
            }
            t
        };

        /// `x^(8·LANE)` mod P, reflected (`x^0` is the top bit).
        const $xpow: $ty = {
            let mut p: $ty = 1 << (<$ty>::BITS - 1);
            let mut i = 0;
            while i < 8 * LANE {
                p = if p & 1 != 0 { (p >> 1) ^ $poly } else { p >> 1 };
                i += 1;
            }
            p
        };

        /// `a · b` mod P, both reflected.
        fn $mul(a: $ty, mut b: $ty) -> $ty {
            let mut p: $ty = 0;
            let mut m: $ty = 1 << (<$ty>::BITS - 1);
            while m != 0 {
                if a & m != 0 {
                    p ^= b;
                }
                b = if b & 1 != 0 { (b >> 1) ^ $poly } else { b >> 1 };
                m >>= 1;
            }
            p
        }

        /// Fold eight bytes into the register `s`.
        #[inline(always)]
        fn $step(s: $ty, c: &[u8; 8]) -> $ty {
            let t = &$tables;
            // The register overlaps the low bytes of the input word; for a
            // 32-bit register the upper four bytes go in as they are.
            let v = u64::from_le_bytes(*c) ^ (s as u64);
            t[7][(v & 0xFF) as usize]
                ^ t[6][((v >> 8) & 0xFF) as usize]
                ^ t[5][((v >> 16) & 0xFF) as usize]
                ^ t[4][((v >> 24) & 0xFF) as usize]
                ^ t[3][((v >> 32) & 0xFF) as usize]
                ^ t[2][((v >> 40) & 0xFF) as usize]
                ^ t[1][((v >> 48) & 0xFF) as usize]
                ^ t[0][(v >> 56) as usize]
        }

        #[derive(Clone, Copy)]
        pub(super) struct $name {
            state: $ty,
        }

        impl $name {
            pub(super) const fn new() -> Self {
                Self { state: !0 }
            }

            pub(super) fn update(&mut self, mut data: &[u8]) {
                let mut s = self.state;
                while data.len() >= 4 * LANE {
                    let (block, rest) = data.split_at(4 * LANE);
                    let (l0, l1) = block.split_at(LANE);
                    let (l1, l2) = l1.split_at(LANE);
                    let (l2, l3) = l2.split_at(LANE);
                    let (c0, _) = l0.as_chunks::<8>();
                    let (c1, _) = l1.as_chunks::<8>();
                    let (c2, _) = l2.as_chunks::<8>();
                    let (c3, _) = l3.as_chunks::<8>();
                    let (mut s0, mut s1, mut s2, mut s3) = (s, 0, 0, 0);
                    for (((a, b), c), d) in c0.iter().zip(c1).zip(c2).zip(c3) {
                        s0 = $step(s0, a);
                        s1 = $step(s1, b);
                        s2 = $step(s2, c);
                        s3 = $step(s3, d);
                    }
                    s = $mul($xpow, s0) ^ s1;
                    s = $mul($xpow, s) ^ s2;
                    s = $mul($xpow, s) ^ s3;
                    data = rest;
                }
                let (chunks, tail) = data.as_chunks::<8>();
                for c in chunks {
                    s = $step(s, c);
                }
                for &b in tail {
                    s = (s >> 8) ^ $tables[0][((s ^ b as $ty) & 0xFF) as usize];
                }
                self.state = s;
            }

            pub(super) const fn finalize(self) -> $ty {
                !self.state
            }
        }
    };
}

crc_impl!(
    Crc32,
    u32,
    0xEDB8_8320u32,
    CRC32_TABLES,
    CRC32_X_POW_LANE,
    crc32_mul,
    crc32_step8
);
crc_impl!(
    Crc64,
    u64,
    0xC96C_5795_D787_0F42u64,
    CRC64_TABLES,
    CRC64_X_POW_LANE,
    crc64_mul,
    crc64_step8
);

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
        let data: Vec<u8> = (0..4 * LANE * 2 + 77)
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
            63,
            4 * LANE - 1,
            4 * LANE,
            4 * LANE + 13,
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
