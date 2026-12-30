//! Adler-32 (RFC 1950 §9) and CRC-32 (RFC 1952 §8) running checksums.
//!
//! These back the zlib and gzip trailers and rar3's filter recognition. They
//! are public API only when the `checksum` feature is on; otherwise the module
//! stays crate-private and is compiled just for the codecs that need it.
//!
//! The codecs in this crate decode *data streams*, not container framing, so a
//! caller that parses the container itself (a ZIP local header, a PNG `IDAT`
//! chunk, a RAR file header) has to verify those checksum fields on its own.
//! That is what this module is for — no need to pull in a second crate, or to
//! enable `gzip` just to reach a CRC-32.
//!
//! Each impl is additionally gated to the feature that consumes it, so a
//! `zlib`-only or `gzip`-only build doesn't carry the other's table.
//!
//! ```
//! # #[cfg(feature = "checksum")] {
//! use compcol::checksum::Crc32;
//!
//! let mut crc = Crc32::new();
//! crc.update(b"123456789");
//! assert_eq!(crc.finalize(), 0xCBF4_3926); // the CRC catalogue check value
//!
//! // Streaming in pieces gives the same answer as one shot.
//! let mut split = Crc32::new();
//! split.update(b"12345");
//! split.update(b"6789");
//! assert_eq!(split.finalize(), 0xCBF4_3926);
//! # }
//! ```

/// Adler-32 checksum, used in the zlib trailer.
#[cfg(any(
    all(feature = "zlib", not(feature = "embed")),
    feature = "checksum",
    test
))]
#[derive(Debug, Clone, Copy)]
pub struct Adler32 {
    a: u32,
    b: u32,
}

#[cfg(any(
    all(feature = "zlib", not(feature = "embed")),
    feature = "checksum",
    test
))]
impl Adler32 {
    /// Initial state defined by RFC 1950 §9 (a = 1, b = 0).
    pub const fn new() -> Self {
        Self { a: 1, b: 0 }
    }

    /// Update with a chunk of bytes.
    pub fn update(&mut self, data: &[u8]) {
        #[cfg(target_arch = "x86_64")]
        let (a, b) = adler32_swar(self.a, self.b, data);
        #[cfg(not(target_arch = "x86_64"))]
        let (a, b) = adler32_lanes(self.a, self.b, data);
        self.a = a;
        self.b = b;
    }

    /// The checksum of everything fed so far, as `b << 16 | a`.
    pub const fn finalize(&self) -> u32 {
        (self.b << 16) | self.a
    }

    /// Re-arm for a fresh stream.
    // Only the standard deflate-family codecs reset a checksum in place.
    #[cfg_attr(not(feature = "checksum"), allow(dead_code))]
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

#[cfg(any(
    all(feature = "zlib", not(feature = "embed")),
    feature = "checksum",
    test
))]
impl Default for Adler32 {
    fn default() -> Self {
        Self::new()
    }
}

/// The Adler-32 modulus.
#[cfg(any(
    all(feature = "zlib", not(feature = "embed")),
    feature = "checksum",
    test
))]
const ADLER_MOD: u32 = 65521;

/// Fold `data` into the Adler-32 sums `a` and `b` (both below the modulus)
/// with 32 vertical lanes, which the compiler vectorises well on targets
/// with enough SIMD registers to hold every lane (NEON has 32).
#[cfg(all(
    not(target_arch = "x86_64"),
    any(
        all(feature = "zlib", not(feature = "embed")),
        feature = "checksum",
        test
    )
))]
fn adler32_lanes(mut a: u32, mut b: u32, data: &[u8]) -> (u32, u32) {
    const MOD: u32 = ADLER_MOD;
    // Bytes per block between reductions: whole 32-byte chunks, few
    // enough that the per-lane sums below cannot overflow a `u32`
    // (255 · k(k+1)/2 < 2^32 for k = 4096 chunks).
    const BLOCK: usize = 32 * 4096;
    for block in data.chunks(BLOCK) {
        let (chunks, tail) = block.as_chunks::<32>();
        if !chunks.is_empty() {
            // Lane `i` sees bytes `32c + i` of the block: `s[i]` sums
            // them and `t[i]` sums `s[i]` after each chunk, i.e. weighs
            // the byte of chunk `c` by `k - c`. The 32 independent lanes
            // vectorise; their totals are folded back into `a` and `b`
            // below.
            let mut s = [0u32; 32];
            let mut t = [0u32; 32];
            for c in chunks {
                for i in 0..32 {
                    s[i] += c[i] as u32;
                    t[i] += s[i];
                }
            }
            // A byte at offset `32c + i` of an `n = 32k`-byte run adds
            // `n - (32c + i) = 32(k - c) - i` times its value to `b`.
            let n = (chunks.len() * 32) as u64;
            let mut sum_s = 0u64;
            let mut sum_t = 0u64;
            let mut weighted = 0u64;
            for i in 0..32 {
                sum_s += s[i] as u64;
                sum_t += t[i] as u64;
                weighted += i as u64 * s[i] as u64;
            }
            let bb = b as u64 + n * a as u64 + 32 * sum_t - weighted;
            a = ((a as u64 + sum_s) % MOD as u64) as u32;
            b = (bb % MOD as u64) as u32;
        }
        // Under 32 bytes left: one at a time (no overflow possible).
        for &byte in tail {
            a += byte as u32;
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (a, b)
}

/// Fold `data` into the Adler-32 sums `a` and `b` (both below the modulus)
/// with SWAR arithmetic in 64-bit registers: each 8-byte word splits into
/// its even and odd bytes, four 16-bit lanes each, summed per word
/// position of a 32-byte chunk. Plain integer code, so it does not depend
/// on the auto-vectoriser, which with x86-64's 16 SSE registers spills the
/// 32-lane version (about 2.5x slower there).
#[cfg(all(
    target_arch = "x86_64",
    any(
        all(feature = "zlib", not(feature = "embed")),
        feature = "checksum",
        test
    )
))]
fn adler32_swar(mut a: u32, mut b: u32, data: &[u8]) -> (u32, u32) {
    const MOD: u64 = ADLER_MOD as u64;
    const LO: u64 = 0x00FF_00FF_00FF_00FF;
    // Chunks per block: a 16-bit lane gains at most 255 per chunk.
    const BLOCK: usize = 256;
    let (chunks, tail) = data.as_chunks::<32>();
    for block in chunks.chunks(BLOCK) {
        // `even[j]` / `odd[j]`: the column sums of the even / odd bytes of
        // word `j`, lane `l` holding byte `8j + 2l` (`+ 1`). `sum` is the
        // total of the chunks so far and `prefix` the total of `sum`
        // before each chunk.
        let mut even = [0u64; 4];
        let mut odd = [0u64; 4];
        let mut sum = 0u64;
        let mut prefix = 0u64;
        for chunk in block {
            let (words, _) = chunk.as_chunks::<8>();
            let mut lanes = 0u64;
            for ((w, e), o) in words.iter().zip(&mut even).zip(&mut odd) {
                let w = u64::from_le_bytes(*w);
                let lo = w & LO;
                let hi = (w >> 8) & LO;
                *e += lo;
                *o += hi;
                lanes += lo + hi;
            }
            prefix += sum;
            // The four 16-bit lanes (each at most 4 * 510) added up in the
            // top lane of the product.
            sum += lanes.wrapping_mul(0x0001_0001_0001_0001) >> 48;
        }
        // The byte at offset `i` of chunk `c` of `k` adds itself to `b`
        // `32(k - c) - i = 32(k - 1 - c) + (32 - i)` times.
        let k = block.len() as u64;
        let mut weighted = 0u64;
        for (j, (e, o)) in even.iter().zip(&odd).enumerate() {
            for l in 0..4 {
                let i = (8 * j + 2 * l) as u64;
                weighted += (32 - i) * ((e >> (16 * l)) & 0xFFFF);
                weighted += (31 - i) * ((o >> (16 * l)) & 0xFFFF);
            }
        }
        let bb = b as u64 + 32 * k * a as u64 + 32 * prefix + weighted;
        a = ((a as u64 + sum) % MOD) as u32;
        b = (bb % MOD) as u32;
    }
    // Under 32 bytes left: one at a time (no overflow possible).
    for &byte in tail {
        a += byte as u32;
        b += a;
    }
    (a % ADLER_MOD, b % ADLER_MOD)
}

// ─── CRC-32 ────────────────────────────────────────────────────────────────

/// IEEE / gzip CRC-32. Polynomial `0xEDB88320` (reflected), initial value
/// `0xFFFFFFFF`, final XOR `0xFFFFFFFF`.
#[cfg(any(
    all(feature = "gzip", not(feature = "embed")),
    feature = "rar3",
    feature = "checksum",
    test
))]
#[derive(Debug, Clone, Copy)]
pub struct Crc32 {
    state: u32,
}

#[cfg(any(
    all(feature = "gzip", not(feature = "embed")),
    feature = "rar3",
    feature = "checksum",
    test
))]
impl Crc32 {
    /// A fresh checksum over the empty input.
    pub const fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    /// Fold `data` into the running checksum. Splitting the input across
    /// calls yields the same result as one call over the concatenation.
    pub fn update(&mut self, data: &[u8]) {
        self.state = crc32_tables::update(self.state, data);
    }

    /// The checksum of everything fed so far. Non-consuming: the value can be
    /// read mid-stream and `update` may continue afterwards.
    pub const fn finalize(&self) -> u32 {
        self.state ^ 0xFFFF_FFFF
    }

    /// Re-arm for a fresh stream. Within the crate only the gzip codec does
    /// this mid-stream (rar3's filter recognition uses one-shot instances),
    /// but it is part of the public surface so a caller can reuse one
    /// instance across many members.
    #[cfg(any(
        all(feature = "gzip", not(feature = "embed")),
        feature = "checksum",
        test
    ))]
    // Only the standard deflate-family codecs reset a checksum in place.
    #[cfg_attr(not(feature = "checksum"), allow(dead_code))]
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

#[cfg(any(
    all(feature = "gzip", not(feature = "embed")),
    feature = "rar3",
    feature = "checksum",
    test
))]
impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

/// The table-driven CRC-32 kernels behind [`Crc32`].
///
/// Long inputs are *braided*: the data is read as consecutive 8-byte
/// words dealt round-robin to `BRAIDS` lanes, each with its own CRC
/// register, so the table lookups of one lane overlap those of the others
/// instead of all waiting on one dependency chain, and the input is still
/// read front to back. A lane's register is XORed into its next word and
/// the word's eight bytes are then folded with `BRAID`, whose tables move
/// each byte's contribution forward to the start of the lane's following
/// word, `8 · BRAIDS` bytes later. CRC-32 is linear, so after the last
/// whole round each lane's register is just the remainder owed by the data
/// before its pending word: the final round runs those words through the
/// ordinary slice-by-8 step in order, each XORed with its lane's register.
#[cfg(any(
    all(feature = "gzip", not(feature = "embed")),
    feature = "rar3",
    feature = "checksum",
    test
))]
mod crc32_tables {
    /// The reflected CRC-32 polynomial.
    const POLY: u32 = 0xEDB8_8320;

    /// Independent lanes of the braided loop.
    const BRAIDS: usize = 4;

    /// `slices()[n][b]`: the CRC register after feeding byte `b` and then `n`
    /// zero bytes to a zero register. `slices()[0]` is the classic byte table.
    const fn slices() -> [[u32; 256]; 8 * BRAIDS] {
        let mut t = [[0u32; 256]; 8 * BRAIDS];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 { POLY ^ (c >> 1) } else { c >> 1 };
                k += 1;
            }
            t[0][i] = c;
            i += 1;
        }
        let mut n = 1;
        while n < 8 * BRAIDS {
            let mut j = 0;
            while j < 256 {
                let p = t[n - 1][j];
                t[n][j] = (p >> 8) ^ t[0][(p & 0xFF) as usize];
                j += 1;
            }
            n += 1;
        }
        t
    }

    /// Slice-by-8, by byte position: `STEP[k]` folds byte `k` of an
    /// 8-byte word, carried over the `7 - k` bytes after it.
    static STEP: [[u32; 256]; 8] = {
        let s = slices();
        let mut t = [[0u32; 256]; 8];
        let mut k = 0;
        while k < 8 {
            t[k] = s[7 - k];
            k += 1;
        }
        t
    };

    /// `BRAID[k]`: byte `k` of a lane's word, carried to the lane's next
    /// word (over the `8 * BRAIDS - 1 - k` bytes that follow it).
    static BRAID: [[u32; 256]; 8] = {
        let s = slices();
        let mut t = [[0u32; 256]; 8];
        let mut k = 0;
        while k < 8 {
            t[k] = s[8 * BRAIDS - 1 - k];
            k += 1;
        }
        t
    };

    /// Fold the 8-byte word `c` into the register `s` with the per-byte
    /// tables `t` ([`STEP`] or [`BRAID`]). Only the low four bytes mix with
    /// the register; the high four index their tables straight from
    /// memory, which saves the shifts and masks of extracting them from a
    /// register (the loop is bound by those, not by the loads).
    #[inline(always)]
    fn fold(t: &[[u32; 256]; 8], s: u32, c: &[u8; 8]) -> u32 {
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

    /// Fold `data` into the (pre-inverted) register `s`.
    pub(super) fn update(mut s: u32, mut data: &[u8]) -> u32 {
        // Two rounds at least, so that the braided loop runs.
        let (rounds, rest) = data.as_chunks::<{ 8 * BRAIDS }>();
        if rounds.len() >= 2
            && let Some((last, rounds)) = rounds.split_last()
        {
            let mut lanes = [0u32; BRAIDS];
            lanes[0] = s;
            for round in rounds {
                let (words, _) = round.as_chunks::<8>();
                for (lane, word) in lanes.iter_mut().zip(words) {
                    *lane = fold(&BRAID, *lane, word);
                }
            }
            s = 0;
            let (words, _) = last.as_chunks::<8>();
            for (lane, word) in lanes.iter().zip(words) {
                s = fold(&STEP, s ^ lane, word);
            }
            data = rest;
        }
        let (words, tail) = data.as_chunks::<8>();
        for w in words {
            s = fold(&STEP, s, w);
        }
        for &b in tail {
            s = (s >> 8) ^ STEP[7][((s ^ b as u32) & 0xFF) as usize];
        }
        s
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use super::*;

    #[test]
    fn adler32_known_vectors() {
        // RFC 1950 examples: Adler-32("") = 1, Adler-32("a") = 0x00620062.
        let mut a = Adler32::new();
        a.update(b"");
        assert_eq!(a.finalize(), 1);

        let mut a = Adler32::new();
        a.update(b"a");
        assert_eq!(a.finalize(), 0x0062_0062);

        // "Wikipedia" → 0x11E60398 per Wikipedia's article.
        let mut a = Adler32::new();
        a.update(b"Wikipedia");
        assert_eq!(a.finalize(), 0x11E6_0398);
    }

    #[test]
    fn crc32_known_vectors() {
        // CRC-32("") = 0; CRC-32("123456789") = 0xCBF43926 (the classic check
        // value from the CRC catalogue).
        let mut c = Crc32::new();
        c.update(b"");
        assert_eq!(c.finalize(), 0);

        let mut c = Crc32::new();
        c.update(b"123456789");
        assert_eq!(c.finalize(), 0xCBF4_3926);
    }

    #[test]
    fn crc32_chunked_matches_oneshot() {
        let data: alloc::vec::Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
        let mut whole = Crc32::new();
        whole.update(&data);

        let mut chunked = Crc32::new();
        for chunk in data.chunks(7) {
            chunked.update(chunk);
        }
        assert_eq!(whole.finalize(), chunked.finalize());
    }
    /// Bit-at-a-time CRC-32 and byte-at-a-time Adler-32, straight from the
    /// RFCs, to check the fast paths against.
    fn crc32_ref(data: &[u8]) -> u32 {
        let mut c = 0xFFFF_FFFFu32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    (c >> 1) ^ 0xEDB8_8320
                } else {
                    c >> 1
                };
            }
        }
        !c
    }

    fn adler32_ref(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &x in data {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        b << 16 | a
    }

    #[test]
    fn fast_paths_match_reference() {
        let mut x = 0x1234_5678u32;
        let data: alloc::vec::Vec<u8> = (0..300_000)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                // A run of 0xFF over a whole block pushes the Adler lane sums
                // to their maximum.
                if i < 150_000 { 0xFF } else { x as u8 }
            })
            .collect();
        let lens = [
            0, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 95, 96, 97, 4095, 8191, 8192, 8193, 5552,
            65536, 131_072, 140_000, 300_000,
        ];
        for &n in &lens {
            let d = &data[..n];
            let mut c = Crc32::new();
            c.update(d);
            assert_eq!(c.finalize(), crc32_ref(d), "crc32 len {n}");
            let mut a = Adler32::new();
            a.update(d);
            assert_eq!(a.finalize(), adler32_ref(d), "adler32 len {n}");
        }
        // Uneven splits give the same result as one call.
        for step in [1usize, 3, 1000, 8191, 70_001] {
            let mut c = Crc32::new();
            let mut a = Adler32::new();
            for piece in data.chunks(step) {
                c.update(piece);
                a.update(piece);
            }
            assert_eq!(c.finalize(), crc32_ref(&data), "crc32 step {step}");
            assert_eq!(a.finalize(), adler32_ref(&data), "adler32 step {step}");
        }
    }
}
