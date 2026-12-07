//! Sequence-section helpers for the Zstandard encoder.
//!
//! - Conversion `value → (code, extra_bits, extra_value)` for literal
//!   lengths, match lengths, and offsets (the inverse of the decoder's
//!   `*_base_extra` tables in [`crate::zstd::sequences`]).
//! - Encoding the variable-width `Number_of_Sequences` field that prefixes
//!   the sequence section (RFC 8478 §3.1.1.3.2.1).

use alloc::vec::Vec;

/// Literal-length code baselines and extra-bit counts (RFC 8478 §3.1.1.3.2.1.1).
const LL_BASE: [u32; 36] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64,
    128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];
const LL_EXTRA: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16,
];
/// Match-length code baselines and extra-bit counts.
const ML_BASE: [u32; 53] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027,
    2051, 4099, 8195, 16387, 32771, 65539,
];
const ML_EXTRA: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

/// The code of every value below `N` whose code is found by scanning
/// `base` (the largest code whose baseline is at most the value), offset by
/// `bias` (the value of code 0).
const fn small_codes<const N: usize>(base: &[u32], bias: u32) -> [u8; N] {
    let mut out = [0u8; N];
    let mut v = 0;
    let mut c = 0;
    while v < N {
        while c + 1 < base.len() && base[c + 1] <= v as u32 + bias {
            c += 1;
        }
        out[v] = c as u8;
        v += 1;
    }
    out
}

/// Literal-length codes of the values below 64; above, the code is
/// `19 + floor(log2(value))`.
const LL_CODE: [u8; 64] = small_codes::<64>(&LL_BASE, 0);
/// Match-length codes of `value - 3` below 128; above, the code is
/// `36 + floor(log2(value - 3))`.
const ML_CODE: [u8; 128] = small_codes::<128>(&ML_BASE, 3);

/// Extra-bit counts by code, padded to 64 entries so a masked index needs no
/// bounds check.
const fn pad64(src: &[u8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    let mut i = 0;
    while i < src.len() {
        out[i] = src[i];
        i += 1;
    }
    out
}
/// Literal-length extra-bit counts, indexed by code (`< 64`).
pub(crate) const LL_BITS: [u8; 64] = pad64(&LL_EXTRA);
/// Match-length extra-bit counts, indexed by code (`< 64`).
pub(crate) const ML_BITS: [u8; 64] = pad64(&ML_EXTRA);

/// `BIT_MASK[n]` keeps the low `n` bits (`n < 64`).
pub(crate) const BIT_MASK: [u64; 64] = {
    let mut m = [0u64; 64];
    let mut i = 0;
    while i < 64 {
        m[i] = (1u64 << i) - 1;
        i += 1;
    }
    m
};

/// Literal-length code of `value`, for the sequence encoder's hot loop.
///
/// Every code's baseline is a multiple of `1 << LL_BITS[code]`, so the
/// extra bits of `value` are just its low `LL_BITS[code]` bits.
#[inline(always)]
pub(crate) fn ll_code_fast(value: u32) -> u32 {
    let big = 19 + (value | 1).ilog2();
    if value < 64 {
        u32::from(LL_CODE[value as usize % 64])
    } else {
        big
    }
}

/// Match-length code of `value - 3` (`value >= 3`), for the sequence
/// encoder's hot loop. As for literal lengths, the extra bits of
/// `value - 3` are its low `ML_BITS[code]` bits.
#[inline(always)]
pub(crate) fn ml_code_fast(value_minus_3: u32) -> u32 {
    let big = 36 + (value_minus_3 | 1).ilog2();
    if value_minus_3 < 128 {
        u32::from(ML_CODE[value_minus_3 as usize % 128])
    } else {
        big
    }
}

/// Convert a literal-length value to its FSE code, extra-bit count, and
/// extra-bit payload (the low bits to send after the FSE state).
#[inline]
pub fn ll_code(value: u32) -> (u8, u32, u32) {
    let code = if value < 64 {
        LL_CODE[value as usize]
    } else {
        (19 + (31 - value.leading_zeros())).min(35) as u8
    };
    let c = code as usize;
    (code, u32::from(LL_EXTRA[c]), value - LL_BASE[c])
}

/// Convert a match-length value to its FSE code, extra-bit count, and
/// extra-bit payload. ML in zstd starts at 3 (encoded as code 0).
#[inline]
pub fn ml_code(value: u32) -> (u8, u32, u32) {
    // Should never happen — minimum match is 3.
    let v = value.max(3) - 3;
    let code = if v < 128 {
        ML_CODE[v as usize]
    } else {
        (36 + (31 - v.leading_zeros())).min(52) as u8
    };
    let c = code as usize;
    (code, u32::from(ML_EXTRA[c]), value.max(3) - ML_BASE[c])
}

/// Convert an offset_value (the encoded one used in the bitstream, including
/// repeat-offset aliasing) to its FSE code and extra-bit value. Unlike LL/ML,
/// offset codes are `floor(log2(offset_value))` and the extra bits store
/// `offset_value - (1 << code)`.
pub fn of_code(offset_value: u32) -> (u8, u32, u32) {
    // offset_value should be ≥ 1 (zero is reserved as a "no value" marker).
    if offset_value == 0 {
        return (0, 0, 0);
    }
    let code = 31 - offset_value.leading_zeros();
    let base = 1u32 << code;
    (code as u8, code, offset_value - base)
}

/// Encode the Number_of_Sequences header bytes. RFC 8478 §3.1.1.3.2.1:
///
/// - `0`             → 1 byte: `0x00`.
/// - `1..=127`       → 1 byte: `count`.
/// - `128..=32639`   → 2 bytes: `((count >> 8) | 0x80, count & 0xFF)` … or
///   per the spec, `( (count >> 8) + 0x80, count & 0xFF)` with the count
///   adjusted so the high byte encodes (count - 128) etc.
/// - `≥ 32640`       → 3 bytes: `0xFF, (count - 32512) & 0xFF, (count - 32512) >> 8`.
///
/// Returns the encoded bytes.
pub fn encode_sequence_count(count: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(3);
    if count < 128 {
        out.push(count as u8);
    } else if count < 0x7F00 {
        // 2-byte form: byte0 = (count >> 8) + 128, byte1 = count & 0xFF.
        // Decoder formula: value = ((b0 - 128) << 8) | b1.
        let b0 = ((count >> 8) | 0x80) as u8;
        let b1 = (count & 0xFF) as u8;
        out.push(b0);
        out.push(b1);
    } else {
        // 3-byte form: 0xFF, low byte, high byte. Decoder formula:
        //   value = 0x7F00 + b1 + (b2 << 8).
        let v = count - 0x7F00;
        out.push(0xFF);
        out.push((v & 0xFF) as u8);
        out.push(((v >> 8) & 0xFF) as u8);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // We test these encoder helpers by composing them with the decoder-side
    // base tables (replicated locally): encode a value, decode (base + extra),
    // expect the original value back.

    fn ll_decode(code: u8, extra_val: u32) -> u32 {
        let bases: [u32; 36] = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40,
            48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
        ];
        bases[code as usize] + extra_val
    }

    fn ml_decode(code: u8, extra_val: u32) -> u32 {
        let bases: [u32; 53] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
            26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131,
            259, 515, 1027, 2051, 4099, 8195, 16387, 32771, 65539,
        ];
        bases[code as usize] + extra_val
    }

    #[test]
    fn ll_round_trip_small() {
        for v in 0..=15u32 {
            let (code, _extra_bits, extra_val) = ll_code(v);
            assert_eq!(ll_decode(code, extra_val), v);
        }
    }

    #[test]
    fn ll_round_trip_medium() {
        for v in [16u32, 17, 18, 23, 24, 100, 500, 4096, 65535] {
            let (code, _eb, ev) = ll_code(v);
            assert_eq!(ll_decode(code, ev), v, "v={}", v);
        }
    }

    #[test]
    fn ml_round_trip() {
        for v in [3u32, 4, 10, 34, 35, 36, 100, 500, 65538] {
            let (code, _eb, ev) = ml_code(v);
            assert_eq!(ml_decode(code, ev), v, "v={}", v);
        }
    }

    #[test]
    fn ll_ml_round_trip_exhaustive() {
        for v in 0..=131_071u32 {
            let (code, eb, ev) = ll_code(v);
            assert_eq!(ll_decode(code, ev), v, "v={}", v);
            assert!(ev < 1 << eb || (eb == 0 && ev == 0), "v={}", v);
        }
        for v in 3..=131_074u32 {
            let (code, eb, ev) = ml_code(v);
            assert_eq!(ml_decode(code, ev), v, "v={}", v);
            assert!(ev < 1 << eb || (eb == 0 && ev == 0), "v={}", v);
        }
    }

    #[test]
    fn fast_codes_match_and_extras_are_low_bits() {
        for v in 0..=131_071u32 {
            let (code, eb, ev) = ll_code(v);
            assert_eq!(ll_code_fast(v), u32::from(code), "v={v}");
            assert_eq!(u32::from(LL_BITS[code as usize]), eb, "v={v}");
            assert_eq!(u64::from(v) & BIT_MASK[eb as usize], u64::from(ev), "v={v}");
        }
        for v in 3..=131_074u32 {
            let (code, eb, ev) = ml_code(v);
            assert_eq!(ml_code_fast(v - 3), u32::from(code), "v={v}");
            assert_eq!(u32::from(ML_BITS[code as usize]), eb, "v={v}");
            assert_eq!(
                u64::from(v - 3) & BIT_MASK[eb as usize],
                u64::from(ev),
                "v={v}"
            );
        }
        for ov in [1u32, 2, 3, 4, 7, 8, 100, 65536, (1 << 27) + 5] {
            let (code, eb, ev) = of_code(ov);
            assert_eq!(u64::from(ov) & BIT_MASK[eb as usize], u64::from(ev));
            assert_eq!(u32::from(code), eb);
        }
    }

    #[test]
    fn of_round_trip() {
        for ov in [1u32, 2, 3, 4, 5, 100, 1024, 65536] {
            let (code, _eb, ev) = of_code(ov);
            // Decoder formula: offset_value = (1 << code) + ev (for code > 0)
            // or 1 (for code == 0).
            let decoded = if code == 0 { 1 } else { (1u32 << code) + ev };
            assert_eq!(decoded, ov, "ov={}", ov);
        }
    }

    #[test]
    fn n_seq_round_trip() {
        for &n in &[0u32, 1, 127, 128, 255, 1000, 32639, 32640, 70000] {
            let encoded = encode_sequence_count(n);
            // Decode via the same logic as decoder's parse_sequence_count
            let b0 = encoded[0];
            let v = if b0 == 0 {
                0u32
            } else if b0 < 128 {
                b0 as u32
            } else if b0 < 255 {
                (((b0 as u32) - 128) << 8) | (encoded[1] as u32)
            } else {
                ((encoded[1] as u32) | ((encoded[2] as u32) << 8)) + 0x7F00
            };
            assert_eq!(v, n, "round-trip failed for n={}", n);
        }
    }
}
