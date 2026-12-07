//! Tests for [`SevenZDecoder`], the 7z PPMd coder decoder.
//!
//! The `7z_*.dat` fixtures were cut out of archives made by 7-Zip 26.02
//! (`7zz a -mhc=off -m0=PPMd:<opts>`): the coder's 5 property bytes, then
//! its packed stream. Their plaintexts are other fixtures of this
//! directory, or `words()` below.

#![cfg(feature = "ppmd")]

use compcol::ppmd::{DecoderConfig, SevenZDecoder};
use compcol::{Decoder as _, Error, Status};

const ENGLISH: &[u8] = include_bytes!("fixtures/ppmd/english.bin");
const TEXT: &[u8] = include_bytes!("fixtures/ppmd/text.bin");
const MIXED: &[u8] = include_bytes!("fixtures/ppmd/mixed.bin");
/// A standalone-framed stream: 11 header bytes (order 6, 16 MiB), then a
/// raw 7z Ppmd7 stream of `MIXED`.
const MIXED_FRAMED: &[u8] = include_bytes!("fixtures/ppmd/mixed.ppmd");

/// Order 32, 64 KiB: 30000 bytes of `words()` overflow the arena many
/// times over, so the model restarts.
const O32_M64K_WORDS: &[u8] = include_bytes!("fixtures/ppmd/7z_o32_m64k_words.dat");
/// Order 32, 100000 bytes (not a whole number of KiB), `TEXT`.
const O32_M100000_TEXT: &[u8] = include_bytes!("fixtures/ppmd/7z_o32_m100000_text.dat");
/// Order 2, 64 KiB, `ENGLISH`.
const O2_M64K_ENGLISH: &[u8] = include_bytes!("fixtures/ppmd/7z_o2_m64k_english.dat");
/// 7-Zip's defaults: order 6, and 512 KiB (shrunk from 16 MiB to fit the
/// input), `ENGLISH`.
const O6_DEFAULT_ENGLISH: &[u8] = include_bytes!("fixtures/ppmd/7z_o6_default_english.dat");

/// Pseudo-random words; the same generator made the input of
/// `7z_o32_m64k_words.dat`.
fn words(n: usize) -> Vec<u8> {
    const WORDS: &str = "the of and to in is was that for on with as by at from it an be \
        this which or are were his not but had have all been one their has more its new \
        after also who first two other they into than time only over some most";
    let words: Vec<&str> = WORDS.split_whitespace().collect();
    let mut s: u32 = 0x2545_F491;
    let mut out = Vec::new();
    while out.len() < n {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        out.extend_from_slice(words[s as usize % words.len()].as_bytes());
        out.push(if (s >> 8).is_multiple_of(11) {
            b'\n'
        } else {
            b' '
        });
    }
    out.truncate(n);
    out
}

/// Every fixture with its plaintext.
fn fixtures() -> Vec<(&'static str, &'static [u8], Vec<u8>)> {
    let mixed_props = [6, 0, 0, 0, 1];
    let mixed: &'static [u8] = Box::leak(
        [&mixed_props[..], &MIXED_FRAMED[11..]]
            .concat()
            .into_boxed_slice(),
    );
    vec![
        ("o32_m64k_words", O32_M64K_WORDS, words(30000)),
        ("o32_m100000_text", O32_M100000_TEXT, TEXT.to_vec()),
        ("o2_m64k_english", O2_M64K_ENGLISH, ENGLISH.to_vec()),
        ("o6_default_english", O6_DEFAULT_ENGLISH, ENGLISH.to_vec()),
        ("o6_m16m_mixed", mixed, MIXED.to_vec()),
    ]
}

/// Decode `data` (props then stream) feeding at most `in_step` input bytes
/// and offering at most `out_step` output bytes per call.
fn decode(
    dec: &mut SevenZDecoder,
    stream: &[u8],
    in_step: usize,
    out_step: usize,
) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    let mut buf = vec![0u8; out_step];
    let mut pos = 0;
    let mut spins = 0;
    while pos < stream.len() {
        let end = (pos + in_step).min(stream.len());
        let (p, status) = dec.decode(&stream[pos..end], &mut buf)?;
        assert!(p.written <= out_step);
        pos += p.consumed;
        out.extend_from_slice(&buf[..p.written]);
        if status == Status::StreamEnd {
            return Ok(out);
        }
        spins += 1;
        assert!(spins < 10_000_000, "decode spins");
    }
    loop {
        let (p, status) = dec.finish(&mut buf)?;
        out.extend_from_slice(&buf[..p.written]);
        if status == Status::StreamEnd {
            return Ok(out);
        }
        assert!(p.written > 0, "finish made no progress");
    }
}

fn decoder(data: &[u8], len: usize) -> SevenZDecoder {
    SevenZDecoder::new(&data[..5], len as u64).unwrap()
}

#[test]
fn decodes_7zip_streams() {
    for (name, data, plain) in fixtures() {
        let mut dec = decoder(data, plain.len());
        assert_eq!(
            decode(&mut dec, &data[5..], usize::MAX, 1 << 16).unwrap(),
            plain,
            "{name}"
        );
    }
}

#[test]
fn props_are_parsed() {
    let dec = decoder(O32_M100000_TEXT, 1);
    assert_eq!(dec.order(), 32);
    assert_eq!(dec.mem_size(), 100_000);
    let dec = decoder(O6_DEFAULT_ENGLISH, 1);
    assert_eq!((dec.order(), dec.mem_size()), (6, 512 << 10));
}

#[test]
fn tiny_and_odd_buffers() {
    for (name, data, plain) in fixtures() {
        for (i, o) in [(1, 1), (1, 7), (3, 1), (13, 64), (4096, 3), (usize::MAX, 1)] {
            let mut dec = decoder(data, plain.len());
            assert_eq!(
                decode(&mut dec, &data[5..], i, o).unwrap(),
                plain,
                "{name} {i}/{o}"
            );
        }
    }
}

/// Output comes out of `decode` while input is still arriving, not only
/// from `finish`.
#[test]
fn streams_before_finish() {
    let (_, data, plain) = fixtures().pop().unwrap();
    let mut dec = decoder(data, plain.len());
    let mut buf = vec![0u8; plain.len()];
    let (p, status) = dec.decode(&data[5..], &mut buf).unwrap();
    assert_eq!(status, Status::InputEmpty);
    assert!(p.written > 0);
    assert_eq!(buf[..p.written], plain[..p.written]);
}

#[test]
fn reset_decodes_again() {
    let (_, data, plain) = &fixtures()[0];
    let mut dec = decoder(data, plain.len());
    assert_eq!(decode(&mut dec, &data[5..], 1000, 1000).unwrap(), *plain);
    dec.reset();
    assert_eq!(decode(&mut dec, &data[5..], 777, 333).unwrap(), *plain);
    // Also after an error.
    dec.reset();
    assert!(decode(&mut dec, &data[5..data.len() - 100], 1000, 1000).is_err());
    dec.reset();
    assert_eq!(
        decode(&mut dec, &data[5..], 1 << 20, 1 << 20).unwrap(),
        *plain
    );
}

#[test]
fn bad_props_are_refused() {
    for props in [
        &[][..],
        &[6, 0, 0, 1][..],
        &[6, 0, 0, 1, 0, 0][..],
        &[1, 0, 0, 1, 0][..],
        &[33, 0, 0, 1, 0][..],
        &[6, 0xFF, 0x07, 0, 0][..],
        &[6, 0xFF, 0xFF, 0xFF, 0xFF][..],
        &[6, 0xDC, 0xFF, 0xFF, 0xFF][..],
    ] {
        assert!(
            matches!(SevenZDecoder::new(props, 1), Err(Error::BadHeader)),
            "{props:?}"
        );
    }
    // The limits themselves are accepted.
    for props in [[2, 0, 8, 0, 0], [32, 0xDB, 0xFF, 0xFF, 0xFF]] {
        assert!(SevenZDecoder::new(&props, 1).is_ok());
    }
    assert_eq!(SevenZDecoder::MIN_MEM_SIZE, 2048);
    assert_eq!(SevenZDecoder::MAX_MEM_SIZE, 0xFFFF_FFDB);
    assert_eq!(
        (SevenZDecoder::MIN_ORDER, SevenZDecoder::MAX_ORDER),
        (2, 32)
    );
}

#[test]
fn memory_cap_refuses_large_arenas_before_allocating() {
    let mut out = [0u8; 16];
    // 4 GiB - 37 by default: over the 256 MiB default cap.
    let props = [6, 0xDB, 0xFF, 0xFF, 0xFF];
    let mut dec = SevenZDecoder::new(&props, 10).unwrap();
    assert_eq!(dec.decode(&[0; 5], &mut out), Err(Error::Unsupported));
    assert_eq!(dec.finish(&mut out), Err(Error::Unsupported));
    // The cap is configuration: kept across reset, and checked on `finish`.
    let mut dec = SevenZDecoder::new(&[6, 0, 0, 0, 1], 10)
        .unwrap()
        .with_max_memory((16 << 20) - 1);
    assert_eq!(dec.finish(&mut out), Err(Error::Unsupported));
    dec.reset();
    assert_eq!(dec.decode(&[], &mut out), Err(Error::Unsupported));

    // Exactly the arena size passes.
    let (_, data, plain) = &fixtures()[1];
    for mut dec in [
        decoder(data, plain.len()).with_max_memory(100_000),
        SevenZDecoder::with_config(
            &data[..5],
            plain.len() as u64,
            DecoderConfig::default().with_max_memory(100_000),
        )
        .unwrap(),
    ] {
        assert_eq!(decode(&mut dec, &data[5..], 64, 64).unwrap(), *plain);
    }
    let mut dec = decoder(data, plain.len()).with_max_memory(99_999);
    assert_eq!(
        decode(&mut dec, &data[5..], 64, 64),
        Err(Error::Unsupported)
    );
}

#[test]
fn output_limit_is_checked_against_the_unpack_size() {
    let (_, data, plain) = &fixtures()[0];
    let mut dec = decoder(data, plain.len());
    dec.set_output_limit(plain.len() as u64 - 1);
    assert_eq!(
        decode(&mut dec, &data[5..], 64, 64),
        Err(Error::OutputLimitExceeded)
    );
    let mut dec = decoder(data, plain.len());
    dec.set_output_limit(plain.len() as u64);
    assert_eq!(decode(&mut dec, &data[5..], 64, 64).unwrap(), *plain);
}

#[test]
fn truncation_and_wrong_lengths_fail() {
    for (name, data, plain) in fixtures() {
        let stream = &data[5..];
        for cut in [0, 1, 4, 5, stream.len() / 2, stream.len() - 1] {
            let mut dec = decoder(data, plain.len());
            let r = decode(&mut dec, &stream[..cut], 100, 100);
            assert!(
                matches!(r, Err(Error::UnexpectedEnd | Error::Corrupt)),
                "{name} cut {cut}: {r:?}"
            );
        }
        // A wrong length usually leaves the coder unfinished, but not
        // always: highly predictable symbols decode without moving the
        // coder off a clean end. Either way the bytes are the real ones.
        for len in [plain.len() - 1, plain.len() + 1] {
            let mut dec = decoder(data, len);
            if let Ok(out) = decode(&mut dec, stream, 100, 100) {
                let n = len.min(plain.len());
                assert_eq!(out[..n], plain[..n], "{name} {len}");
            }
        }
    }
}

#[test]
fn first_stream_byte_must_be_zero() {
    let mut dec = SevenZDecoder::new(&[6, 0, 0, 1, 0], 4).unwrap();
    let mut out = [0u8; 16];
    assert_eq!(
        dec.decode(&[1, 0, 0, 0, 0, 0], &mut out),
        Err(Error::Corrupt)
    );
}

#[test]
fn zero_length_stream() {
    // The range coder's flush of an empty stream.
    let mut dec = SevenZDecoder::new(&[6, 0, 0, 1, 0], 0).unwrap();
    assert_eq!(decode(&mut dec, &[0; 5], 5, 16).unwrap(), b"");
}

/// Corrupted streams: no panic, and nothing written past the buffer.
#[test]
fn corrupted_streams_do_not_panic() {
    let mut seed = 0x9E37_79B9u32;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for (_, data, plain) in fixtures() {
        for _ in 0..40 {
            let mut d = data.to_vec();
            for _ in 0..1 + rnd() % 4 {
                let i = 5 + rnd() as usize % (d.len() - 5);
                d[i] ^= 1 << (rnd() % 8);
            }
            let mut dec = decoder(&d, plain.len());
            let _ = decode(
                &mut dec,
                &d[5..],
                1 + rnd() as usize % 3000,
                1 + rnd() as usize % 3000,
            );
        }
    }
}
