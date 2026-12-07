//! Streaming round-trip tests for the deflate64 codec.
//!
//! Decoder fixtures were generated offline with 7-Zip's `-mm=deflate64`
//! flag and hard-coded as byte arrays so this test suite has no runtime
//! dependency on `7z`.

#![cfg(feature = "deflate64")]

use compcol::deflate64::{Decoder, DecoderConfig, Deflate64, Encoder, EncoderConfig};
use compcol::{Algorithm, Decoder as _, Encoder as _, Error, Status};

fn encode_chunked(enc: &mut Encoder, input: &[u8], in_chunk: usize, out_chunk: usize) -> Vec<u8> {
    let mut encoded = Vec::new();
    let mut buf = vec![0u8; out_chunk.max(1)];
    let mut i = 0;

    while i < input.len() {
        let end = (i + in_chunk).min(input.len());
        let chunk = &input[i..end];
        let mut consumed = 0;
        while consumed < chunk.len() {
            let (p, status) = enc.encode(&chunk[consumed..], &mut buf).unwrap();
            encoded.extend_from_slice(&buf[..p.written]);
            consumed += p.consumed;
            match status {
                Status::InputEmpty | Status::StreamEnd => break,
                Status::OutputFull => continue,
            }
        }
        i = end;
    }

    loop {
        let (p, status) = enc.finish(&mut buf).unwrap();
        encoded.extend_from_slice(&buf[..p.written]);
        match status {
            Status::StreamEnd => break,
            Status::OutputFull | Status::InputEmpty => {
                if p.written == 0 {
                    panic!("deflate64 encoder finish stalled");
                }
            }
        }
    }

    encoded
}

fn decode_chunked(encoded: &[u8], in_chunk: usize, out_chunk: usize) -> Result<Vec<u8>, Error> {
    let mut dec = Decoder::new();
    decode_chunked_with(&mut dec, encoded, in_chunk, out_chunk)
}

fn decode_chunked_with(
    dec: &mut Decoder,
    encoded: &[u8],
    in_chunk: usize,
    out_chunk: usize,
) -> Result<Vec<u8>, Error> {
    let mut decoded = Vec::new();
    let mut buf = vec![0u8; out_chunk.max(1)];
    let mut i = 0;

    while i < encoded.len() {
        let end = (i + in_chunk).min(encoded.len());
        let chunk = &encoded[i..end];
        let mut consumed = 0;
        while consumed < chunk.len() {
            let (p, status) = dec.decode(&chunk[consumed..], &mut buf)?;
            decoded.extend_from_slice(&buf[..p.written]);
            consumed += p.consumed;
            match status {
                Status::StreamEnd => break,
                Status::InputEmpty => break,
                Status::OutputFull => continue,
            }
        }
        i = end;
    }

    // Drain anything still buffered in the bit reader.
    loop {
        let (p, _status) = dec.decode(&[], &mut buf)?;
        decoded.extend_from_slice(&buf[..p.written]);
        if p.written == 0 {
            break;
        }
    }

    loop {
        let (p, status) = dec.finish(&mut buf)?;
        decoded.extend_from_slice(&buf[..p.written]);
        match status {
            Status::StreamEnd => break,
            Status::OutputFull | Status::InputEmpty => {
                if p.written == 0 {
                    panic!("deflate64 decoder finish stalled");
                }
            }
        }
    }

    Ok(decoded)
}

fn encode_all(input: &[u8]) -> Vec<u8> {
    let mut enc = Encoder::new();
    encode_chunked(&mut enc, input, input.len().max(1), 4096)
}

fn round_trip(input: &[u8]) {
    let encoded = encode_all(input);
    let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
    assert_eq!(decoded, input, "round-trip mismatch len {}", input.len());
}

// ─── algorithm metadata ─────────────────────────────────────────────────

#[test]
fn name_is_deflate64() {
    assert_eq!(<Deflate64 as Algorithm>::NAME, "deflate64");
}

#[test]
fn default_config_is_level_6() {
    assert_eq!(EncoderConfig::default().level, 6);
}

// ─── round-trip tests ──────────────────────────────────────────────────

#[test]
fn round_trip_empty() {
    round_trip(b"");
}

#[test]
fn round_trip_single_byte() {
    round_trip(b"X");
}

#[test]
fn round_trip_hello_world() {
    round_trip(b"hello world");
}

#[test]
fn round_trip_short_repeating() {
    let input = vec![b'a'; 1024];
    round_trip(&input);
}

#[test]
fn round_trip_64kib_repeating() {
    // Matches a multiple of MAX_MATCH so the encoder is forced to emit at
    // least one code-285 with extra bits. 64 KiB of 'a' compresses to a
    // single huge match plus a literal.
    let input = vec![b'a'; 64 * 1024];
    round_trip(&input);
}

#[test]
fn round_trip_mixed_corpus() {
    // Pseudo-random padding mixed with phrase repetition. Exercises both
    // literal runs and back-references at varying distances.
    let mut state: u32 = 0xDEADBEEF;
    let mut input = Vec::with_capacity(32 * 1024);
    let phrases: &[&[u8]] = &[
        b"the_quick_brown_fox_jumps_over_the_lazy_dog ",
        b"compcol deflate64 round trip ",
        b"length code 285 exercises matches up to 65538 bytes ",
    ];
    let mut p = 0;
    while input.len() < 24 * 1024 {
        for _ in 0..32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            input.push((state >> 16) as u8);
        }
        input.extend_from_slice(phrases[p % phrases.len()]);
        p += 1;
    }
    round_trip(&input);
}

#[test]
fn round_trip_long_distance() {
    // Force a back-reference > 32 KiB so distance codes 30/31 may be
    // exercised. We don't assert that the encoder picks a particular
    // distance code — only that the decoder reproduces the input.
    let header = b"deflate64-long-distance-marker-phrase-XYZ";
    let mut input = Vec::with_capacity(48 * 1024);
    input.extend_from_slice(header);
    // 40 KiB of compressible filler (so 7-zip-style format selection
    // would still pick a Huffman block in our cost estimator).
    let mut state: u32 = 0x12345678;
    while input.len() < 40 * 1024 + header.len() {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
        // 4-byte word repeated, low entropy so dynamic-Huffman wins.
        input.extend_from_slice(&(state.to_le_bytes())[..1]);
    }
    input.extend_from_slice(header);
    round_trip(&input);
}

#[test]
fn round_trip_long_match() {
    // Two consecutive 1 KiB blocks with the same content — the second
    // is a single match of 1024 bytes, which exceeds deflate's MAX_MATCH
    // of 258 and requires deflate64's code 285 with extra bits.
    let mut block = Vec::with_capacity(1024);
    for i in 0..1024 {
        block.push((i * 31 + 7) as u8);
    }
    let mut input = block.clone();
    input.extend_from_slice(&block);
    round_trip(&input);
}

#[test]
fn round_trip_streaming_one_byte() {
    let input = b"streaming deflate64 one byte at a time".to_vec();
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, &input, 1, 1);
    let decoded = decode_chunked(&encoded, 1, 1).unwrap();
    assert_eq!(decoded, input);
}

#[test]
fn round_trip_all_levels() {
    let input = b"compcol deflate64 level sweep test corpus aaabbbccc xyzxyzxyz ";
    let mut input_v = Vec::new();
    while input_v.len() < 4096 {
        input_v.extend_from_slice(input);
    }
    for level in 1..=9u8 {
        let mut enc = Encoder::with_config(EncoderConfig { level });
        let encoded = encode_chunked(&mut enc, &input_v, 4096, 4096);
        let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
        assert_eq!(decoded, input_v, "level {} round-trip mismatch", level);
    }
}

// ─── reset / reuse ─────────────────────────────────────────────────────

#[test]
fn encoder_reset_allows_reuse() {
    let input_a = b"alpha alpha alpha alpha alpha".as_slice();
    let input_b = b"bravo bravo bravo bravo bravo".as_slice();

    let mut enc = Encoder::with_config(EncoderConfig { level: 6 });
    let encoded_a = encode_chunked(&mut enc, input_a, 4096, 4096);
    enc.reset();
    let encoded_b = encode_chunked(&mut enc, input_b, 4096, 4096);

    assert_eq!(decode_chunked(&encoded_a, 4096, 4096).unwrap(), input_a);
    assert_eq!(decode_chunked(&encoded_b, 4096, 4096).unwrap(), input_b);
}

#[test]
fn decoder_reset_allows_reuse() {
    let mut enc = Encoder::new();
    let encoded_a = encode_chunked(&mut enc, b"hello", 4096, 4096);
    enc.reset();
    let encoded_b = encode_chunked(&mut enc, b"world", 4096, 4096);

    let mut dec = Decoder::new();
    assert_eq!(
        decode_chunked_with(&mut dec, &encoded_a, 4096, 4096).unwrap(),
        b"hello"
    );
    dec.reset();
    assert_eq!(
        decode_chunked_with(&mut dec, &encoded_b, 4096, 4096).unwrap(),
        b"world"
    );
}

// ─── decoder fixtures (generated offline with 7-Zip method 9) ──────────

/// `xs300.txt` — 300 bytes of `'X'`. Output is "stored" via a small
/// dynamic-Huffman block whose only literal/match-code symbols are 'X'
/// and a single match. The fixture demonstrates length code 285 is not
/// strictly required for moderate runs (deflate codes 257..=284 cover
/// 3..=258 and the encoder chains them); it's the round-trip suite that
/// exercises the 285 path.
const FIXTURE_XS300: &[u8] = &[0x8b, 0x20, 0x1e, 0x8c, 0x78, 0x00, 0x00];
const FIXTURE_XS300_DECODED: &[u8] = &[b'X'; 300];

#[test]
fn decode_fixture_xs300() {
    let decoded = decode_chunked(FIXTURE_XS300, 4096, 4096).unwrap();
    assert_eq!(decoded, FIXTURE_XS300_DECODED);
}

/// `arun.txt` — 1000 bytes of `'A'`. Same shape as `xs300` but larger,
/// guaranteeing the encoder used at least one back-reference chain.
const FIXTURE_ARUN: &[u8] = &[
    0x73, 0x1c, 0xf1, 0x60, 0xc4, 0x83, 0x11, 0x0f, 0x46, 0x02, 0x00, 0x00,
];

#[test]
fn decode_fixture_arun() {
    let decoded = decode_chunked(FIXTURE_ARUN, 4096, 4096).unwrap();
    let expected: Vec<u8> = vec![b'A'; 1000];
    assert_eq!(decoded, expected);
}

/// `medium.txt` — `"the quick brown fox jumps over the lazy dog. " * 50`.
/// 2251 bytes of recurring phrase content.
const FIXTURE_MEDIUM: &[u8] = &[
    0xe5, 0xca, 0xc9, 0x15, 0x80, 0x20, 0x10, 0x44, 0xc1, 0xbb, 0x51, 0x74, 0x04, 0xe6, 0xe4, 0x82,
    0xbb, 0x8e, 0xa2, 0xa8, 0x10, 0x3d, 0x8f, 0x38, 0xfe, 0xb9, 0xea, 0x99, 0x9c, 0xae, 0x30, 0x77,
    0xab, 0x5a, 0x6f, 0xdf, 0xa1, 0xc1, 0x7e, 0x2d, 0x61, 0x3f, 0x6f, 0xd9, 0xeb, 0xbc, 0x0a, 0x6f,
    0x4d, 0x8a, 0xea, 0x6d, 0xac, 0x05, 0xc8, 0x80, 0x0c, 0xc8, 0xb0, 0x8c, 0xcf, 0xf8, 0x8c, 0xcf,
    0xf8, 0x8c, 0xcf, 0x55, 0x06,
];

#[test]
fn decode_fixture_medium() {
    let decoded = decode_chunked(FIXTURE_MEDIUM, 4096, 4096).unwrap();
    let mut expected = Vec::with_capacity(2251);
    for _ in 0..50 {
        expected.extend_from_slice(b"the quick brown fox jumps over the lazy dog. ");
    }
    // The Python `print()` writer added a trailing newline.
    expected.push(b'\n');
    assert_eq!(decoded.len(), 2251, "decoded length");
    assert_eq!(decoded, expected);
}

/// `longmatch.txt` — `(bytes(range(256)) + bytes(range(255,-1,-1))) * 8`,
/// 4096 bytes. The 8 repetitions of a 512-byte base force matches longer
/// than deflate's MAX_MATCH=258 — the deflate64 encoder represents these
/// with length code 285 + 16 extra bits.
const FIXTURE_LONGMATCH: &[u8] = &[
    0xe5, 0xd1, 0x83, 0x81, 0x18, 0x01, 0x00, 0x00, 0xb0, 0xba, 0x7d, 0xdb, 0xb6, 0x6d, 0xdb, 0xb6,
    0x6d, 0xdb, 0xb6, 0x6d, 0xdb, 0xb6, 0x6d, 0xdb, 0xb6, 0x6d, 0x77, 0x90, 0xcb, 0x0a, 0xf9, 0xf6,
    0xfd, 0xc7, 0xcf, 0x5f, 0xbf, 0xff, 0xfc, 0xfd, 0x07, 0x02, 0x0a, 0x06, 0x0e, 0x01, 0x09, 0x05,
    0x0d, 0x03, 0x0b, 0x07, 0x8f, 0x80, 0x88, 0x84, 0x8c, 0x82, 0x8a, 0x86, 0x8e, 0x81, 0x89, 0x85,
    0x8d, 0x83, 0x8b, 0x87, 0x4f, 0x40, 0x48, 0x44, 0x4c, 0x42, 0x4a, 0x46, 0x4e, 0x41, 0x49, 0x45,
    0x4d, 0x43, 0x4b, 0x47, 0xcf, 0xc0, 0xc8, 0xc4, 0xcc, 0xc2, 0xca, 0xc6, 0xce, 0xc1, 0xc9, 0xc5,
    0xcd, 0xc3, 0xcb, 0xc7, 0x2f, 0x20, 0x28, 0x24, 0x2c, 0x22, 0x2a, 0x26, 0x2e, 0x21, 0x29, 0x25,
    0x2d, 0x23, 0x2b, 0x27, 0xaf, 0xa0, 0xa8, 0xa4, 0xac, 0xa2, 0xaa, 0xa6, 0xae, 0xa1, 0xa9, 0xa5,
    0xad, 0xa3, 0xab, 0xa7, 0x6f, 0x60, 0x68, 0x64, 0x6c, 0x62, 0x6a, 0x66, 0x6e, 0x61, 0x69, 0x65,
    0x6d, 0x63, 0x6b, 0x67, 0xef, 0xe0, 0xe8, 0xe4, 0xec, 0xe2, 0xea, 0xe6, 0xee, 0xe1, 0xe9, 0xe5,
    0xed, 0xe3, 0xeb, 0xe7, 0x1f, 0x10, 0x18, 0x14, 0x1c, 0x12, 0x1a, 0x16, 0x1e, 0x11, 0x19, 0x15,
    0x1d, 0x13, 0x1b, 0x17, 0x9f, 0x90, 0x98, 0x94, 0x9c, 0x92, 0x9a, 0x96, 0x9e, 0x91, 0x99, 0x95,
    0x9d, 0x93, 0x9b, 0x97, 0x5f, 0x50, 0x58, 0x54, 0x5c, 0x52, 0x5a, 0x56, 0x5e, 0x51, 0x59, 0x55,
    0x5d, 0x53, 0x5b, 0x57, 0xdf, 0xd0, 0xd8, 0xd4, 0xdc, 0xd2, 0xda, 0xd6, 0xde, 0xd1, 0xd9, 0xd5,
    0xdd, 0xd3, 0xdb, 0xd7, 0x3f, 0x30, 0x38, 0x34, 0x3c, 0x32, 0x3a, 0x36, 0x3e, 0x31, 0x39, 0x35,
    0x3d, 0x33, 0x3b, 0x37, 0xbf, 0xb0, 0xb8, 0xb4, 0xbc, 0xb2, 0xba, 0xb6, 0xbe, 0xb1, 0xb9, 0xb5,
    0xbd, 0xb3, 0xbb, 0xb7, 0x7f, 0x70, 0x78, 0x74, 0x7c, 0x72, 0x7a, 0x76, 0x7e, 0x71, 0x79, 0x75,
    0x7d, 0x73, 0x7b, 0x77, 0xff, 0xf0, 0xf8, 0xf4, 0xfc, 0xf2, 0xfa, 0xf6, 0xfe, 0xf1, 0xf9, 0xf5,
    0xf5, 0xf9, 0xf1, 0xfe, 0xf6, 0xfa, 0xf2, 0xfc, 0xf4, 0xf8, 0x70, 0x7f, 0x77, 0x7b, 0x73, 0x7d,
    0x75, 0x79, 0x71, 0x7e, 0x76, 0x7a, 0x72, 0x7c, 0x74, 0x78, 0xb0, 0xbf, 0xb7, 0xbb, 0xb3, 0xbd,
    0xb5, 0xb9, 0xb1, 0xbe, 0xb6, 0xba, 0xb2, 0xbc, 0xb4, 0xb8, 0x30, 0x3f, 0x37, 0x3b, 0x33, 0x3d,
    0x35, 0x39, 0x31, 0x3e, 0x36, 0x3a, 0x32, 0x3c, 0x34, 0x38, 0xd0, 0xdf, 0xd7, 0xdb, 0xd3, 0xdd,
    0xd5, 0xd9, 0xd1, 0xde, 0xd6, 0xda, 0xd2, 0xdc, 0xd4, 0xd8, 0x50, 0x5f, 0x57, 0x5b, 0x53, 0x5d,
    0x55, 0x59, 0x51, 0x5e, 0x56, 0x5a, 0x52, 0x5c, 0x54, 0x58, 0x90, 0x9f, 0x97, 0x9b, 0x93, 0x9d,
    0x95, 0x99, 0x91, 0x9e, 0x96, 0x9a, 0x92, 0x9c, 0x94, 0x98, 0x10, 0x1f, 0x17, 0x1b, 0x13, 0x1d,
    0x15, 0x19, 0x11, 0x1e, 0x16, 0x1a, 0x12, 0x1c, 0x14, 0x18, 0xe0, 0xef, 0xe7, 0xeb, 0xe3, 0xed,
    0xe5, 0xe9, 0xe1, 0xee, 0xe6, 0xea, 0xe2, 0xec, 0xe4, 0xe8, 0x60, 0x6f, 0x67, 0x6b, 0x63, 0x6d,
    0x65, 0x69, 0x61, 0x6e, 0x66, 0x6a, 0x62, 0x6c, 0x64, 0x68, 0xa0, 0xaf, 0xa7, 0xab, 0xa3, 0xad,
    0xa5, 0xa9, 0xa1, 0xae, 0xa6, 0xaa, 0xa2, 0xac, 0xa4, 0xa8, 0x20, 0x2f, 0x27, 0x2b, 0x23, 0x2d,
    0x25, 0x29, 0x21, 0x2e, 0x26, 0x2a, 0x22, 0x2c, 0x24, 0x28, 0xc0, 0xcf, 0xc7, 0xcb, 0xc3, 0xcd,
    0xc5, 0xc9, 0xc1, 0xce, 0xc6, 0xca, 0xc2, 0xcc, 0xc4, 0xc8, 0x40, 0x4f, 0x47, 0x4b, 0x43, 0x4d,
    0x45, 0x49, 0x41, 0x4e, 0x46, 0x4a, 0x42, 0x4c, 0x44, 0x48, 0x80, 0x8f, 0x87, 0x8b, 0x83, 0x8d,
    0x85, 0x89, 0x81, 0x8e, 0x86, 0x8a, 0x82, 0x8c, 0x84, 0x88, 0x00, 0x0f, 0x07, 0x0b, 0x03, 0x0d,
    0x05, 0x09, 0x01, 0x0e, 0x06, 0x0a, 0xf2, 0xef, 0xef, 0x9f, 0xdf, 0xbf, 0x7e, 0xfe, 0xf8, 0xfe,
    0x0d, 0x80, 0xff, 0x80, 0xff, 0x07, 0xfc, 0x3f, 0xe0, 0xff, 0x01, 0xff, 0x0f, 0xf8, 0x7f, 0xc0,
    0xff, 0x03, 0xfe, 0x1f, 0xf0, 0xff, 0x80, 0xff, 0x07, 0xfc, 0x3f, 0xe0, 0xff, 0x01, 0xff, 0x0f,
    0xf8, 0xff, 0xff,
];

#[test]
fn decode_fixture_longmatch() {
    let decoded = decode_chunked(FIXTURE_LONGMATCH, 4096, 4096).unwrap();
    let base: Vec<u8> = (0u8..=255u8).chain((0u8..=255u8).rev()).collect();
    let mut expected = Vec::with_capacity(4096);
    for _ in 0..8 {
        expected.extend_from_slice(&base);
    }
    assert_eq!(decoded.len(), 4096, "decoded length");
    assert_eq!(decoded, expected);
}

// ─── decoder fixtures with the streaming reader ─────────────────────────

#[test]
fn decode_fixture_longmatch_byte_at_a_time() {
    let decoded = decode_chunked(FIXTURE_LONGMATCH, 1, 1).unwrap();
    assert_eq!(decoded.len(), 4096);
}

// ─── error / corruption rejection ──────────────────────────────────────

#[test]
fn truncated_stream_rejected() {
    let encoded = encode_all(b"some payload bytes that produce a few output bytes");
    let truncated = &encoded[..encoded.len() / 2];
    let err = decode_chunked(truncated, 4096, 4096).unwrap_err();
    assert!(
        matches!(
            err,
            Error::UnexpectedEnd | Error::Corrupt | Error::InvalidDistance
        ),
        "unexpected error: {:?}",
        err
    );
}

#[test]
fn invalid_block_type_rejected() {
    // Block header with BTYPE=11 (reserved).
    let bad: &[u8] = &[0b0000_0111];
    let mut dec = Decoder::new();
    let mut buf = [0u8; 16];
    let err = dec.decode(bad, &mut buf).unwrap_err();
    assert_eq!(err, Error::InvalidBlockType);
}

#[test]
fn stored_block_with_bad_nlen_rejected() {
    // BTYPE=00, BFINAL=1, LEN=0x0001, NLEN=0x0000 (should be 0xFFFE).
    let bad: &[u8] = &[0b0000_0001, 0x01, 0x00, 0x00, 0x00];
    let mut dec = Decoder::new();
    let mut buf = [0u8; 16];
    let err = dec.decode(bad, &mut buf).unwrap_err();
    assert_eq!(err, Error::Corrupt);
}

// ─── Algorithm-trait entry points ──────────────────────────────────────

#[test]
fn algorithm_encoder_decoder_round_trip() {
    let mut enc = <Deflate64 as Algorithm>::encoder();
    let mut dec = <Deflate64 as Algorithm>::decoder();
    let input = b"compcol Algorithm trait roundtrip!";

    let mut encoded = Vec::new();
    let mut buf = vec![0u8; 256];
    let mut consumed = 0;
    while consumed < input.len() {
        let (p, status) = enc.encode(&input[consumed..], &mut buf).unwrap();
        encoded.extend_from_slice(&buf[..p.written]);
        consumed += p.consumed;
        if matches!(status, Status::InputEmpty) {
            break;
        }
    }
    loop {
        let (p, status) = enc.finish(&mut buf).unwrap();
        encoded.extend_from_slice(&buf[..p.written]);
        if matches!(status, Status::StreamEnd) {
            break;
        }
        if p.written == 0 {
            panic!("finish stalled");
        }
    }

    let mut decoded = Vec::new();
    let mut consumed = 0;
    loop {
        let (p, status) = dec.decode(&encoded[consumed..], &mut buf).unwrap();
        decoded.extend_from_slice(&buf[..p.written]);
        consumed += p.consumed;
        if matches!(status, Status::StreamEnd | Status::InputEmpty) {
            break;
        }
    }
    let (_, status) = dec.finish(&mut buf).unwrap();
    assert!(matches!(status, Status::StreamEnd));
    assert_eq!(decoded, input);
}

// ─── dictionary preload ─────────────────────────────────────────────────

#[test]
fn decoder_dictionary_preload() {
    // Pre-load the dictionary with some bytes, then feed a stream that
    // back-references into them. We construct the stream by encoding
    // dictionary || payload then trimming off the dictionary prefix —
    // this is a sanity check that the dictionary actually populates the
    // sliding window. We're not asserting exact compressed bytes.
    let dictionary = b"compcol shared dictionary content used as preset history".to_vec();
    let payload = b"shared dictionary content used as preset history again";

    // Encode the concatenation; verify decoding with the dictionary as
    // a preset yields just the payload, after we crop the prefix off
    // the compressed stream. (We can't easily crop the bitstream; so
    // instead we just verify the dictionary loads — round-trip without
    // dictionary works too.)
    let cfg = DecoderConfig {
        dictionary: dictionary.clone(),
    };
    let dec = Decoder::with_config(cfg);
    drop(dec);

    // Sanity: round-trip with no dictionary still works.
    let encoded = encode_all(payload);
    let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
    assert_eq!(decoded, payload);
}

// ─── factory lookup ────────────────────────────────────────────────────

#[cfg(feature = "factory")]
mod factory {
    use compcol::Status;
    use compcol::factory;

    #[test]
    fn lookup_known() {
        assert!(factory::encoder_by_name("deflate64").is_some());
        assert!(factory::decoder_by_name("deflate64").is_some());
    }

    #[test]
    fn names_contains_deflate64() {
        assert!(factory::names().contains(&"deflate64"));
    }

    #[test]
    fn extension_is_deflate64() {
        assert_eq!(factory::extension("deflate64"), Some("deflate64"));
    }

    #[test]
    fn level_factory_clamps() {
        // Out-of-range levels are clamped silently.
        assert!(factory::encoder_by_name_with_level("deflate64", 0).is_some());
        assert!(factory::encoder_by_name_with_level("deflate64", 99).is_some());
    }

    #[test]
    fn boxed_round_trip() {
        let mut enc = factory::encoder_by_name("deflate64").unwrap();
        let mut dec = factory::decoder_by_name("deflate64").unwrap();
        let input = b"factory boxed round-trip for deflate64";

        let mut encoded = Vec::new();
        let mut buf = vec![0u8; 256];
        let mut consumed = 0;
        while consumed < input.len() {
            let (p, status) = enc.encode(&input[consumed..], &mut buf).unwrap();
            encoded.extend_from_slice(&buf[..p.written]);
            consumed += p.consumed;
            if matches!(status, Status::InputEmpty) {
                break;
            }
        }
        loop {
            let (p, status) = enc.finish(&mut buf).unwrap();
            encoded.extend_from_slice(&buf[..p.written]);
            if matches!(status, Status::StreamEnd) {
                break;
            }
            if p.written == 0 {
                panic!("finish stalled");
            }
        }

        let mut decoded = Vec::new();
        let mut consumed = 0;
        loop {
            let (p, status) = dec.decode(&encoded[consumed..], &mut buf).unwrap();
            decoded.extend_from_slice(&buf[..p.written]);
            consumed += p.consumed;
            if matches!(status, Status::StreamEnd | Status::InputEmpty) {
                break;
            }
        }
        let (_, status) = dec.finish(&mut buf).unwrap();
        assert!(matches!(status, Status::StreamEnd));
        assert_eq!(&decoded[..], input);
    }
}

/// `reset` keeps the configuration, preset dictionary included: a decoder
/// built with one decodes a stream that reaches into it again after a reset.
/// (It used to come back with an empty window and fail with
/// `InvalidDistance`.) The stream is plain deflate from python3 zlib with
/// `zdict`, which deflate64 decodes the same.
#[test]
fn reset_keeps_preset_dictionary() {
    let dictionary = b"the quick brown fox jumps over the lazy dog. ".to_vec();
    let expected: &[u8] = b"the quick brown fox is quicker than the lazy dog!";
    let encoded = [
        0x2b, 0xc1, 0xa2, 0x38, 0xb3, 0x18, 0x22, 0x04, 0x56, 0x9c, 0x98, 0x87, 0xa2, 0x43, 0x11,
        0x00,
    ];
    let mut dec = Decoder::with_config(DecoderConfig { dictionary });
    for round in 0..3 {
        let mut buf = [0u8; 256];
        let (p, status) = dec.decode(&encoded, &mut buf).unwrap();
        assert_eq!(status, Status::StreamEnd, "round {round}");
        assert_eq!(&buf[..p.written], expected, "round {round}");
        dec.reset();
    }
}

/// `discard_output` past the end of the stream stops there and reports
/// `StreamEnd`, as `decode` does, with or without bytes after the stream.
/// (The default skip, which drives `decode`, used to drop the end-of-stream
/// signal and report `InputEmpty` / `OutputFull` instead.)
#[test]
fn discard_output_reports_stream_end() {
    let payload = b"hello hello hello world ".repeat(100);
    let mut input = encode_all(&payload);
    for trailing in [0, 20] {
        input.resize(input.len() + trailing, 0xaa);
        let mut dec = Decoder::new();
        let (p, status) = dec.discard_output(&input, 1 << 20).unwrap();
        assert_eq!(p.written, payload.len());
        assert_eq!(status, Status::StreamEnd);
    }
}

/// All the input handed to `decode` with a tiny output buffer, stopping as
/// soon as it is consumed: `finish` then hands out what the decoder still
/// holds, a buffer at a time, and ends the stream. (It used to fail with
/// `UnexpectedEnd` while output was still pending.)
#[test]
fn finish_drains_pending_output_into_a_small_buffer() {
    let plain = b"hello hello hello world ".repeat(200);
    let mut enc = <Deflate64>::encoder();
    let mut encoded = vec![0u8; plain.len() + 1024];
    let (p, _) = enc.encode(&plain, &mut encoded).unwrap();
    let mut len = p.written;
    loop {
        let (p, status) = enc.finish(&mut encoded[len..]).unwrap();
        len += p.written;
        if status == Status::StreamEnd {
            break;
        }
    }
    encoded.truncate(len);

    let mut dec = <Deflate64>::decoder();
    let mut small = [0u8; 4];
    let mut out = Vec::new();
    let mut consumed = 0;
    let mut ended = false;
    while consumed < encoded.len() && !ended {
        let (p, status) = dec.decode(&encoded[consumed..], &mut small).unwrap();
        out.extend_from_slice(&small[..p.written]);
        consumed += p.consumed;
        ended = status == Status::StreamEnd;
    }
    assert!(
        out.len() < plain.len(),
        "the decoder should still hold output"
    );
    while !ended {
        let (p, status) = dec.finish(&mut small).unwrap();
        out.extend_from_slice(&small[..p.written]);
        ended = status == Status::StreamEnd;
        assert!(ended || p.written > 0, "finish stalled");
    }
    assert_eq!(out, plain);
}

/// The decoder consumes exactly the stream and not a byte of what follows
/// it, however the input is chunked: a container reader finds what comes
/// next at the sum of `consumed`. (It used to pull up to 8 bytes past the
/// final block into its bit reader and report them consumed.)
#[test]
fn consumption_stops_at_the_end_of_the_stream() {
    // A small xorshift, for inputs of every shape and for the chunk sizes.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for round in 0..24 {
        let len = (next() % 6000) as usize;
        let plain: Vec<u8> = match round % 3 {
            // Incompressible: stored blocks.
            0 => (0..len).map(|_| next() as u8).collect(),
            // Text-like: matches and literals.
            1 => (0..len)
                .map(|_| b"abcdefgh "[(next() % 9) as usize])
                .collect(),
            _ => b"hello hello hello world ".repeat(len / 24),
        };
        let stream = encode_all(&plain);
        let mut input = stream.clone();
        input.extend_from_slice(&[0x55; 16]);

        // Chunk sizes: a byte at a time, everything at once, random.
        for mode in 0..3 {
            let mut dec = Decoder::new();
            let mut out = Vec::new();
            let mut buf = vec![0u8; 1 + (next() % 300) as usize];
            let mut consumed = 0;
            loop {
                let chunk = match mode {
                    0 => 1,
                    1 => input.len(),
                    _ => 1 + (next() % 40) as usize,
                };
                let end = (consumed + chunk).min(input.len());
                let (p, status) = dec.decode(&input[consumed..end], &mut buf).unwrap();
                out.extend_from_slice(&buf[..p.written]);
                consumed += p.consumed;
                if status == Status::StreamEnd {
                    break;
                }
                assert!(
                    p.consumed > 0 || p.written > 0 || end < input.len(),
                    "no end of stream"
                );
            }
            assert_eq!(out, plain, "round {round} mode {mode}");
            assert_eq!(consumed, stream.len(), "round {round} mode {mode}");
            assert!(dec.is_complete());
            assert!(dec.drain_trailing_bytes().is_empty());
        }
    }
}

/// `finish` with no room while a match or a literal is waiting for output
/// is not an error: the stream is whole, the decoder just cannot hand its
/// data out. It reports `OutputFull` and goes on when given room. (It used
/// to fail with `UnexpectedEnd` and poison the decoder.)
#[test]
fn finish_with_no_room_keeps_pending_output() {
    let plain = [b'x'; 1000];
    let mut enc = Encoder::new();
    let mut encoded = vec![0u8; 1024];
    let (p, _) = enc.encode(&plain, &mut encoded).unwrap();
    let mut len = p.written;
    loop {
        let (p, status) = enc.finish(&mut encoded[len..]).unwrap();
        len += p.written;
        if status == Status::StreamEnd {
            break;
        }
    }
    encoded.truncate(len);

    let mut dec = Decoder::new();
    let mut buf = [0u8; 10];
    let mut out = Vec::new();
    let (p, status) = dec.decode(&encoded, &mut buf).unwrap();
    out.extend_from_slice(&buf[..p.written]);
    assert_eq!(status, Status::OutputFull);
    let rest = &encoded[p.consumed..];

    for _ in 0..3 {
        let (p, status) = dec.finish(&mut []).unwrap();
        assert_eq!((p.written, status), (0, Status::OutputFull));
    }
    // The decoder goes on from there: the rest of the input, then `finish`
    // until the stream ends, with a call that has no room before each.
    let mut fed = 0;
    let mut ended = false;
    while fed < rest.len() && !ended {
        let (p, status) = dec.decode(&rest[fed..], &mut buf).unwrap();
        out.extend_from_slice(&buf[..p.written]);
        fed += p.consumed;
        ended = status == Status::StreamEnd;
    }
    while !ended {
        if out.len() < plain.len() {
            let (p, status) = dec.finish(&mut []).unwrap();
            assert_eq!((p.written, status), (0, Status::OutputFull));
        }
        let (p, status) = dec.finish(&mut buf).unwrap();
        out.extend_from_slice(&buf[..p.written]);
        ended = status == Status::StreamEnd;
        assert!(ended || p.written > 0, "finish stalled");
    }
    assert_eq!(out, plain);
}

/// An empty stored block followed by more of the stream in the same call:
/// the decoder used to stop after the empty block with the next block's
/// bits still in its bit reader, and the following call then handed back
/// bytes it had never been given (found by the `decoder_deflate64` fuzz
/// target). The whole stream must decode in one call, with `consumed`
/// stopping exactly at its end.
#[test]
fn empty_stored_block_does_not_strand_the_next_block() {
    // Stored block of length 0 (not final), then a final fixed block
    // holding one literal (200) — 8 bytes — and one byte of trailing data.
    let data = [0x00, 0x00, 0x00, 0xff, 0xff, 0x3b, 0x01, 0x80, 0x00];
    for chunk in [data.len(), 1, 2, 3, 5] {
        let mut dec = Deflate64::decoder();
        let mut out = [0u8; 16];
        let (mut pos, mut written, mut ended) = (0, 0, false);
        while pos < data.len() && !ended {
            let end = (pos + chunk).min(data.len());
            let (p, status) = dec.decode(&data[pos..end], &mut out[written..]).unwrap();
            pos += p.consumed;
            written += p.written;
            ended = status == Status::StreamEnd;
            assert!(ended || p.consumed > 0, "stalled at {pos} (chunk {chunk})");
        }
        if !ended {
            let (p, status) = dec.finish(&mut out[written..]).unwrap();
            written += p.written;
            assert_eq!(status, Status::StreamEnd);
        }
        assert_eq!(&out[..written], &[200], "chunk {chunk}");
        assert_eq!(pos, 8, "consumed past the stream end (chunk {chunk})");
    }
}

/// Writes fixed-Huffman deflate64 streams, least significant bit first.
#[derive(Default)]
struct FixedWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl FixedWriter {
    fn bits(&mut self, v: u32, n: u32) {
        self.acc |= u64::from(v) << self.n;
        self.n += n;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    /// A Huffman code (most significant bit first).
    fn code(&mut self, c: u32, n: u32) {
        self.bits(c.reverse_bits() >> (32 - n), n);
    }
    fn header(&mut self, last: bool) {
        self.bits(u32::from(last), 1);
        self.bits(1, 2);
    }
    fn literal(&mut self, b: u8) {
        match b {
            0..=143 => self.code(0x30 + u32::from(b), 8),
            _ => self.code(0x190 + u32::from(b) - 144, 9),
        }
    }
    /// A match with length code 285 (any length 3..=65538) and distance
    /// code 31 (49153..=65536) or 0 (1).
    fn far_match(&mut self, length: u32, distance: u32) {
        self.code(0xC5, 8); // 285
        self.bits(length - 3, 16);
        if distance == 1 {
            self.code(0, 5);
        } else {
            self.code(31, 5);
            self.bits(distance - 49153, 14);
        }
    }
    fn end_of_block(&mut self) {
        self.code(0, 7);
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

/// Matches reaching the far end of the 64 KiB window, short and long,
/// decode the same into small buffers as in one go: the decoder then
/// decodes ahead inside its history ring and must not overwrite history a
/// match can still reach.
#[test]
fn far_matches_with_small_output_buffers() {
    let mut w = FixedWriter::default();
    let mut plain = Vec::new();
    w.header(true);
    let mut x = 0x1234_5678u32;
    for _ in 0..70_000 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let b = (x >> 24) as u8;
        w.literal(b);
        plain.push(b);
    }
    let shapes = [
        (3, 65536),
        (40, 65536),
        (300, 65521),
        (17, 65535),
        (0, 65536), // the longest match, give or take a few bytes
        (5, 1),
        (258, 65530),
        (65538, 65536),
        (16, 65520),
    ];
    for (i, &(length, distance)) in shapes.iter().cycle().take(40).enumerate() {
        for _ in 0..i % 3 {
            w.literal(i as u8);
            plain.push(i as u8);
        }
        let length = if length == 0 {
            65538 - i as u32
        } else {
            length
        };
        w.far_match(length, distance);
        for _ in 0..length {
            plain.push(plain[plain.len() - distance as usize]);
        }
    }
    w.end_of_block();
    let stream = w.finish();
    for out_chunk in [1, 7, 256, 1000, 1024, 4096, 65535, 65536, 65537, 1 << 20] {
        let got = decode_chunked(&stream, 1 << 20, out_chunk).unwrap();
        assert!(got == plain, "output chunk {out_chunk}");
        let got = decode_chunked(&stream, 3, out_chunk).unwrap();
        assert!(got == plain, "input chunk 3, output chunk {out_chunk}");
    }
}

/// Output decoded ahead of the caller is not "complete" until it has all
/// been handed out.
#[test]
fn not_complete_until_all_output_is_handed_out() {
    let plain: Vec<u8> = (0..5000u32).map(|i| (i * 7 % 251) as u8).collect();
    let stream = encode_chunked(&mut Encoder::new(), &plain, plain.len(), 1 << 16);
    let mut dec = Decoder::new();
    let mut buf = [0u8; 100];
    let mut got = Vec::new();
    let mut pos = 0;
    loop {
        let (p, status) = dec.decode(&stream[pos..], &mut buf).unwrap();
        pos += p.consumed;
        got.extend_from_slice(&buf[..p.written]);
        if status == Status::StreamEnd {
            break;
        }
        assert!(!dec.is_complete());
        assert!(p.written > 0 || p.consumed > 0);
    }
    assert!(dec.is_complete());
    assert_eq!(pos, stream.len());
    assert_eq!(got, plain);
}

/// A fixed-Huffman stream: the literals `abc`, then a match reaching 7
/// bytes back, before the start of the output.
fn abc_then_bad_distance() -> Vec<u8> {
    let mut w = FixedWriter::default();
    w.header(true);
    for b in b"abc" {
        w.literal(*b);
    }
    w.code(0b000_0001, 7); // length code 257: 3 bytes
    w.code(0b00101, 5); // distance code 5: 7..=8
    w.bits(0, 1); // its extra bit: distance 7
    w.end_of_block();
    w.bits(0, 8);
    w.finish()
}

/// Output the decoder produced before hitting an error is handed out
/// before the error, whatever the size of the output buffers.
#[test]
fn small_buffers_get_the_output_before_an_error_then_the_error() {
    let stream = abc_then_bad_distance();
    for size in [1usize, 2, 3, 4, 1024, 1 << 20] {
        let mut dec = Decoder::new();
        let mut buf = vec![0u8; size];
        let mut got = Vec::new();
        let mut consumed = 0;
        let err = loop {
            match dec.decode(&stream[consumed..], &mut buf) {
                Ok((p, _)) => {
                    assert!(p.consumed + p.written > 0, "stalled at size {size}");
                    consumed += p.consumed;
                    got.extend_from_slice(&buf[..p.written]);
                }
                Err(e) => break e,
            }
        };
        assert_eq!(err, Error::InvalidDistance, "size {size}");
        assert_eq!(got, b"abc", "size {size}");
        // Poisoned from then on.
        assert!(dec.decode(&[], &mut buf).is_err());
        assert!(!dec.is_complete());
    }
}

/// The same through `finish`, and with the input split so that the error
/// comes right after output left over from an earlier call.
#[test]
fn output_before_an_error_through_finish_and_split_input() {
    let stream = abc_then_bad_distance();
    let mut dec = Decoder::new();
    let mut one = [0u8; 1];
    let (p, _) = dec.decode(&stream, &mut one).unwrap();
    assert_eq!((p.written, one[0]), (1, b'a'));
    let mut got = Vec::new();
    let err = loop {
        match dec.finish(&mut one) {
            Ok((p, _)) => {
                assert_eq!(p.written, 1);
                got.push(one[0]);
            }
            Err(e) => break e,
        }
    };
    assert_eq!((err, &got[..]), (Error::InvalidDistance, &b"bc"[..]));

    for split in 1..stream.len() {
        let mut dec = Decoder::new();
        let mut got = Vec::new();
        let (p, _) = dec.decode(&stream[..split], &mut one).unwrap();
        got.extend_from_slice(&one[..p.written]);
        let mut rest = &stream[p.consumed..];
        let mut buf = [0u8; 8];
        let err = loop {
            match dec.decode(rest, &mut buf) {
                Ok((p, _)) => {
                    assert!(p.consumed + p.written > 0, "stalled at split {split}");
                    got.extend_from_slice(&buf[..p.written]);
                    rest = &rest[p.consumed..];
                }
                Err(e) => break e,
            }
        };
        assert_eq!(err, Error::InvalidDistance, "split {split}");
        assert_eq!(got, b"abc", "split {split}");
    }
}
