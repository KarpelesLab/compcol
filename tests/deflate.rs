//! Streaming round-trip tests for the deflate algorithm.
//!
//! Canonical v0.3 port: every call returns `(Progress, Status)` and the
//! loop dispatches on `Status` rather than inferring from byte counts.

#![cfg(feature = "deflate")]

use compcol::deflate::{Decoder, Deflate, Encoder, EncoderConfig};
use compcol::{Algorithm, Decoder as _, Encoder as _, Error, Status};

/// Parse a hex string into a byte vector — used by the decoder fixtures
/// produced from python3 zlib.
fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// Drive an encoder to completion, feeding `input` in `in_chunk`-sized
/// slices and draining via an `out_chunk`-sized buffer. Returns the
/// fully-encoded byte stream.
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
                    panic!("encoder finish stalled");
                }
            }
        }
    }

    encoded
}

/// Drive a decoder to completion. After feeding each input chunk we drain
/// the decoder; once all chunks are fed we also keep calling `decode` with
/// an empty input slice to flush any output the decoder can still produce
/// from bits already buffered internally, before calling `finish`.
fn decode_chunked(encoded: &[u8], in_chunk: usize, out_chunk: usize) -> Result<Vec<u8>, Error> {
    decode_with_decoder(Decoder::new(), encoded, in_chunk, out_chunk)
}

fn decode_with_decoder(
    mut dec: Decoder,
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

    // The decoder can hold up to 7+ compressed bytes internally in its bit
    // reader. Drain any output those buffered bits can still produce by
    // calling decode with an empty slice until it stops making progress.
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
                    panic!("decoder finish stalled");
                }
            }
        }
    }

    Ok(decoded)
}

fn round_trip(input: &[u8]) {
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, input, 4096, 4096);
    let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
    assert_eq!(
        decoded,
        input,
        "round-trip mismatch (input len {})",
        input.len()
    );
}

// ─── algorithm metadata ─────────────────────────────────────────────────

#[test]
fn name_is_deflate() {
    assert_eq!(<Deflate as Algorithm>::NAME, "deflate");
}

#[test]
fn default_config_is_level_6() {
    assert_eq!(EncoderConfig::default().level, 6);
}

// ─── decoder fixtures (reference outputs from python3 zlib) ─────────────

#[test]
fn decode_handcrafted_stored_block() {
    // Hand-constructed stored deflate block carrying "hello":
    //   header byte:  BFINAL=1 | BTYPE=00 | 5 bits of byte-alignment padding = 0x01
    //   LEN  = 5 (little-endian)              -> 0x05 0x00
    //   NLEN = ~5 = 0xFFFA (little-endian)    -> 0xFA 0xFF
    //   data = "hello"                        -> 68 65 6C 6C 6F
    let stream = [0x01, 0x05, 0x00, 0xFA, 0xFF, b'h', b'e', b'l', b'l', b'o'];
    let decoded = decode_chunked(&stream, 1024, 1024).unwrap();
    assert_eq!(decoded, b"hello");
}

#[test]
fn decode_two_stored_blocks() {
    // Block 1 (not final): BFINAL=0, BTYPE=00. Header byte 0x00.
    //   LEN=3, NLEN=~3   -> 03 00 FC FF, data "abc"
    // Block 2 (final):    Header byte 0x01.
    //   LEN=2, NLEN=~2   -> 02 00 FD FF, data "de"
    let stream = [
        0x00, 0x03, 0x00, 0xFC, 0xFF, b'a', b'b', b'c', //
        0x01, 0x02, 0x00, 0xFD, 0xFF, b'd', b'e',
    ];
    let decoded = decode_chunked(&stream, 1024, 1024).unwrap();
    assert_eq!(decoded, b"abcde");
}

#[test]
fn decode_stored_block_streaming_one_byte_at_a_time() {
    let stream = [0x01, 0x05, 0x00, 0xFA, 0xFF, b'h', b'e', b'l', b'l', b'o'];
    let decoded = decode_chunked(&stream, 1, 1).unwrap();
    assert_eq!(decoded, b"hello");
}

#[test]
fn decode_fixed_huffman_hello() {
    // "hello" at zlib level 6 picks a fixed-Huffman block.
    let stream = hex("cb48cdc9c90700");
    let decoded = decode_chunked(&stream, 1024, 1024).unwrap();
    assert_eq!(decoded, b"hello");
}

#[test]
fn decode_fixed_huffman_long_run() {
    // 300 zero bytes — exercises the run-overlap copy (distance=1, length>1).
    let stream = hex("63601805c40200");
    let decoded = decode_chunked(&stream, 1024, 1024).unwrap();
    assert_eq!(decoded.len(), 300);
    assert!(decoded.iter().all(|&b| b == 0));
}

#[test]
fn decode_fixed_huffman_two_runs() {
    // 256x 'A' followed by 256x 'B' — exercises long matches across distance.
    let stream = hex("73741cd9c069840300");
    let decoded = decode_chunked(&stream, 1024, 1024).unwrap();
    let mut expected = vec![b'A'; 256];
    expected.extend(vec![b'B'; 256]);
    assert_eq!(decoded, expected);
}

#[test]
fn decode_lorem_fixed_huffman() {
    // 896-byte Lorem ipsum compressed at level 6 — fixed Huffman block.
    let stream =
        hex("f3c92f4acd55c82c282ecd5548c9cfc92f5228ce2c5148cc4d2dd151f019951b951b95a3a91c00");
    let decoded = decode_chunked(&stream, 1024, 1024).unwrap();
    let expected = b"Lorem ipsum dolor sit amet, ".repeat(32);
    assert_eq!(decoded, expected);
}

#[test]
fn decode_dynamic_huffman_quick_brown_fox() {
    // 4500-byte "The quick brown fox..." compressed at level 6 — dynamic Huffman.
    let stream = hex(
        "edca470180301045412b5f016a628092d0d910084d3d88e0f8ce33aef35a735f8faa929d8b825d1af21c37d9e193f68fa7f2b9d5585bc891c96432994c2693c96432994c2693ffc82f",
    );
    let decoded = decode_chunked(&stream, 1024, 1024).unwrap();
    let expected = b"The quick brown fox jumps over the lazy dog. ".repeat(100);
    assert_eq!(decoded, expected);
}

#[test]
fn decode_dynamic_huffman_streaming_one_byte() {
    // Same dynamic-Huffman fixture, fed 1 byte at a time, drained 1 byte at a time.
    let stream = hex(
        "edca470180301045412b5f016a628092d0d910084d3d88e0f8ce33aef35a735f8faa929d8b825d1af21c37d9e193f68fa7f2b9d5585bc891c96432994c2693c96432994c2693ffc82f",
    );
    let decoded = decode_chunked(&stream, 1, 1).unwrap();
    let expected = b"The quick brown fox jumps over the lazy dog. ".repeat(100);
    assert_eq!(decoded, expected);
}

// ─── encoder round-trip tests at the default level ──────────────────────

#[test]
fn round_trip_empty() {
    round_trip(b"");
}

#[test]
fn round_trip_single_byte() {
    round_trip(b"x");
}

#[test]
fn round_trip_hello_world() {
    round_trip(b"hello world");
}

#[test]
fn round_trip_repeated_string() {
    // Should compress well with LZ77 references.
    round_trip(b"abcabcabcabcabcabcabcabcabc");
}

#[test]
fn round_trip_long_zeros() {
    let input = vec![0u8; 4096];
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, &input, 4096, 4096);
    assert!(
        encoded.len() < input.len() / 10,
        "zeros didn't compress: {} -> {}",
        input.len(),
        encoded.len()
    );
    let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
    assert_eq!(decoded, input);
}

#[test]
fn round_trip_lorem_ipsum() {
    let input = b"Lorem ipsum dolor sit amet, consectetur adipiscing elit. ".repeat(20);
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, &input, 4096, 4096);
    assert!(
        encoded.len() < input.len() / 2,
        "text didn't compress: {} -> {}",
        input.len(),
        encoded.len()
    );
    let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
    assert_eq!(decoded, input);
}

#[test]
fn round_trip_streaming_one_byte() {
    let input = b"Hello, world! ".repeat(50);
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, &input, 1, 1);
    let decoded = decode_chunked(&encoded, 1, 1).unwrap();
    assert_eq!(decoded, input);
}

#[test]
fn round_trip_cross_block_matches() {
    // Construct an input where the second 16 KiB block contains a long
    // verbatim copy of the first 16 KiB block. With cross-block matching
    // this should compress to a tiny output (mostly back-references into
    // the previous block).
    let unique = b"The quick brown fox jumps over the lazy dog. ".repeat(370); // ~16.6 KiB
    let mut input = Vec::new();
    input.extend_from_slice(&unique);
    input.extend_from_slice(&unique); // exact repeat → should be one big match
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, &input, 4096, 4096);
    assert!(
        encoded.len() < 2048,
        "cross-block matching not effective: {} -> {}",
        input.len(),
        encoded.len()
    );
    let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
    assert_eq!(decoded, input);
}

/// Build a ≥64 KiB corpus that genuinely separates compression levels.
///
/// The corpus is constructed so that:
///   1. The match finder fires often (lots of recurring 3-grams), keeping
///      the encoder's lazy-matching and chain-walking paths exercised.
///   2. Long-but-distant matches exist that level 1's tiny chain budget
///      (`max_chain=4`) walks past — only level 9's larger budget will
///      find them. This is what makes level 9 measurably smaller than
///      level 1 on the same input.
///
/// We pick a short alphabet so 3-byte hashes collide often (driving up
/// chain length) and we mix in long repeated phrases at scattered offsets
/// so high-budget walks have something to find that low-budget walks miss.
fn mixed_corpus() -> Vec<u8> {
    let mut state: u32 = 0xC0FFEE_u32;
    let mut out = Vec::with_capacity(80 * 1024);
    // Short alphabet → 3-gram hash buckets fill up fast.
    let alphabet = b"abcdef";
    // Long phrases placed periodically so back-references must walk
    // through many chained 3-grams before reaching them.
    let phrases: &[&[u8]] = &[
        b"the_quick_brown_fox_jumps_over_the_lazy_dog_xxxxxxxxxxxxxxxxxxxxxxxx",
        b"lorem_ipsum_dolor_sit_amet_consectetur_adipiscing_elit_yyyyyyyyyyyyyy",
        b"compcol_streaming_codec_test_corpus_for_level_differentiation_zzzzz",
    ];
    let mut phrase_idx = 0usize;
    while out.len() < 64 * 1024 {
        // ~64 bytes drawn from the short alphabet — lots of recurring 3-grams.
        for _ in 0..64 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.push(alphabet[(state as usize) % alphabet.len()]);
        }
        // A long phrase — when it recurs, only a deep chain walk finds it
        // because the short-alphabet noise floods the hash buckets.
        out.extend_from_slice(phrases[phrase_idx % phrases.len()]);
        phrase_idx += 1;
    }
    out
}

#[test]
fn round_trip_mixed_corpus_default_level() {
    let input = mixed_corpus();
    assert!(input.len() >= 64 * 1024);
    round_trip(&input);
}

// ─── level-specific tests ───────────────────────────────────────────────

fn encode_at_level(input: &[u8], level: u8) -> Vec<u8> {
    let mut enc = Encoder::with_config(EncoderConfig::default().with_level(level));
    encode_chunked(&mut enc, input, 4096, 4096)
}

#[test]
fn round_trip_level_1() {
    // Empty, tiny, and a compressible block — all must roundtrip at the
    // fastest level.
    for input in [
        &b""[..],
        b"hello world",
        &b"abcabcabcabcabc".repeat(100)[..],
    ] {
        let mut enc = Encoder::with_config(EncoderConfig::default().with_level(1));
        let encoded = encode_chunked(&mut enc, input, 4096, 4096);
        let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
        assert_eq!(decoded, input);
    }
}

#[test]
fn round_trip_level_9() {
    for input in [
        &b""[..],
        b"hello world",
        &b"abcabcabcabcabc".repeat(100)[..],
    ] {
        let mut enc = Encoder::with_config(EncoderConfig::default().with_level(9));
        let encoded = encode_chunked(&mut enc, input, 4096, 4096);
        let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
        assert_eq!(decoded, input);
    }
}

#[test]
fn level_9_no_worse_than_level_1_on_compressible_corpus() {
    // The whole point of having levels: max-effort must produce output
    // at least as small as min-effort on a realistic corpus.
    let input = mixed_corpus();
    let lo = encode_at_level(&input, 1);
    let hi = encode_at_level(&input, 9);
    assert!(
        hi.len() <= lo.len(),
        "level 9 ({} bytes) was bigger than level 1 ({} bytes)",
        hi.len(),
        lo.len(),
    );
    // Sanity: both must roundtrip.
    assert_eq!(decode_chunked(&lo, 4096, 4096).unwrap(), input);
    assert_eq!(decode_chunked(&hi, 4096, 4096).unwrap(), input);
}

#[test]
fn out_of_range_level_is_clamped() {
    // Level 0 (stored) and level 250 (clamped to 9) should both produce
    // valid streams — we don't expose a fallible constructor.
    let input = b"the rain in spain falls mainly on the plain";
    let mut enc_lo = Encoder::with_config(EncoderConfig::default().with_level(0));
    let enc_lo_out = encode_chunked(&mut enc_lo, input, 4096, 4096);
    assert_eq!(decode_chunked(&enc_lo_out, 4096, 4096).unwrap(), input);
    let mut enc_hi = Encoder::with_config(EncoderConfig::default().with_level(250));
    let enc_hi_out = encode_chunked(&mut enc_hi, input, 4096, 4096);
    assert_eq!(decode_chunked(&enc_hi_out, 4096, 4096).unwrap(), input);
}

// Levels are a knob of the standard encoder; the `embed` one ignores them.
#[cfg(not(feature = "embed"))]
#[test]
fn level_1_does_less_work_than_level_9() {
    // We don't directly time the encoders (flaky in CI). The level-1 vs
    // level-9 separation is twofold:
    //   - level 1 walks at most 4 hash-chain links per probe; level 9
    //     walks up to 4096. On a hash-collision-heavy corpus, the level-1
    //     encoder misses long matches the level-9 encoder finds.
    //   - level 1 disables lazy matching entirely (greedy parsing); level
    //     9 enables it.
    // The user-visible signal is encoded size: on `mixed_corpus`, which is
    // designed to defeat low chain budgets, level 1 must be strictly
    // larger than level 9.
    let input = mixed_corpus();
    let lo = encode_at_level(&input, 1);
    let hi = encode_at_level(&input, 9);
    assert!(
        lo.len() > hi.len(),
        "level 1 did not produce a measurably larger output: lo={} hi={}",
        lo.len(),
        hi.len(),
    );
    // And both roundtrip.
    assert_eq!(decode_chunked(&lo, 4096, 4096).unwrap(), input);
    assert_eq!(decode_chunked(&hi, 4096, 4096).unwrap(), input);
}

// ─── reset / reuse ──────────────────────────────────────────────────────

#[test]
fn reset_preserves_level_and_allows_reuse() {
    let input_a = b"alpha alpha alpha alpha alpha".as_slice();
    let input_b = b"bravo bravo bravo bravo bravo".as_slice();

    let mut enc = Encoder::with_config(EncoderConfig::default().with_level(9));
    let encoded_a = encode_chunked(&mut enc, input_a, 4096, 4096);
    enc.reset();
    let encoded_b = encode_chunked(&mut enc, input_b, 4096, 4096);

    assert_eq!(decode_chunked(&encoded_a, 4096, 4096).unwrap(), input_a);
    assert_eq!(decode_chunked(&encoded_b, 4096, 4096).unwrap(), input_b);

    // After reset, an encoder configured at level 9 should still be at
    // level 9. Compare with a fresh level-9 encoder on the same input.
    let mut fresh = Encoder::with_config(EncoderConfig::default().with_level(9));
    let fresh_b = encode_chunked(&mut fresh, input_b, 4096, 4096);
    assert_eq!(encoded_b, fresh_b, "reset must preserve compression level");
}

#[test]
fn decoder_reset_allows_reuse() {
    let mut enc = Encoder::new();
    let encoded_a = encode_chunked(&mut enc, b"hello", 4096, 4096);
    enc.reset();
    let encoded_b = encode_chunked(&mut enc, b"world", 4096, 4096);

    let mut dec = Decoder::new();
    assert_eq!(decode_chunked_with(&mut dec, &encoded_a).unwrap(), b"hello");
    dec.reset();
    assert_eq!(decode_chunked_with(&mut dec, &encoded_b).unwrap(), b"world");
}

/// Variant of `decode_chunked` that drives the given decoder once with the
/// full input — used by `decoder_reset_allows_reuse` to keep the same
/// decoder across two streams.
fn decode_chunked_with(dec: &mut Decoder, encoded: &[u8]) -> Result<Vec<u8>, Error> {
    let mut decoded = Vec::new();
    let mut buf = vec![0u8; 4096];
    let mut consumed = 0;
    while consumed < encoded.len() {
        let (p, status) = dec.decode(&encoded[consumed..], &mut buf)?;
        decoded.extend_from_slice(&buf[..p.written]);
        consumed += p.consumed;
        match status {
            Status::StreamEnd => break,
            Status::InputEmpty => break,
            Status::OutputFull => continue,
        }
    }
    // Drain output the decoder can still produce from internally-buffered bits.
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
        if matches!(status, Status::StreamEnd) {
            break;
        }
        if p.written == 0 {
            panic!("decoder finish stalled");
        }
    }
    Ok(decoded)
}

// ─── algorithm-trait entry points ───────────────────────────────────────

#[test]
fn algorithm_encoder_decoder_round_trip() {
    let mut enc = <Deflate as Algorithm>::encoder();
    let mut dec = <Deflate as Algorithm>::decoder();
    let input = b"compcol Algorithm trait roundtrip!";

    // Encode.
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
    }

    // Decode.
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

#[test]
fn algorithm_encoder_with_uses_config() {
    let input = b"abcabcabcabcabcabc".repeat(100);
    let mut enc_lo = <Deflate as Algorithm>::encoder_with(EncoderConfig::default().with_level(1));
    let mut enc_hi = <Deflate as Algorithm>::encoder_with(EncoderConfig::default().with_level(9));
    let lo = encode_chunked(&mut enc_lo, &input, 4096, 4096);
    let hi = encode_chunked(&mut enc_hi, &input, 4096, 4096);
    assert!(
        hi.len() <= lo.len(),
        "encoder_with(level=9) was bigger than encoder_with(level=1)"
    );
    assert_eq!(decode_chunked(&lo, 4096, 4096).unwrap(), input);
    assert_eq!(decode_chunked(&hi, 4096, 4096).unwrap(), input);
}

// ─── factory lookup ─────────────────────────────────────────────────────

#[cfg(feature = "factory")]
mod factory {
    use compcol::Status;
    use compcol::factory;

    #[test]
    fn lookup_known() {
        assert!(factory::encoder_by_name("deflate").is_some());
        assert!(factory::decoder_by_name("deflate").is_some());
    }

    #[test]
    fn names_contains_deflate() {
        assert!(factory::names().contains(&"deflate"));
    }

    #[test]
    fn boxed_round_trip() {
        let mut enc = factory::encoder_by_name("deflate").unwrap();
        let mut dec = factory::decoder_by_name("deflate").unwrap();
        let input = b"hello hello hello world world world!";

        // Encode the whole input.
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
        }

        // Decode and compare.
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

// ─── Preset dictionary + cross-block window (#22) ─────────────────────────

#[cfg(not(feature = "embed"))]
use compcol::deflate::DecoderConfig;

/// Drain a decoder over a single input slice. The decoder must reach
/// StreamEnd within this slice (these tests give it a complete stream).
#[cfg(not(feature = "embed"))]
fn drain_full(mut dec: Decoder, encoded: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    let mut buf = vec![0u8; 4096];
    let mut consumed = 0;
    loop {
        let (p, status) = dec.decode(&encoded[consumed..], &mut buf)?;
        out.extend_from_slice(&buf[..p.written]);
        consumed += p.consumed;
        if matches!(status, Status::StreamEnd) {
            return Ok(out);
        }
        if matches!(status, Status::InputEmpty) {
            break;
        }
    }
    loop {
        let (p, status) = dec.finish(&mut buf)?;
        out.extend_from_slice(&buf[..p.written]);
        if matches!(status, Status::StreamEnd) {
            break;
        }
    }
    Ok(out)
}

/// Real cross-block back-reference fixture: a 16-byte raw deflate stream
/// produced by `python3 -c "zlib.compressobj(wbits=-15, zdict=DICT)..."`
/// whose payload is "the quick brown fox is quicker than the lazy dog!"
/// using DICT = "the quick brown fox jumps over the lazy dog. ".
///
/// The compressed stream contains back-references at distances larger
/// than the bytes it has itself emitted so far — they reach into the
/// preset dictionary. Without the dictionary the decoder MUST error
/// with `Corrupt` (libmspack does, Python's zlib does, and ours has to
/// as well or we'd silently corrupt MSZIP output). With the dictionary
/// supplied via [`DecoderConfig`] the stream decodes cleanly.
// Preset dictionaries need the heap-backed decoder; the `embed` build has none.
#[cfg(not(feature = "embed"))]
#[test]
fn deflate_decoder_preset_dictionary_decodes_cross_block_backref() {
    let dictionary: Vec<u8> = b"the quick brown fox jumps over the lazy dog. ".to_vec();
    let expected: &[u8] = b"the quick brown fox is quicker than the lazy dog!";
    let encoded = hex("2bc1a238b3182204569c9887a2431100");

    // Without dictionary: decoding must error (distance too far back).
    let no_dict = Decoder::new();
    let err = drain_full(no_dict, &encoded).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Corrupt | Error::UnexpectedEnd | Error::InvalidDistance
        ),
        "expected Corrupt/UnexpectedEnd/InvalidDistance without dictionary, got {err:?}"
    );

    // With dictionary: decoding succeeds and yields the original payload.
    let with_dict =
        Decoder::with_config(DecoderConfig::default().with_dictionary(dictionary.clone()));
    let out = drain_full(with_dict, &encoded).unwrap();
    assert_eq!(out, expected);

    // Same fixture via Algorithm::decoder_with — confirms the wiring up
    // through the public type-associated config type is sound.
    let from_algo: Decoder =
        Deflate::decoder_with(DecoderConfig::default().with_dictionary(dictionary));
    let out = drain_full(from_algo, &encoded).unwrap();
    assert_eq!(out, expected);
}

/// `reset` keeps the configuration, preset dictionary included: a decoder
/// built with one decodes the dictionary-referencing fixture again after a
/// reset. (It used to come back with an empty window and fail with
/// `InvalidDistance`.)
#[cfg(not(feature = "embed"))]
#[test]
fn deflate_decoder_reset_keeps_preset_dictionary() {
    let dictionary: Vec<u8> = b"the quick brown fox jumps over the lazy dog. ".to_vec();
    let expected: &[u8] = b"the quick brown fox is quicker than the lazy dog!";
    let encoded = hex("2bc1a238b3182204569c9887a2431100");

    let mut dec = Decoder::with_config(DecoderConfig::default().with_dictionary(dictionary));
    for round in 0..3 {
        let mut buf = [0u8; 256];
        let (p, status) = dec.decode(&encoded, &mut buf).unwrap();
        assert_eq!(status, Status::StreamEnd, "round {round}");
        assert_eq!(&buf[..p.written], expected, "round {round}");
        dec.reset();
    }
}

/// `reset_keep_window` re-arms the decoder for a fresh deflate stream
/// while keeping the sliding window contents. Concretely: decode any
/// stream that fills the window, then `reset_keep_window`, then decode
/// the cross-block-backref fixture above. The second decode succeeds
/// because the dictionary text happens to be in the window already.
///
/// To make the test deterministic we explicitly preload the window via
/// `with_config(dictionary=DICT)` for the first round (decoding an empty
/// stream is the cheapest way to get the window primed without exercising
/// the encoder), then `reset_keep_window`, then decode the fixture.
// Preset dictionaries need the heap-backed decoder; the `embed` build has none.
#[cfg(not(feature = "embed"))]
#[test]
fn deflate_decoder_reset_keep_window_preserves_history_for_mszip() {
    let dictionary: Vec<u8> = b"the quick brown fox jumps over the lazy dog. ".to_vec();
    let expected: &[u8] = b"the quick brown fox is quicker than the lazy dog!";
    let encoded = hex("2bc1a238b3182204569c9887a2431100");

    // Round 1: build a decoder primed with the dictionary, and "decode"
    // a single-block empty deflate stream (BFINAL=1 BTYPE=01 EOB).
    // That advances the decoder to Done while leaving the window full
    // of the dictionary text.
    let mut dec =
        Decoder::with_config(DecoderConfig::default().with_dictionary(dictionary.clone()));
    // Empty fixed-Huffman block: BFINAL=1, BTYPE=01, then EOB (code 256
    // = 7-bit 0b0000000). Packed LSB-first: 0b00000011 = 0x03, 0x00.
    let empty_block = [0x03u8, 0x00];
    let mut buf = vec![0u8; 64];
    let (_, status) = dec.decode(&empty_block, &mut buf).unwrap();
    assert!(matches!(status, Status::StreamEnd | Status::InputEmpty));
    let (_, _) = dec.finish(&mut buf).unwrap();

    // Round 2: reset bit reader + state, KEEP the dictionary in the
    // window, and decode the cross-block fixture.
    dec.reset_keep_window();
    let out = drain_full(dec, &encoded).unwrap();
    assert_eq!(out, expected);
}

/// A preset dictionary longer than 32 KiB is silently truncated to its
/// last 32 KiB. The truncated bytes weren't reachable by any deflate
/// back-reference anyway (distances cap at 32768), but the API contract
/// is to accept the slice and not error.
// Preset dictionaries need the heap-backed decoder; the `embed` build has none.
#[cfg(not(feature = "embed"))]
#[test]
fn deflate_decoder_preset_dictionary_long_is_truncated() {
    let huge = vec![0xAAu8; 48 * 1024]; // 48 KiB of one byte
    let dec = Decoder::with_config(DecoderConfig::default().with_dictionary(huge.clone()));
    // Decode an empty block — just smoke-test that construction worked.
    let empty_block = [0x03u8, 0x00];
    let mut buf = vec![0u8; 64];
    let mut dec = dec;
    let (_, status) = dec.decode(&empty_block, &mut buf).unwrap();
    assert!(matches!(status, Status::StreamEnd | Status::InputEmpty));
}

// ─── max_distance cap (small-window decoder interop, e.g. qemu/qcow2) ─────

/// A decoder running a 4 KiB sliding window (zlib `inflateInit2(-12)`, as
/// qemu/qcow2 uses for compressed clusters) rejects any back-reference
/// farther than 4096 bytes. `EncoderConfig::max_distance` caps the LZ77
/// distance so the output stays within such a window. Dependency-free checks:
///   1. capping still round-trips correctly through our decoder, and
///   2. the cap actually suppresses the far match — a repeat placed > 4 KiB
///      back is codable as a match with the full 32 KiB window but not with
///      the 4 KiB cap, so the capped stream is strictly larger.
// `max_distance` is a knob of the standard encoder; the `embed` one has a fixed reach.
#[cfg(not(feature = "embed"))]
#[test]
fn max_distance_cap_suppresses_far_matches_and_round_trips() {
    // 64-byte distinctive marker, then ~8 KiB of incompressible filler, then
    // the marker again — the second copy is ~8 KiB behind the first.
    let marker: Vec<u8> = (0..64u16)
        .map(|i| (i.wrapping_mul(37) ^ 0xA5) as u8)
        .collect();
    let mut input = Vec::new();
    input.extend_from_slice(&marker);
    let mut s = 0x1234_5678u32;
    for _ in 0..8192 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        input.push((s >> 24) as u8);
    }
    input.extend_from_slice(&marker);

    // Full 32 KiB window (default): can reference the marker ~8 KiB back.
    let mut enc_full = Encoder::with_config(EncoderConfig::default().with_level(9));
    let full = encode_chunked(&mut enc_full, &input, input.len(), 4096);

    // 4 KiB cap: the far marker match is out of range.
    let mut enc_cap = Encoder::with_config(
        EncoderConfig::default()
            .with_level(9)
            .with_max_distance(4096),
    );
    let capped = encode_chunked(&mut enc_cap, &input, input.len(), 4096);

    // Both must decode back to the original.
    assert_eq!(decode_chunked(&full, full.len(), 4096).unwrap(), input);
    assert_eq!(decode_chunked(&capped, capped.len(), 4096).unwrap(), input);

    // The cap suppressed the far match, so the capped stream can't be smaller.
    assert!(
        capped.len() > full.len(),
        "max_distance cap should suppress the far match (capped={}, full={})",
        capped.len(),
        full.len()
    );
}

/// End-to-end pairing of the encoder distance cap with the decoder window
/// cap, reproducing the qemu/qcow2 scenario: a stream encoded with
/// `max_distance: 4096` decodes under a 4 KiB-window decoder, while the
/// full-window encoding of the same far-repeat data is *rejected* by that
/// decoder with `InvalidDistance` — exactly what zlib's `inflateInit2(-12)`
/// does (Z_DATA_ERROR). A full-window decoder still reads the latter fine.
// The capped stream comes from the standard encoder's `max_distance`.
#[cfg(not(feature = "embed"))]
#[test]
fn small_window_decoder_accepts_capped_and_rejects_far_refs() {
    let marker: Vec<u8> = (0..64u16)
        .map(|i| (i.wrapping_mul(37) ^ 0xA5) as u8)
        .collect();
    let mut input = Vec::new();
    input.extend_from_slice(&marker);
    let mut s = 0x1234_5678u32;
    for _ in 0..8192 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        input.push((s >> 24) as u8);
    }
    input.extend_from_slice(&marker);

    let win = || Deflate::decoder_with(DecoderConfig::default().with_window_size(4096));

    // Capped encoder → a 4 KiB-window decoder reads it correctly.
    let mut enc_cap = Encoder::with_config(
        EncoderConfig::default()
            .with_level(9)
            .with_max_distance(4096),
    );
    let capped = encode_chunked(&mut enc_cap, &input, input.len(), 4096);
    assert_eq!(
        decode_with_decoder(win(), &capped, capped.len(), 4096).unwrap(),
        input
    );

    // Full-window encoder uses the far (~8 KiB) match → the 4 KiB-window
    // decoder rejects it, just like qemu would.
    let mut enc_full = Encoder::with_config(EncoderConfig::default().with_level(9));
    let full = encode_chunked(&mut enc_full, &input, input.len(), 4096);
    let res = decode_with_decoder(win(), &full, full.len(), 4096);
    assert!(
        matches!(res, Err(Error::InvalidDistance)),
        "4 KiB-window decoder must reject a >4 KiB back-reference, got {res:?}"
    );

    // The full 32 KiB-window decoder still reads the full-window stream fine.
    assert_eq!(decode_chunked(&full, full.len(), 4096).unwrap(), input);
}

// ─── regression: no-progress stall on trailing bytes (DoS) ──────────────

/// Crafted stream reported against 0.6.8: a valid 24-byte DEFLATE stream
/// followed by ~120 bytes of trailing garbage. The decoder reached its
/// internal `Done` state but `raw_decode` hardcoded `done: false`, so the
/// bridge saw "input left, output not full" and reported
/// `Status::OutputFull` with nothing consumed and nothing written. Any
/// caller looping until `StreamEnd` — including `vec::decompress_to_vec` —
/// then spun on unchanged state: CPU-bound, flat RSS, no output, so no
/// memory or output-size cap could stop it.
///
/// The payload is the reporter's, offset 7 (their harness prefixes 5 bytes
/// and the stream is wrapped in zlib; byte 7 is where raw DEFLATE starts).
static TRAILING_GARBAGE: &[u8] = include_bytes!("fixtures/deflate/trailing_garbage_stall.bin");

/// The decoded payload both the raw-DEFLATE and zlib framings produce.
const TRAILING_GARBAGE_PLAIN: &[u8] = b"NNNNNNNNNNNNNNJNNNNNNNNH";

#[test]
fn trailing_bytes_after_final_block_report_stream_end() {
    let stream = &TRAILING_GARBAGE[7..];
    let mut dec = <Deflate>::decoder();
    let mut out = vec![0u8; 4096];
    let (p, status) = dec.decode(stream, &mut out).unwrap();
    assert_eq!(&out[..p.written], TRAILING_GARBAGE_PLAIN);
    assert_eq!(
        status,
        Status::StreamEnd,
        "a completed BFINAL block must report StreamEnd even with trailing \
         bytes left in the input; reporting OutputFull with no progress \
         spins the caller forever"
    );
    // The stall is the real hazard: whatever the status, a second call must
    // never report "call me again" while making no progress.
    let (p2, status2) = dec.decode(&stream[p.consumed..], &mut out).unwrap();
    assert!(
        !(p2.consumed == 0 && p2.written == 0 && status2 == Status::OutputFull),
        "decoder asked to be called again without making progress"
    );
}

/// `discard_output` past the end of the stream stops there and reports
/// `StreamEnd`, as `decode` does, with or without bytes after the stream.
/// (The default skip, which drives `decode`, used to drop the end-of-stream
/// signal and report `InputEmpty` / `OutputFull` instead.)
#[test]
fn discard_output_reports_stream_end() {
    let stream = &TRAILING_GARBAGE[7..];
    let mut dec = <Deflate>::decoder();
    let (p, _) = dec.decode(stream, &mut [0u8; 4096]).unwrap();
    let end = p.consumed;
    for input in [&stream[..end], stream] {
        let mut dec = <Deflate>::decoder();
        let (p, status) = dec.discard_output(input, 1 << 20).unwrap();
        assert_eq!(p.written, TRAILING_GARBAGE_PLAIN.len());
        assert_eq!(status, Status::StreamEnd);
    }
}

#[cfg(feature = "alloc")]
#[test]
fn trailing_bytes_do_not_stall_decompress_to_vec() {
    // Before the fix this call never returned.
    let got = compcol::vec::decompress_to_vec::<Deflate>(&TRAILING_GARBAGE[7..]).unwrap();
    assert_eq!(got, TRAILING_GARBAGE_PLAIN);
}

/// All the input handed to `decode` with a tiny output buffer, stopping as
/// soon as it is consumed: `finish` then hands out what the decoder still
/// holds, a buffer at a time, and ends the stream. (It used to fail with
/// `UnexpectedEnd` while output was still pending.)
#[test]
fn finish_drains_pending_output_into_a_small_buffer() {
    // Output is still pending once all input is consumed only when the
    // stream's last bits share a byte with the final match, so try a few
    // lengths.
    let mut held = 0;
    for reps in 190..230 {
        let plain = b"hello hello hello world ".repeat(reps);
        let mut enc = <Deflate>::encoder();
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

        let mut dec = <Deflate>::decoder();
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
        if out.len() < plain.len() {
            held += 1;
        }
        while !ended {
            let (p, status) = dec.finish(&mut small).unwrap();
            out.extend_from_slice(&small[..p.written]);
            ended = status == Status::StreamEnd;
            assert!(ended || p.written > 0, "finish stalled");
        }
        assert_eq!(out, plain);
    }
    // (The `embed` decoder takes its input a step at a time, so it never
    // gets ahead of its output like this.)
    #[cfg(not(feature = "embed"))]
    assert!(held > 0, "the decoder should sometimes still hold output");
    let _ = held;
}

/// `finish` with no room while a match or a literal is waiting for output
/// is not an error: the stream is whole, the decoder just cannot hand its
/// data out. It reports `OutputFull` and goes on when given room. (It used
/// to fail with `UnexpectedEnd` and poison the decoder.)
// (The `embed` decoder cannot tell output it owes from a truncated stream
// when it is given no room at all, and reports the latter.)
#[cfg(not(feature = "embed"))]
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

// ─── output buffer sizes ─────────────────────────────────────────────────
//
// The decoder decodes a call with a small output buffer inside its own
// history buffer and copies the result out, and a call with a large one
// straight into the caller's buffer; these mix the two, with matches that
// reach across calls, windows and the preset dictionary.

/// Data whose matches reach far back: stretches copied from up to 32 KiB
/// earlier with a few bytes changed, short-period runs, and noise.
#[cfg(not(feature = "embed"))]
fn far_match_corpus(len: usize) -> Vec<u8> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out: Vec<u8> = Vec::with_capacity(len + 4096);
    while out.len() < len {
        let r = next();
        let n = 64 + (r % 3000) as usize;
        match r >> 60 {
            0..=5 if out.len() > 40_000 => {
                let back = 1 + (next() % 32_000) as usize;
                let start = out.len() - back;
                for i in 0..n {
                    let b = out[start + i];
                    out.push(if next() % 97 == 0 { b ^ 0x20 } else { b });
                }
            }
            6..=8 => {
                let period = 1 + (next() % 12) as usize;
                let seed = next().to_le_bytes();
                for i in 0..n {
                    out.push(seed[i % period % 8]);
                }
            }
            _ => {
                for _ in 0..n {
                    out.push(b'a' + (next() % 20) as u8);
                }
            }
        }
    }
    out.truncate(len);
    out
}

/// Decode `encoded` with output buffers cycling through `sizes`, feeding
/// the input `in_chunk` bytes at a time.
#[cfg(not(feature = "embed"))]
fn decode_sizes(mut dec: Decoder, encoded: &[u8], in_chunk: usize, sizes: &[usize]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = vec![0u8; sizes.iter().copied().max().unwrap()];
    let (mut ip, mut k, mut idle) = (0usize, 0usize, 0usize);
    loop {
        let n = sizes[k % sizes.len()];
        k += 1;
        let end = ip.saturating_add(in_chunk).min(encoded.len());
        let (p, status) = dec.decode(&encoded[ip..end], &mut buf[..n]).unwrap();
        assert!(p.written <= n);
        out.extend_from_slice(&buf[..p.written]);
        ip += p.consumed;
        if status == Status::StreamEnd {
            return out;
        }
        idle = if p.consumed == 0 && p.written == 0 {
            idle + 1
        } else {
            0
        };
        assert!(idle <= sizes.len() + 1, "decoder stalled");
    }
}

#[cfg(not(feature = "embed"))]
#[test]
fn any_output_buffer_size_decodes_the_same() {
    let input = far_match_corpus(400_000);
    for level in [1u8, 6, 9] {
        let encoded = encode_at_level(&input, level);
        for sizes in [
            &[1usize][..],
            &[256],
            &[1024],
            &[8192],
            &[65536],
            &[65537],
            &[1 << 20],
            &[100_000, 1000, 50_000, 7, 65536, 32768, 40000],
            &[33000, 65536, 3, 70000, 277, 276, 278, 300],
        ] {
            if sizes == [1] && level != 6 {
                continue;
            }
            for in_chunk in [usize::MAX, 1, 4096] {
                if in_chunk == 1 && sizes.len() == 1 && sizes[0] < 8192 {
                    continue;
                }
                let got = decode_sizes(Decoder::new(), &encoded, in_chunk, sizes);
                assert!(
                    got == input,
                    "level {level} sizes {sizes:?} in_chunk {in_chunk}"
                );
            }
        }
    }
}

#[cfg(not(feature = "embed"))]
#[test]
fn small_window_and_dictionary_with_any_output_buffer_size() {
    let input = far_match_corpus(200_000);
    let dict = far_match_corpus(50_000)[10_000..].to_vec();
    for window in [4096usize, 1000, 32768] {
        let cfg = EncoderConfig::default().with_max_distance(window);
        let mut enc = Encoder::with_config(cfg).with_dictionary(&dict);
        let encoded = encode_chunked(&mut enc, &input, 4096, 4096);
        for sizes in [
            &[1024usize][..],
            &[65536],
            &[1 << 20],
            &[70000, 5, 30000, 65536],
            &[8192, 3, 6000, 2000, 1000, 8193],
        ] {
            let dec = Decoder::with_config(
                DecoderConfig::default()
                    .with_window_size(window)
                    .with_dictionary(dict.clone()),
            );
            let got = decode_sizes(dec, &encoded, 3000, sizes);
            assert!(got == input, "window {window} sizes {sizes:?}");
        }
    }
}

/// A fixed-Huffman stream: the literals `abc`, then a match reaching 7
/// bytes back, before the start of the output.
#[cfg(not(feature = "embed"))]
fn abc_then_bad_distance() -> Vec<u8> {
    let mut out = Vec::new();
    let (mut acc, mut n) = (0u32, 0u32);
    // Huffman codes go most significant bit first.
    let mut code = |c: u32, bits: u32, out: &mut Vec<u8>| {
        acc |= (c.reverse_bits() >> (32 - bits)) << n;
        n += bits;
        while n >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            n -= 8;
        }
    };
    code(0b1, 1, &mut out); // BFINAL
    code(0b10, 2, &mut out); // fixed Huffman (BTYPE 01, LSB first)
    for b in b"abc" {
        code(0x30 + u32::from(*b), 8, &mut out);
    }
    code(0b000_0001, 7, &mut out); // length code 257: 3 bytes
    code(0b00101, 5, &mut out); // distance code 5: 7..=8
    code(0, 1, &mut out); // its extra bit: distance 7
    code(0, 7, &mut out); // end of block, and padding
    code(0, 8, &mut out);
    out
}

/// Output the decoder produced before hitting an error is handed out
/// before the error, whatever the size of the output buffers.
#[cfg(not(feature = "embed"))]
#[test]
fn small_buffers_get_the_output_before_an_error_then_the_error() {
    let stream = abc_then_bad_distance();
    for size in [1usize, 2, 3, 4, 1024] {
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
    }
}

/// The same through `finish`, and with the input split so that the error
/// comes right after output left over from an earlier call.
#[cfg(not(feature = "embed"))]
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

    // Split after four bytes, say, the first call decodes "abc" and hands
    // out "a"; the next one hands out "bc" and meets the bad distance.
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
