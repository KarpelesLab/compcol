//! Streaming round-trip tests for the Brotli (RFC 7932) codec.
//!
//! Canonical v0.3 port: every call returns `(Progress, Status)` and the
//! loop dispatches on `Status` rather than inferring from byte counts.

#![cfg(feature = "brotli")]

use compcol::brotli::{Brotli, Decoder, Encoder, EncoderConfig};
use compcol::{Algorithm, Decoder as _, Encoder as _, Error, Flush, Status};

/// Parse a hex string into a byte vector.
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
/// the decoder; once all chunks are fed we keep calling `decode` with
/// an empty input slice to flush any output the decoder can still
/// produce from bits already buffered internally before calling `finish`.
fn decode_chunked(encoded: &[u8], in_chunk: usize, out_chunk: usize) -> Result<Vec<u8>, Error> {
    let mut dec = Decoder::new();
    decode_chunked_with(&mut dec, encoded, in_chunk, out_chunk)
}

/// Variant that drives a caller-supplied decoder — used by reset tests.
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

    // Drain any output the decoder can still produce from internally-
    // buffered bits.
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
fn name_is_brotli() {
    assert_eq!(<Brotli as Algorithm>::NAME, "brotli");
}

#[test]
fn default_config_is_quality_6() {
    assert_eq!(EncoderConfig::default().quality, 6);
}

// ─── decoder fixtures (reference outputs from the brotli CLI) ───────────

#[test]
fn decode_handcrafted_hello_uncompressed() {
    // Hand-built brotli stream containing a single uncompressed meta-block
    // carrying "hello", followed by the empty-last terminator.
    //
    // Bits in emission order (LSB-first within each byte):
    //
    //   WBITS=16        : 0
    //   ISLAST=0        : 0
    //   MNIBBLES=4 nib  : 0 0
    //   MLEN-1 = 4      : 0 0 1 0   0 0 0 0   0 0 0 0   0 0 0 0   (16 bits)
    //   ISUNCOMPRESSED  : 1
    //   pad to byte     : 0 0 0      (3 zero bits)
    //   payload         : "hello"
    //   ISLAST=1        : 1
    //   ISLASTEMPTY=1   : 1
    //   pad to byte     : 0 0 0 0 0 0
    let stream = hex("40001068656c6c6f03");
    let decoded = decode_chunked(&stream, 1024, 1024).unwrap();
    assert_eq!(decoded, b"hello");
}

#[test]
fn decode_rejects_unsupported_large_window_flag() {
    // The "large window" flag uses WBITS preamble: first bit = 1, next
    // 3 bits = 0, next 3 bits = 1. Packed LSB-first as bits 1,0,0,0,1,0,0
    // -> 0b00010001 = 0x11. Decoder must reject as Unsupported.
    let stream = [0x11u8];
    let mut dec = Decoder::new();
    let mut buf = [0u8; 32];
    let err = dec.decode(&stream, &mut buf).unwrap_err();
    assert_eq!(err, Error::Unsupported);
}

#[test]
fn decode_rejects_truncated_stream() {
    // Valid prefix: just WBITS + ISLAST=0 + half of MLEN. finish() should
    // report UnexpectedEnd.
    let stream = [0x00];
    let mut dec = Decoder::new();
    let mut buf = [0u8; 32];
    let _ = dec.decode(&stream, &mut buf).unwrap();
    let err = dec.finish(&mut buf).unwrap_err();
    assert_eq!(err, Error::UnexpectedEnd);
}

/// Bench of hand-picked reference streams generated with the brotli
/// CLI at default settings. Verifies the decoder copes with the full
/// range of features exercised by realistic input — complex prefix
/// codes, dictionary references with transforms, ring-buffer reuse,
/// and back-references.
#[test]
fn decode_fixed_reference_streams() {
    let cases: &[(&str, &[u8])] = &[
        // Eight 'a's, compressed (uses NSYM=1 literal+IC+dist trees).
        ("1f0700f825c242840000", b"aaaaaaaa"),
        // 14 'a's, also NSYM=1.
        ("1f0d00f825c2e2850000", b"aaaaaaaaaaaaaa"),
        // 40 'a's — block of repeated literals via back-refs.
        (
            "1f2700f825c2a28c00c0",
            b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ),
        // Phrase whose words "the", "time", "has", "come" all live in
        // the static dictionary — exercises the dictionary path with
        // transforms applied.
        (
            "1f1000f8a541c2d0e69428c0d429203d343906",
            b"the time has come",
        ),
        // Short phrase mixing literal and dict references.
        ("1f0d00f825004a9042ea16999e2200", b"this is a test"),
        // 43 chars: complex prefix codes for literal/IC trees + dict.
        (
            "1f2a00889c09364ea87737bc2433a34b9033bc427b4b90b23998c881435ba0f7dea7150ee90b4789ea0c1be0563506",
            b"the quick brown fox jumps over the lazy dog",
        ),
    ];
    for (hex_s, expected) in cases {
        let stream = hex(hex_s);
        let got = decode_chunked(&stream, 1024, 1024).unwrap();
        assert_eq!(
            got,
            *expected,
            "mismatch for stream {hex_s}: got {:?}",
            String::from_utf8_lossy(&got)
        );
    }
}

// ─── encoder round-trip tests at the default quality ────────────────────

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
fn round_trip_alphabet() {
    let input: Vec<u8> = (0..=255u8).collect();
    round_trip(&input);
}

#[test]
fn round_trip_streaming_one_byte() {
    let input = b"Hello, world! ".repeat(50);
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, &input, 1, 1);
    let decoded = decode_chunked(&encoded, 1, 1).unwrap();
    assert_eq!(decoded, input);
}

/// Build a ≤64 KiB corpus that genuinely separates quality levels.
///
/// The corpus is constructed so that:
///   1. The match finder fires often (lots of recurring 4-grams), keeping
///      the encoder's chain-walking path exercised. (Brotli's hash uses
///      4-byte keys.)
///   2. Long-but-distant matches exist that quality 1's tiny chain
///      budget walks past — only quality 11 finds them.
///
/// The corpus is deliberately capped just under 64 KiB so it fits in one
/// brotli meta-block — keeps the level-1 vs level-11 comparison clean of
/// chunk-boundary effects.
fn mixed_corpus() -> Vec<u8> {
    let mut state: u32 = 0xC0FFEE_u32;
    let mut out = Vec::with_capacity(64 * 1024);
    // Short alphabet → 4-gram hash buckets fill up fast.
    let alphabet = b"abcdef";
    // Long phrases placed periodically so back-references must walk
    // through many chained 4-grams before reaching them.
    let phrases: &[&[u8]] = &[
        b"the_quick_brown_fox_jumps_over_the_lazy_dog_xxxxxxxxxxxxxxxxxxxxxxxx",
        b"lorem_ipsum_dolor_sit_amet_consectetur_adipiscing_elit_yyyyyyyyyyyyyy",
        b"compcol_streaming_codec_test_corpus_for_level_differentiation_zzzzz",
    ];
    let mut phrase_idx = 0usize;
    while out.len() < 60 * 1024 {
        for _ in 0..64 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.push(alphabet[(state as usize) % alphabet.len()]);
        }
        out.extend_from_slice(phrases[phrase_idx % phrases.len()]);
        phrase_idx += 1;
    }
    out.truncate(60 * 1024);
    out
}

#[test]
fn round_trip_mixed_corpus_default_quality() {
    let input = mixed_corpus();
    assert!(input.len() <= 64 * 1024);
    round_trip(&input);
}

// ─── quality-specific tests ─────────────────────────────────────────────

fn encode_at_quality(input: &[u8], quality: u8) -> Vec<u8> {
    let mut enc = Encoder::with_config(EncoderConfig { quality });
    encode_chunked(&mut enc, input, 4096, 4096)
}

#[test]
fn round_trip_quality_1() {
    // Empty, tiny, and a compressible block — all must roundtrip at the
    // fastest level.
    for input in [
        &b""[..],
        b"hello world",
        &b"abcabcabcabcabc".repeat(100)[..],
    ] {
        let mut enc = Encoder::with_config(EncoderConfig { quality: 1 });
        let encoded = encode_chunked(&mut enc, input, 4096, 4096);
        let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
        assert_eq!(decoded, input);
    }
}

#[test]
fn round_trip_quality_11() {
    for input in [
        &b""[..],
        b"hello world",
        &b"abcabcabcabcabc".repeat(100)[..],
    ] {
        let mut enc = Encoder::with_config(EncoderConfig { quality: 11 });
        let encoded = encode_chunked(&mut enc, input, 4096, 4096);
        let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
        assert_eq!(decoded, input);
    }
}

#[test]
fn quality_11_no_worse_than_quality_1_on_compressible_corpus() {
    // The whole point of having levels: max-effort must produce output
    // at least as small as min-effort on a realistic corpus.
    let input = mixed_corpus();
    let lo = encode_at_quality(&input, 1);
    let hi = encode_at_quality(&input, 11);
    assert!(
        hi.len() <= lo.len(),
        "quality 11 ({} bytes) was bigger than quality 1 ({} bytes)",
        hi.len(),
        lo.len(),
    );
    // Sanity: both must roundtrip.
    assert_eq!(decode_chunked(&lo, 4096, 4096).unwrap(), input);
    assert_eq!(decode_chunked(&hi, 4096, 4096).unwrap(), input);
}

#[test]
fn quality_1_does_less_work_than_quality_11() {
    // On a corpus designed to defeat low chain budgets, quality 1 must
    // be strictly larger than quality 11 — same idea as deflate's
    // level_1_does_less_work_than_level_9 test.
    let input = mixed_corpus();
    let lo = encode_at_quality(&input, 1);
    let hi = encode_at_quality(&input, 11);
    assert!(
        lo.len() > hi.len(),
        "quality 1 did not produce a measurably larger output: lo={} hi={}",
        lo.len(),
        hi.len(),
    );
    // And both roundtrip.
    assert_eq!(decode_chunked(&lo, 4096, 4096).unwrap(), input);
    assert_eq!(decode_chunked(&hi, 4096, 4096).unwrap(), input);
}

#[test]
fn low_qualities_gather_runs_into_one_meta_block() {
    // 1 MiB of zeros is 16 of the 64 KiB blocks of qualities 0-3; each a
    // meta-block of its own took ~180 bytes in all.
    let zeros = vec![0u8; 1 << 20];
    // Runs of a few hundred bytes of one value, then zeros, then text
    // whose blocks are coded on their own, then zeros again.
    let mut mixed: Vec<u8> = (0..2000u32)
        .flat_map(|i| core::iter::repeat_n((i * 37 % 251) as u8, 200 + (i * 7 % 300) as usize))
        .collect();
    mixed.resize(mixed.len() + 300_000, 0);
    mixed.extend_from_slice(&mixed_corpus());
    mixed.resize(mixed.len() + 200_000, 0);
    for q in 0..=3u8 {
        let out = encode_at_quality(&zeros, q);
        assert!(out.len() <= 16, "q{q}: {} bytes", out.len());
        assert_eq!(decode_chunked(&out, 4096, 4096).unwrap(), zeros);
        for in_chunk in [1000, 1 << 20] {
            let mut enc = Encoder::with_config(EncoderConfig { quality: q });
            let out = encode_chunked(&mut enc, &mixed, in_chunk, 4096);
            assert_eq!(decode_chunked(&out, 777, 4096).unwrap(), mixed, "q{q}");
        }
    }
}

#[test]
fn out_of_range_quality_is_clamped() {
    // Quality 250 should be clamped to 11 and still produce a valid
    // stream — we don't expose a fallible constructor.
    let input = b"the rain in spain falls mainly on the plain";
    let mut enc_lo = Encoder::with_config(EncoderConfig { quality: 0 });
    let enc_lo_out = encode_chunked(&mut enc_lo, input, 4096, 4096);
    assert_eq!(decode_chunked(&enc_lo_out, 4096, 4096).unwrap(), input);
    let mut enc_hi = Encoder::with_config(EncoderConfig { quality: 250 });
    let enc_hi_out = encode_chunked(&mut enc_hi, input, 4096, 4096);
    assert_eq!(decode_chunked(&enc_hi_out, 4096, 4096).unwrap(), input);
}

// ─── reset / reuse ──────────────────────────────────────────────────────

#[test]
fn reset_preserves_quality_and_allows_reuse() {
    let input_a = b"alpha alpha alpha alpha alpha".as_slice();
    let input_b = b"bravo bravo bravo bravo bravo".as_slice();

    let mut enc = Encoder::with_config(EncoderConfig { quality: 11 });
    let encoded_a = encode_chunked(&mut enc, input_a, 4096, 4096);
    enc.reset();
    let encoded_b = encode_chunked(&mut enc, input_b, 4096, 4096);

    assert_eq!(decode_chunked(&encoded_a, 4096, 4096).unwrap(), input_a);
    assert_eq!(decode_chunked(&encoded_b, 4096, 4096).unwrap(), input_b);

    // After reset, an encoder configured at quality 11 should still be
    // at quality 11. Compare with a fresh quality-11 encoder.
    let mut fresh = Encoder::with_config(EncoderConfig { quality: 11 });
    let fresh_b = encode_chunked(&mut fresh, input_b, 4096, 4096);
    assert_eq!(encoded_b, fresh_b, "reset must preserve quality");
}

/// Several meta-blocks of text-like data that are not all alike (the
/// optimal parse carries statistics from block to block within a stream).
fn multi_block_text(seed: u32, len: usize) -> Vec<u8> {
    let words: &[&[u8]] = &[
        b"stream ",
        b"window ",
        b"block ",
        b"parse ",
        b"the ",
        b"of ",
        b"copy ",
        b"literal ",
        b"distance ",
        b"length ",
        b"code ",
        b"tree ",
        b"\n",
        b"{ ",
        b"} ",
        b"0x1f, ",
    ];
    let mut state = seed;
    let mut out = Vec::with_capacity(len + 16);
    while out.len() < len {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Skewed word choice, shifting with the position.
        let pick = ((state >> 16) as usize % 7 + out.len() / 100_000) % words.len();
        out.extend_from_slice(words[pick]);
        if state.is_multiple_of(13) {
            out.extend_from_slice(&state.to_le_bytes());
        }
    }
    out.truncate(len);
    out
}

#[test]
fn reset_forgets_the_last_stream_at_the_top_qualities() {
    // Long enough for several meta-blocks: nothing of stream A may carry
    // over into stream B after a reset.
    let input_a = multi_block_text(1, 700_000);
    let input_b = multi_block_text(2, 600_000);
    for quality in [9, 11] {
        let mut enc = Encoder::with_config(EncoderConfig { quality });
        let encoded_a = encode_chunked(&mut enc, &input_a, 1 << 16, 1 << 16);
        enc.reset();
        let encoded_b = encode_chunked(&mut enc, &input_b, 1 << 16, 1 << 16);
        assert_eq!(decode_chunked(&encoded_a, 4096, 4096).unwrap(), input_a);
        assert_eq!(decode_chunked(&encoded_b, 4096, 4096).unwrap(), input_b);
        let mut fresh = Encoder::with_config(EncoderConfig { quality });
        let fresh_b = encode_chunked(&mut fresh, &input_b, 1 << 16, 1 << 16);
        assert_eq!(encoded_b, fresh_b, "q{quality}: reset must forget stream A");
    }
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

// ─── algorithm-trait entry points ───────────────────────────────────────

#[test]
fn algorithm_encoder_decoder_round_trip() {
    let mut enc = <Brotli as Algorithm>::encoder();
    let mut dec = <Brotli as Algorithm>::decoder();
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
    let input = mixed_corpus();
    let mut enc_lo = <Brotli as Algorithm>::encoder_with(EncoderConfig { quality: 1 });
    let mut enc_hi = <Brotli as Algorithm>::encoder_with(EncoderConfig { quality: 11 });
    let lo = encode_chunked(&mut enc_lo, &input, 4096, 4096);
    let hi = encode_chunked(&mut enc_hi, &input, 4096, 4096);
    assert!(
        hi.len() <= lo.len(),
        "encoder_with(quality=11) was bigger than encoder_with(quality=1)"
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
        assert!(factory::encoder_by_name("brotli").is_some());
        assert!(factory::decoder_by_name("brotli").is_some());
    }

    #[test]
    fn names_contains_brotli() {
        assert!(factory::names().contains(&"brotli"));
    }

    #[test]
    fn boxed_round_trip() {
        let mut enc = factory::encoder_by_name("brotli").unwrap();
        let mut dec = factory::decoder_by_name("brotli").unwrap();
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

// ─── large-input round-trip regression ────────────────────────────────
//
// Locks in the fix for the long-standing "fails above 128 KiB" report.
// The actual bug turned out to live in the *decoder*'s `raw_finish`:
// when the caller's output buffer filled mid-stream, `raw_decode`
// returned early with meta-blocks still pending in `self.raw`, and
// `raw_finish` then gave up immediately instead of draining and
// processing them. Now finish loops the drain-and-process pair until
// either the stream ends or output fills again.

#[test]
fn encoder_many_blocks_in_one_call_matches_chunked() {
    // One `encode` call holding many meta-blocks (and drained through a
    // small buffer) walks the pending input by offset and compacts its
    // output queue lazily — once quadratic memmoves. The bytes must match
    // a stream fed and drained in small pieces.
    let input: Vec<u8> = (0..(7 << 16) + 12_345u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8 & 0x3F)
        .collect();
    for quality in [1, 6] {
        let mut enc = Encoder::with_config(EncoderConfig { quality });
        let one_call = encode_chunked(&mut enc, &input, input.len(), 1000);
        enc.reset();
        let chunked = encode_chunked(&mut enc, &input, 4096, 1 << 20);
        assert_eq!(one_call, chunked, "quality {quality}");
        assert_eq!(decode_chunked(&one_call, 1 << 20, 1 << 20).unwrap(), input);
    }
}

/// Hand-built stream whose literal prefix code uses a single non-zero
/// code-length code (RFC 7932 §3.5: that code then has zero bits, so every
/// literal gets length 8). The reference encoder emits this for meta-blocks
/// whose literals are spread evenly over all 256 values; the decoder used
/// to reject it as an incomplete code-length code.
fn single_code_length_code_stream(text: &[u8]) -> Vec<u8> {
    struct W {
        out: Vec<u8>,
        acc: u64,
        n: u32,
    }
    impl W {
        fn put(&mut self, v: u32, bits: u32) {
            self.acc |= (v as u64) << self.n;
            self.n += bits;
            while self.n >= 8 {
                self.out.push(self.acc as u8);
                self.acc >>= 8;
                self.n -= 8;
            }
        }
    }
    assert!((1..=5).contains(&text.len()));
    let mut w = W {
        out: Vec::new(),
        acc: 0,
        n: 0,
    };
    w.put(0, 1); // WBITS = 16
    w.put(1, 1); // ISLAST
    w.put(0, 1); // ISLASTEMPTY = 0
    w.put(0, 2); // MNIBBLES = 4
    w.put(text.len() as u32 - 1, 16); // MLEN - 1
    w.put(0, 3); // NBLTYPESL/I/D = 1
    w.put(0, 2); // NPOSTFIX
    w.put(0, 4); // NDIRECT
    w.put(0, 2); // CMODE = LSB6
    w.put(0, 2); // NTREESL = 1, NTREESD = 1
    // Literal code: complex, HSKIP = 0. Code-length code lengths in the
    // order 1,2,3,4,0,5,17,6,16,7,8,9..15 — only symbol 8 is non-zero.
    w.put(0, 2);
    for i in 0..18 {
        if i == 10 {
            w.put(0b10, 2); // value 3 (fixed code `2`, 2 bits)
        } else {
            w.put(0, 2); // value 0
        }
    }
    // Insert-and-copy code: simple, one symbol: insert len, copy 2.
    w.put(1, 2);
    w.put(0, 2);
    w.put((text.len() as u32) << 3, 10);
    // Distance code: simple, one symbol (0).
    w.put(1, 2);
    w.put(0, 2);
    w.put(0, 6);
    // The command, then the literals: all codes are 8 bits long, so a
    // literal's code is its value, sent most-significant bit first.
    for &b in text {
        w.put(b.reverse_bits() as u32, 8);
    }
    if w.n > 0 {
        w.put(0, 8 - w.n);
    }
    w.out
}

#[test]
fn decoder_accepts_single_code_length_code() {
    let stream = single_code_length_code_stream(b"abc");
    assert_eq!(decode_chunked(&stream, 1 << 10, 1 << 10).unwrap(), b"abc");
    assert_eq!(decode_chunked(&stream, 1, 1).unwrap(), b"abc");
}

#[test]
fn decode_reports_stream_end_and_leaves_trailing_bytes() {
    let plain = b"stream end must be visible to decode, ".repeat(3000);
    let mut enc = Encoder::new();
    let stream = encode_chunked(&mut enc, &plain, 1 << 20, 1 << 20);
    let mut input = stream.clone();
    input.extend_from_slice(b"trailing bytes");

    // One call, room for everything: StreamEnd, tail left unconsumed.
    let mut dec = Decoder::new();
    let mut out = vec![0u8; plain.len() + 100];
    let (p, status) = dec.decode(&input, &mut out).unwrap();
    assert_eq!(status, Status::StreamEnd);
    assert_eq!(p.consumed, stream.len());
    assert!(out[..p.written] == plain[..]);
    let (p, status) = dec.decode(b"more", &mut out).unwrap();
    assert_eq!((p.consumed, p.written, status), (0, 0, Status::StreamEnd));

    // Small output buffer: drain until StreamEnd, then finish agrees.
    let mut dec = Decoder::new();
    let mut buf = [0u8; 1000];
    let mut got = Vec::new();
    let mut pos = 0;
    loop {
        let (p, status) = dec.decode(&input[pos..], &mut buf).unwrap();
        got.extend_from_slice(&buf[..p.written]);
        pos += p.consumed;
        if status == Status::StreamEnd {
            break;
        }
    }
    assert!(got == plain);
    // Input handed over before the end was found has been buffered (and
    // reported consumed); only the call that finds the end can give back.
    assert!(pos >= stream.len() && pos <= input.len());
    assert_eq!(dec.finish(&mut buf).unwrap().1, Status::StreamEnd);
}

#[test]
fn decoder_many_blocks_in_one_call() {
    // A whole multi-meta-block stream handed over in one `decode` call is
    // decoded in place (no per-meta-block copy of the remaining input) and
    // its consumed prefix dropped lazily; the result must not depend on
    // how the input and output are sliced.
    let input: Vec<u8> = (0..(9 << 16) + 777u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8 & 0x3F)
        .collect();
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, &input, 1 << 20, 1 << 20);
    for (in_chunk, out_chunk) in [(encoded.len(), 1000), (encoded.len(), 1 << 20), (4096, 333)] {
        let decoded = decode_chunked(&encoded, in_chunk, out_chunk).unwrap();
        assert!(decoded == input, "in {in_chunk} out {out_chunk}");
    }
}

#[test]
fn encoder_above_128kib() {
    // 131 072 bytes — one byte past the 128 KiB threshold called out in
    // the original report. Used to fail; must round-trip now.
    let input: Vec<u8> = (0..131_072).map(|i| (i % 251) as u8).collect();
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, &input, 4096, 4096);
    let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
    assert_eq!(decoded, input);
}

#[test]
fn roundtrip_above_old_buggy_size_with_full_buffer() {
    // Regression for the >256 KiB decoder bug: when the caller's output
    // buffer fills mid-stream, raw_decode returns early with bytes still
    // pending in self.raw. The driver naturally calls finish next; finish
    // used to give up immediately if state != Done, leaving every pending
    // meta-block undecoded. Now finish processes pending meta-blocks
    // until either the stream ends or the caller's buffer fills.
    use compcol::brotli;
    use compcol::{Decoder as _, Encoder as _, Status};

    for &n in &[262_145usize, 1_000_000, 4 * 1024 * 1024] {
        let input: Vec<u8> = (0..n)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 8) as u8)
            .collect();
        let mut enc = brotli::Encoder::new();
        let mut compressed = Vec::new();
        let mut buf = vec![0u8; 1 << 18];
        let mut consumed = 0;
        while consumed < input.len() {
            let (p, _) = enc.encode(&input[consumed..], &mut buf).unwrap();
            compressed.extend_from_slice(&buf[..p.written]);
            consumed += p.consumed;
            if p.consumed == 0 && p.written == 0 {
                break;
            }
        }
        loop {
            let (p, s) = enc.finish(&mut buf).unwrap();
            compressed.extend_from_slice(&buf[..p.written]);
            if matches!(s, Status::StreamEnd) {
                break;
            }
        }
        let mut dec = brotli::Decoder::new();
        let mut out = Vec::new();
        let mut c2 = 0;
        loop {
            let (p, s) = dec.decode(&compressed[c2..], &mut buf).unwrap();
            out.extend_from_slice(&buf[..p.written]);
            c2 += p.consumed;
            if matches!(s, Status::StreamEnd) {
                break;
            }
            if matches!(s, Status::InputEmpty) && c2 == compressed.len() {
                break;
            }
            if p.consumed == 0 && p.written == 0 {
                break;
            }
        }
        loop {
            let (p, s) = dec.finish(&mut buf).unwrap();
            out.extend_from_slice(&buf[..p.written]);
            if matches!(s, Status::StreamEnd) {
                break;
            }
        }
        assert_eq!(out.len(), input.len(), "n={n}");
        assert_eq!(out, input, "n={n}");
    }
}

#[test]
fn decoder_resumes_inside_a_meta_block() {
    // A meta-block whose bytes arrive in pieces is decoded as they come
    // (once used to restart from its first command on every call:
    // quadratic). Output from the commands already received shows up
    // before the meta-block is complete, and the result must not depend
    // on where the input is cut, including mid-symbol.
    let input: Vec<u8> = (0..60_000u32)
        .map(|i| b"etaoin shrdlu"[(i.wrapping_mul(2_654_435_761) >> 20) as usize % 13])
        .collect();
    for quality in [1, 6, 11] {
        let encoded = encode_at_quality(&input, quality);
        for in_chunk in [1, 7, 1000] {
            let decoded = decode_chunked(&encoded, in_chunk, 4096).unwrap();
            assert!(decoded == input, "quality {quality} in {in_chunk}");
        }

        let mut dec = Decoder::new();
        let mut out = vec![0u8; input.len()];
        let half = encoded.len() / 2;
        let (p, status) = dec.decode(&encoded[..half], &mut out).unwrap();
        assert_eq!(status, Status::InputEmpty);
        assert!(
            p.written > 0,
            "quality {quality}: no output from half the stream"
        );
        assert!(out[..p.written] == input[..p.written]);
        assert_eq!(dec.finish(&mut out).unwrap_err(), Error::UnexpectedEnd);
    }
}

// ─── flush ───────────────────────────────────────────────────────────────

/// `encode` all of `input`, draining through a buffer of `out_chunk` bytes.
fn flush_feed(enc: &mut Encoder, input: &[u8], out_chunk: usize, wire: &mut Vec<u8>) {
    let mut buf = vec![0u8; out_chunk];
    let mut pos = 0;
    while pos < input.len() {
        let (p, status) = enc.encode(&input[pos..], &mut buf).unwrap();
        wire.extend_from_slice(&buf[..p.written]);
        pos += p.consumed;
        assert_ne!(status, Status::StreamEnd);
        assert!(p.consumed > 0 || p.written > 0, "encode stalled");
    }
}

/// Run `flush(mode)` to completion through a buffer of `out_chunk` bytes.
fn flush_now(enc: &mut Encoder, mode: Flush, out_chunk: usize, wire: &mut Vec<u8>) {
    let mut buf = vec![0u8; out_chunk];
    loop {
        let (p, status) = enc.flush(&mut buf, mode).unwrap();
        assert_eq!(p.consumed, 0);
        wire.extend_from_slice(&buf[..p.written]);
        match status {
            Status::InputEmpty => return,
            Status::OutputFull => assert!(p.written > 0, "flush stalled"),
            Status::StreamEnd => panic!("flush ended the stream"),
        }
    }
}

/// Run `finish` to completion through a buffer of `out_chunk` bytes.
fn flush_finish(enc: &mut Encoder, out_chunk: usize, wire: &mut Vec<u8>) {
    let mut buf = vec![0u8; out_chunk];
    loop {
        let (p, status) = enc.finish(&mut buf).unwrap();
        wire.extend_from_slice(&buf[..p.written]);
        if status == Status::StreamEnd {
            return;
        }
        assert!(p.written > 0, "finish stalled");
    }
}

/// What a decoder that was handed `wire` and nothing else (no `finish`) has
/// produced by the time it asks for more input, and whether it saw the end
/// of the stream.
fn decode_so_far(wire: &[u8], in_chunk: usize) -> (Vec<u8>, bool) {
    let mut dec = Decoder::new();
    let mut out = Vec::new();
    let mut buf = vec![0u8; 4096];
    let mut pos = 0;
    loop {
        let end = (pos + in_chunk).min(wire.len());
        let (p, status) = dec.decode(&wire[pos..end], &mut buf).unwrap();
        out.extend_from_slice(&buf[..p.written]);
        pos += p.consumed;
        if status == Status::StreamEnd {
            return (out, true);
        }
        if pos == wire.len() && p.consumed == 0 && p.written == 0 {
            return (out, false);
        }
    }
}

/// Inputs for the flush tests: text, a run, noise, prose, and a mix that
/// spans several 64 KiB meta-blocks. (Nothing here has long runs or long
/// repeats: the higher qualities are very slow on those when unoptimised.)
fn flush_inputs() -> Vec<Vec<u8>> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut noise = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 24) as u8
            })
            .collect()
    };
    let text = mixed_corpus();
    let mut big = text.clone();
    big.extend_from_slice(&noise(40_000));
    big.extend(text.iter().rev());
    let english = b"It was the best of times, it was the worst of times, it was the age of \
        wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch \
        of incredulity, it was the season of Light, it was the season of Darkness, it was \
        the spring of hope, it was the winter of despair, we had everything before us, we \
        had nothing before us, we were all going direct to Heaven, we were all going direct \
        the other way."
        .to_vec();
    let text = text[..12_000].to_vec();
    vec![text, vec![0u8; 300], noise(3_000), english, big]
}

/// Feed each input in pieces with a `flush(Sync)` after every piece: what
/// has been written by the end of each flush decodes, without `finish`, to
/// exactly the bytes fed so far, and the finished stream decodes whole.
#[test]
fn flush_sync_makes_everything_fed_so_far_decodable() {
    for (n, input) in flush_inputs().iter().enumerate() {
        // Every quality on the small inputs, a few on the big one.
        let qualities: &[u8] = if input.len() > 100_000 {
            &[0, 6]
        } else {
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        };
        for &quality in qualities {
            for (piece, out_chunk) in [(1usize, 4096usize), (7, 1), (1000, 3), (70_000, 4096)] {
                // Tiny pieces only on a prefix: every flush is a meta-block.
                let input = match piece {
                    1 => &input[..input.len().min(300)],
                    7 => &input[..input.len().min(700)],
                    _ if quality >= 10 => &input[..input.len().min(4_000)],
                    _ => &input[..],
                };
                let what = format!("input {n}, quality {quality}, pieces of {piece}");
                let mut enc = Encoder::with_config(EncoderConfig { quality });
                let mut wire = Vec::new();
                let mut fed = 0;
                // Decoding every prefix from scratch is quadratic: check a
                // bounded number of the flush points, and always the last.
                let pieces = input.len().div_ceil(piece);
                let every = pieces.div_ceil(40);
                for (i, chunk) in input.chunks(piece).enumerate() {
                    flush_feed(&mut enc, chunk, out_chunk, &mut wire);
                    flush_now(&mut enc, Flush::Sync, out_chunk, &mut wire);
                    fed += chunk.len();
                    if i % every == 0 || i + 1 == pieces {
                        let (got, ended) = decode_so_far(&wire, 4096);
                        assert!(!ended, "{what}: flush ended the stream");
                        assert!(got == input[..fed], "{what}: wrong data after {fed} bytes");
                    }
                }
                flush_finish(&mut enc, out_chunk, &mut wire);
                assert!(
                    decode_chunked(&wire, 4096, 4096).unwrap() == input,
                    "{what}: whole stream"
                );
                // A decoder fed a byte at a time sees the same thing.
                if piece == 1000 && input.len() < 10_000 {
                    assert!(decode_chunked(&wire, 1, 1).unwrap() == input, "{what}");
                    assert!(decode_so_far(&wire[..wire.len() - 1], 1).0 == input);
                }
            }
        }
    }
}

/// `Flush::Full` gives the same guarantee as `Flush::Sync`.
#[test]
fn flush_full_makes_everything_fed_so_far_decodable() {
    let input = mixed_corpus();
    for quality in [0u8, 6, 11] {
        let mut enc = Encoder::with_config(EncoderConfig { quality });
        let mut wire = Vec::new();
        let mut fed = 0;
        for (i, chunk) in input.chunks(1500).enumerate() {
            flush_feed(&mut enc, chunk, 4096, &mut wire);
            let mode = if i % 2 == 0 { Flush::Full } else { Flush::Sync };
            flush_now(&mut enc, mode, 4096, &mut wire);
            fed += chunk.len();
            let (got, ended) = decode_so_far(&wire, 4096);
            assert!(!ended);
            assert!(got == input[..fed], "quality {quality}: after {fed} bytes");
        }
        flush_finish(&mut enc, 4096, &mut wire);
        assert!(decode_chunked(&wire, 4096, 4096).unwrap() == input);
    }
}

/// A flush as the very first call writes the stream header and an empty
/// metadata meta-block (RFC 7932 §9.2), padded to a byte: WBITS (`1101`
/// for the default 22: the input to come is unknown, so the configured
/// window it is; `0` for 16), ISLAST `0`, MNIBBLES `11`, reserved `0`,
/// MSKIPBYTES `00`, LSB first.
#[test]
fn flush_as_first_call() {
    let mut enc = Encoder::new().with_window_bits(16);
    let mut wire = Vec::new();
    flush_now(&mut enc, Flush::Sync, 4096, &mut wire);
    assert_eq!(wire, [0x0c]);
    let mut enc = Encoder::new();
    let mut wire = Vec::new();
    flush_now(&mut enc, Flush::Sync, 4096, &mut wire);
    assert_eq!(wire, [0x6b, 0x00]);
    assert_eq!(decode_so_far(&wire, 4096), (Vec::new(), false));

    // Finished right away: a valid empty stream.
    let mut empty = enc.clone();
    let mut w = wire.clone();
    flush_finish(&mut empty, 4096, &mut w);
    assert_eq!(w, [0x6b, 0x00, 0x03]);
    assert_eq!(decode_chunked(&w, 4096, 4096).unwrap(), b"");

    // Or carried on with.
    flush_feed(&mut enc, b"after the flush", 4096, &mut wire);
    flush_finish(&mut enc, 4096, &mut wire);
    assert_eq!(
        decode_chunked(&wire, 4096, 4096).unwrap(),
        b"after the flush"
    );
}

/// A flush with nothing pending on a stream that is already byte-aligned
/// owes nothing, so it writes nothing (as the reference encoder's
/// `BROTLI_OPERATION_FLUSH` does), however often it is repeated.
#[test]
fn flush_with_nothing_pending_writes_nothing() {
    let text = b"some input, some input, some input";
    let mut enc = Encoder::new();
    let mut wire = Vec::new();
    flush_feed(&mut enc, text, 4096, &mut wire);
    flush_now(&mut enc, Flush::Sync, 4096, &mut wire);
    let len = wire.len();
    assert!(len > 0);
    for mode in [Flush::Sync, Flush::Full, Flush::Sync] {
        flush_now(&mut enc, mode, 4096, &mut wire);
        // With no room at all, too.
        let (p, status) = enc.flush(&mut [], mode).unwrap();
        assert_eq!((p.written, status), (0, Status::InputEmpty));
    }
    assert_eq!(wire.len(), len);
    flush_feed(&mut enc, b" and more", 4096, &mut wire);
    flush_now(&mut enc, Flush::Sync, 4096, &mut wire);
    assert!(wire.len() > len);
    let all = [&text[..], b" and more"].concat();
    assert_eq!(decode_so_far(&wire, 4096).0, all);
    flush_finish(&mut enc, 4096, &mut wire);
    assert_eq!(decode_chunked(&wire, 4096, 4096).unwrap(), all);
}

/// With a one-byte output buffer a flush reports `OutputFull` until its
/// last byte is out, then `InputEmpty`.
#[test]
fn flush_through_one_byte_buffer() {
    let input = mixed_corpus();
    let mut enc = Encoder::new();
    let mut wire = Vec::new();
    flush_feed(&mut enc, &input, 4096, &mut wire);
    let before = wire.len();
    let mut byte = [0u8; 1];
    let mut calls = 0;
    loop {
        let (p, status) = enc.flush(&mut byte, Flush::Sync).unwrap();
        wire.extend_from_slice(&byte[..p.written]);
        calls += 1;
        if status == Status::InputEmpty {
            break;
        }
        assert_eq!((p.written, status), (1, Status::OutputFull));
    }
    let flushed = wire.len() - before;
    assert!(flushed > 100);
    // One call per byte; the call that hands over the last byte may be the
    // one that reports completion, or the one after it.
    assert!(calls == flushed || calls == flushed + 1);
    assert!(decode_so_far(&wire, 4096).0 == input);
}

/// A flush cut short by `OutputFull` and followed by `encode` instead of
/// the rest of the flush: the next completed flush covers everything fed.
#[test]
fn flush_interrupted_by_encode() {
    let input = &mixed_corpus()[..16_000];
    let (a, rest) = input.split_at(2000);
    let (b, c) = rest.split_at(3000);
    for quality in [0u8, 6, 11] {
        for with_input in [true, false] {
            let mut enc = Encoder::with_config(EncoderConfig { quality });
            let mut wire = Vec::new();
            flush_feed(&mut enc, a, 4096, &mut wire);
            let mut small = [0u8; 5];
            let (p, status) = enc.flush(&mut small, Flush::Sync).unwrap();
            wire.extend_from_slice(&small[..p.written]);
            assert_eq!(status, Status::OutputFull);

            let mut fed = a.len();
            if with_input {
                // One byte of room per call: the rest of the cut-short
                // flush trickles out, then the input is taken.
                loop {
                    let (p, _) = enc.encode(b, &mut small[..1]).unwrap();
                    wire.extend_from_slice(&small[..p.written]);
                    if p.consumed > 0 {
                        assert_eq!(p.consumed, b.len());
                        break;
                    }
                    assert_eq!(p.written, 1, "encode stalled");
                }
                fed += b.len();
            } else {
                let (p, _) = enc.encode(&[], &mut small[..1]).unwrap();
                wire.extend_from_slice(&small[..p.written]);
            }
            flush_now(&mut enc, Flush::Sync, 7, &mut wire);
            let (got, ended) = decode_so_far(&wire, 4096);
            assert!(!ended);
            assert!(got == input[..fed], "quality {quality}, {with_input}");

            if !with_input {
                flush_feed(&mut enc, b, 4096, &mut wire);
            }
            flush_feed(&mut enc, c, 4096, &mut wire);
            flush_finish(&mut enc, 4096, &mut wire);
            assert!(decode_chunked(&wire, 4096, 4096).unwrap() == input);
        }
    }
}

/// `finish` right after a flush ends the stream with the empty last
/// meta-block; flushing a finished stream is an error.
#[test]
fn flush_then_finish() {
    let input = mixed_corpus();
    let mut enc = Encoder::new();
    let mut wire = Vec::new();
    flush_feed(&mut enc, &input, 4096, &mut wire);
    flush_now(&mut enc, Flush::Sync, 4096, &mut wire);
    let len = wire.len();
    flush_finish(&mut enc, 4096, &mut wire);
    assert_eq!(wire[len..], [0x03]);
    assert!(decode_chunked(&wire, 4096, 4096).unwrap() == input);
    assert!(enc.flush(&mut [0u8; 16], Flush::Sync).is_err());

    // Reset: a fresh stream, flushable again.
    enc.reset();
    let mut wire = Vec::new();
    flush_feed(&mut enc, b"again", 4096, &mut wire);
    flush_now(&mut enc, Flush::Sync, 4096, &mut wire);
    assert_eq!(decode_so_far(&wire, 4096).0, b"again");
}

/// A stream that is never flushed does not depend on how it was fed, and
/// the empty stream is still the single byte it always was.
#[test]
fn unflushed_stream_is_unchanged() {
    assert_eq!(encode_at_quality(b"", 6), [0x06]);
    let input = mixed_corpus();
    let whole = encode_at_quality(&input, 6);
    let mut enc = Encoder::new();
    let mut wire = Vec::new();
    for chunk in input.chunks(777) {
        flush_feed(&mut enc, chunk, 4096, &mut wire);
    }
    flush_finish(&mut enc, 4096, &mut wire);
    assert_eq!(wire, whole);
}

// ─── stored (uncompressed) meta-blocks ──────────────────────────────────

/// Bytes from a fixed LCG: incompressible to brotli.
fn lcg_noise(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 24) as u8
        })
        .collect()
}

/// Incompressible input is stored, not expanded: at most the 3-byte
/// stored meta-block header per 64 KiB block, plus the stream header and
/// the empty last meta-block.
#[test]
fn incompressible_input_is_stored_not_expanded() {
    for &n in &[1usize, 2, 100, 4096, 65_535, 65_536, 65_537, 200_000] {
        let input = lcg_noise(n, 0x5EED_0000 ^ n as u32);
        for q in [0u8, 1, 4, 6, 9, 11] {
            let encoded = encode_at_quality(&input, q);
            let blocks = n.div_ceil(65_536);
            assert!(
                encoded.len() <= n + 3 * blocks + 2,
                "q{q} n={n}: {} bytes",
                encoded.len()
            );
            for (in_chunk, out_chunk) in [(1 << 20, 1 << 20), (7, 13), (1, 1)] {
                if n > 70_000 && in_chunk == 1 {
                    continue;
                }
                let decoded = decode_chunked(&encoded, in_chunk, out_chunk).unwrap();
                assert!(decoded == input, "q{q} n={n} chunks {in_chunk}/{out_chunk}");
            }
        }
    }
}

/// Stored and compressed meta-blocks interleave: compressed blocks after
/// a stored one see the right literal context (the stored bytes) and
/// the right output count for dictionary distances.
#[test]
fn stored_and_compressed_blocks_interleave() {
    let text = mixed_corpus();
    let mut input = Vec::new();
    for i in 0..3u32 {
        input.extend_from_slice(&lcg_noise(70_000, i));
        input.extend_from_slice(&text);
        input.extend_from_slice(b"The time of the people, and the world. ");
    }
    for q in [0u8, 4, 6, 9] {
        let encoded = encode_at_quality(&input, q);
        assert!(encoded.len() < input.len(), "q{q}");
        let decoded = decode_chunked(&encoded, 1 << 20, 1 << 20).unwrap();
        assert!(decoded == input, "q{q}");
        let decoded = decode_chunked(&encoded, 997, 4096).unwrap();
        assert!(decoded == input, "q{q} chunked");
    }
}

// ─── window ─────────────────────────────────────────────────────────────

/// `WBITS` of a stream's header (RFC 7932 §9.1).
fn stream_wbits(stream: &[u8]) -> u32 {
    let bits = u16::from_le_bytes([stream[0], *stream.get(1).unwrap_or(&0)]) as u32;
    if bits & 1 == 0 {
        return 16;
    }
    match (bits >> 1) & 7 {
        0 => match (bits >> 4) & 7 {
            0 => 17,
            m => 8 + m,
        },
        n => 17 + n,
    }
}

/// Text-like input with repeats at every distance up to `reach`: lines
/// drawn from a vocabulary, plus whole earlier stretches copied again.
fn window_corpus(len: usize, reach: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    let mut next = move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s >> 8
    };
    let words: Vec<&str> = "window meta-block distance copy literal tree bucket chain fn let mut"
        .split(' ')
        .chain(["self", "{", "}", "(", ");", "\n", "    "])
        .collect();
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        if out.len() > 4096 && next() % 8 == 0 {
            let back = 1 + next() as usize % reach.min(out.len() - 1);
            let n = (64 + next() as usize % 512).min(back);
            let from = out.len() - back;
            out.extend_from_within(from..from + n);
        } else {
            out.extend_from_slice(words[next() as usize % words.len()].as_bytes());
            out.push(b' ');
            if next() % 3 == 0 {
                out.extend_from_slice(format!("{}", next() % 1000).as_bytes());
            }
        }
    }
    out.truncate(len);
    out
}

/// Every window size round-trips at every quality across many meta-blocks
/// fed in pieces, with copies reaching up to (and past) the window, and
/// declares the window in its header.
#[test]
fn every_window_round_trips() {
    let input = window_corpus(300_000, 200_000, 0x0123_4567);
    for wbits in [10u8, 12, 15, 16, 17, 18, 22, 24] {
        for quality in [0u8, 1, 3, 4, 6, 8, 9, 11] {
            if quality >= 9 && !matches!(wbits, 10 | 17 | 22) {
                continue;
            }
            let mut enc = Encoder::with_config(EncoderConfig { quality }).with_window_bits(wbits);
            assert_eq!(enc.window_bits(), wbits);
            let encoded = encode_chunked(&mut enc, &input, 10_007, 4096);
            assert_eq!(stream_wbits(&encoded), wbits as u32, "q{quality} w{wbits}");
            let decoded = decode_chunked(&encoded, 65_536, 65_536).unwrap();
            assert!(decoded == input, "q{quality} w{wbits}");
        }
    }
}

/// Window bits outside RFC 7932's `10..=24` are clamped; the default is
/// the reference encoder's 22.
#[test]
fn window_bits_are_clamped() {
    assert_eq!(Encoder::new().window_bits(), 22);
    assert_eq!(compcol::brotli::DEFAULT_WINDOW_BITS, 22);
    assert_eq!(Encoder::new().with_window_bits(0).window_bits(), 10);
    assert_eq!(Encoder::new().with_window_bits(25).window_bits(), 24);
    assert_eq!(Encoder::new().with_window_bits(255).window_bits(), 24);
}

/// A stream whose whole input is known when its header is written (no
/// flush before `finish`, at most one 256 KiB meta-block) declares the
/// smallest window that covers it, the one-bit `WBITS = 16` for anything
/// up to 64 KiB − 16; a smaller configured window stays.
#[test]
fn whole_small_input_declares_a_small_window() {
    let text = window_corpus(270_000, 10_000, 7);
    for (n, wbits, want) in [
        (0usize, 22u8, 16u32),
        (1_000, 22, 16),
        (65_520, 22, 16),
        (65_521, 22, 17),
        (65_536, 24, 17),
        (65_537, 22, 17),
        (131_056, 22, 17),
        (131_057, 22, 18),
        (262_144, 22, 19),
        (262_145, 22, 22),
        (262_144, 18, 18),
        (1_000, 12, 12),
        (60_000, 16, 16),
        (65_536, 16, 16),
    ] {
        let input = &text[..n];
        let mut enc = Encoder::new().with_window_bits(wbits);
        let encoded = encode_chunked(&mut enc, input, 1 << 20, 4096);
        assert_eq!(stream_wbits(&encoded), want, "n {n} w{wbits}");
        assert!(decode_chunked(&encoded, 4096, 4096).unwrap() == input);
    }
}

/// Copies reach across meta-blocks as far as the window: noise repeated
/// 150 KiB later compresses to about half with the default window, and
/// not at all with a 64 KiB one — at every quality (noise goes out in
/// stored meta-blocks, which the finders still see).
#[test]
fn copies_reach_back_as_far_as_the_window() {
    let noise = lcg_noise(150_000, 0xD15_7A2C);
    let input = [&noise[..], &noise[..]].concat();
    for quality in [0u8, 1, 4, 6, 9, 11] {
        let far = encode_at_quality(&input, quality);
        assert!(far.len() < 165_000, "q{quality}: {}", far.len());
        assert!(decode_chunked(&far, 4096, 4096).unwrap() == input);
        let mut enc = Encoder::with_config(EncoderConfig { quality }).with_window_bits(16);
        let near = encode_chunked(&mut enc, &input, 4096, 4096);
        assert!(near.len() > 295_000, "q{quality}: {}", near.len());
        assert!(decode_chunked(&near, 4096, 4096).unwrap() == input);
    }
}

/// After [`Flush::Full`] nothing copies from before it, after
/// [`Flush::Sync`] it does.
#[test]
fn flush_full_cuts_the_window() {
    let text = window_corpus(20_000, 5_000, 99);
    for quality in [1u8, 6, 11] {
        let mut sizes = Vec::new();
        for mode in [Flush::Sync, Flush::Full] {
            let mut enc = Encoder::with_config(EncoderConfig { quality });
            let mut wire = Vec::new();
            flush_feed(&mut enc, &text, 4096, &mut wire);
            flush_now(&mut enc, mode, 4096, &mut wire);
            let first = wire.len();
            flush_feed(&mut enc, &text, 4096, &mut wire);
            flush_finish(&mut enc, 4096, &mut wire);
            let all = [&text[..], &text[..]].concat();
            assert!(decode_chunked(&wire, 4096, 4096).unwrap() == all);
            sizes.push(wire.len() - first);
        }
        assert!(sizes[0] * 10 < sizes[1], "q{quality}: {sizes:?}");
    }
}
