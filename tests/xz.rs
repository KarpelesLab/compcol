//! Streaming round-trip tests for the xz codec.
//!
//! Canonical v0.3 port: every call returns `(Progress, Status)` and the
//! loop dispatches on `Status` rather than inferring from byte counts.

#![cfg(feature = "xz")]

use std::io::Write;
use std::process::{Command, Stdio};

use compcol::xz::{Decoder, Encoder, EncoderConfig, Xz};
use compcol::{Algorithm, ContiguousDecoder, Decoder as _, Encoder as _, Error, Flush, Status};

// ─── helpers ───────────────────────────────────────────────────────────────

/// Drive an encoder to completion, feeding `input` in `in_chunk`-sized
/// slices and draining via an `out_chunk`-sized buffer.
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
                    panic!("xz encoder finish stalled");
                }
            }
        }
    }

    encoded
}

/// Convenience wrapper: encode with a fresh default-config encoder.
fn encode_all(input: &[u8]) -> Vec<u8> {
    let mut enc = Encoder::new();
    encode_chunked(&mut enc, input, 4096, 4096)
}

/// Drive a decoder to completion — and check that the contiguous calls
/// agree (see `assert_contiguous_agrees`), so that every test going through
/// here covers both modes.
fn decode_chunked(encoded: &[u8], in_chunk: usize, out_chunk: usize) -> Result<Vec<u8>, Error> {
    let result = decode_chunked_streaming(encoded, in_chunk, out_chunk);
    assert_contiguous_agrees(encoded, in_chunk, out_chunk, &result);
    result
}

/// Drive a decoder to completion. Mirrors `tests/deflate.rs`.
fn decode_chunked_streaming(
    encoded: &[u8],
    in_chunk: usize,
    out_chunk: usize,
) -> Result<Vec<u8>, Error> {
    let mut dec = Decoder::new();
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

    // Drain any output buffered internally from compressed-chunk state.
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
                    panic!("xz decoder finish stalled");
                }
            }
        }
    }

    Ok(decoded)
}

fn round_trip(input: &[u8]) {
    let encoded = encode_all(input);
    // Stream Header magic.
    assert_eq!(&encoded[..6], &[0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00]);
    // Stream Footer magic in the last 2 bytes.
    assert_eq!(&encoded[encoded.len() - 2..], b"YZ");
    let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
    assert_eq!(decoded, input, "round-trip mismatch (len {})", input.len());
}

// ─── algorithm metadata ─────────────────────────────────────────────────

#[test]
fn name_is_xz() {
    assert_eq!(<Xz as Algorithm>::NAME, "xz");
}

#[test]
fn default_config_is_level_6() {
    assert_eq!(EncoderConfig::default().level, 6);
}

// ─── round-trip tests at the default level ─────────────────────────────

#[test]
fn round_trip_empty() {
    round_trip(b"");
}

#[test]
fn round_trip_hello_world() {
    round_trip(b"hello world");
}

#[test]
fn round_trip_short() {
    round_trip(b"hello xz");
}

#[test]
fn round_trip_repeated() {
    round_trip(&b"the quick brown fox ".repeat(100));
}

#[test]
fn round_trip_zeros_long() {
    round_trip(&vec![0u8; 8192]);
}

#[test]
fn round_trip_pseudo_random() {
    let data: Vec<u8> = (0..50_000u32)
        .map(|i| ((i.wrapping_mul(0x9E37_79B1)) >> 24) as u8)
        .collect();
    round_trip(&data);
}

#[test]
fn round_trip_structured() {
    let mut v = Vec::new();
    for i in 0..200u32 {
        let s = format!(
            "record {:04} | timestamp 2026-05-28T{:02}:{:02}:00Z\n",
            i,
            (i / 60) % 24,
            i % 60
        );
        v.extend_from_slice(s.as_bytes());
    }
    round_trip(&v);
}

#[test]
fn round_trip_exactly_one_chunk() {
    round_trip(&vec![0xABu8; 65_536]);
}

#[test]
fn round_trip_just_over_one_chunk() {
    let mut v = vec![0u8; 65_537];
    for (i, b) in v.iter_mut().enumerate() {
        *b = (i & 0xFF) as u8;
    }
    round_trip(&v);
}

#[test]
fn round_trip_multi_chunk() {
    let v: Vec<u8> = (0..200_000u32)
        .map(|i| (i as u8).wrapping_mul(17))
        .collect();
    round_trip(&v);
}

#[test]
fn streaming_one_byte_both_sides() {
    let input = b"one byte at a time, all the way through".to_vec();
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, &input, 1, 1);
    let decoded = decode_chunked(&encoded, 1, 1).unwrap();
    assert_eq!(decoded, input);
}

#[test]
fn streaming_irregular_chunks() {
    let input: Vec<u8> = (0..70_000u32).map(|i| (i ^ (i >> 7)) as u8).collect();
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, &input, 13, 257);
    let decoded = decode_chunked(&encoded, 521, 1024).unwrap();
    assert_eq!(decoded, input);
}

/// Build a ≥64 KiB corpus that genuinely separates compression levels.
///
/// Same construction principle as `tests/deflate.rs::mixed_corpus`: a
/// short alphabet floods the 3-gram hash buckets, and periodic long
/// phrases give the high-chain levels something to find that the low
/// levels' tiny chain budget walks past. The phrases are also stitched
/// across chunk boundaries so cross-chunk match opportunities exist
/// (though our encoder full-resets between chunks, so that part is moot
/// — what matters is in-chunk chain depth).
fn mixed_corpus() -> Vec<u8> {
    let mut state: u32 = 0xC0FFEE_u32;
    let mut out = Vec::with_capacity(80 * 1024);
    let alphabet = b"abcdef";
    let phrases: &[&[u8]] = &[
        b"the_quick_brown_fox_jumps_over_the_lazy_dog_xxxxxxxxxxxxxxxxxxxxxxxx",
        b"lorem_ipsum_dolor_sit_amet_consectetur_adipiscing_elit_yyyyyyyyyyyyyy",
        b"compcol_streaming_codec_test_corpus_for_level_differentiation_zzzzz",
    ];
    let mut phrase_idx = 0usize;
    while out.len() < 64 * 1024 {
        for _ in 0..64 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.push(alphabet[(state as usize) % alphabet.len()]);
        }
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
    let mut enc = Encoder::with_config(EncoderConfig { level });
    encode_chunked(&mut enc, input, 4096, 4096)
}

#[test]
fn round_trip_level_0() {
    for input in [
        &b""[..],
        b"hello world",
        &b"abcabcabcabcabc".repeat(100)[..],
    ] {
        let mut enc = Encoder::with_config(EncoderConfig { level: 0 });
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
        let mut enc = Encoder::with_config(EncoderConfig { level: 9 });
        let encoded = encode_chunked(&mut enc, input, 4096, 4096);
        let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
        assert_eq!(decoded, input);
    }
}

#[test]
fn level_9_no_worse_than_level_0_on_compressible_corpus() {
    // The whole point of having levels: max-effort must produce output at
    // least as small as min-effort on a realistic corpus. The level is
    // wired into our LZMA2 chunk encoder's match-finder tuning, so we
    // expect a measurable difference here.
    let input = mixed_corpus();
    let lo = encode_at_level(&input, 0);
    let hi = encode_at_level(&input, 9);
    assert!(
        hi.len() <= lo.len(),
        "level 9 ({} bytes) was bigger than level 0 ({} bytes)",
        hi.len(),
        lo.len(),
    );
    // Both must roundtrip.
    assert_eq!(decode_chunked(&lo, 4096, 4096).unwrap(), input);
    assert_eq!(decode_chunked(&hi, 4096, 4096).unwrap(), input);
}

#[test]
fn out_of_range_level_is_clamped() {
    // Level 250 should snap to 9 and still roundtrip; level 0 is the legal
    // floor so it also roundtrips cleanly.
    let input = b"the rain in spain falls mainly on the plain";
    let mut enc_lo = Encoder::with_config(EncoderConfig { level: 0 });
    let enc_lo_out = encode_chunked(&mut enc_lo, input, 4096, 4096);
    assert_eq!(decode_chunked(&enc_lo_out, 4096, 4096).unwrap(), input);
    let mut enc_hi = Encoder::with_config(EncoderConfig { level: 250 });
    let enc_hi_out = encode_chunked(&mut enc_hi, input, 4096, 4096);
    assert_eq!(decode_chunked(&enc_hi_out, 4096, 4096).unwrap(), input);
}

// ─── reset / reuse ──────────────────────────────────────────────────────

#[test]
fn reset_preserves_level_and_allows_reuse() {
    let input_a = b"alpha alpha alpha alpha alpha".as_slice();
    let input_b = b"bravo bravo bravo bravo bravo".as_slice();

    let mut enc = Encoder::with_config(EncoderConfig { level: 9 });
    let encoded_a = encode_chunked(&mut enc, input_a, 4096, 4096);
    enc.reset();
    let encoded_b = encode_chunked(&mut enc, input_b, 4096, 4096);

    assert_eq!(decode_chunked(&encoded_a, 4096, 4096).unwrap(), input_a);
    assert_eq!(decode_chunked(&encoded_b, 4096, 4096).unwrap(), input_b);

    // After reset, a level-9 encoder must still be level-9.
    let mut fresh = Encoder::with_config(EncoderConfig { level: 9 });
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

// ─── error path tests ──────────────────────────────────────────────────

#[test]
fn bad_magic_rejected() {
    let stream = [0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x01]; // last byte wrong
    let mut dec = Decoder::new();
    let mut buf = [0u8; 16];
    let err = dec.decode(&stream, &mut buf).unwrap_err();
    assert_eq!(err, Error::BadHeader);
}

#[test]
fn truncated_stream_rejected() {
    let mut encoded = encode_all(b"some payload");
    encoded.truncate(encoded.len() - 4);
    let err = decode_chunked(&encoded, 1024, 1024).unwrap_err();
    assert_eq!(err, Error::UnexpectedEnd);
}

#[test]
fn corrupted_check_rejected() {
    let input = b"checksum me please";
    let mut encoded = encode_all(input);
    let mid = encoded.len() / 2;
    encoded[mid] ^= 0x01;
    let err = decode_chunked(&encoded, 1024, 1024).unwrap_err();
    assert!(
        matches!(
            err,
            Error::ChecksumMismatch | Error::Corrupt | Error::Unsupported | Error::TrailerMismatch
        ),
        "unexpected error variant: {:?}",
        err
    );
}

// ─── algorithm-trait entry points ───────────────────────────────────────

#[test]
fn algorithm_encoder_decoder_round_trip() {
    let mut enc = <Xz as Algorithm>::encoder();
    let mut dec = <Xz as Algorithm>::decoder();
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
        if p.written == 0 {
            panic!("encoder finish stalled");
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
    // Flush any output buffered from a partial compressed chunk.
    loop {
        let (p, _status) = dec.decode(&[], &mut buf).unwrap();
        decoded.extend_from_slice(&buf[..p.written]);
        if p.written == 0 {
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
    let mut enc_lo = <Xz as Algorithm>::encoder_with(EncoderConfig { level: 0 });
    let mut enc_hi = <Xz as Algorithm>::encoder_with(EncoderConfig { level: 9 });
    let lo = encode_chunked(&mut enc_lo, &input, 4096, 4096);
    let hi = encode_chunked(&mut enc_hi, &input, 4096, 4096);
    assert!(
        hi.len() <= lo.len(),
        "encoder_with(level=9) was bigger than encoder_with(level=0)"
    );
    assert_eq!(decode_chunked(&lo, 4096, 4096).unwrap(), input);
    assert_eq!(decode_chunked(&hi, 4096, 4096).unwrap(), input);
}

// ─── cross-validation with system `xz` (if installed) ──────────────────

fn tool_available(cmd: &str) -> bool {
    Command::new(cmd)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn pipe_through(cmd: &str, args: &[&str], stdin_data: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut child = Command::new(cmd)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // Feed stdin from a dedicated thread while the parent drains stdout, so a
    // payload larger than the OS pipe buffer (~64 KiB) can't deadlock both ends
    // — the same pattern the bench harness uses.
    let mut stdin = child.stdin.take().unwrap();
    let data = stdin_data.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&data);
        // Drop `stdin` to send EOF.
    });
    let out = child.wait_with_output()?;
    let _ = writer.join();
    if !out.status.success() {
        return Err(std::io::Error::other(format!(
            "{} {:?} exited {:?}: {}",
            cmd,
            args,
            out.status,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(out.stdout)
}

#[test]
fn our_encode_then_system_xz_decode() {
    if !tool_available("xz") {
        println!("skipping: xz not installed");
        return;
    }
    for (label, input) in [
        ("empty", Vec::new()),
        ("short", b"hello xz world".to_vec()),
        ("medium", b"Lorem ipsum dolor sit amet. ".repeat(200)),
        ("two_chunks", vec![0xCDu8; 70_000]),
        // Highly compressible input spanning many 64 KiB chunks: every
        // continuation chunk is a `0x80` (no state/props reset), so the
        // adaptive model carries across all of them. Native `xz` must accept
        // that continuation framing.
        (
            "many_chunks_compressible",
            b"Lorem ipsum dolor sit amet, consectetur adipiscing elit. ".repeat(40_000),
        ),
        // Many chunks of incompressible data: forces uncompressed-fallback
        // chunks interleaved with state-reset (`0xC0`) compressed chunks.
        ("many_chunks_random", {
            let mut v = Vec::with_capacity(600_000);
            let mut s: u32 = 0x1234_5678;
            while v.len() < 600_000 {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                v.push((s >> 16) as u8);
            }
            v
        }),
    ] {
        let encoded = encode_all(&input);
        match pipe_through("xz", &["-d", "-c"], &encoded) {
            Ok(decoded) => assert_eq!(decoded, input, "{}: system xz decoded wrong", label),
            Err(e) => panic!("{}: system xz failed: {}", label, e),
        }
    }
}

#[test]
fn system_xz_encode_then_our_decode_small() {
    if !tool_available("xz") {
        println!("skipping: xz not installed");
        return;
    }
    for input in [
        b"".to_vec(),
        b"hello".to_vec(),
        b"a".to_vec(),
        b"the quick brown fox jumps over".to_vec(),
    ] {
        let encoded = match pipe_through("xz", &["-c", "-z"], &input) {
            Ok(v) => v,
            Err(e) => {
                println!("skipping case (xz failed): {}", e);
                continue;
            }
        };
        match decode_chunked(&encoded, 1024, 1024) {
            Ok(decoded) => assert_eq!(decoded, input),
            Err(e) => panic!(
                "our decoder failed for system-xz output ({:?}): {:?}",
                input, e
            ),
        }
    }
}

// ─── factory lookup ─────────────────────────────────────────────────────

#[cfg(feature = "factory")]
mod factory {
    use compcol::Status;
    use compcol::factory;

    #[test]
    fn lookup_known() {
        assert!(factory::encoder_by_name("xz").is_some());
        assert!(factory::decoder_by_name("xz").is_some());
    }

    #[test]
    fn names_contains_xz() {
        assert!(factory::names().contains(&"xz"));
    }

    #[test]
    fn boxed_round_trip() {
        let mut enc = factory::encoder_by_name("xz").unwrap();
        let mut dec = factory::decoder_by_name("xz").unwrap();
        let input = b"hello hello hello world world world!";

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
                panic!("encoder finish stalled");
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
        loop {
            let (p, _status) = dec.decode(&[], &mut buf).unwrap();
            decoded.extend_from_slice(&buf[..p.written]);
            if p.written == 0 {
                break;
            }
        }
        let (_, status) = dec.finish(&mut buf).unwrap();
        assert!(matches!(status, Status::StreamEnd));
        assert_eq!(&decoded[..], input);
    }
}

/// Bytes after the Stream Footer that are neither Stream Padding nor another
/// Stream (e.g. a following file) belong to the caller: `decode` must not
/// report them as consumed, whatever the input chunking.
#[test]
fn trailing_bytes_after_footer_are_not_consumed() {
    let input = b"hello hello hello trailing-data test".repeat(50);
    let mut stream = encode_all(&input);
    let stream_len = stream.len();
    stream.extend_from_slice(b"NEXT-FILE-DATA");
    for in_chunk in [1usize, 5, 13, stream.len()] {
        let mut dec = Xz::decoder();
        let mut out = vec![0u8; 1 << 16];
        let mut decoded = Vec::new();
        let mut pos = 0;
        loop {
            let end = (pos + in_chunk).min(stream.len());
            let (p, status) = dec.decode(&stream[pos..end], &mut out).unwrap();
            decoded.extend_from_slice(&out[..p.written]);
            pos += p.consumed;
            if status == Status::StreamEnd {
                break;
            }
            assert!(p.consumed > 0 || p.written > 0, "stalled at {pos}");
        }
        assert_eq!(decoded, input);
        assert_eq!(pos, stream_len, "in_chunk={in_chunk}");
    }
}

// ─── flush ──────────────────────────────────────────────────────────────

/// Feed all of `input` through `enc.encode`, draining via `out_chunk`-byte
/// buffers, and append what it emits to `wire`.
fn flush_test_encode(enc: &mut Encoder, input: &[u8], out_chunk: usize, wire: &mut Vec<u8>) {
    let mut buf = vec![0u8; out_chunk];
    let mut consumed = 0;
    loop {
        let (p, status) = enc.encode(&input[consumed..], &mut buf).unwrap();
        wire.extend_from_slice(&buf[..p.written]);
        consumed += p.consumed;
        match status {
            Status::InputEmpty if consumed == input.len() => break,
            Status::InputEmpty | Status::OutputFull => {}
            Status::StreamEnd => panic!("encode returned StreamEnd"),
        }
    }
}

/// Drive `enc.flush(mode)` until it reports `InputEmpty`, re-calling on
/// `OutputFull` as the trait requires.
fn flush_test_flush(enc: &mut Encoder, mode: Flush, out_chunk: usize, wire: &mut Vec<u8>) {
    let mut buf = vec![0u8; out_chunk];
    for _ in 0..10_000_000 {
        let (p, status) = enc.flush(&mut buf, mode).unwrap();
        wire.extend_from_slice(&buf[..p.written]);
        match status {
            Status::InputEmpty => return,
            Status::OutputFull => {}
            Status::StreamEnd => panic!("flush returned StreamEnd"),
        }
    }
    panic!("flush never completed");
}

fn flush_test_finish(enc: &mut Encoder, out_chunk: usize, wire: &mut Vec<u8>) {
    let mut buf = vec![0u8; out_chunk];
    loop {
        let (p, status) = enc.finish(&mut buf).unwrap();
        wire.extend_from_slice(&buf[..p.written]);
        if status == Status::StreamEnd {
            return;
        }
    }
}

/// Decode a stream cut short at a flush point: `decode` only, never
/// `finish` (the stream is deliberately unterminated).
fn decode_prefix(wire: &[u8]) -> Vec<u8> {
    let mut dec = Decoder::new();
    let mut out = Vec::new();
    let mut buf = vec![0u8; 1 << 16];
    let mut consumed = 0;
    loop {
        let (p, _) = dec.decode(&wire[consumed..], &mut buf).unwrap();
        out.extend_from_slice(&buf[..p.written]);
        consumed += p.consumed;
        if p.consumed == 0 && p.written == 0 {
            return out;
        }
    }
}

/// Encode `flush_segments()` with a `mode` flush after each, checking after
/// every flush that the bytes emitted so far decode to everything given so
/// far. Returns the finished stream and the concatenated input.
fn flush_after_each_segment(mode: Flush, out_chunk: usize) -> (Vec<u8>, Vec<u8>) {
    let mut enc = Encoder::new();
    let mut wire = Vec::new();
    let mut given = Vec::new();
    for seg in flush_segments() {
        flush_test_encode(&mut enc, &seg, out_chunk, &mut wire);
        given.extend_from_slice(&seg);
        flush_test_flush(&mut enc, mode, out_chunk, &mut wire);
        let got = decode_prefix(&wire);
        assert!(
            got == given,
            "{mode:?} flush after {} bytes: decoded {} bytes from the prefix",
            given.len(),
            got.len()
        );
        // A second flush with nothing new pending emits nothing.
        let before = wire.len();
        flush_test_flush(&mut enc, mode, out_chunk, &mut wire);
        assert_eq!(wire.len(), before, "empty {mode:?} flush emitted bytes");
    }
    flush_test_finish(&mut enc, out_chunk, &mut wire);
    assert_eq!(decode_chunked(&wire, 4096, 4096).unwrap(), given);
    (wire, given)
}

#[test]
fn sync_flush_makes_everything_given_decodable() {
    flush_after_each_segment(Flush::Sync, 4096);
}

#[test]
fn full_flush_makes_everything_given_decodable() {
    flush_after_each_segment(Flush::Full, 4096);
}

#[test]
fn flush_with_one_byte_output_buffer() {
    flush_after_each_segment(Flush::Sync, 1);
    flush_after_each_segment(Flush::Full, 1);
}

/// After a `Sync` flush, repeated data back-references the pre-flush bytes
/// and costs almost nothing; after a `Full` flush it must be encoded from
/// scratch.
#[test]
fn full_flush_drops_history_sync_keeps_it() {
    let text = flush_text(20_000);
    let tail_size = |mode: Flush| {
        let mut enc = Encoder::new();
        let mut wire = Vec::new();
        flush_test_encode(&mut enc, &text, 4096, &mut wire);
        flush_test_flush(&mut enc, mode, 4096, &mut wire);
        let mark = wire.len();
        flush_test_encode(&mut enc, &text, 4096, &mut wire);
        flush_test_flush(&mut enc, Flush::Sync, 4096, &mut wire);
        let tail = wire.len() - mark;
        flush_test_finish(&mut enc, 4096, &mut wire);
        let mut expect = text.clone();
        expect.extend_from_slice(&text);
        assert_eq!(decode_chunked(&wire, 4096, 4096).unwrap(), expect);
        tail
    };
    let sync_tail = tail_size(Flush::Sync);
    let full_tail = tail_size(Flush::Full);
    assert!(sync_tail < 100, "sync tail {sync_tail} bytes");
    assert!(
        full_tail > 10 * sync_tail,
        "full tail {full_tail} bytes vs sync tail {sync_tail}"
    );
}

/// `-d -c` on a stream cut at each flush point writes out everything given
/// before that flush (then complains about the truncated stream), and the
/// finished stream decodes cleanly.
fn check_flushes_with_system_tool(cmd: &str, mode: Flush) {
    let mut enc = Encoder::new();
    let mut wire = Vec::new();
    let mut given = Vec::new();
    for seg in flush_segments() {
        flush_test_encode(&mut enc, &seg, 4096, &mut wire);
        given.extend_from_slice(&seg);
        flush_test_flush(&mut enc, mode, 4096, &mut wire);
        let out = run_tool(cmd, &["-d", "-c"], &wire);
        assert!(
            out.stdout == given,
            "{cmd} -dc on a stream cut at a {mode:?} flush after {} bytes wrote {} bytes",
            given.len(),
            out.stdout.len()
        );
    }
    flush_test_finish(&mut enc, 4096, &mut wire);
    let out = run_tool(cmd, &["-d", "-c"], &wire);
    assert!(
        out.status.success(),
        "{cmd} -d rejected the {mode:?}-flushed stream"
    );
    assert!(
        out.stdout == given,
        "{cmd} -d decoded the {mode:?}-flushed stream wrong"
    );
}

/// Run `cmd args` with `stdin_data` on stdin; returns its output whatever
/// the exit status.
fn run_tool(cmd: &str, args: &[&str], stdin_data: &[u8]) -> std::process::Output {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new(cmd)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let data = stdin_data.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&data);
    });
    let out = child.wait_with_output().unwrap();
    let _ = writer.join();
    out
}

fn flush_words(n: usize, seed: u32) -> Vec<u8> {
    const WORDS: [&[u8]; 8] = [
        b"alpha ",
        b"beta ",
        b"gamma ",
        b"delta ",
        b"epsilon ",
        b"zeta ",
        b"eta ",
        b"theta ",
    ];
    let mut x = seed;
    let mut out = Vec::with_capacity(n + 8);
    while out.len() < n {
        x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        out.extend_from_slice(WORDS[((x >> 16) & 7) as usize]);
    }
    out.truncate(n);
    out
}

fn flush_noise(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 16) as u8
        })
        .collect()
}

/// Segments fed between flushes: tiny, compressible, incompressible, and
/// one longer than the encoder's 1 MiB chunk lookahead so a flush lands
/// after a full chunk has already gone out.
fn flush_segments() -> Vec<Vec<u8>> {
    vec![
        b"x".to_vec(),
        flush_words(100, 1),
        flush_words(5_000, 2),
        flush_noise(3_000, 3),
        flush_words(1_200_000, 4),
        b"tail".to_vec(),
        flush_words(70_000, 5),
    ]
}

/// Incompressible on its own, so a second copy is cheap only when it can
/// back-reference the first.
fn flush_text(n: usize) -> Vec<u8> {
    flush_noise(n, 11)
}

#[test]
fn flushes_interoperate_with_system_xz() {
    if !tool_available("xz") {
        println!("skipping: xz not installed");
        return;
    }
    check_flushes_with_system_tool("xz", Flush::Sync);
    check_flushes_with_system_tool("xz", Flush::Full);
}

/// Both parsers (greedy at level 0, optimal above) must keep matches and
/// repeat distances on the post-reset side of a `Full` flush, including
/// right at the reset point where the window is empty.
#[test]
fn full_flush_at_greedy_and_optimal_levels() {
    let text = flush_words(30_000, 9);
    let noise = flush_noise(500, 1);
    for level in [0, 1, 6, 9] {
        let mut enc = Encoder::with_config(EncoderConfig { level });
        let mut wire = Vec::new();
        let mut given = Vec::new();
        for seg in [&text[..], &text[..7], &text[..], &noise[..], &text[..]] {
            flush_test_encode(&mut enc, seg, 4096, &mut wire);
            given.extend_from_slice(seg);
            flush_test_flush(&mut enc, Flush::Full, 4096, &mut wire);
            assert!(decode_prefix(&wire) == given, "level {level}");
        }
        flush_test_finish(&mut enc, 4096, &mut wire);
        assert_eq!(
            decode_chunked(&wire, 4096, 4096).unwrap(),
            given,
            "level {level}"
        );
        if tool_available("xz") {
            let out = run_tool("xz", &["-d", "-c"], &wire);
            assert!(out.status.success() && out.stdout == given, "level {level}");
        }
    }
}

// ─── Block Check kinds ──────────────────────────────────────────────────

/// `printf 'hello xz check\n' | xz --check=crc64` (xz-utils 5.8).
const HELLO_CRC64_XZ: [u8; 80] = [
    0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00, 0x00, 0x04, 0xe6, 0xd6, 0xb4, 0x46, 0x04, 0xc0, 0x13, 0x0f,
    0x21, 0x01, 0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6e, 0xf9, 0xff, 0xe9,
    0x01, 0x00, 0x0e, 0x68, 0x65, 0x6c, 0x6c, 0x6f, 0x20, 0x78, 0x7a, 0x20, 0x63, 0x68, 0x65, 0x63,
    0x6b, 0x0a, 0x00, 0x00, 0x41, 0xd7, 0x58, 0x5c, 0x59, 0x9c, 0xfc, 0x20, 0x00, 0x01, 0x2f, 0x0f,
    0xd7, 0x90, 0x25, 0xa2, 0x1f, 0xb6, 0xf3, 0x7d, 0x01, 0x00, 0x00, 0x00, 0x00, 0x04, 0x59, 0x5a,
];

/// `printf 'hello xz check\n' | xz --check=sha256` (xz-utils 5.8).
const HELLO_SHA256_XZ: [u8; 104] = [
    0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00, 0x00, 0x0a, 0xe1, 0xfb, 0x0c, 0xa1, 0x04, 0xc0, 0x13, 0x0f,
    0x21, 0x01, 0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6e, 0xf9, 0xff, 0xe9,
    0x01, 0x00, 0x0e, 0x68, 0x65, 0x6c, 0x6c, 0x6f, 0x20, 0x78, 0x7a, 0x20, 0x63, 0x68, 0x65, 0x63,
    0x6b, 0x0a, 0x00, 0x00, 0xa8, 0xcd, 0x89, 0x31, 0x65, 0xd1, 0xe1, 0x9e, 0x28, 0x68, 0x2f, 0x7d,
    0xb4, 0x9a, 0x1a, 0xfd, 0x77, 0x64, 0xb7, 0xed, 0xac, 0x93, 0x22, 0x09, 0xa4, 0xe5, 0xed, 0x05,
    0x45, 0x1c, 0xf2, 0x8d, 0x00, 0x01, 0x47, 0x0f, 0x78, 0x71, 0x01, 0x0f, 0x18, 0x9b, 0x4b, 0x9a,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x59, 0x5a,
];

/// Offset of the 8-byte CRC64 / 32-byte SHA-256 Check in the fixtures above.
const HELLO_CHECK_OFFSET: usize = 52;

#[test]
fn crc64_and_sha256_checks_verified() {
    for (label, fixture, check_len) in [
        ("crc64", &HELLO_CRC64_XZ[..], 8),
        ("sha256", &HELLO_SHA256_XZ[..], 32),
    ] {
        for chunk in [1, 7, fixture.len()] {
            let out = decode_chunked(fixture, chunk, 3).unwrap();
            assert_eq!(out, b"hello xz check\n", "{label} chunk {chunk}");
        }
        // Flip one bit in each byte of the Check field in turn.
        for i in 0..check_len {
            let mut bad = fixture.to_vec();
            bad[HELLO_CHECK_OFFSET + i] ^= 0x10;
            assert_eq!(
                decode_chunked(&bad, 4096, 4096).unwrap_err(),
                Error::ChecksumMismatch,
                "{label} check byte {i}"
            );
        }
        // Corrupt the payload of the stored LZMA2 chunk: the container is
        // still well-formed, only the Check catches it.
        let mut bad = fixture.to_vec();
        bad[40] ^= 0x01;
        assert_eq!(
            decode_chunked(&bad, 4096, 4096).unwrap_err(),
            Error::ChecksumMismatch,
            "{label} payload"
        );
    }
}

/// Bitwise CRC-32, for patching the fixtures' header/footer CRCs.
fn test_crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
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

/// Rewrite the check ID in a Stream's header and footer flags, fixing both
/// CRCs. The Check field size must stay the same.
fn set_check_id(stream: &mut [u8], id: u8) {
    stream[7] = id;
    let crc = test_crc32(&stream[6..8]);
    stream[8..12].copy_from_slice(&crc.to_le_bytes());
    let n = stream.len();
    stream[n - 3] = id;
    let crc = test_crc32(&stream[n - 8..n - 2]);
    stream[n - 12..n - 8].copy_from_slice(&crc.to_le_bytes());
}

/// Reserved check IDs still define the Check field size; like liblzma by
/// default (and `xz -d`, which only warns), decode and skip the field.
#[test]
fn reserved_check_id_is_skipped_unverified() {
    let input = b"reserved check id ".repeat(30);
    let mut stream = encode_all(&input);
    // Our encoder writes CRC32 (4 bytes); 0x02 and 0x03 share that size.
    for id in [0x02, 0x03] {
        set_check_id(&mut stream, id);
        assert_eq!(decode_chunked(&stream, 4096, 4096).unwrap(), input);
        if tool_available("xz") {
            let out = run_tool("xz", &["-d", "-c", "-q", "-q"], &stream);
            assert_eq!(out.stdout, input, "xz -d check id {id:#x}");
        }
    }
    // A non-zero reserved bit in the Stream Flags is still unsupported.
    set_check_id(&mut stream, 0x11);
    assert_eq!(
        decode_chunked(&stream, 4096, 4096).unwrap_err(),
        Error::Unsupported
    );
}

#[test]
fn system_xz_checks_decode() {
    if !tool_available("xz") {
        println!("skipping: xz not installed");
        return;
    }
    let input = mixed_corpus();
    for check in ["none", "crc32", "crc64", "sha256"] {
        let arg = format!("--check={check}");
        // A small block size makes several Blocks, so the Check is verified
        // (and restarted) per Block.
        let encoded =
            pipe_through("xz", &["-c", "-z", &arg, "--block-size=50000"], &input).unwrap();
        for chunk in [997, encoded.len()] {
            assert_eq!(
                decode_chunked(&encoded, chunk, 4096).unwrap(),
                input,
                "{check} chunk {chunk}"
            );
        }
    }
}

// ─── concatenated Streams and Stream Padding ────────────────────────────

/// Decode `wire` fed in `in_chunk`-byte slices through a small output
/// buffer, then `finish` unless `decode` already reported the end. Returns
/// the output, how many input bytes the decoder consumed, and whether
/// `decode` itself answered `StreamEnd`.
///
/// The contiguous calls, given the same input pieces, must decode the same
/// or fail the same.
fn decode_tracking(wire: &[u8], in_chunk: usize) -> Result<(Vec<u8>, usize, bool), Error> {
    let result = decode_tracking_streaming(wire, in_chunk);
    let got = decode_contiguous(wire, in_chunk, 0, (777, 8));
    assert!(
        got == result.as_ref().map(|r| r.0.clone()).map_err(|e| *e),
        "contiguous (in {in_chunk}): {:?}",
        got.as_ref().map(|v| v.len())
    );
    result
}

fn decode_tracking_streaming(
    wire: &[u8],
    in_chunk: usize,
) -> Result<(Vec<u8>, usize, bool), Error> {
    let mut dec = Decoder::new();
    let mut out = Vec::new();
    let mut buf = [0u8; 777];
    let mut pos = 0;
    while pos < wire.len() {
        let end = (pos + in_chunk).min(wire.len());
        let (p, status) = dec.decode(&wire[pos..end], &mut buf)?;
        out.extend_from_slice(&buf[..p.written]);
        pos += p.consumed;
        match status {
            Status::StreamEnd => return Ok((out, pos, true)),
            Status::InputEmpty | Status::OutputFull => {}
        }
    }
    loop {
        let (p, status) = dec.finish(&mut buf)?;
        out.extend_from_slice(&buf[..p.written]);
        if status == Status::StreamEnd {
            return Ok((out, pos, false));
        }
        assert!(p.written > 0, "finish stalled");
    }
}

#[test]
fn concatenated_streams_and_padding_decode_as_one() {
    let a = b"first stream ".repeat(40);
    let b = mixed_corpus();
    let c = b"".to_vec();
    let (sa, sb, sc) = (encode_all(&a), encode_all(&b), encode_all(&c));
    let pad = |n: usize| vec![0u8; n];
    let want: Vec<u8> = [&a[..], &b[..], &c[..]].concat();
    for wire in [
        [&sa[..], &sb[..], &sc[..]].concat(),
        [&sa[..], &pad(4), &sb[..], &pad(12), &sc[..]].concat(),
        [&sa[..], &sb[..], &sc[..], &pad(8)].concat(),
        [&sa[..], &pad(4), &sb[..], &pad(4), &sc[..], &pad(4)].concat(),
    ] {
        for in_chunk in [1, 3, 4096, wire.len()] {
            // Input ending exactly at a Stream boundary (or after padding)
            // leaves the question "another Stream?" open: `decode` keeps
            // waiting and `finish` settles it.
            let (out, consumed, ended_in_decode) = decode_tracking(&wire, in_chunk).unwrap();
            assert_eq!(out, want, "in_chunk {in_chunk}");
            assert_eq!(consumed, wire.len(), "in_chunk {in_chunk}");
            assert!(!ended_in_decode, "in_chunk {in_chunk}");
        }
        if tool_available("xz") {
            let out = run_tool("xz", &["-d", "-c"], &wire);
            assert!(out.status.success(), "xz -d rejected the test wire");
            assert_eq!(out.stdout, want);
        }
    }
}

#[test]
fn stream_padding_not_multiple_of_four_rejected() {
    let a = b"padding".repeat(9);
    let s = encode_all(&a);
    for wire in [
        // Between Streams.
        [&s[..], &[0u8; 3], &s[..]].concat(),
        [&s[..], &[0u8; 5], &s[..]].concat(),
        // After the last Stream.
        [&s[..], &[0u8; 1]].concat(),
        [&s[..], &[0u8; 6]].concat(),
        // Before bytes that are not a Stream.
        [&s[..], &[0u8; 2], b"junk"].concat(),
    ] {
        for in_chunk in [1, 5, wire.len()] {
            assert_eq!(
                decode_tracking(&wire, in_chunk).unwrap_err(),
                Error::Corrupt,
                "len {} in_chunk {in_chunk}",
                wire.len()
            );
        }
        if tool_available("xz") {
            let out = run_tool("xz", &["-d", "-c"], &wire);
            assert!(!out.status.success(), "xz -d accepted bad padding");
        }
    }
}

/// Bytes after the last Stream (and its padding) that are not another
/// Stream end the data: `decode` answers `StreamEnd` and leaves them
/// unconsumed.
#[test]
fn trailing_garbage_after_concatenated_streams() {
    let a = b"alpha ".repeat(20);
    let b = b"beta ".repeat(30);
    let (sa, sb) = (encode_all(&a), encode_all(&b));
    let want = [&a[..], &b[..]].concat();
    for (xz_len, wire, partial_magic) in [
        (
            sa.len() + sb.len(),
            [&sa[..], &sb[..], b"GARBAGE"].concat(),
            false,
        ),
        (
            sa.len() + 4 + sb.len() + 8,
            [&sa[..], &[0; 4], &sb[..], &[0; 8], b"\x01\x00\x00\x00"].concat(),
            false,
        ),
        // A partial Stream Header magic that then diverges is not a Stream.
        (
            sa.len() + sb.len(),
            [&sa[..], &sb[..], &[0xFD, 0x37, 0x7A, 0x00, 0x00, 0x00]].concat(),
            true,
        ),
    ] {
        for in_chunk in [1, 2, 7, wire.len()] {
            let (out, consumed, ended_in_decode) = decode_tracking(&wire, in_chunk).unwrap();
            assert_eq!(out, want, "in_chunk {in_chunk}");
            assert!(ended_in_decode, "in_chunk {in_chunk}");
            // The bytes of a partial magic that arrived in earlier calls
            // were already buffered; the ones in the call that found the
            // end are handed back.
            if partial_magic && in_chunk < wire.len() {
                assert!(consumed >= xz_len && consumed < wire.len());
            } else {
                assert_eq!(consumed, xz_len, "in_chunk {in_chunk}");
            }
        }
    }
    // Input ending inside a magic prefix is not a Stream either: `finish`
    // ends the data cleanly.
    let wire = [&sa[..], &[0xFD, 0x37]].concat();
    for in_chunk in [1, wire.len()] {
        let (out, _, ended_in_decode) = decode_tracking(&wire, in_chunk).unwrap();
        assert_eq!(out, a);
        assert!(!ended_in_decode);
    }
}

#[test]
fn system_xz_concatenated_streams_decode() {
    if !tool_available("xz") {
        println!("skipping: xz not installed");
        return;
    }
    let parts = [
        (b"one ".repeat(1000), "--check=crc64"),
        (mixed_corpus(), "--check=sha256"),
        (Vec::new(), "--check=none"),
        (b"four".to_vec(), "--check=crc32"),
    ];
    let mut wire = Vec::new();
    let mut want = Vec::new();
    for (data, check) in &parts {
        wire.extend(pipe_through("xz", &["-c", "-z", check], data).unwrap());
        wire.extend_from_slice(&[0; 4]);
        want.extend_from_slice(data);
    }
    for in_chunk in [13, 4096, wire.len()] {
        let (out, consumed, _) = decode_tracking(&wire, in_chunk).unwrap();
        assert_eq!(out, want, "in_chunk {in_chunk}");
        assert_eq!(consumed, wire.len());
    }
}

// ─── filter chains (Delta / BCJ before LZMA2) ───────────────────────────

/// Bytes biased towards the opcodes every BCJ converter looks for (x86
/// E8/E9 with 00/FF operands, ARM/Thumb/ARM64 BL, PowerPC `bl`, SPARC
/// `call`, RISC-V JAL/AUIPC, IA-64 templates), so each filter really
/// rewrites operands, mixed with plain noise.
fn branchy_corpus(len: usize, seed: u32) -> Vec<u8> {
    const HOT: [u8; 16] = [
        0x00, 0xFF, 0xE8, 0xE9, 0xEB, 0x94, 0x48, 0x40, 0xF0, 0xF8, 0xEF, 0x17, 0x90, 0x10, 0x01,
        0x97,
    ];
    let mut s = seed;
    let mut v = Vec::with_capacity(len);
    while v.len() < len {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let r = (s >> 8) as u8;
        v.push(if s >> 31 == 0 {
            HOT[(r & 15) as usize]
        } else {
            r
        });
    }
    v
}

/// Something with real x86-64 branches in it: the test binary itself.
fn own_code(max: usize) -> Vec<u8> {
    let mut v = std::fs::read("/proc/self/exe").unwrap_or_default();
    v.truncate(max);
    v
}

/// Every xz filter-chain option set exercised below (a `--block-size`
/// makes several Blocks, each restarting the filters).
const FILTER_ARGS: &[&[&str]] = &[
    &["--delta=dist=1", "--lzma2"],
    &["--delta=dist=4", "--lzma2"],
    &["--delta=dist=256", "--lzma2"],
    &["--x86", "--lzma2"],
    &["--x86=start=12345", "--lzma2"],
    &["--powerpc", "--lzma2"],
    &["--powerpc=start=8", "--lzma2"],
    &["--ia64", "--lzma2"],
    &["--ia64=start=4096", "--lzma2"],
    &["--arm", "--lzma2"],
    &["--arm=start=1024", "--lzma2"],
    &["--armthumb", "--lzma2"],
    &["--armthumb=start=6", "--lzma2"],
    &["--sparc", "--lzma2"],
    &["--sparc=start=16", "--lzma2"],
    &["--arm64", "--lzma2"],
    &["--arm64=start=4096", "--lzma2"],
    &["--riscv", "--lzma2"],
    &["--riscv=start=2", "--lzma2"],
    // Longer chains: up to the format's four filters.
    &["--x86", "--delta=dist=2", "--lzma2"],
    &["--delta=dist=3", "--arm64", "--lzma2"],
    &["--x86", "--delta=dist=4", "--arm", "--lzma2"],
    &["--riscv", "--sparc", "--ia64", "--lzma2"],
    &["--x86", "--lzma2", "--block-size=40000"],
    &[
        "--delta=dist=7",
        "--powerpc",
        "--lzma2",
        "--block-size=33333",
    ],
];

#[test]
fn system_xz_filter_chains_decode() {
    if !tool_available("xz") {
        println!("skipping: xz not installed");
        return;
    }
    let mut input = branchy_corpus(150_000, 7);
    input.extend(own_code(200_000));
    // An odd length leaves every BCJ filter a short unconverted tail.
    input.extend_from_slice(&branchy_corpus(13, 9));
    for args in FILTER_ARGS {
        let mut cmd_args = vec!["-c", "-z", "--check=crc64"];
        cmd_args.extend_from_slice(args);
        let encoded = match pipe_through("xz", &cmd_args, &input) {
            Ok(v) => v,
            Err(e) => {
                // Older xz-utils lack ARM64 (5.4) / RISC-V (5.6).
                println!("skipping {args:?}: {e}");
                continue;
            }
        };
        for in_chunk in [1 << 20, 4099, 1] {
            if in_chunk == 1 && encoded.len() > 100_000 && args.len() > 2 {
                continue; // keep the byte-at-a-time pass to the short chains
            }
            let (out, consumed, _) = decode_tracking(&encoded, in_chunk)
                .unwrap_or_else(|e| panic!("{args:?} in_chunk {in_chunk}: {e:?}"));
            assert!(out == input, "{args:?} in_chunk {in_chunk}: output differs");
            assert_eq!(consumed, encoded.len());
        }
        // A one-byte output buffer drains the chain's buffer piecemeal.
        let out = decode_chunked(&encoded, 65_536, 1).unwrap();
        assert!(out == input, "{args:?} out_chunk 1: output differs");

        // The start offset matters (and the filter really rewrote
        // branches): decoding with it zeroed fails the Block Check.
        if let Some(start) = args[0].split("start=").nth(1) {
            let start: u32 = start.parse().unwrap();
            let header_len = (encoded[12] as usize + 1) * 4;
            let mut header = encoded[12..12 + header_len].to_vec();
            let props = [&[4u8][..], &start.to_le_bytes()].concat();
            let at = header
                .windows(5)
                .position(|w| w == props)
                .expect("start offset in Block Header");
            header[at + 1..at + 5].fill(0);
            let patched = with_block_header(&encoded, &header);
            assert_eq!(
                decode_chunked(&patched, 65_536, 65_536).unwrap_err(),
                Error::ChecksumMismatch,
                "{args:?}"
            );
        }
    }
}

/// `printf 'abcdabcdabcd' | xz --delta=dist=4 --lzma2 --check=crc32`: a
/// filter chain fixture that does not need the CLI.
const DELTA4_XZ: [u8; 76] = [
    0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00, 0x00, 0x01, 0x69, 0x22, 0xde, 0x36, 0x04, 0xc1, 0x12, 0x0c,
    0x03, 0x01, 0x03, 0x21, 0x01, 0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7f, 0x9f, 0x62, 0x18,
    0xe0, 0x00, 0x0b, 0x00, 0x0a, 0x5d, 0x00, 0x30, 0x98, 0x88, 0x98, 0x39, 0xa0, 0xa0, 0x60, 0x80,
    0x00, 0x00, 0x00, 0x00, 0xb7, 0xe5, 0xb9, 0xd5, 0x00, 0x01, 0x2a, 0x0c, 0x28, 0x35, 0x5b, 0x46,
    0x90, 0x42, 0x99, 0x0d, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01, 0x59, 0x5a,
];

#[test]
fn delta_filter_chain_fixture() {
    for in_chunk in [1, 5, DELTA4_XZ.len()] {
        assert_eq!(
            decode_chunked(&DELTA4_XZ, in_chunk, 3).unwrap(),
            b"abcdabcdabcd"
        );
    }
}

/// Patch the Block Header (at offset 12) of `stream` with `header` (same
/// length, CRC32 recomputed).
fn with_block_header(stream: &[u8], header: &[u8]) -> Vec<u8> {
    let mut s = stream.to_vec();
    let n = header.len();
    s[12..12 + n].copy_from_slice(header);
    let crc = test_crc32(&s[12..12 + n - 4]);
    s[12 + n - 4..12 + n].copy_from_slice(&crc.to_le_bytes());
    s
}

#[test]
fn invalid_filter_chains_rejected() {
    // Block Header of DELTA4_XZ (20 bytes): size, flags (2 filters, both
    // sizes), the sizes, delta (1-byte props), lzma2 (1-byte props),
    // padding, CRC32. Replacements keep the length and drop the sizes.
    assert_eq!(
        &DELTA4_XZ[12..22],
        &[0x04, 0xc1, 0x12, 0x0c, 0x03, 0x01, 0x03, 0x21, 0x01, 0x16]
    );
    let bad = |body: [u8; 16]| {
        let mut h = body.to_vec();
        h.extend_from_slice(&[0; 4]);
        with_block_header(&DELTA4_XZ, &h)
    };
    for (label, stream) in [
        // LZMA2 not last.
        (
            "lzma2 first",
            bad([
                4, 0x01, 0x21, 0x01, 0x16, 0x03, 0x01, 0x03, 0, 0, 0, 0, 0, 0, 0, 0,
            ]),
        ),
        // Last filter is not LZMA2.
        (
            "delta last",
            bad([4, 0x00, 0x03, 0x01, 0x03, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ),
        // Unknown filter ID.
        (
            "unknown id",
            bad([
                4, 0x01, 0x0C, 0x00, 0x21, 0x01, 0x16, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ]),
        ),
        // Delta with 2-byte properties.
        (
            "delta props",
            bad([
                4, 0x01, 0x03, 0x02, 0x03, 0x00, 0x21, 0x01, 0x16, 0, 0, 0, 0, 0, 0, 0,
            ]),
        ),
        // BCJ with a 2-byte start offset (must be 0 or 4 bytes).
        (
            "bcj props",
            bad([
                4, 0x01, 0x04, 0x02, 0x00, 0x00, 0x21, 0x01, 0x16, 0, 0, 0, 0, 0, 0, 0,
            ]),
        ),
    ] {
        assert_eq!(
            decode_chunked(&stream, 4096, 4096).unwrap_err(),
            Error::Unsupported,
            "{label}"
        );
    }
    // Properties running past the Block Header.
    let stream = bad([
        4, 0x01, 0x03, 0x7F, 0x03, 0x21, 0x01, 0x16, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    assert_eq!(
        decode_chunked(&stream, 4096, 4096).unwrap_err(),
        Error::Corrupt
    );
}

/// The documented loop hands the whole stream to `decode` and then calls
/// `finish` until `StreamEnd`, draining between calls. When the buffer
/// is smaller than what is still pending, `finish` must say `OutputFull`
/// and be callable again, not fail with `UnexpectedEnd`.
#[test]
fn finish_drains_pending_output_through_a_small_buffer() {
    let plain = mixed_corpus();
    let stream = encode_all(&plain);
    let mut cat = stream.clone();
    cat.extend_from_slice(&[0, 0, 0, 0]);
    cat.extend_from_slice(&stream);
    let mut want = plain.clone();
    want.extend_from_slice(&plain);

    // With and without a filter chain: the BCJ stage holds back a tail
    // of its own.
    let mut x86 = None;
    if let Ok(mut child) = Command::new("xz")
        .args(["-c", "--x86", "--lzma2"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
    {
        child.stdin.take().unwrap().write_all(&plain).unwrap();
        x86 = Some(child.wait_with_output().unwrap().stdout);
    }

    let mut cases = vec![(stream, plain.clone()), (cat, want)];
    if let Some(s) = x86 {
        cases.push((s, plain.clone()));
    }
    // xz-utils packs up to 2 MiB of output into one LZMA2 chunk: a few
    // input bytes of zeros leave megabytes pending once all input is in.
    let zeros = vec![0u8; 3 << 20];
    if let Ok(mut child) = Command::new("xz")
        .arg("-c")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
    {
        let mut stdin = child.stdin.take().unwrap();
        let data = zeros.clone();
        let writer = std::thread::spawn(move || stdin.write_all(&data));
        let s = child.wait_with_output().unwrap().stdout;
        writer.join().unwrap().unwrap();
        cases.push((s, zeros));
    }
    for (stream, want) in &cases {
        for out_chunk in [1usize, 7, 4096, 1 << 16] {
            let mut dec = Decoder::new();
            let mut buf = vec![0u8; out_chunk];
            let mut got = Vec::new();
            let mut pos = 0;
            while pos < stream.len() {
                let (p, _) = dec.decode(&stream[pos..], &mut buf).unwrap();
                got.extend_from_slice(&buf[..p.written]);
                pos += p.consumed;
            }
            loop {
                let (p, status) = dec.finish(&mut buf).unwrap();
                got.extend_from_slice(&buf[..p.written]);
                match status {
                    Status::StreamEnd => break,
                    Status::OutputFull => assert!(p.written > 0, "finish stalled"),
                    Status::InputEmpty => panic!("finish returned InputEmpty"),
                }
            }
            assert!(got == *want, "out_chunk {out_chunk}");
        }
    }

    // A truncated stream is still an error once the output has room.
    let short = &cases[0].0[..cases[0].0.len() - 20];
    let mut dec = Decoder::new();
    let mut buf = vec![0u8; 1 << 20];
    let _ = dec.decode(short, &mut buf).unwrap();
    assert_eq!(dec.finish(&mut buf).unwrap_err(), Error::UnexpectedEnd);
}

/// Offset and compressed size of the first LZMA2 chunk in a one-filter
/// stream: after the 12-byte Stream Header and the Block Header, a
/// compressed chunk's header is control, 2 bytes of size, then 2 bytes of
/// compressed size - 1 (and a props byte).
fn first_compressed_chunk(stream: &[u8]) -> (usize, usize) {
    let hdr = (stream[12] as usize + 1) * 4;
    let at = 12 + hdr;
    assert!(stream[at] >= 0x80, "first chunk is not compressed");
    let comp = ((stream[at + 3] as usize) << 8 | stream[at + 4] as usize) + 1;
    let header = if stream[at] >= 0xC0 { 6 } else { 5 };
    (at + header, comp)
}

/// Decoding starts while a compressed chunk is still arriving, as in
/// liblzma: half of the first chunk's bytes already give output. It used
/// to wait for the whole chunk (up to 64 KiB of input, 2 MiB of output).
#[test]
fn compressed_chunk_decodes_as_it_arrives() {
    let plain = mixed_corpus();
    let stream = encode_all(&plain);
    let (start, comp) = first_compressed_chunk(&stream);
    let half = &stream[..start + comp / 2];
    for in_chunk in [1usize, 100, half.len()] {
        let mut dec = Decoder::new();
        let mut buf = vec![0u8; 1 << 17];
        let mut got = Vec::new();
        for piece in half.chunks(in_chunk) {
            let (p, _) = dec.decode(piece, &mut buf).unwrap();
            assert_eq!(p.consumed, piece.len());
            got.extend_from_slice(&buf[..p.written]);
        }
        assert!(
            !got.is_empty(),
            "in_chunk {in_chunk}: no output from half a chunk"
        );
        assert!(plain.starts_with(&got));
    }
    // And the rest of the stream, fed in odd pieces, completes it.
    assert_eq!(decode_chunked(&stream, 333, 1000).unwrap(), plain);
}

/// A stream cut inside a compressed chunk yields every byte the cut-off
/// chunk's complete packets hold, then `UnexpectedEnd` — like `xz -d`,
/// and checked against it when the tool is installed. It used to lose
/// the whole chunk.
#[test]
fn truncated_chunk_yields_what_it_holds() {
    fn decode_cut(cut: &[u8], out_chunk: usize) -> Vec<u8> {
        let mut dec = Decoder::new();
        let mut buf = vec![0u8; out_chunk];
        let mut got = Vec::new();
        let mut pos = 0;
        while pos < cut.len() {
            let (p, _) = dec.decode(&cut[pos..], &mut buf).unwrap();
            got.extend_from_slice(&buf[..p.written]);
            pos += p.consumed;
        }
        loop {
            match dec.finish(&mut buf) {
                Ok((p, status)) => {
                    assert_ne!(status, Status::StreamEnd);
                    got.extend_from_slice(&buf[..p.written]);
                }
                Err(e) => {
                    assert_eq!(e, Error::UnexpectedEnd);
                    return got;
                }
            }
        }
    }

    let plain = mixed_corpus();
    let stream = encode_all(&plain);
    let (start, comp) = first_compressed_chunk(&stream);
    for cut_len in [
        start + 30,
        start + comp / 2,
        start + comp - 1,
        stream.len() / 2,
    ] {
        let cut = &stream[..cut_len];
        let got = decode_cut(cut, 1 << 20);
        assert!(plain.starts_with(&got), "cut {cut_len}");
        // More than the whole chunks before the cut (our encoder's chunks
        // hold 64 KiB each).
        assert!(
            !got.len().is_multiple_of(65536),
            "cut {cut_len}: {} bytes",
            got.len()
        );
        for out_chunk in [1usize, 4096] {
            assert!(
                decode_cut(cut, out_chunk) == got,
                "cut {cut_len}/{out_chunk}"
            );
        }
        if let Ok(mut child) = Command::new("xz")
            .args(["-dc"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            let mut stdin = child.stdin.take().unwrap();
            let data = cut.to_vec();
            let writer = std::thread::spawn(move || stdin.write_all(&data));
            let out = child.wait_with_output().unwrap();
            let _ = writer.join().unwrap();
            assert!(
                out.stdout == got,
                "cut {cut_len}: xz -d {} vs {}",
                out.stdout.len(),
                got.len()
            );
        }
    }
}

/// A truncated stream still ends in `UnexpectedEnd`, but only after
/// `finish` has handed over everything already decoded, whatever the
/// buffer size. It used to fail on the first call, dropping the decoded
/// bytes it had just written: up to a buffer's worth whenever the input
/// stopped right after an LZMA2 chunk whose output was still pending.
#[test]
fn finish_drains_decoded_bytes_before_reporting_truncation() {
    fn decode_truncated(cut: &[u8], out_chunk: usize) -> (Vec<u8>, Error) {
        let mut dec = Decoder::new();
        let mut buf = vec![0u8; out_chunk];
        let mut got = Vec::new();
        let mut pos = 0;
        while pos < cut.len() {
            let (p, _) = dec.decode(&cut[pos..], &mut buf).unwrap();
            got.extend_from_slice(&buf[..p.written]);
            pos += p.consumed;
        }
        let err = loop {
            match dec.finish(&mut buf) {
                Ok((p, status)) => {
                    assert_ne!(status, Status::StreamEnd);
                    assert!(p.written > 0, "finish stalled");
                    got.extend_from_slice(&buf[..p.written]);
                }
                Err(e) => break e,
            }
        };
        (got, err)
    }

    let plain: Vec<u8> = (0..300_000u32)
        .map(|i| (i % 251) as u8 ^ (i >> 9) as u8)
        .collect();
    let stream = encode_all(&plain);
    // Every cut in the tail: after the last chunk, the end marker, the
    // Block Check, inside the Index and the Stream Footer.
    for cut_len in stream.len() - 64..stream.len() {
        let cut = &stream[..cut_len];
        let (want, _) = decode_truncated(cut, 1 << 20);
        assert!(plain.starts_with(&want));
        for out_chunk in [1usize, 7, 4096] {
            let (got, err) = decode_truncated(cut, out_chunk);
            assert_eq!(err, Error::UnexpectedEnd);
            assert!(
                got == want,
                "cut {cut_len}, out_chunk {out_chunk}: {} of {} bytes",
                got.len(),
                want.len()
            );
        }
    }
}

// ─── hand-built containers ──────────────────────────────────────────────

fn test_varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// A one-Block `.xz` Stream with a CRC32 Check. `bh_body` is the Block
/// Header after its size byte (Block Flags, optional sizes, Filter Flags),
/// `lzma2` the Block's compressed data and `plain` what it decodes to (for
/// the Check and the Index).
fn build_xz(bh_body: &[u8], lzma2: &[u8], plain: &[u8]) -> Vec<u8> {
    build_xz_blocks(&[(bh_body, lzma2, plain)])
}

/// A `.xz` Stream with a CRC32 Check made of the given Blocks, each a
/// `(bh_body, lzma2, plain)` as for [`build_xz`].
fn build_xz_blocks(blocks: &[(&[u8], &[u8], &[u8])]) -> Vec<u8> {
    let mut out = stream_header(0x01);
    let mut idx = vec![0u8];
    test_varint(blocks.len() as u64, &mut idx);
    for &(bh_body, lzma2, plain) in blocks {
        let mut bh = vec![0u8];
        bh.extend_from_slice(bh_body);
        while bh.len() % 4 != 0 {
            bh.push(0);
        }
        bh[0] = ((bh.len() + 4) / 4 - 1) as u8;
        let c = test_crc32(&bh);
        bh.extend_from_slice(&c.to_le_bytes());
        let unpadded = bh.len() + lzma2.len() + 4;
        out.extend_from_slice(&bh);
        out.extend_from_slice(lzma2);
        out.resize(out.len() + (4 - unpadded % 4) % 4, 0);
        out.extend_from_slice(&test_crc32(plain).to_le_bytes());
        test_varint(unpadded as u64, &mut idx);
        test_varint(plain.len() as u64, &mut idx);
    }
    while idx.len() % 4 != 0 {
        idx.push(0);
    }
    let c = test_crc32(&idx);
    idx.extend_from_slice(&c.to_le_bytes());
    out.extend_from_slice(&idx);
    let mut body = ((idx.len() / 4 - 1) as u32).to_le_bytes().to_vec();
    body.extend_from_slice(&[0, 1]);
    out.extend_from_slice(&test_crc32(&body).to_le_bytes());
    out.extend_from_slice(&body);
    out.extend_from_slice(b"YZ");
    out
}

/// Check a hand-built Stream against both this decoder (at several input
/// chunkings) and, when installed, `xz -d`: `want` is the plaintext, or
/// `None` when both must reject it (this decoder with `Error::Corrupt`).
fn check_hand_built(label: &str, stream: &[u8], want: Option<&[u8]>) {
    for in_chunk in [1, 3, stream.len()] {
        let got = decode_chunked(stream, in_chunk, 4096);
        match want {
            Some(plain) => assert!(
                got.as_deref() == Ok(plain),
                "{label}, in_chunk {in_chunk}: {:?}",
                got.map(|v| v.len())
            ),
            None => assert!(
                got == Err(Error::Corrupt),
                "{label}, in_chunk {in_chunk}: {:?}",
                got.map(|v| v.len())
            ),
        }
    }
    if tool_available("xz") {
        let out = run_tool("xz", &["-d", "-c"], stream);
        match want {
            Some(plain) => assert!(out.status.success() && out.stdout == plain, "xz: {label}"),
            None => assert!(!out.status.success(), "xz accepts: {label}"),
        }
    }
}

/// The Block Header's optional Compressed Size and Uncompressed Size were
/// parsed and thrown away; a Block that contradicts them is corrupt.
#[test]
fn block_header_sizes_are_verified() {
    // One stored chunk holding "A", then the end marker: 5 bytes of
    // compressed data for 1 byte.
    let lzma2 = [0x01, 0x00, 0x00, b'A', 0x00];
    let header = |comp: Option<u64>, uncomp: Option<u64>| {
        let flags = if comp.is_some() { 0x40 } else { 0 } | if uncomp.is_some() { 0x80 } else { 0 };
        let mut body = vec![flags];
        for v in [comp, uncomp].into_iter().flatten() {
            test_varint(v, &mut body);
        }
        body.extend_from_slice(&[0x21, 0x01, 0x00]);
        build_xz(&body, &lzma2, b"A")
    };
    check_hand_built("no sizes", &header(None, None), Some(b"A"));
    check_hand_built("both right", &header(Some(5), Some(1)), Some(b"A"));
    check_hand_built("compressed right", &header(Some(5), None), Some(b"A"));
    check_hand_built("uncompressed right", &header(None, Some(1)), Some(b"A"));

    check_hand_built("both wrong", &header(Some(1000), Some(2000)), None);
    for comp in [0, 1, 3, 4, 6, 1000, (1 << 63) - 1] {
        check_hand_built("compressed", &header(Some(comp), None), None);
        check_hand_built("compressed", &header(Some(comp), Some(1)), None);
    }
    for uncomp in [0, 2, 1000, (1 << 63) - 1] {
        check_hand_built("uncompressed", &header(None, Some(uncomp)), None);
        check_hand_built("uncompressed", &header(Some(5), Some(uncomp)), None);
    }
}

/// The first LZMA2 chunk of `data` as this crate's encoder writes it — a
/// full-reset compressed chunk — split into its 5 control/size bytes, its
/// properties byte and its LZMA payload. `data` must compress into one
/// chunk.
fn split_first_chunk(data: &[u8]) -> ([u8; 5], u8, Vec<u8>) {
    let stream = encode_all(data);
    let at = 12 + (stream[12] as usize + 1) * 4;
    let c = &stream[at..];
    assert!(c[0] >= 0xE0, "not a full-reset compressed chunk");
    let uncomp = (((c[0] & 0x1F) as usize) << 16 | (c[1] as usize) << 8 | c[2] as usize) + 1;
    assert_eq!(uncomp, data.len());
    let comp = ((c[3] as usize) << 8 | c[4] as usize) + 1;
    assert_eq!(c[6 + comp], 0x00, "end marker after the chunk");
    (
        [c[0], c[1], c[2], c[3], c[4]],
        c[5],
        c[6..6 + comp].to_vec(),
    )
}

/// Block Header body for a plain LZMA2 Block with a 4 MiB dictionary.
const PLAIN_LZMA2_BLOCK: [u8; 4] = [0x00, 0x21, 0x01, 0x14];

/// After a dictionary reset the next compressed chunk must carry new
/// properties (liblzma's `need_properties`): a stored `0x01` chunk followed
/// by a `0x80`/`0xA0` chunk used to be decoded with made-up default
/// properties.
#[test]
fn compressed_chunk_after_dict_reset_needs_properties() {
    let data = b"hello hello hello hello hello hello hello hello ".repeat(20);
    let (head, props, payload) = split_first_chunk(&data);
    let size_bits = head[0] & 0x1F;
    // Four stored bytes keep the payload's position alignment (pb = 2).
    let stored = [0x01, 0x00, 0x03, b'Z', b'Z', b'Z', b'Z'];
    let plain = [b"ZZZZ", &data[..]].concat();
    let chunk = |control: u8, with_props: bool| {
        let mut c = vec![control | size_bits];
        c.extend_from_slice(&head[1..]);
        if with_props {
            c.push(props);
        }
        c.extend_from_slice(&payload);
        c
    };

    // New properties (0xC0) or a full reset (0xE0) after the stored chunk.
    for control in [0xC0, 0xE0] {
        let lzma2 = [&stored[..], &chunk(control, true), &[0x00]].concat();
        let stream = build_xz(&PLAIN_LZMA2_BLOCK, &lzma2, &plain);
        // (0xE0 drops the stored bytes from the dictionary, not the output.)
        check_hand_built("with properties", &stream, Some(&plain));
    }
    // No properties: state reset only (0xA0), or nothing reset (0x80).
    for control in [0xA0, 0x80] {
        let lzma2 = [&stored[..], &chunk(control, false), &[0x00]].concat();
        let stream = build_xz(&PLAIN_LZMA2_BLOCK, &lzma2, &plain);
        check_hand_built("without properties", &stream, None);
    }
    // Properties given once do not survive a later dictionary reset.
    for control in [0xA0, 0x80] {
        let lzma2 = [
            &chunk(0xE0, true)[..],
            &stored,
            &chunk(control, false),
            &[0x00],
        ]
        .concat();
        let plain = [&data[..], b"ZZZZ", &data[..]].concat();
        let stream = build_xz(&PLAIN_LZMA2_BLOCK, &lzma2, &plain);
        check_hand_built("after a later reset", &stream, None);
    }
    // A Block's first chunk must reset the dictionary.
    for control in [0x80, 0xA0, 0xC0] {
        let with_props = control == 0xC0;
        let lzma2 = [&chunk(control, with_props)[..], &[0x00]].concat();
        let stream = build_xz(&PLAIN_LZMA2_BLOCK, &lzma2, &data);
        check_hand_built("first chunk", &stream, None);
    }
    let stream = build_xz(&PLAIN_LZMA2_BLOCK, &[0x02, 0x00, 0x00, b'A', 0x00], b"A");
    check_hand_built("first chunk stored without reset", &stream, None);
}

/// A compressed chunk's payload must be exactly what the range coder
/// reads: once the chunk's output is complete, every compressed byte has
/// been consumed and the coder's `code` is zero (liblzma's
/// `rc_is_finished` plus its Compressed Size check). Up to 64 KiB of
/// arbitrary bytes per chunk used to ride along in a Stream that passed
/// its Check and Index.
#[test]
fn compressed_chunk_must_use_its_whole_payload() {
    let data = b"hello hello hello hello hello hello hello hello ".repeat(20);
    let (head, props, payload) = split_first_chunk(&data);
    let block = |payload: &[u8]| {
        let mut lzma2 = vec![head[0], head[1], head[2]];
        lzma2.push(((payload.len() - 1) >> 8) as u8);
        lzma2.push((payload.len() - 1) as u8);
        lzma2.push(props);
        lzma2.extend_from_slice(payload);
        lzma2.push(0x00);
        build_xz(&PLAIN_LZMA2_BLOCK, &lzma2, &data)
    };
    check_hand_built("as encoded", &block(&payload), Some(&data));

    // Extra bytes inside the chunk, after the LZMA data.
    for slack in [&[0x00][..], &[0x00; 5], &[0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3]] {
        let padded = [&payload[..], slack].concat();
        check_hand_built("slack", &block(&padded), None);
    }
    let padded = [&payload[..], &[0x5A; 60_000]].concat();
    check_hand_built("60 KB of slack", &block(&padded), None);

    // The range coder's final bytes are not padding either: with the last
    // byte changed, the coder does not end on `code == 0`.
    let mut changed = payload.clone();
    *changed.last_mut().unwrap() ^= 0x01;
    check_hand_built("last byte changed", &block(&changed), None);
}

/// A Block running past a size its header declared fails as soon as it
/// does, not at the end of the Block.
#[test]
fn block_header_sizes_fail_early() {
    // 100 stored chunks of 1000 bytes each; no end marker, no Check.
    let mut lzma2 = Vec::new();
    for i in 0..100u8 {
        lzma2.extend_from_slice(&[if i == 0 { 0x01 } else { 0x02 }, 0x03, 0xE7]);
        lzma2.extend_from_slice(&[i; 1000]);
    }
    for (flags, declared) in [(0x40u8, 2500u64), (0x80, 2500)] {
        let mut bh = vec![0u8, flags];
        test_varint(declared, &mut bh);
        bh.extend_from_slice(&[0x21, 0x01, 0x00]);
        while bh.len() % 4 != 0 {
            bh.push(0);
        }
        bh[0] = ((bh.len() + 4) / 4 - 1) as u8;
        let c = test_crc32(&bh);
        bh.extend_from_slice(&c.to_le_bytes());
        let mut s = stream_header(0x00);
        s.extend_from_slice(&bh);
        let data_at = s.len();
        s.extend_from_slice(&lzma2);
        let (err, fed) = first_error(&s, 1);
        assert_eq!(err, Error::Corrupt, "flags {flags:#x}");
        // Within the chunk that crosses the declared size (the third).
        assert!(fed <= data_at + 3 * 1003, "flags {flags:#x}: {fed}");
    }
}

/// A 12-byte Stream Header with the given check ID.
fn stream_header(check_id: u8) -> Vec<u8> {
    let mut s = vec![0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00, 0x00, check_id];
    let c = test_crc32(&s[6..8]);
    s.extend_from_slice(&c.to_le_bytes());
    s
}

/// Feed `stream` in `in_chunk`-byte pieces until the decoder fails; returns
/// the error and how many bytes had been handed over (consumed or not) by
/// then. Panics if the decoder never fails.
fn first_error(stream: &[u8], in_chunk: usize) -> (Error, usize) {
    let mut dec = Decoder::new();
    let mut buf = vec![0u8; 1 << 16];
    let mut pos = 0;
    while pos < stream.len() {
        let end = (pos + in_chunk).min(stream.len());
        match dec.decode(&stream[pos..end], &mut buf) {
            Ok((p, _)) => {
                assert!(p.consumed > 0 || p.written > 0, "stalled at {pos}");
                pos += p.consumed;
            }
            Err(e) => return (e, end),
        }
    }
    match dec.finish(&mut buf) {
        Err(e) => (e, stream.len()),
        Ok(_) => panic!("decoded without an error"),
    }
}

/// The Index's Number of Records must equal the number of Blocks decoded;
/// that is known as soon as the field is read. The decoder used to buffer
/// the whole Index first — without bound, as fast as the caller supplied
/// it — and compare the count only after reading that many Records.
#[test]
fn index_record_count_is_checked_as_soon_as_it_is_read() {
    // No Blocks, an Index claiming 2^56 - 1 Records.
    let mut s = stream_header(0x00);
    let claims_at = s.len() + 1;
    s.push(0x00);
    s.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F]);
    let count_end = s.len();
    // What used to be swallowed: "Records" for as long as the input lasts.
    s.extend_from_slice(&[0x01; 4096]);
    for in_chunk in [1, 7, s.len()] {
        let (err, fed) = first_error(&s, in_chunk);
        assert_eq!(err, Error::Corrupt, "in_chunk {in_chunk}");
        if in_chunk == 1 {
            assert_eq!(fed, count_end, "error only after {fed} bytes");
        }
    }
    assert!(claims_at < count_end);

    // A real one-Block Stream whose Index claims two Records: rejected at
    // that byte, with the rest of the Index (and its CRC) still unread.
    let good = encode_all(b"hello");
    // Index: indicator, count, Unpadded Size, Uncompressed Size, CRC32 —
    // 8 bytes here, before the 12-byte Stream Footer.
    let index_at = good.len() - 12 - 8;
    assert_eq!(&good[index_at..index_at + 2], &[0x00, 0x01]);
    assert_eq!(good[index_at + 3], 5);
    let mut bad = good.clone();
    bad[index_at + 1] = 0x02;
    let (err, fed) = first_error(&bad, 1);
    assert_eq!(err, Error::Corrupt);
    assert_eq!(fed, index_at + 2);
    // And claiming none.
    bad[index_at + 1] = 0x00;
    let (err, fed) = first_error(&bad, 1);
    assert_eq!(err, Error::Corrupt);
    assert_eq!(fed, index_at + 2);
}

/// Input past the end of the Index is not buffered: however much follows
/// in the same call, the decoder takes the Index and Stream Footer and
/// hands the rest back.
#[test]
fn index_consumes_only_its_own_bytes() {
    let good = encode_all(b"hello");
    let mut wire = good.clone();
    wire.extend_from_slice(&[0xAB; 1 << 16]);
    let mut dec = Decoder::new();
    let mut buf = vec![0u8; 4096];
    let mut pos = 0;
    let mut out = Vec::new();
    loop {
        let (p, st) = dec.decode(&wire[pos..], &mut buf).unwrap();
        out.extend_from_slice(&buf[..p.written]);
        pos += p.consumed;
        if st == Status::StreamEnd {
            break;
        }
        assert!(p.consumed > 0 || p.written > 0);
    }
    assert_eq!(out, b"hello");
    assert_eq!(pos, good.len());

    // Records that never end (continuation bytes forever) are cut off at
    // the 9-byte limit of a multibyte integer.
    let index_at = good.len() - 12 - 8;
    let mut bad = good[..index_at + 2].to_vec();
    bad.extend_from_slice(&[0x80; 4096]);
    let (err, fed) = first_error(&bad, 1);
    assert_eq!(err, Error::Corrupt);
    assert!(fed <= index_at + 2 + 10, "{fed}");
}

// ─── contiguous output ──────────────────────────────────────────────────

/// Decode `stream` through the [`ContiguousDecoder`] calls the way a caller
/// growing its buffer would: input in `in_chunk`-byte pieces, an output
/// buffer of `start` bytes which, whenever the decoder asks for room, is
/// replaced by a *new* allocation holding the same decoded prefix — `step`
/// bytes longer, plus 1/`ratio` of its length when `ratio` is not 0 (so
/// that a large output does not take a quadratic number of copies). The
/// old buffer is scribbled over first and the new tail is junk: the decoder
/// may rely on neither. `finish_contiguous` is called once the input is
/// used up.
///
/// Returns what was decoded, the input consumed (or the error), and how
/// often the buffer had to grow.
fn drive_contiguous<D: ContiguousDecoder>(
    dec: &mut D,
    stream: &[u8],
    in_chunk: usize,
    start: usize,
    (step, ratio): (usize, usize),
) -> (Vec<u8>, Result<usize, Error>, usize) {
    let mut out = vec![0xA5u8; start];
    let (mut filled, mut pos, mut grows) = (0usize, 0usize, 0usize);
    let result = loop {
        let end = pos.saturating_add(in_chunk).min(stream.len());
        let feeding = pos < stream.len();
        let r = if feeding {
            dec.decode_contiguous(&stream[pos..end], &mut out, filled)
        } else {
            dec.finish_contiguous(&mut out, filled)
        };
        let (p, status) = match r {
            Ok(v) => v,
            Err(e) => break Err(e),
        };
        pos += p.consumed;
        filled += p.written;
        assert!(pos <= end && filled <= out.len());
        match status {
            Status::StreamEnd => break Ok(pos),
            Status::OutputFull if filled == out.len() => {
                let extra = step + out.len().checked_div(ratio).unwrap_or(0);
                let junk = if grows % 2 == 0 { 0x5A } else { 0xC3 };
                let mut longer = vec![junk; out.len() + extra];
                longer[..filled].copy_from_slice(&out[..filled]);
                out.fill(0xEE);
                out = longer;
                grows += 1;
            }
            Status::OutputFull => assert!(
                p.written > 0 || p.consumed > 0,
                "OutputFull with room left and nothing done"
            ),
            Status::InputEmpty => assert!(feeding && pos == end, "InputEmpty with input left"),
        }
    };
    out.truncate(filled);
    (out, result, grows)
}

/// [`drive_contiguous`] with a fresh decoder, as a `Result` like
/// `decode_chunked`'s.
fn decode_contiguous(
    stream: &[u8],
    in_chunk: usize,
    start: usize,
    grow: (usize, usize),
) -> Result<Vec<u8>, Error> {
    let (out, r, _) = drive_contiguous(&mut Decoder::new(), stream, in_chunk, start, grow);
    r.map(|_| out)
}

/// What the streaming calls made of `stream` — its output, or the error —
/// is what the contiguous calls must give too: with the same input
/// chunking into a buffer grown from nothing, and in one go into a buffer
/// of exactly the decoded size (which then never has to grow).
fn assert_contiguous_agrees(
    stream: &[u8],
    in_chunk: usize,
    out_chunk: usize,
    want: &Result<Vec<u8>, Error>,
) {
    let len = want.as_ref().map_or(0, |v| v.len());
    for (in_chunk, start, grow) in [
        (in_chunk.max(1), 0, (out_chunk.max(1), 8)),
        (usize::MAX, len, (1, 4)),
    ] {
        let mut dec = Decoder::new();
        let (out, r, grows) = drive_contiguous(&mut dec, stream, in_chunk, start, grow);
        let got = r.map(|_| out);
        assert!(
            got == *want,
            "contiguous (in {in_chunk}, start {start}, grow {grow:?}): {:?}, streaming: {:?}",
            got.as_ref().map(|v| v.len()),
            want.as_ref().map(|v| v.len()),
        );
        if want.is_ok() && start == len {
            assert_eq!(grows, 0, "a buffer of the exact size had to grow");
        }
    }
}

/// Encoder output at every level — plain, and with a Sync or Full flush
/// after each segment — decodes the same through the contiguous calls,
/// however the input is cut and the buffer grown.
#[test]
fn contiguous_matches_streaming_at_every_level() {
    let segments = [
        b"x".to_vec(),
        flush_words(100, 1),
        flush_words(3_000, 2),
        flush_noise(2_500, 3),
        flush_words(6_000, 4),
        b"tail".to_vec(),
        vec![0u8; 2_000],
        flush_words(2_000, 2),
    ];
    let given = segments.concat();
    for level in 0..=9u8 {
        for mode in [None, Some(Flush::Sync), Some(Flush::Full)] {
            let mut enc = Encoder::with_config(EncoderConfig { level });
            let mut wire = Vec::new();
            let mut sofar = 0;
            for seg in &segments {
                flush_test_encode(&mut enc, seg, 4096, &mut wire);
                sofar += seg.len();
                let Some(mode) = mode else { continue };
                flush_test_flush(&mut enc, mode, 4096, &mut wire);
                // The flushed prefix (an unfinished Block): everything
                // given so far comes out and the decoder waits for more.
                let mut dec = Decoder::new();
                let mut out = vec![0u8; sofar];
                let (p, status) = dec.decode_contiguous(&wire, &mut out, 0).unwrap();
                assert_eq!((p.consumed, status), (wire.len(), Status::InputEmpty));
                assert!(out[..p.written] == given[..sofar], "level {level} {mode:?}");
            }
            flush_test_finish(&mut enc, 4096, &mut wire);
            let what = format!("level {level} {mode:?}");
            assert!(decode_chunked_streaming(&wire, 4096, 4096).unwrap() == given);
            let len = given.len();
            for (in_chunk, start, grow) in [
                (usize::MAX, 0, (1, 24)),
                (1, 1, (2, 8)),
                (4099, 0, (1000, 0)),
                (usize::MAX, len, (1, 0)),
                (1, len, (1, 0)),
            ] {
                let mut dec = Decoder::new();
                let (out, r, grows) = drive_contiguous(&mut dec, &wire, in_chunk, start, grow);
                assert_eq!(r, Ok(wire.len()), "{what} ({in_chunk}, {start}, {grow:?})");
                assert!(out == given, "{what} ({in_chunk}, {start}, {grow:?})");
                if start == len {
                    assert_eq!(grows, 0, "{what}: a buffer of the exact size had to grow");
                }
            }
        }
    }
}

/// The LZMA payload of a chunk that is one match of length 2 at distance 9
/// (the bytes 9 and 8 back), decoded from a freshly reset state at a
/// position that is a multiple of 4. (Built by `match_len2_dist9_payload`
/// in `tests/lzma2.rs`.)
const MATCH_LEN2_DIST9: [u8; 6] = [0x00, 0x80, 0x5F, 0xFC, 0x00, 0x00];

/// An LZMA2 compressed chunk of 2 bytes — [`MATCH_LEN2_DIST9`] — with a
/// properties byte (lc=3, lp=0, pb=2); `control` is `0xC0` (keep the
/// dictionary) or `0xE0` (reset it).
fn match_chunk(control: u8) -> Vec<u8> {
    let mut c = vec![control, 0x00, 0x01, 0x00, 0x05, 0x5D];
    c.extend_from_slice(&MATCH_LEN2_DIST9);
    c
}

/// A stored LZMA2 chunk: `0x01` resets the dictionary, `0x02` keeps it.
fn stored_chunk(control: u8, data: &[u8]) -> Vec<u8> {
    let mut c = vec![
        control,
        ((data.len() - 1) >> 8) as u8,
        (data.len() - 1) as u8,
    ];
    c.extend_from_slice(data);
    c
}

/// A hand-built Stream of five Blocks, and its plaintext: plain LZMA2 ones
/// (a compressed chunk; stored chunks; stored chunks and a match into
/// them) around a Delta-filtered one, which the contiguous mode has to
/// decode through a window.
fn mixed_blocks_stream() -> (Vec<u8>, Vec<u8>) {
    let compressed = |data: &[u8]| {
        let (head, props, payload) = split_first_chunk(data);
        [&head[..], &[props], &payload[..], &[0x00]].concat()
    };
    let text_a = b"A block of text, text, text; a block of text. ".repeat(13);
    let text_b = b"the last Block: tick tock tick tock tick tock\n".repeat(9);
    let (comp_a, comp_b) = (compressed(&text_a), compressed(&text_b));
    let stored = [
        &stored_chunk(0x01, b"stored, then ")[..],
        &stored_chunk(0x02, b"stored again")[..],
        &[0x00],
    ]
    .concat();
    let matched = [
        &stored_chunk(0x01, b"0123456789abcdef")[..],
        &stored_chunk(0x02, b"ABCDEFGH")[..],
        &match_chunk(0xC0)[..],
        &[0x00],
    ]
    .concat();
    let hdr = &PLAIN_LZMA2_BLOCK[..];
    let blocks: [(&[u8], &[u8], &[u8]); 5] = [
        (hdr, &comp_a, &text_a),
        (hdr, &stored, b"stored, then stored again"),
        // The Block of `DELTA4_XZ`: Delta (distance 4), then LZMA2.
        (&DELTA4_XZ[13..22], &DELTA4_XZ[32..50], b"abcdabcdabcd"),
        (hdr, &matched, b"0123456789abcdefABCDEFGHfA"),
        (hdr, &comp_b, &text_b),
    ];
    let plain = blocks.iter().flat_map(|b| b.2.iter().copied()).collect();
    (build_xz_blocks(&blocks), plain)
}

/// Hand-built files of several Blocks — plain LZMA2 ones decoded straight
/// into the caller's buffer and a filtered one decoded through a window —
/// and of several Streams, decoded with the buffer grown a byte at a time
/// (so that every match and stored chunk is cut somewhere), with the input
/// fed a byte at a time, and into a buffer of the exact size.
#[test]
fn contiguous_decodes_hand_built_blocks_and_streams() {
    let (multi_block, plain) = mixed_blocks_stream();
    let other = b"another Stream, from the encoder ".repeat(30);
    let files = [
        (multi_block.clone(), plain.clone()),
        (
            [
                &multi_block[..],
                &[0u8; 8],
                &encode_all(&other)[..],
                &DELTA4_XZ[..],
                &encode_all(b"")[..],
                &multi_block[..],
                &[0u8; 4],
            ]
            .concat(),
            [&plain[..], &other[..], b"abcdabcdabcd", &plain[..]].concat(),
        ),
    ];
    for (wire, want) in &files {
        // (`decode_chunked` compares the two modes as well.)
        for (in_chunk, out_chunk) in [(1, 1), (7, 4096), (wire.len(), 3)] {
            assert!(decode_chunked(wire, in_chunk, out_chunk).as_ref() == Ok(want));
        }
        for (in_chunk, start, grow) in [
            (usize::MAX, 0, (1, 0)),
            (1, 0, (1, 0)),
            (3, 5, (7, 0)),
            (usize::MAX, want.len(), (1, 0)),
            (1, want.len(), (1, 0)),
        ] {
            let mut dec = Decoder::new();
            let (out, r, grows) = drive_contiguous(&mut dec, wire, in_chunk, start, grow);
            assert_eq!(r, Ok(wire.len()), "({in_chunk}, {start}, {grow:?})");
            assert!(out == *want, "({in_chunk}, {start}, {grow:?})");
            if start == want.len() {
                assert_eq!(grows, 0, "a buffer of the exact size had to grow");
            }
        }
        // What follows the last Stream is left to the caller.
        let trailed = [&wire[..], b"GARBAGE"].concat();
        for in_chunk in [1, 5, usize::MAX] {
            let mut dec = Decoder::new();
            let (out, r, _) = drive_contiguous(&mut dec, &trailed, in_chunk, 0, (9, 0));
            assert_eq!(r, Ok(wire.len()), "in_chunk {in_chunk}");
            assert!(out == *want);
        }
    }
}

/// The contiguous buffer holds everything decoded so far, but each Block —
/// and so each Stream — starts a fresh history, as does a dictionary reset
/// inside a Block: a match reaching before that point is corrupt in the
/// contiguous mode exactly as in the streaming one, however much room the
/// buffer has when the match arrives.
#[test]
fn contiguous_history_does_not_cross_blocks_or_streams() {
    let first: &[u8] = b"0123456789abcdef";
    let second: &[u8] = b"ABCDEFGH";
    let block = |chunks: &[&[u8]]| [&chunks.concat()[..], &[0x00]].concat();
    let first_block = block(&[&stored_chunk(0x01, first)]);
    // `second`, then a match 9 back: one byte more than this Block has.
    let reaching = block(&[&stored_chunk(0x01, second), &match_chunk(0xC0)]);
    let both = [first, second].concat();
    let both_fa = [&both[..], b"fA"].concat();
    let hdr = &PLAIN_LZMA2_BLOCK[..];

    // Within one Block (one dictionary) the match is fine.
    let good = build_xz_blocks(&[(
        hdr,
        &block(&[
            &stored_chunk(0x01, first),
            &stored_chunk(0x02, second),
            &match_chunk(0xC0),
        ]),
        &both_fa,
    )]);
    let bad = [
        // A dictionary reset inside the Block.
        build_xz_blocks(&[(
            hdr,
            &block(&[
                &stored_chunk(0x01, first),
                &stored_chunk(0x01, second),
                &match_chunk(0xC0),
            ]),
            &both_fa,
        )]),
        // The same bytes, with a Block boundary in between.
        build_xz_blocks(&[(hdr, &first_block, first), (hdr, &reaching, b"ABCDEFGHfA")]),
        // A first chunk that is the match itself.
        build_xz_blocks(&[
            (hdr, &first_block, first),
            (hdr, &block(&[&match_chunk(0xE0)]), b"78"),
        ]),
        // After a filtered Block (whose output is in the buffer too).
        build_xz_blocks(&[
            (&DELTA4_XZ[13..22], &DELTA4_XZ[32..50], b"abcdabcdabcd"),
            (hdr, &reaching, b"ABCDEFGHcA"),
        ]),
        // With a Stream boundary in between.
        [
            build_xz_blocks(&[(hdr, &first_block, first)]),
            build_xz_blocks(&[(hdr, &reaching, b"ABCDEFGHfA")]),
        ]
        .concat(),
    ];

    assert_eq!(
        decode_chunked_streaming(&good, good.len(), 64).as_deref(),
        Ok(&both_fa[..])
    );
    for (i, wire) in bad.iter().enumerate() {
        assert_eq!(
            decode_chunked_streaming(wire, wire.len(), 64),
            Err(Error::Corrupt),
            "file {i}"
        );
    }
    for start in 0..=40 {
        for in_chunk in [1, usize::MAX] {
            assert_eq!(
                decode_contiguous(&good, in_chunk, start, (1, 0)).as_deref(),
                Ok(&both_fa[..])
            );
            for (i, wire) in bad.iter().enumerate() {
                assert_eq!(
                    decode_contiguous(wire, in_chunk, start, (1, 0)),
                    Err(Error::Corrupt),
                    "file {i}, start {start}, in_chunk {in_chunk}"
                );
            }
        }
    }
}

/// Feed all of `wire`, then `finish` until it settles: the output up to
/// the end or the error.
fn streaming_outcome(wire: &[u8]) -> (Vec<u8>, Result<(), Error>) {
    let mut dec = Decoder::new();
    let mut out = Vec::new();
    let mut buf = [0u8; 512];
    let mut pos = 0;
    loop {
        let r = if pos < wire.len() {
            dec.decode(&wire[pos..], &mut buf)
        } else {
            dec.finish(&mut buf)
        };
        match r {
            Ok((p, status)) => {
                pos += p.consumed;
                out.extend_from_slice(&buf[..p.written]);
                if status == Status::StreamEnd {
                    return (out, Ok(()));
                }
            }
            Err(e) => return (out, Err(e)),
        }
    }
}

/// A file cut short at any byte gives the same bytes and the same error in
/// both modes; with any one bit flipped, the same error (or, where the bit
/// does not matter, the same output).
#[test]
fn contiguous_agrees_on_every_truncation_and_corruption() {
    let (multi_block, _) = mixed_blocks_stream();
    let wire = [&multi_block[..], &[0u8; 4], &DELTA4_XZ[..]].concat();

    for cut in 0..wire.len() {
        let cut = &wire[..cut];
        let (want, end) = streaming_outcome(cut);
        // A cut at a Stream boundary (or in the padding after one, or in
        // the next Stream's magic) is a complete file to `finish`, or one
        // with bad padding.
        assert!(
            matches!(end, Err(Error::UnexpectedEnd | Error::Corrupt) | Ok(())),
            "cut at {}: {end:?}",
            cut.len()
        );
        for (in_chunk, start, grow) in [(usize::MAX, 0, (3, 0)), (1, 0, (50, 0)), (4, 2000, (1, 0))]
        {
            let (out, r, _) = drive_contiguous(&mut Decoder::new(), cut, in_chunk, start, grow);
            assert_eq!(r.map(|_| ()), end, "cut at {}", cut.len());
            assert!(out == want, "cut at {}", cut.len());
        }
    }

    for at in 0..wire.len() {
        for bit in [0x01, 0x10, 0x80] {
            let mut bad = wire.clone();
            bad[at] ^= bit;
            let want = decode_chunked_streaming(&bad, bad.len(), 512);
            for (in_chunk, start, grow) in [(usize::MAX, 0, (5, 2)), (1, 3, (64, 0))] {
                let got = decode_contiguous(&bad, in_chunk, start, grow);
                assert!(
                    got == want,
                    "byte {at} ^ {bit:#x} ({in_chunk}, {start}): {:?}, streaming: {:?}",
                    got.as_ref().map(|v| v.len()),
                    want.as_ref().map(|v| v.len()),
                );
            }
        }
    }
}

/// An input is decoded with the streaming calls or the contiguous ones,
/// not both; `filled` must be what the decoder has written. Either mistake
/// is refused without harming the decoder, and `reset` allows either mode
/// again.
#[test]
fn contiguous_and_streaming_calls_do_not_mix() {
    let (wire, data) = mixed_blocks_stream();
    let (head, rest) = wire.split_at(wire.len() / 2);
    let mut out = vec![0u8; data.len()];
    let mut scratch = vec![0u8; data.len() + 1];

    // Contiguous first: the streaming calls are refused, and decoding goes
    // on undisturbed afterwards.
    let mut dec = Decoder::new();
    let (p, status) = dec.decode_contiguous(head, &mut out, 0).unwrap();
    assert_eq!((p.consumed, status), (head.len(), Status::InputEmpty));
    let mut filled = p.written;
    assert!(filled > 0 && filled < data.len());
    assert_eq!(dec.decode(rest, &mut scratch), Err(Error::Unsupported));
    assert_eq!(dec.finish(&mut scratch), Err(Error::Unsupported));
    assert_eq!(
        dec.discard_output(rest, 10).map(|_| ()),
        Err(Error::Unsupported)
    );
    // A wrong `filled`: too small, too large, beyond the buffer.
    for bad in [0, filled - 1, filled + 1, out.len() + 1] {
        assert_eq!(
            dec.decode_contiguous(rest, &mut out, bad),
            Err(Error::Unsupported),
            "filled {bad} instead of {filled}"
        );
        assert_eq!(
            dec.finish_contiguous(&mut out, bad),
            Err(Error::Unsupported)
        );
    }
    let (p, status) = dec.decode_contiguous(rest, &mut out, filled).unwrap();
    filled += p.written;
    // Another Stream could follow: `finish_contiguous` settles the end.
    assert_eq!((p.consumed, status), (rest.len(), Status::InputEmpty));
    assert_eq!(
        dec.finish_contiguous(&mut out, filled),
        Ok((Default::default(), Status::StreamEnd))
    );
    assert!(out[..filled] == data);

    // Streaming first: the contiguous calls are refused.
    dec.reset();
    let (p, _) = dec.decode(head, &mut scratch).unwrap();
    let n = p.written;
    assert_eq!(
        dec.decode_contiguous(rest, &mut out, 0),
        Err(Error::Unsupported)
    );
    assert_eq!(dec.finish_contiguous(&mut out, 0), Err(Error::Unsupported));
    let (p, _) = dec.decode(rest, &mut scratch[n..]).unwrap();
    assert!(scratch[..n + p.written] == data);
    assert_eq!(dec.finish(&mut []).map(|(_, s)| s), Ok(Status::StreamEnd));

    // After a reset, contiguous again — from `filled` 0.
    dec.reset();
    assert_eq!(
        dec.decode_contiguous(&wire, &mut out, filled),
        Err(Error::Unsupported)
    );
    out.fill(0);
    let (p, _) = dec.decode_contiguous(&wire, &mut out, 0).unwrap();
    assert!(out[..p.written] == data);
    assert_eq!(
        dec.finish_contiguous(&mut out, p.written),
        Ok((Default::default(), Status::StreamEnd))
    );
}

/// A match further back than the Block's dictionary size is corrupt in
/// both modes, even though the contiguous buffer still has the bytes.
#[test]
fn contiguous_distances_are_bounded_by_the_dictionary_size() {
    // 6000 bytes with no long repeats (but compressible: 4 bits each),
    // then the first 300 again: a match 6000 back.
    let mut s = 0x1234_5678u32;
    let mut data: Vec<u8> = (0..6000)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            b'a' + (s >> 28) as u8
        })
        .collect();
    data.extend_from_within(..300);
    let wire = encode_all(&data);
    assert!(wire.len() < 4000, "the repeat was not found");
    // The Block Header declares LZMA2 with a 4 MiB dictionary (0x14).
    let header = wire[12..24].to_vec();
    assert_eq!(header[2..5], [0x21, 0x01, 0x14]);
    let with_dict = |flag: u8| {
        let mut h = header.clone();
        h[4] = flag;
        with_block_header(&wire, &h)
    };

    // 8 KiB (0x02) is enough; 4 KiB (0x00) is not.
    // (`decode_chunked` checks that the contiguous calls fail alike.)
    assert!(decode_chunked(&with_dict(0x02), 4096, 4096).unwrap() == data);
    let tight = with_dict(0x00);
    assert_eq!(decode_chunked(&tight, 4096, 4096), Err(Error::Corrupt));
    for start in [0, 5000, data.len()] {
        assert_eq!(
            decode_contiguous(&tight, usize::MAX, start, (1, 2)),
            Err(Error::Corrupt),
            "start {start}"
        );
    }
}

/// An input with two defects is rejected in both modes, but not always for
/// the same one. Here a Block declares 100 bytes of output while its one
/// chunk claims 700 and holds LZMA data for 600. The streaming mode decodes
/// a chunk as far as its compressed bytes go before handing any of it out,
/// so it runs into the end of the LZMA data; the contiguous mode decodes
/// only what it has room for, and with a buffer that makes it stop at the
/// declared size it finds the Block too long first. (The streaming mode has
/// the same latitude: there it is how the input is cut that decides.)
#[test]
fn contiguous_may_meet_another_defect_first() {
    // Text that compresses only modestly, so the LZMA data for the first 101
    // bytes ends well before the chunk does.
    let data: Vec<u8> = (0..200u32)
        .flat_map(|i| format!("{} ", i * 7919 % 1000).into_bytes())
        .collect();
    let data = &data[..600];
    let (mut head, props, payload) = split_first_chunk(data);
    // The chunk now claims 700 bytes.
    head[1..3].copy_from_slice(&699u16.to_be_bytes());
    let lzma2 = [&head[..], &[props], &payload[..], &[0x00]].concat();
    // Block Flags: Uncompressed Size present — 100 — then LZMA2, 4 MiB.
    let wire = build_xz(&[0x80, 100, 0x21, 0x01, 0x14], &lzma2, &data[..100]);

    let streaming = decode_chunked_streaming(&wire, wire.len(), 4096);
    assert_eq!(streaming, Err(Error::UnexpectedEnd));
    // With room for all of it the contiguous mode gets as far.
    let roomy = decode_contiguous(&wire, usize::MAX, 1000, (1, 0));
    assert_eq!(roomy, Err(Error::UnexpectedEnd));
    // Grown a byte at a time, it stops at byte 101.
    let tight = decode_contiguous(&wire, usize::MAX, 0, (1, 0));
    assert_eq!(tight, Err(Error::Corrupt));
    // As does the streaming mode when the chunk arrives slowly enough for
    // 101 bytes to be handed out before its end is seen.
    assert_eq!(
        decode_chunked_streaming(&wire, 1, 4096),
        Err(Error::Corrupt)
    );
}

// ─── encoder dictionary size ────────────────────────────────────────────

/// The Block Header declares the configured dictionary (the smallest
/// LZMA2 size covering it); every level round-trips with it, through our
/// decoder and, when installed, system `xz`; and `reset` keeps it.
#[test]
fn encoder_dict_size_is_declared_and_round_trips() {
    let mut data = flush_words(120_000, 3);
    data.extend_from_slice(&flush_noise(8_000, 4));
    data.extend_from_within(..50_000);
    assert_eq!(Encoder::new().dict_size(), 4 << 20);
    for (asked, used, flag) in [
        (0u32, 4096u32, 0x00u8),
        (6000, 6000, 0x01),
        (1 << 20, 1 << 20, 0x10),
        (16 << 20, 16 << 20, 0x18),
        (64 << 20, 64 << 20, 0x1C),
    ] {
        for level in [0u8, 2, 3, 6, 9] {
            let mut enc = Encoder::with_config(EncoderConfig { level }).with_dict_size(asked);
            assert_eq!(enc.dict_size(), used);
            let wire = encode_chunked(&mut enc, &data, 1 << 16, 1 << 16);
            assert_eq!(wire[12..17], [0x02, 0x00, 0x21, 0x01, flag]);
            assert!(decode_chunked(&wire, 1 << 16, 1 << 16).unwrap() == data);
            if let Ok(mut child) = Command::new("xz")
                .args(["-d", "-c"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
            {
                let mut stdin = child.stdin.take().unwrap();
                let w = wire.clone();
                let writer = std::thread::spawn(move || stdin.write_all(&w));
                let out = child.wait_with_output().unwrap();
                writer.join().unwrap().unwrap();
                assert!(
                    out.status.success() && out.stdout == data,
                    "{asked} {level}"
                );
            }
            // Configuration survives a reset.
            enc.reset();
            assert_eq!(enc.dict_size(), used);
            assert!(encode_chunked(&mut enc, &data, 1 << 16, 1 << 16) == wire);
        }
    }
    // The default is unchanged: `with_dict_size(4 MiB)` is `new()`.
    let a = encode_chunked(&mut Encoder::new(), &data, 4096, 4096);
    let b = encode_chunked(
        &mut Encoder::new().with_dict_size(4 << 20),
        &data,
        4096,
        4096,
    );
    assert!(a == b);
}

/// A repeat further back than the default 4 MiB is found with a larger
/// dictionary.
#[test]
fn encoder_large_dictionary_finds_far_repeat() {
    let block = flush_noise(256 << 10, 21);
    let mut data = block.clone();
    data.extend_from_slice(&flush_noise(4 << 20, 22));
    data.extend_from_slice(&block);
    let small = encode_chunked(&mut Encoder::new(), &data, 1 << 16, 1 << 16);
    let mut enc = Encoder::new().with_dict_size(8 << 20);
    let large = encode_chunked(&mut enc, &data, 1 << 16, 1 << 16);
    assert!(
        large.len() + (250 << 10) < small.len(),
        "{} vs {}",
        large.len(),
        small.len()
    );
    assert!(decode_chunked_streaming(&large, 1 << 16, 1 << 16).unwrap() == data);
}
