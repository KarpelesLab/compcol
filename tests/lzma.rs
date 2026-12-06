//! Integration tests for the LZMA encoder and decoder.
//!
//! The decoder tests use pre-generated `.lzma` fixtures produced by Python's
//! stdlib `lzma` module (which uses XZ Utils internally) via
//! `lzma.compress(payload, format=lzma.FORMAT_ALONE)`.
//!
//! The encoder tests verify round-trip against our own decoder, plus a
//! handful of decoder-only edge cases. Canonical v0.3 port: every call
//! returns `(Progress, Status)` and the loop dispatches on `Status` rather
//! than inferring from byte counts.

#![cfg(feature = "lzma")]

use compcol::lzma::{
    DEFAULT_MAX_DICT_SIZE, Decoder, DecoderConfig, Encoder, EncoderConfig, Lzma, MAX_DICT_SIZE,
};
use compcol::{Algorithm, ContiguousDecoder, Decoder as _, Encoder as _, Error, Flush, Status};

fn hex(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn decode_one_shot(compressed: &[u8]) -> Result<Vec<u8>, Error> {
    decode_chunked(compressed, compressed.len().max(1), 65536)
}

/// Drive a fresh decoder to completion. Feeds the input in `in_chunk`-sized
/// slices and drains via an `out_chunk`-sized buffer.
fn decode_chunked(compressed: &[u8], in_chunk: usize, out_chunk: usize) -> Result<Vec<u8>, Error> {
    let mut dec = Decoder::new();
    decode_chunked_with(&mut dec, compressed, in_chunk, out_chunk)
}

/// Same as `decode_chunked`, but operates on a caller-supplied decoder so the
/// reset-and-reuse test can hit the same instance with two streams.
fn decode_chunked_with(
    dec: &mut Decoder,
    compressed: &[u8],
    in_chunk: usize,
    out_chunk: usize,
) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    let mut buf = vec![0u8; out_chunk.max(1)];
    let mut i = 0;

    while i < compressed.len() {
        let end = (i + in_chunk).min(compressed.len());
        let chunk = &compressed[i..end];
        let mut consumed = 0;
        while consumed < chunk.len() {
            let (p, status) = dec.decode(&chunk[consumed..], &mut buf)?;
            out.extend_from_slice(&buf[..p.written]);
            consumed += p.consumed;
            match status {
                Status::StreamEnd => return Ok(out),
                Status::InputEmpty => break,
                Status::OutputFull => continue,
            }
        }
        i = end;
    }

    // Drain any output the decoder can still produce from internally
    // buffered bytes.
    loop {
        let (p, status) = dec.decode(&[], &mut buf)?;
        out.extend_from_slice(&buf[..p.written]);
        if matches!(status, Status::StreamEnd) {
            return Ok(out);
        }
        if p.written == 0 {
            break;
        }
    }

    loop {
        let (p, status) = dec.finish(&mut buf)?;
        out.extend_from_slice(&buf[..p.written]);
        match status {
            Status::StreamEnd => break,
            Status::OutputFull | Status::InputEmpty => {
                if p.written == 0 {
                    panic!("decoder finish stalled");
                }
            }
        }
    }
    Ok(out)
}

// ─── decoder fixtures (FORMAT_ALONE, "alone" / .lzma legacy) ─────────────

/// `python3 -c "import lzma; print(lzma.compress(b'', format=lzma.FORMAT_ALONE).hex())"`
const FIX_EMPTY: &str = "5d00008000ffffffffffffffff0083fffbffffc0000000";

/// `lzma.compress(b'hello world', format=lzma.FORMAT_ALONE)`
const FIX_HELLO: &str = "5d00008000ffffffffffffffff00341949ee8de917893a336005f7cf64fffb782000";

/// `lzma.compress(b'A' * 4096, format=lzma.FORMAT_ALONE)`
const FIX_REP4K: &str =
    "5d00008000ffffffffffffffff0020effbbffea3b15ee5f83fb2aa2655f868704170150ee40930ffffb52c0000";

#[test]
fn decode_empty() {
    let out = decode_one_shot(&hex(FIX_EMPTY)).unwrap();
    assert!(
        out.is_empty(),
        "empty fixture decoded to {} bytes",
        out.len()
    );
}

#[test]
fn decode_hello_world() {
    let out = decode_one_shot(&hex(FIX_HELLO)).unwrap();
    assert_eq!(out, b"hello world");
}

#[test]
fn decode_hello_world_chunked() {
    let stream = hex(FIX_HELLO);
    for in_chunk in [1, 2, 3, 5, 8, 16] {
        let out = decode_chunked(&stream, in_chunk, 7).unwrap();
        assert_eq!(out, b"hello world", "in_chunk={in_chunk}");
    }
}

#[test]
fn decode_4kib_repeating_bytes() {
    let out = decode_one_shot(&hex(FIX_REP4K)).unwrap();
    assert_eq!(out.len(), 4096);
    assert!(out.iter().all(|&b| b == b'A'));
}

#[test]
fn decode_4kib_chunked_tiny_output() {
    let stream = hex(FIX_REP4K);
    let out = decode_chunked(&stream, 7, 13).unwrap();
    assert_eq!(out.len(), 4096);
    assert!(out.iter().all(|&b| b == b'A'));
}

#[test]
fn decode_lorem_16kib() {
    // 16 KiB of repeating Lorem ipsum (well past one dictionary refresh).
    let fix = concat!(
        "5d00008000ffffffffffffffff00261bca46675af277b87d86d841db0535cd",
        "83a57c12a505db90bd2f14d3717296a88a7d8456718d6a2298ab9e3dc355ef",
        "cca5c3dd5b8ebf03812140d6269102454f92a178bb8a00af902a26920223e5",
        "5cb32de3e85c2cfb3221c66f6a37b16620cdb7527d66a42108d1441495affc",
        "58cfe5db354c05b89327ad7fe5fcbd0afbe2eda9e4d660d61c60112bf411e2",
        "9134c192bd8d4ac7c3c84aef9b3dda35640dd2db8ac9fd8cacc0",
    );
    let out = decode_one_shot(&hex(fix)).unwrap();
    let lorem_chunk = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. ";
    let expected: Vec<u8> = lorem_chunk
        .repeat(200)
        .into_bytes()
        .into_iter()
        .take(16384)
        .collect();
    assert_eq!(out.len(), 16384);
    assert_eq!(out, expected);
}

#[test]
fn decode_known_uncompressed_size_header() {
    // Same payload as FIX_HELLO but with the uncompressed-size field set
    // to 11 instead of u64::MAX. The decoder should stop after producing
    // exactly 11 bytes.
    let mut stream = hex(FIX_HELLO);
    stream[5..13].copy_from_slice(&11u64.to_le_bytes());
    let out = decode_one_shot(&stream).unwrap();
    assert_eq!(out, b"hello world");
}

#[test]
fn bad_header_props_rejected() {
    // properties byte 0xFF (>= 9*5*5 = 225) is illegal.
    let mut stream = hex(FIX_HELLO);
    stream[0] = 0xFF;
    let mut dec = Decoder::new();
    let mut buf = [0u8; 64];
    let err = dec.decode(&stream, &mut buf).unwrap_err();
    assert_eq!(err, Error::BadHeader);
}

#[test]
fn corrupt_first_init_byte_rejected() {
    // The first byte of the range-coder payload (offset 13) must be 0x00.
    let mut stream = hex(FIX_HELLO);
    stream[13] = 0x01;
    let mut dec = Decoder::new();
    let mut buf = [0u8; 64];
    let err = dec.decode(&stream, &mut buf).unwrap_err();
    assert_eq!(err, Error::Corrupt);
}

#[test]
fn unexpected_eof_on_finish() {
    let stream = hex(FIX_HELLO);
    let truncated = &stream[..stream.len() - 4]; // chop the EOS marker
    let mut dec = Decoder::new();
    let mut buf = vec![0u8; 64];
    let _ = dec.decode(truncated, &mut buf).unwrap();
    // finish should now realise we're stuck without input.
    let err = dec.finish(&mut buf).unwrap_err();
    assert_eq!(err, Error::UnexpectedEnd);
}

// ─── end of stream ───────────────────────────────────────────────────────

/// A `.lzma` stream with the size in the header and no end marker, made
/// from the marker-less ZIP framing of the same payload.
fn known_size_stream(payload: &[u8]) -> Vec<u8> {
    let mut enc = Encoder::zip(EncoderConfig::default(), false);
    let z = encode_with(&mut enc, payload);
    let mut s = z[4..9].to_vec();
    s.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    s.extend_from_slice(&z[9..]);
    s
}

/// Once the stream has ended, `decode` reports `StreamEnd` and consumes
/// nothing more: it used to absorb (and buffer) every byte it was given and
/// never report the end.
#[test]
fn decode_reports_stream_end_and_ignores_later_input() {
    let payload = b"hello hello hello hello";
    let marker = encode_one_shot(payload);
    let known = known_size_stream(payload);
    // A declared size followed by an end marker anyway.
    let mut both = marker.clone();
    both[5..13].copy_from_slice(&(payload.len() as u64).to_le_bytes());

    for (name, stream) in [("marker", &marker), ("known", &known), ("both", &both)] {
        // Junk after the stream, in the same slice: the stream's own bytes
        // are consumed and nothing else.
        let mut input = stream.clone();
        input.extend_from_slice(&[0x55; 4000]);
        let mut dec = Decoder::new();
        let mut out = vec![0u8; 256];
        let (p, status) = dec.decode(&input, &mut out).unwrap();
        assert_eq!(status, Status::StreamEnd, "{name}");
        assert_eq!(p.consumed, stream.len(), "{name}");
        assert_eq!(&out[..p.written], payload, "{name}");
        for _ in 0..4 {
            let (p, status) = dec.decode(&[0x55; 65536], &mut out).unwrap();
            assert_eq!(
                (p.consumed, p.written, status),
                (0, 0, Status::StreamEnd),
                "{name}"
            );
        }
        let (p, status) = dec.finish(&mut out).unwrap();
        assert_eq!((p.written, status), (0, Status::StreamEnd), "{name}");

        // Junk arriving after the whole stream was fed: the end is reported
        // as soon as the decoder can see it, then nothing is consumed.
        let mut dec = Decoder::new();
        let (p, _) = dec.decode(stream, &mut out).unwrap();
        assert_eq!(p.consumed, stream.len(), "{name}");
        let mut n = p.written;
        let mut ended = false;
        let mut taken = 0;
        for _ in 0..8 {
            let (p, status) = dec.decode(&[0x55; 65536], &mut out[n..]).unwrap();
            n += p.written;
            taken += p.consumed;
            if ended {
                assert_eq!((p.consumed, p.written), (0, 0), "{name}");
            }
            ended |= status == Status::StreamEnd;
        }
        assert!(ended, "{name}: decode never reported StreamEnd");
        assert_eq!(taken, 0, "{name}: junk consumed");
        assert_eq!(&out[..n], payload, "{name}");
    }
}

/// A full output buffer stops the decoder from taking more input, so one
/// large input slice is not copied into the decoder wholesale.
#[test]
fn decode_applies_backpressure_to_input() {
    let payload = flush_noise(300 * 1024, 7);
    let stream = encode_at_level(&payload, 0);
    assert!(stream.len() > 250 * 1024);
    let mut dec = Decoder::new();
    let mut out = [0u8; 512];
    let (p, status) = dec.decode(&stream, &mut out).unwrap();
    assert_eq!((p.written, status), (512, Status::OutputFull));
    assert!(p.consumed < 8192, "consumed {} bytes", p.consumed);
    // And the whole thing still decodes that way.
    assert_eq!(decode_chunked(&stream, stream.len(), 512).unwrap(), payload);
    assert_eq!(decode_chunked(&stream, 1, 100_000).unwrap(), payload);
}

/// A declared size whose stream neither ends there nor continues with an
/// end marker is corrupt; the trailing packets used to be ignored.
#[test]
fn data_past_declared_size_is_corrupt() {
    // "hello world" with the size set to 5: a literal follows.
    let mut stream = hex(FIX_HELLO);
    stream[5..13].copy_from_slice(&5u64.to_le_bytes());
    assert_eq!(decode_one_shot(&stream), Err(Error::Corrupt));
}

/// A match that runs past the declared size is corrupt too: it used to be
/// cut at the size and the stream reported as complete.
#[test]
fn match_past_declared_size_is_corrupt() {
    // 30 bytes that end inside a match.
    let data = b"abcabcabcabcabcabcabcabcabcabc";
    let good = encode_one_shot(data);
    assert_eq!(decode_one_shot(&good).unwrap(), data);
    for (size, ok) in [(30u64, true), (29, false), (26, false), (4, false)] {
        let mut stream = good.clone();
        stream[5..13].copy_from_slice(&size.to_le_bytes());
        for (ic, oc) in [(stream.len(), 65536), (1, 1), (7, 3)] {
            let r = decode_chunked(&stream, ic, oc);
            if ok {
                assert_eq!(r.unwrap(), data, "size {size} chunks {ic}/{oc}");
            } else {
                assert_eq!(r, Err(Error::Corrupt), "size {size} chunks {ic}/{oc}");
            }
        }
    }
}

// ─── algorithm metadata ─────────────────────────────────────────────────

#[test]
fn name_is_lzma() {
    assert_eq!(<Lzma as Algorithm>::NAME, "lzma");
}

#[test]
fn default_config_is_level_6() {
    assert_eq!(EncoderConfig::default().level, 6);
}

// ─── dictionary size limit (DecoderConfig::max_dict_size) ────────────────

const MIB: u64 = 1024 * 1024;

/// `stream` with the dictionary size field of its `.lzma` header replaced.
fn with_header_dict(stream: &[u8], dict: u32) -> Vec<u8> {
    let mut s = stream.to_vec();
    s[1..5].copy_from_slice(&dict.to_le_bytes());
    s
}

fn decode_limited(max_dict_size: u64, stream: &[u8]) -> Result<Vec<u8>, Error> {
    let mut dec = Decoder::with_config(DecoderConfig::with_max_dict_size(max_dict_size));
    decode_chunked_with(&mut dec, stream, stream.len(), 65536)
}

/// The default limit is the 64 MiB the decoder has always had (what
/// `xz --format=lzma -9` writes), through every default constructor.
#[test]
fn default_max_dict_size_is_64_mib() {
    assert_eq!(DEFAULT_MAX_DICT_SIZE, 64 * MIB);
    assert_eq!(DecoderConfig::default().max_dict_size, 64 * MIB);
    assert_eq!(DecoderConfig::new(), DecoderConfig::default());
    assert_eq!(Decoder::new().max_dict_size(), 64 * MIB);
    assert_eq!(Decoder::default().max_dict_size(), 64 * MIB);
    assert_eq!(Lzma::decoder().max_dict_size(), 64 * MIB);

    let hello = hex(FIX_HELLO);
    let at = with_header_dict(&hello, 64 << 20);
    let over = with_header_dict(&hello, (64 << 20) + 1);
    type Make = fn() -> Decoder;
    let makers: [Make; 4] = [Decoder::new, Decoder::default, Lzma::decoder, || {
        Lzma::decoder_with(DecoderConfig::default())
    }];
    for make in makers {
        let mut dec = make();
        assert_eq!(
            decode_chunked_with(&mut dec, &at, at.len(), 64).unwrap(),
            b"hello world"
        );
        let mut dec = make();
        assert_eq!(
            decode_chunked_with(&mut dec, &over, over.len(), 64),
            Err(Error::Unsupported)
        );
    }
}

/// A header declaring exactly the configured maximum is accepted, one byte
/// more is `Unsupported`, for limits below and above the default.
#[test]
fn header_dict_size_checked_against_max_dict_size() {
    let hello = hex(FIX_HELLO);
    for max in [4096u32, 65536, 1 << 20, 64 << 20, 100 << 20, 1 << 30] {
        for (dict, ok) in [(max - 1, true), (max, true), (max + 1, false)] {
            let got = decode_limited(max as u64, &with_header_dict(&hello, dict));
            if ok {
                assert_eq!(got.unwrap(), b"hello world", "max {max} dict {dict}");
            } else {
                assert_eq!(got, Err(Error::Unsupported), "max {max} dict {dict}");
            }
        }
        // Whatever the limit, the fixture's own 8 MiB header only passes
        // when the limit allows 8 MiB.
        assert_eq!(
            decode_limited(max as u64, &hello).is_ok(),
            max >= 8 << 20,
            "max {max}"
        );
    }

    // Both a header and a limit below the format's 4 KiB minimum mean 4 KiB.
    for dict in [0u32, 1, 4095, 4096] {
        for max in [0u64, 1, 4096] {
            assert_eq!(
                decode_limited(max, &with_header_dict(&hello, dict)).unwrap(),
                b"hello world"
            );
        }
    }
    assert_eq!(
        decode_limited(0, &with_header_dict(&hello, 4097)),
        Err(Error::Unsupported)
    );
    assert_eq!(DecoderConfig::with_max_dict_size(0).max_dict_size, 0);
    assert_eq!(
        Decoder::with_config(DecoderConfig::with_max_dict_size(0)).max_dict_size(),
        4096
    );
}

/// The limit can be raised to everything the 32-bit header field can say
/// (as far as the address space allows), and no further.
#[test]
fn max_dict_size_tops_out_at_the_format_limit() {
    assert!(MAX_DICT_SIZE <= u32::MAX as u64);
    assert_eq!(
        Decoder::with_config(DecoderConfig::with_max_dict_size(u64::MAX)).max_dict_size(),
        MAX_DICT_SIZE
    );
    assert_eq!(
        Decoder::new().with_max_dict_size(u64::MAX).max_dict_size(),
        MAX_DICT_SIZE
    );
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(MAX_DICT_SIZE, u32::MAX as u64);
        let stream = with_header_dict(&hex(FIX_HELLO), u32::MAX);
        assert_eq!(decode_limited(u64::MAX, &stream).unwrap(), b"hello world");
        assert_eq!(
            decode_limited(u32::MAX as u64 - 1, &stream),
            Err(Error::Unsupported)
        );
    }
}

/// A stream that declares a 1 GiB dictionary but produces a few bytes
/// decodes under a 1 GiB limit without allocating the gigabyte: the
/// dictionary grows with the output actually produced.
#[test]
fn huge_declared_dictionary_is_not_allocated() {
    let stream = with_header_dict(&hex(FIX_HELLO), 1 << 30);

    let mut dec = Decoder::new();
    assert_eq!(
        decode_chunked_with(&mut dec, &stream, stream.len(), 64),
        Err(Error::Unsupported)
    );
    assert_eq!(dec.dict_allocated(), 0);

    let mut dec = Decoder::new().with_max_dict_size(1 << 30);
    assert_eq!(dec.dict_allocated(), 0);
    // Header and range-coder init alone allocate nothing.
    let mut out = [0u8; 64];
    let (p, _) = dec.decode(&stream[..18], &mut out).unwrap();
    assert_eq!((p.consumed, p.written), (18, 0));
    assert_eq!(dec.dict_allocated(), 0);
    let mut dec = Decoder::new().with_max_dict_size(1 << 30);
    assert_eq!(
        decode_chunked_with(&mut dec, &stream, 7, 5).unwrap(),
        b"hello world"
    );
    assert!(dec.dict_allocated() > 0);
    assert!(
        dec.dict_allocated() <= 64 * 1024,
        "{}",
        dec.dict_allocated()
    );
}

/// The dictionary allocation follows the output, up to the declared size.
#[test]
fn dictionary_grows_with_the_output() {
    let plain = lorem_corpus(300 * 1024);
    let stream = with_header_dict(&encode_at_level(&plain, 1), 64 << 20);
    let mut dec = Decoder::new();
    let mut out = vec![0u8; 4096];
    let mut got = Vec::new();
    let mut pos = 0;
    loop {
        let (p, st) = if pos < stream.len() {
            dec.decode(&stream[pos..], &mut out).unwrap()
        } else {
            dec.finish(&mut out).unwrap()
        };
        pos += p.consumed;
        got.extend_from_slice(&out[..p.written]);
        // Never more than double what has been produced (plus the floor).
        assert!(
            dec.dict_allocated() <= 2 * got.len() + 8192,
            "{} allocated for {} bytes",
            dec.dict_allocated(),
            got.len()
        );
        if st == Status::StreamEnd {
            break;
        }
        assert!(p.consumed + p.written > 0, "stalled");
    }
    assert!(got == plain);
    assert!(dec.dict_allocated() >= plain.len());
    assert!(dec.dict_allocated() < 1 << 20);
}

/// A dictionary smaller than the data still wraps around correctly now
/// that it is grown lazily, and is never grown past its declared size.
/// (`plain` only repeats at distances below 4 KiB, so the 4 KiB header is
/// truthful.)
#[test]
fn small_dictionary_wraps_and_is_not_overgrown() {
    let mut x = 0x2545_f491u32;
    let period: Vec<u8> = (0..1500)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 24) as u8
        })
        .collect();
    let plain = period.repeat(200);
    for (dict, in_chunk, out_chunk) in [
        (4096u32, 1 << 20, 65536),
        (4096, 13, 7),
        (4097, 1000, 4096),
        (6000, 999, 4095),
        (65536, 1 << 20, 1),
    ] {
        let stream = with_header_dict(&encode_at_level(&plain, 1), dict);
        let mut dec = Decoder::new();
        let got = decode_chunked_with(&mut dec, &stream, in_chunk, out_chunk).unwrap();
        assert!(got == plain, "dict {dict}");
        // The ring keeps a few hundred bytes beyond the dictionary (the
        // oldest, out of every match's reach) as room for fast copies.
        let alloc = dec.dict_allocated();
        assert!(
            alloc >= dict as usize && alloc <= dict as usize + 1024,
            "dict {dict}: {alloc}"
        );
    }
}

/// Exceeding the limit is reported as soon as the 13-byte header is in, is
/// repeated by later calls, and `reset` keeps the configured limit.
#[test]
fn over_limit_header_is_reported_early_and_reset_keeps_the_limit() {
    let hello = hex(FIX_HELLO);
    let over = with_header_dict(&hello, (1 << 20) + 1);
    let mut dec = Decoder::with_config(DecoderConfig::with_max_dict_size(MIB));
    let mut out = [0u8; 64];
    for (i, b) in over[..12].iter().enumerate() {
        let (p, st) = dec.decode(std::slice::from_ref(b), &mut out).unwrap();
        assert_eq!(
            (p.consumed, p.written, st),
            (1, 0, Status::InputEmpty),
            "{i}"
        );
    }
    assert_eq!(dec.decode(&over[12..13], &mut out), Err(Error::Unsupported));
    assert_eq!(dec.decode(&over[13..], &mut out), Err(Error::Unsupported));
    assert_eq!(dec.finish(&mut out), Err(Error::Unsupported));
    assert_eq!(dec.dict_allocated(), 0);

    dec.reset();
    assert_eq!(dec.max_dict_size(), MIB);
    let ok = with_header_dict(&hello, 1 << 20);
    assert_eq!(
        decode_chunked_with(&mut dec, &ok, 3, 64).unwrap(),
        b"hello world"
    );
    dec.reset();
    assert_eq!(
        decode_chunked_with(&mut dec, &over, over.len(), 64),
        Err(Error::Unsupported)
    );
}

// ─── encoder round-trip tests ────────────────────────────────────────────

fn encode_one_shot(payload: &[u8]) -> Vec<u8> {
    let mut enc = Encoder::new();
    encode_with(&mut enc, payload)
}

fn encode_at_level(payload: &[u8], level: u8) -> Vec<u8> {
    let mut enc = Encoder::with_config(EncoderConfig { level });
    encode_with(&mut enc, payload)
}

fn encode_with(enc: &mut Encoder, payload: &[u8]) -> Vec<u8> {
    // The `.lzma` encoder is now a bounded-memory streaming encoder: it emits
    // range-coded output during `encode` as the sliding-window parse produces
    // it (header up front, then body), so we must drain `output` while feeding
    // input. A small scratch buffer exercises the `OutputFull` path.
    let mut out = Vec::new();
    let mut scratch = [0u8; 64];
    let mut consumed = 0;
    while consumed < payload.len() {
        let (p, status) = enc.encode(&payload[consumed..], &mut scratch).unwrap();
        out.extend_from_slice(&scratch[..p.written]);
        consumed += p.consumed;
        match status {
            Status::InputEmpty | Status::StreamEnd => break,
            Status::OutputFull => {
                // Drain and retry; making no progress at all is a real stall.
                if p.consumed == 0 && p.written == 0 {
                    panic!("encoder stalled mid-input");
                }
            }
        }
    }

    let mut buf = vec![0u8; 4096];
    loop {
        let (p, status) = enc.finish(&mut buf).unwrap();
        out.extend_from_slice(&buf[..p.written]);
        match status {
            Status::StreamEnd => break,
            Status::OutputFull | Status::InputEmpty => {
                if p.written == 0 {
                    panic!("encoder finish stalled");
                }
            }
        }
    }
    out
}

fn round_trip(payload: &[u8]) {
    let compressed = encode_one_shot(payload);
    let recovered = decode_one_shot(&compressed).expect("decoding our own output failed");
    assert_eq!(
        recovered,
        payload,
        "round-trip mismatch (input len {})",
        payload.len()
    );
}

#[test]
fn encode_empty_round_trip() {
    let compressed = encode_one_shot(b"");
    assert!(
        compressed.len() >= 13,
        "encoder must always emit a header, got {} bytes",
        compressed.len()
    );
    assert_eq!(
        compressed[0], 0x5d,
        "props byte = (pb=2)*5*9 + (lp=0)*9 + (lc=3)"
    );
    // Uncompressed size sentinel = u64::MAX.
    for &b in &compressed[5..13] {
        assert_eq!(b, 0xFF);
    }
    let recovered = decode_one_shot(&compressed).unwrap();
    assert!(recovered.is_empty());
}

#[test]
fn encode_single_byte_round_trip() {
    for b in [0u8, 1, 0x7F, 0xFE, 0xFF, b'A'] {
        let compressed = encode_one_shot(&[b]);
        let recovered = decode_one_shot(&compressed).unwrap();
        assert_eq!(recovered, vec![b], "byte 0x{:02x}", b);
    }
}

#[test]
fn encode_hello_world_round_trip() {
    round_trip(b"hello world");
}

#[test]
fn encode_small_text_round_trip() {
    round_trip(b"hello world! hello world! hello world!");
}

#[test]
fn encode_4kib_repeating_byte_round_trip() {
    // All-A's: dominated by rep matches.
    let payload = vec![b'A'; 4096];
    let compressed = encode_one_shot(&payload);
    // Highly compressible: should be well under 100 bytes for this case.
    assert!(
        compressed.len() < 100,
        "expected strong compression on repeating byte, got {} bytes",
        compressed.len()
    );
    let recovered = decode_one_shot(&compressed).unwrap();
    assert_eq!(recovered, payload);
}

#[test]
fn encode_byte_value_coverage() {
    // Every byte value 0..=255 in sequence, to exercise every literal path.
    let payload: Vec<u8> = (0u8..=255).collect();
    round_trip(&payload);
}

#[test]
fn encode_streaming_one_byte_chunks_round_trip() {
    let payload = b"The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog.";

    let mut enc = Encoder::new();
    let mut scratch = [0u8; 4];
    let mut compressed = Vec::new();
    // Streaming `.lzma` may emit header/body bytes during `encode`; drain them
    // and re-offer a byte until it is consumed. Feed exactly one input byte at
    // a time.
    for byte in payload {
        let mut consumed = 0;
        while consumed == 0 {
            let (p, _status) = enc
                .encode(core::slice::from_ref(byte), &mut scratch)
                .unwrap();
            compressed.extend_from_slice(&scratch[..p.written]);
            consumed += p.consumed;
            if p.consumed == 0 && p.written == 0 {
                panic!("encoder stalled feeding a single byte");
            }
        }
    }
    let mut buf = [0u8; 1];
    loop {
        let (p, status) = enc.finish(&mut buf).unwrap();
        compressed.extend_from_slice(&buf[..p.written]);
        match status {
            Status::StreamEnd => break,
            Status::OutputFull | Status::InputEmpty => {
                if p.written == 0 {
                    panic!("encoder finish stalled in single-byte streaming mode");
                }
            }
        }
    }

    // Also stream the decode side one byte at a time on input and output.
    let recovered = decode_chunked(&compressed, 1, 1).unwrap();
    assert_eq!(recovered, payload);
}

// ─── ≥64 KiB mixed corpus ───────────────────────────────────────────────

/// Build a ≥64 KiB corpus that compresses well but is not the
/// random-data pathology documented in BENCH.md (high-distance-slot path
/// is slow on incompressible input). Mixes a small alphabet with
/// long recurring phrases that benefit from match-finder depth.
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

/// Repeated "Lorem ipsum" buffer of at least 16 KiB — well past the point
/// where lzma at higher levels can find very long matches the lower-level
/// chain budget walks past.
fn lorem_corpus(min_len: usize) -> Vec<u8> {
    let chunk = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. ";
    let mut out = Vec::with_capacity(min_len + chunk.len());
    while out.len() < min_len {
        out.extend_from_slice(chunk.as_bytes());
    }
    out
}

#[test]
fn round_trip_level_1() {
    for input in [
        &b""[..],
        b"hello world",
        &b"abcabcabcabcabc".repeat(100)[..],
    ] {
        let compressed = encode_at_level(input, 1);
        let recovered = decode_one_shot(&compressed).unwrap();
        assert_eq!(recovered, input);
    }
}

#[test]
fn round_trip_level_9() {
    for input in [
        &b""[..],
        b"hello world",
        &b"abcabcabcabcabc".repeat(100)[..],
    ] {
        let compressed = encode_at_level(input, 9);
        let recovered = decode_one_shot(&compressed).unwrap();
        assert_eq!(recovered, input);
    }
}

#[test]
fn level_9_no_worse_than_level_1_on_compressible_corpus() {
    // The whole point of having levels: max-effort must produce output
    // at least as small as min-effort on a compressible corpus. We use a
    // ≥16 KiB lorem corpus so the chain-depth difference has room to
    // produce a measurable size delta — on tiny inputs LZMA's greedy
    // parser converges and the levels collapse.
    let input = lorem_corpus(16 * 1024);
    let lo = encode_at_level(&input, 1);
    let hi = encode_at_level(&input, 9);
    assert!(
        hi.len() <= lo.len(),
        "level 9 ({} bytes) was bigger than level 1 ({} bytes)",
        hi.len(),
        lo.len(),
    );
    // Sanity: both must roundtrip.
    assert_eq!(decode_one_shot(&lo).unwrap(), input);
    assert_eq!(decode_one_shot(&hi).unwrap(), input);
}

#[test]
fn out_of_range_level_is_clamped() {
    // Level 250 should produce a valid stream (clamped to 9) — we don't
    // expose a fallible constructor.
    let input = b"the rain in spain falls mainly on the plain";
    let compressed = encode_at_level(input, 250);
    assert_eq!(decode_one_shot(&compressed).unwrap(), input);
}

// ─── reset / reuse ──────────────────────────────────────────────────────

#[test]
fn reset_preserves_level_and_allows_reuse() {
    let input_a = b"alpha alpha alpha alpha alpha".as_slice();
    let input_b = b"bravo bravo bravo bravo bravo".as_slice();

    let mut enc = Encoder::with_config(EncoderConfig { level: 9 });
    let encoded_a = encode_with(&mut enc, input_a);
    enc.reset();
    let encoded_b = encode_with(&mut enc, input_b);

    assert_eq!(decode_one_shot(&encoded_a).unwrap(), input_a);
    assert_eq!(decode_one_shot(&encoded_b).unwrap(), input_b);

    // After reset, an encoder configured at level 9 should still be at
    // level 9. A fresh level-9 encoder on the same input must produce
    // an identical byte stream — this is the contract that reset
    // preserves configuration.
    let mut fresh = Encoder::with_config(EncoderConfig { level: 9 });
    let fresh_b = encode_with(&mut fresh, input_b);
    assert_eq!(encoded_b, fresh_b, "reset must preserve compression level");
}

#[test]
fn decoder_reset_allows_reuse() {
    let encoded_a = encode_one_shot(b"hello");
    let encoded_b = encode_one_shot(b"world");

    let mut dec = Decoder::new();
    assert_eq!(
        decode_chunked_with(&mut dec, &encoded_a, 64, 64).unwrap(),
        b"hello"
    );
    dec.reset();
    assert_eq!(
        decode_chunked_with(&mut dec, &encoded_b, 64, 64).unwrap(),
        b"world"
    );
}

// ─── algorithm-trait entry points ───────────────────────────────────────

#[test]
fn algorithm_encoder_decoder_round_trip() {
    let mut enc = <Lzma as Algorithm>::encoder();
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

    // Decode through Algorithm::decoder() as well.
    let mut dec = <Lzma as Algorithm>::decoder();
    let decoded = decode_chunked_with(&mut dec, &encoded, encoded.len(), 256).unwrap();
    assert_eq!(decoded, input);
}

#[test]
fn algorithm_encoder_with_uses_config() {
    let input = lorem_corpus(16 * 1024);
    let mut enc_lo = <Lzma as Algorithm>::encoder_with(EncoderConfig { level: 1 });
    let mut enc_hi = <Lzma as Algorithm>::encoder_with(EncoderConfig { level: 9 });
    let lo = encode_with(&mut enc_lo, &input);
    let hi = encode_with(&mut enc_hi, &input);
    assert!(
        hi.len() <= lo.len(),
        "encoder_with(level=9) was bigger than encoder_with(level=1): hi={} lo={}",
        hi.len(),
        lo.len(),
    );
    assert_eq!(decode_one_shot(&lo).unwrap(), input);
    assert_eq!(decode_one_shot(&hi).unwrap(), input);
}

// ─── factory lookup ─────────────────────────────────────────────────────

#[cfg(feature = "factory")]
mod factory {
    use compcol::Status;
    use compcol::factory;

    #[test]
    fn lookup_known() {
        assert!(factory::encoder_by_name("lzma").is_some());
        assert!(factory::decoder_by_name("lzma").is_some());
    }

    #[test]
    fn names_contains_lzma() {
        assert!(factory::names().contains(&"lzma"));
    }

    #[test]
    fn boxed_round_trip() {
        let mut enc = factory::encoder_by_name("lzma").unwrap();
        let mut dec = factory::decoder_by_name("lzma").unwrap();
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
        }

        // Decode — feed the whole thing in one go (the decoder's loop
        // tolerates partial draws), then drain anything still buffered,
        // then finish.
        let mut decoded = Vec::new();
        let mut consumed = 0;
        while consumed < encoded.len() {
            let (p, status) = dec.decode(&encoded[consumed..], &mut buf).unwrap();
            decoded.extend_from_slice(&buf[..p.written]);
            consumed += p.consumed;
            if matches!(status, Status::StreamEnd) {
                break;
            }
            if matches!(status, Status::InputEmpty) {
                break;
            }
        }
        loop {
            let (p, status) = dec.decode(&[], &mut buf).unwrap();
            decoded.extend_from_slice(&buf[..p.written]);
            if matches!(status, Status::StreamEnd) {
                break;
            }
            if p.written == 0 {
                break;
            }
        }
        loop {
            let (p, status) = dec.finish(&mut buf).unwrap();
            decoded.extend_from_slice(&buf[..p.written]);
            if matches!(status, Status::StreamEnd) {
                break;
            }
            if p.written == 0 {
                panic!("decoder finish stalled");
            }
        }
        assert_eq!(&decoded[..], input);
    }
}

// ─── interop with system xz --format=lzma (issue #14) ───────────────────

/// Regression for the encoder direction of issue #14 — assert the
/// encoder emits a liblzma-compatible "alone" header at every level.
///
/// The contract liblzma's `.lzma` reader enforces:
/// - byte 0       = properties packed `(pb*5 + lp)*9 + lc` = 0x5D for
///   the canonical `(lc=3, lp=0, pb=2)` triple.
/// - bytes 1..=4  = dictionary size, little-endian u32, ≥ 4 KiB.
/// - bytes 5..=12 = uncompressed size, little-endian u64. liblzma
///   accepts an exact size, but `xz --format=lzma -c` writes the
///   sentinel `u64::MAX` ("unknown size, terminate on EOS marker"),
///   and that's what we want our output to interoperate with. Anything
///   less than `u64::MAX` makes `xz -d` skip the EOS check and refuse
///   streams whose body terminates with an EOS marker.
///
/// If any of those bytes regress, `xz --format=lzma -dc` rejects our
/// output as "Compressed data is corrupt". The manual `xz` round-trip
/// across levels 0..=9 has been verified at PR time; this test locks
/// the header contract so a future encoder change can't silently
/// reintroduce the original interop bug.
#[test]
fn encoder_emits_liblzma_compatible_alone_header_at_every_level() {
    use compcol::Algorithm;
    use compcol::Encoder as _;

    let payload: Vec<u8> = b"the quick brown fox jumps over the lazy dog. ".repeat(100);

    for level in 0..=9u8 {
        let mut enc = compcol::lzma::Lzma::encoder_with(compcol::lzma::EncoderConfig { level });
        let mut out = Vec::new();
        let mut buf = vec![0u8; 4096];
        let mut consumed = 0;
        while consumed < payload.len() {
            let (p, _) = enc.encode(&payload[consumed..], &mut buf).unwrap();
            out.extend_from_slice(&buf[..p.written]);
            consumed += p.consumed;
        }
        loop {
            let (p, s) = enc.finish(&mut buf).unwrap();
            out.extend_from_slice(&buf[..p.written]);
            if matches!(s, Status::StreamEnd) {
                break;
            }
        }
        assert!(out.len() >= 13, "level {level}: header truncated");

        // Properties byte: (pb=2)*5 + (lp=0) = 10, *9 = 90, + (lc=3) = 93 = 0x5D.
        assert_eq!(out[0], 0x5D, "level {level}: properties byte not 0x5D");

        // Dictionary size: u32 LE, ≥ 4 KiB.
        let dict_size = u32::from_le_bytes([out[1], out[2], out[3], out[4]]);
        assert!(
            dict_size >= 4 * 1024,
            "level {level}: dict_size {dict_size} < 4 KiB"
        );

        // Uncompressed size: u64 LE, expected `u64::MAX` (unknown / EOS-marker
        // terminated). This is the bit that liblzma's `xz -d` needs in order
        // to honour the EOS marker we emit at the end of the stream.
        let unc = u64::from_le_bytes([
            out[5], out[6], out[7], out[8], out[9], out[10], out[11], out[12],
        ]);
        assert_eq!(
            unc,
            u64::MAX,
            "level {level}: uncompressed-size field is {unc:#x}, expected u64::MAX (unknown). \
             liblzma's `xz -d` interprets any other value as a known-size stream and refuses \
             the trailing EOS marker — this is the original #14 interop bug."
        );

        // Round-trips through our own decoder regardless.
        let back = compcol::vec::decompress_to_vec::<compcol::lzma::Lzma>(&out).unwrap();
        assert_eq!(back, payload, "level {level}: self round-trip failed");
    }
}

#[test]
fn xz_format_lzma_round_trips_via_vec_helper() {
    // Reporter's exact path: xz --format=lzma → vec::decompress_to_vec.
    // We don't depend on `xz` being on PATH; instead we hard-code a
    // small fixture produced offline by `echo "hello lzma alone" |
    // xz --format=lzma -c | xxd -i` (echo appends a trailing newline).
    const FIXTURE: &[u8] = &[
        0x5d, 0x00, 0x00, 0x80, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x34,
        0x19, 0x49, 0xee, 0x8d, 0xe9, 0x14, 0x8a, 0x6a, 0xa5, 0xd6, 0xb6, 0x11, 0x0a, 0xd7, 0x39,
        0x16, 0x6a, 0x19, 0x15, 0x45, 0xff, 0xfe, 0x66, 0xec, 0x00,
    ];
    let decoded = compcol::vec::decompress_to_vec::<compcol::lzma::Lzma>(FIXTURE).unwrap();
    assert_eq!(decoded, b"hello lzma alone\n");
}

#[test]
fn limited_decoder_at_exact_budget_terminates_cleanly() {
    // Used to fail with Error::OutputLimitExceeded because the decoder's
    // raw_finish couldn't recognize EOS once the budget exhausted the
    // output slice. The decoder produced exactly N bytes correctly but
    // never returned StreamEnd — the EOS packet (which emits zero
    // output bytes) wasn't being decoded inside drain_output. Fixed by
    // restructuring drain_output so EOS / packet-with-no-output paths
    // run regardless of remaining output capacity.
    use compcol::Algorithm;
    use compcol::limit::LimitedDecoder;
    let original = vec![b'A'; 65536];
    let compressed = compcol::vec::compress_to_vec::<compcol::lzma::Lzma>(&original).unwrap();

    let mut dec = LimitedDecoder::new(compcol::lzma::Lzma::decoder(), original.len() as u64);
    let mut buf = vec![0u8; 4096];
    let mut decoded = Vec::new();
    let mut consumed = 0;
    while consumed < compressed.len() {
        let (p, s) = dec.decode(&compressed[consumed..], &mut buf).unwrap();
        decoded.extend_from_slice(&buf[..p.written]);
        consumed += p.consumed;
        if matches!(s, compcol::Status::StreamEnd) {
            break;
        }
        if matches!(s, compcol::Status::InputEmpty) && consumed == compressed.len() {
            break;
        }
        if p.consumed == 0 && p.written == 0 {
            break;
        }
    }
    loop {
        let (p, s) = dec.finish(&mut buf).unwrap();
        decoded.extend_from_slice(&buf[..p.written]);
        if matches!(s, compcol::Status::StreamEnd) {
            break;
        }
    }
    assert_eq!(decoded, original);
}

/// Direction of the wire-level uniform "direct bits" used by long-distance
/// matches (slot >= 14): liblzma encodes MSB-first, and so must we. Issue
/// #14 was a regression where both encoder and decoder used LSB-first
/// internally — round-tripping cleanly with each other, but producing
/// streams `xz --format=lzma -d` mis-decoded the moment any match landed
/// in a slot >= 14 (i.e. distance >= 128).
///
/// The minimal repro from the issue is a 472-byte LCG pseudo-random
/// stream: incompressible enough that the encoder is forced to emit a
/// new MATCH at a high distance, which lands the encoder in the
/// direct-bits path. A separate 4 000-line test exercises the original
/// reporter's pattern (highly-compressible text with long-range
/// repetitions).
///
/// We don't shell out to `xz` here (no infrastructure dependency) — the
/// round-trip through our own decoder is sufficient *once both sides are
/// wire-correct*: the encoder writing MSB-first to a probability table
/// the decoder reads back identically is what proves the bug fixed,
/// because the only way the original LSB-first round-trip stayed green
/// was that BOTH sides shared the bug.
#[test]
fn encoder_round_trips_472_byte_lcg_pseudo_random() {
    // 472-byte minimal repro for #14. Encoding this with the old LSB-first
    // encoder produced a stream `xz -d` could not finish.
    let mut data = Vec::with_capacity(472);
    let mut state: u32 = 2_882_400_000;
    for _ in 0..472 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        data.push(((state >> 16) & 0xFF) as u8);
    }
    let compressed = encode_one_shot(&data);
    let decoded = decode_one_shot(&compressed).expect("decode after #14 fix");
    assert_eq!(decoded, data);
}

#[test]
fn encoder_round_trips_4000_line_long_range_text() {
    // 4 000 lines of "line NNNNN the quick brown fox жжж\n" — the original
    // reporter's pattern. Long-range repetitions push matches into slot >= 14,
    // which is exactly where the direct-bits LSB/MSB confusion bit.
    let mut data = Vec::new();
    for n in 0..4000u32 {
        // Match the reporter's exact bytes (Cyrillic жжж = 6 UTF-8 bytes).
        data.extend_from_slice(format!("line {n} the quick brown fox жжж\n").as_bytes());
    }
    let compressed = encode_one_shot(&data);
    let decoded = decode_one_shot(&compressed).expect("decode after #14 fix");
    assert_eq!(
        decoded.len(),
        data.len(),
        "length mismatch after round-trip"
    );
    assert_eq!(decoded, data);
}

/// Pin the direction of `decode_direct_bits_msb` independently of the
/// encoder by feeding an actual liblzma-produced stream that forces a
/// match into a high distance slot. The encoder's direction could in
/// theory regress in lockstep with the decoder and a pure round-trip
/// test wouldn't catch that — this fixture makes the decoder face
/// MSB-first direct bits no matter what the encoder does.
///
/// Fixture built offline from Python's stdlib:
/// ```python
/// import lzma
/// data = bytes(b for _ in range(4) for b in range(256))  # 1024 bytes
/// data = data + b'X' * 64 + data                         # 2112 bytes
/// compressed = lzma.compress(data, format=lzma.FORMAT_ALONE, preset=6)
/// ```
/// The 64-byte 'X' run pushes the second 1 024-byte block far enough
/// from its first occurrence (>= 1024 bytes) that liblzma emits a match
/// with `slot >= 14` — exactly the code path that uses the direct-bits
/// uniform encoding that issue #14 had backwards.
#[test]
fn decoder_handles_liblzma_long_distance_slot() {
    const LIBLZMA_LONGDIST: &[u8] = &[
        0x5d, 0x00, 0x00, 0x80, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00,
        0x00, 0x52, 0x50, 0x0a, 0x84, 0xf9, 0x9b, 0xb2, 0x80, 0x21, 0xa9, 0x69, 0xd6, 0x27, 0xe0,
        0x3e, 0x06, 0x5a, 0x5f, 0x04, 0x8d, 0x53, 0xd4, 0x04, 0xba, 0x39, 0x57, 0x05, 0x09, 0xc1,
        0x55, 0x24, 0xde, 0x9d, 0xb8, 0x71, 0x59, 0x31, 0x60, 0xa1, 0x9f, 0xf9, 0x6f, 0x49, 0x73,
        0xf2, 0xc8, 0xea, 0x8c, 0xba, 0x1a, 0x8b, 0x29, 0x69, 0x21, 0x80, 0xfe, 0x33, 0x83, 0x66,
        0xaf, 0x46, 0x6d, 0xec, 0x9e, 0x89, 0x8a, 0x0b, 0x83, 0xf0, 0x3c, 0x0e, 0x89, 0x8e, 0x3f,
        0xed, 0x5f, 0xe7, 0x9e, 0x90, 0xd9, 0x1c, 0xff, 0x32, 0xf4, 0xb2, 0xe0, 0x39, 0x51, 0xb2,
        0xd2, 0x14, 0x15, 0xb4, 0xc5, 0x71, 0xba, 0xdb, 0x06, 0xe3, 0x79, 0x9a, 0x9f, 0xbb, 0x38,
        0xc1, 0xb0, 0x00, 0xac, 0x93, 0x0b, 0xaa, 0x06, 0x19, 0x03, 0x12, 0x08, 0x15, 0x5b, 0x9b,
        0xc8, 0x48, 0xf0, 0x32, 0x2e, 0xfe, 0x2d, 0xa0, 0x87, 0xc8, 0xf0, 0xa4, 0xe0, 0xd2, 0x51,
        0xeb, 0x8d, 0x67, 0x56, 0x92, 0xb2, 0x4d, 0x84, 0xc5, 0xf1, 0x86, 0x31, 0xdf, 0x6a, 0x62,
        0x5b, 0xc2, 0x79, 0x2d, 0xd9, 0xf7, 0x3c, 0x73, 0xba, 0x74, 0x74, 0x07, 0xd8, 0x3c, 0xa9,
        0x56, 0x22, 0x24, 0xa1, 0x66, 0xf8, 0x5a, 0x84, 0x5f, 0x30, 0x67, 0xd2, 0xf6, 0x4b, 0x49,
        0x2e, 0x7f, 0x20, 0xeb, 0xdb, 0xf8, 0x10, 0x0e, 0x94, 0x78, 0x77, 0xc7, 0x3f, 0x6b, 0xef,
        0xb4, 0xcd, 0x95, 0xe2, 0x6f, 0xf6, 0x44, 0x6e, 0x06, 0xcf, 0x0b, 0x82, 0x1a, 0xcb, 0xdb,
        0x7a, 0xf0, 0x57, 0x8d, 0x98, 0xff, 0x90, 0xc0, 0x3e, 0xe6, 0xc1, 0x12, 0x41, 0x75, 0xee,
        0x03, 0x28, 0x96, 0xeb, 0x13, 0xfb, 0xa7, 0x28, 0xcc, 0xaf, 0x2c, 0xd5, 0x1d, 0xc8, 0x66,
        0x34, 0x99, 0x5b, 0x10, 0x51, 0x43, 0x31, 0x0f, 0xae, 0xbb, 0x9f, 0xff, 0xf7, 0x85, 0x07,
        0xc5,
    ];

    // Reconstruct the expected plaintext: 0..=255 cycled to 1024 bytes,
    // 64 'X', then the same 1024 bytes again.
    let mut expected: Vec<u8> = Vec::with_capacity(2112);
    for _ in 0..4 {
        for b in 0u8..=255 {
            expected.push(b);
        }
    }
    expected.extend(core::iter::repeat_n(b'X', 64));
    for _ in 0..4 {
        for b in 0u8..=255 {
            expected.push(b);
        }
    }

    let decoded = decode_one_shot(LIBLZMA_LONGDIST).expect("decode liblzma high-slot fixture");
    assert_eq!(decoded.len(), expected.len(), "length mismatch");
    assert_eq!(decoded, expected);
}

// ─── flush ──────────────────────────────────────────────────────────────
//
// `.lzma` has no in-band sync point: the range coder always holds its last
// few undetermined bytes until the EOS marker ends the stream. `flush`
// therefore guarantees only that everything given has been encoded and every
// settled byte emitted, so a decoder lags by no more than what those last
// few range-coder bytes cover. On incompressible input that is a handful of
// bytes; before `flush` did anything, the encoder sat on up to 64 KiB.

fn flush_noise(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 16) as u8
        })
        .collect()
}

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

fn xz_available() -> bool {
    std::process::Command::new("xz")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Run `xz --format=lzma -d -c` over `data`; returns its output whatever the
/// exit status.
fn xz_lzma_decode(data: &[u8]) -> std::process::Output {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("xz")
        .args(["--format=lzma", "-d", "-c"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let data = data.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&data);
    });
    let out = child.wait_with_output().unwrap();
    let _ = writer.join();
    out
}

/// After each flush, both our decoder and `xz` decode all but the last few
/// bytes given; the finished stream round-trips and `xz` accepts it.
fn check_flush_lag(level: u8, mode: Flush, out_chunk: usize) {
    const MAX_LAG: usize = 32;
    let xz = xz_available();
    let mut enc = Encoder::with_config(EncoderConfig { level });
    let mut wire = Vec::new();
    let mut given = Vec::new();
    for (i, n) in [1usize, 100, 5_000, 70_000, 3, 20_000]
        .into_iter()
        .enumerate()
    {
        let seg = flush_noise(n, i as u32);
        flush_test_encode(&mut enc, &seg, out_chunk, &mut wire);
        given.extend_from_slice(&seg);
        flush_test_flush(&mut enc, mode, out_chunk, &mut wire);
        let got = decode_prefix(&wire);
        assert!(
            given.starts_with(&got),
            "level {level}: decoded wrong bytes"
        );
        let lag = given.len() - got.len();
        assert!(
            lag <= MAX_LAG,
            "level {level} {mode:?}: decoder lags {lag} bytes after a flush at {}",
            given.len()
        );
        if xz {
            let out = xz_lzma_decode(&wire);
            assert!(
                given.starts_with(&out.stdout),
                "level {level}: xz decoded wrong"
            );
            let lag = given.len() - out.stdout.len();
            assert!(
                lag <= MAX_LAG,
                "level {level} {mode:?}: xz lags {lag} bytes after a flush at {}",
                given.len()
            );
        }
        // A second flush with nothing new given emits nothing.
        let before = wire.len();
        flush_test_flush(&mut enc, mode, out_chunk, &mut wire);
        assert_eq!(wire.len(), before, "empty {mode:?} flush emitted bytes");
    }
    flush_test_finish(&mut enc, out_chunk, &mut wire);
    assert_eq!(decode_chunked(&wire, 4096, 4096).unwrap(), given);
    if xz {
        let out = xz_lzma_decode(&wire);
        assert!(out.status.success() && out.stdout == given, "level {level}");
    }
}

#[test]
fn flush_emits_everything_but_the_range_coder_tail() {
    for level in [0, 6, 9] {
        check_flush_lag(level, Flush::Sync, 4096);
    }
    check_flush_lag(6, Flush::Full, 4096);
}

#[test]
fn flush_with_one_byte_output_buffer() {
    check_flush_lag(6, Flush::Sync, 1);
}

/// Repetitive data still round-trips through flushes, including a flush
/// before any input.
#[test]
fn flushed_compressible_stream_round_trips() {
    let text = lorem_corpus(50_000);
    let mut enc = Encoder::new();
    let mut wire = Vec::new();
    flush_test_flush(&mut enc, Flush::Sync, 4096, &mut wire);
    assert!(wire.is_empty(), "flush before any input emitted bytes");
    let mut given = Vec::new();
    for part in text.chunks(7_777) {
        flush_test_encode(&mut enc, part, 4096, &mut wire);
        given.extend_from_slice(part);
        flush_test_flush(&mut enc, Flush::Sync, 4096, &mut wire);
        assert!(given.starts_with(&decode_prefix(&wire)));
    }
    flush_test_finish(&mut enc, 4096, &mut wire);
    assert_eq!(decode_chunked(&wire, 4096, 4096).unwrap(), given);
    if xz_available() {
        let out = xz_lzma_decode(&wire);
        assert!(out.status.success() && out.stdout == given);
    }
}

// ─── more than 4 GiB of input ────────────────────────────────────────────
//
// The encoders' absolute input offsets used to be `usize`, so on 32-bit
// targets they wrapped at 4 GiB: `.lzma` silently dropped data, xz and
// lzma2 buffered without bound and then panicked. These stream a little
// over 4 GiB through an encoder straight into a decoder and compare the
// byte counts. They take minutes, so they are ignored by default; run on a
// 32-bit target with
// `cargo test --release --target i686-unknown-linux-gnu --features all
//  --test lzma -- --ignored four_gib`.
// The quick always-on equivalents are the `stream_encoder_crosses_4gib`
// unit tests next to each encoder.

fn four_gib_pipe<E: compcol::Encoder, D: compcol::Decoder>(mut enc: E, mut dec: D) {
    let total: u64 = (1u64 << 32) + (64 << 20);
    let inbuf = vec![0u8; 1 << 20];
    let mut comp = vec![0u8; 1 << 20];
    let mut plain = vec![0u8; 1 << 22];
    let (mut fed, mut decoded) = (0u64, 0u64);
    let mut feed = |b: &[u8], dec: &mut D, decoded: &mut u64| {
        let mut c = 0;
        loop {
            let (p, _) = dec.decode(&b[c..], &mut plain).unwrap();
            c += p.consumed;
            *decoded += p.written as u64;
            assert!(plain[..p.written].iter().all(|&x| x == 0));
            if p.consumed == 0 && p.written == 0 {
                break;
            }
        }
    };
    while fed < total {
        let n = (total - fed).min(inbuf.len() as u64) as usize;
        let mut c = 0;
        while c < n {
            let (p, _) = enc.encode(&inbuf[c..n], &mut comp).unwrap();
            c += p.consumed;
            feed(&comp[..p.written], &mut dec, &mut decoded);
        }
        fed += n as u64;
    }
    loop {
        let (p, st) = enc.finish(&mut comp).unwrap();
        feed(&comp[..p.written], &mut dec, &mut decoded);
        if st == Status::StreamEnd {
            break;
        }
    }
    let mut plain = vec![0u8; 1 << 22];
    loop {
        let (p, st) = dec.finish(&mut plain).unwrap();
        decoded += p.written as u64;
        if st == Status::StreamEnd || p.written == 0 {
            break;
        }
    }
    assert_eq!(decoded, fed);
}

#[test]
#[ignore = "streams 4 GiB; takes minutes"]
fn four_gib_lzma() {
    four_gib_pipe(
        Encoder::with_config(EncoderConfig { level: 0 }),
        Decoder::new(),
    );
}

#[cfg(feature = "xz")]
#[test]
#[ignore = "streams 4 GiB; takes minutes"]
fn four_gib_xz() {
    four_gib_pipe(
        compcol::xz::Encoder::with_config(compcol::xz::EncoderConfig { level: 0 }),
        compcol::xz::Decoder::new(),
    );
}

#[cfg(feature = "lzma2")]
#[test]
#[ignore = "streams 4 GiB; takes minutes"]
fn four_gib_lzma2() {
    four_gib_pipe(
        compcol::lzma2::Encoder::new(),
        compcol::lzma2::Decoder::default(),
    );
}

// ─── contiguous output (ContiguousDecoder) ───────────────────────────────
//
// `decode_contiguous` / `finish_contiguous` use the caller's buffer as the
// history and allocate no dictionary. Everything else — what is consumed,
// when the stream ends, what is rejected and how — must match the windowed
// `decode` / `finish` path, so most tests here run both and compare.

/// The windowed path, the reference: the whole of `input` in `in_chunk`
/// pieces through a large output buffer, then `finish`. Returns the output
/// and how many input bytes were consumed.
fn windowed_run(
    dec: &mut Decoder,
    input: &[u8],
    in_chunk: usize,
) -> Result<(Vec<u8>, usize), Error> {
    let mut out = Vec::new();
    let mut buf = vec![0u8; 1 << 16];
    let mut pos = 0;
    while pos < input.len() {
        let end = (pos + in_chunk).min(input.len());
        let (p, status) = dec.decode(&input[pos..end], &mut buf)?;
        out.extend_from_slice(&buf[..p.written]);
        pos += p.consumed;
        if status == Status::StreamEnd {
            return Ok((out, pos));
        }
        assert!(p.consumed + p.written > 0, "windowed decode stalled");
    }
    loop {
        let (p, status) = dec.finish(&mut buf)?;
        out.extend_from_slice(&buf[..p.written]);
        if status == Status::StreamEnd {
            return Ok((out, pos));
        }
        assert!(p.written > 0, "windowed finish stalled");
    }
}

/// The contiguous path. The output buffer starts `start` bytes long; on
/// every `OutputFull` a *new* buffer `step` bytes longer is allocated, the
/// decoded prefix copied over and the old one scribbled on, so a decoder
/// holding on to anything about the previous slice would be caught.
/// `step == 0` means the buffer must already be big enough.
fn contiguous_run(
    dec: &mut Decoder,
    input: &[u8],
    in_chunk: usize,
    start: usize,
    step: usize,
) -> Result<(Vec<u8>, usize), Error> {
    fn grow(out: &mut Vec<u8>, filled: usize, step: usize) {
        assert_eq!(filled, out.len(), "OutputFull with room left");
        assert!(step > 0, "OutputFull with a buffer that should be enough");
        let mut bigger = vec![0xA5u8; out.len() + step];
        bigger[..filled].copy_from_slice(&out[..filled]);
        out.fill(0x5A);
        *out = bigger;
    }
    let mut out = vec![0xA5u8; start];
    let mut filled = 0;
    let mut pos = 0;
    while pos < input.len() {
        let end = (pos + in_chunk).min(input.len());
        let (p, status) = dec.decode_contiguous(&input[pos..end], &mut out, filled)?;
        assert!(p.written <= out.len() - filled);
        pos += p.consumed;
        filled += p.written;
        match status {
            Status::StreamEnd => {
                out.truncate(filled);
                return Ok((out, pos));
            }
            Status::OutputFull => grow(&mut out, filled, step),
            Status::InputEmpty => assert_eq!(pos, end, "InputEmpty with input left"),
        }
    }
    loop {
        let (p, status) = dec.finish_contiguous(&mut out, filled)?;
        assert_eq!(p.consumed, 0);
        filled += p.written;
        if status == Status::StreamEnd {
            out.truncate(filled);
            return Ok((out, pos));
        }
        grow(&mut out, filled, step);
    }
}

/// Decode `stream` both ways with decoders from `make` and check that the
/// contiguous path agrees with the windowed one on output, consumption and
/// error, for the given ways of feeding input and growing the buffer.
/// `shapes` is `(in_chunk, start, step)`. Returns the windowed result for
/// the input in one piece.
fn assert_paths_agree(
    make: &dyn Fn() -> Decoder,
    stream: &[u8],
    shapes: &[(usize, usize, usize)],
    ctx: &str,
) -> Result<(Vec<u8>, usize), Error> {
    let whole = stream.len().max(1);
    let reference = windowed_run(&mut make(), stream, whole);
    for &(in_chunk, start, step) in shapes {
        let ctx = format!("{ctx}: in {in_chunk}, buffer {start}+{step}");
        let want = if in_chunk >= whole {
            reference.clone()
        } else {
            windowed_run(&mut make(), stream, in_chunk)
        };
        let mut dec = make();
        let got = contiguous_run(&mut dec, stream, in_chunk, start, step);
        assert_eq!(dec.dict_allocated(), 0, "{ctx}: dictionary allocated");
        match (&got, &want) {
            (Ok((g, gc)), Ok((w, wc))) => {
                assert!(g == w, "{ctx}: output differs");
                if in_chunk >= whole {
                    assert_eq!(gc, wc, "{ctx}: consumed");
                } else {
                    // Input in small pieces: either path may have taken up
                    // to a packet's worth of lookahead (20 bytes) past the
                    // end of the stream in calls before the last one, and
                    // where those calls fall depends on when the output
                    // filled up.
                    assert!(gc.abs_diff(*wc) <= 20, "{ctx}: consumed {gc} / {wc}");
                }
            }
            (Err(g), Err(w)) => assert_eq!(g, w, "{ctx}"),
            _ => panic!(
                "{ctx}: contiguous {:?}, windowed {:?}",
                got.as_ref().map(|r| r.0.len()),
                want.as_ref().map(|r| r.0.len())
            ),
        }
    }
    reference
}

/// Feeding and buffer-growth shapes for a stream decoding to `n` bytes:
/// whole input / 1-byte input / odd chunks, against an exact-size buffer,
/// one that starts empty or tiny and grows a little at a time, and one
/// that is too big.
fn contiguous_shapes(n: usize, stream_len: usize) -> Vec<(usize, usize, usize)> {
    let whole = stream_len.max(1);
    let mut v = vec![
        (whole, n, 0),
        (whole, n + 1000, 0),
        (whole, 0, n / 7 + 1),
        (whole, 1, n / 3 + 13),
        (977, n / 2, n / 5 + 1),
    ];
    if stream_len <= 1 << 14 {
        v.extend([(1, n, 0), (1, 0, n / 50 + 1), (7, 3, n / 20 + 3)]);
    }
    if n <= 4096 {
        v.extend([(whole, 0, 1), (1, 0, 1), (3, 1, 2)]);
    }
    v
}

/// Payloads from empty to tens of kilobytes, compressible and not.
fn contiguous_payloads() -> Vec<(&'static str, Vec<u8>)> {
    let mut long_range = flush_noise(6_000, 3);
    long_range.extend(flush_noise(6_000, 3));
    long_range.extend_from_slice(&lorem_corpus(1_000));
    long_range.extend(flush_noise(2_000, 3));
    vec![
        ("empty", Vec::new()),
        ("one byte", vec![b'x']),
        ("hello", b"hello hello hello hello".to_vec()),
        ("run", vec![b'A'; 5000]),
        ("period 3", b"abc".repeat(700)),
        ("lorem", lorem_corpus(20_000)),
        ("mixed", mixed_corpus()[..16_000].to_vec()),
        ("noise", flush_noise(8_000, 11)),
        ("long range", long_range),
    ]
}

/// Our encoder's output at several levels, with an end marker, with a
/// declared size, and with both: the contiguous path gives what the
/// windowed one gives, however the input arrives and the buffer grows.
#[test]
fn contiguous_matches_windowed() {
    for (name, payload) in contiguous_payloads() {
        // (Setting up a high-level encoder is what costs time here.)
        let levels: &[u8] = if payload.len() > 6_000 {
            &[1]
        } else if name == "hello" {
            &[0, 6, 9]
        } else {
            &[0, 6]
        };
        for &level in levels {
            let marker = encode_at_level(&payload, level);
            let mut both = marker.clone();
            both[5..13].copy_from_slice(&(payload.len() as u64).to_le_bytes());
            let mut streams = vec![("marker", marker), ("both", both)];
            if level == levels[0] {
                streams.push(("known", known_size_stream(&payload)));
            }
            for (kind, stream) in &streams {
                let ctx = format!("{name} level {level} {kind}");
                // Junk after the stream must stay unconsumed either way.
                let mut input = stream.clone();
                input.extend_from_slice(&[0x55; 100]);
                let shapes = contiguous_shapes(payload.len(), input.len());
                let (out, consumed) =
                    assert_paths_agree(&Decoder::new, &input, &shapes, &ctx).unwrap();
                assert!(out == payload, "{ctx}");
                assert_eq!(consumed, stream.len(), "{ctx}");
                // And without the junk (the end then comes from `finish`
                // when the input is fed in small pieces).
                let shapes = &shapes[if payload.len() > 6_000 { 2 } else { 0 }..];
                let (out, consumed) =
                    assert_paths_agree(&Decoder::new, stream, shapes, &ctx).unwrap();
                assert!(out == payload, "{ctx}");
                assert_eq!(consumed, stream.len(), "{ctx}");
            }
        }
    }
}

/// A few megabytes, mostly matches, with incompressible stretches: the
/// buffer is reallocated many times while it holds megabytes of history.
#[test]
fn contiguous_matches_windowed_on_megabytes() {
    let noise = flush_noise(100_000, 5);
    let mut payload = Vec::new();
    while payload.len() < 3_000_000 {
        payload.extend_from_slice(&noise[payload.len() % 977..]);
        payload.extend_from_slice(&lorem_corpus(30_000));
    }
    let stream = encode_at_level(&payload, 1);
    let n = payload.len();
    let shapes = [
        (stream.len(), n, 0),
        (stream.len(), 0, 65_537),
        (4096, 1 << 20, 300_001),
    ];
    let (out, consumed) = assert_paths_agree(&Decoder::new, &stream, &shapes, "megabytes").unwrap();
    assert!(out == payload);
    assert_eq!(consumed, stream.len());
}

/// Reference streams from liblzma (via Python).
#[test]
fn contiguous_decodes_liblzma_fixtures() {
    for (fix, want) in [
        (FIX_EMPTY, Vec::new()),
        (FIX_HELLO, b"hello world".to_vec()),
        (FIX_REP4K, vec![b'A'; 4096]),
    ] {
        let stream = hex(fix);
        let shapes = contiguous_shapes(want.len(), stream.len());
        let (out, consumed) = assert_paths_agree(&Decoder::new, &stream, &shapes, fix).unwrap();
        assert_eq!(out, want);
        assert_eq!(consumed, stream.len());
    }
}

/// An exact-size buffer is enough, with or without an end marker and
/// however the input is cut: `OutputFull` is only reported when a decoded
/// byte has nowhere to go.
#[test]
fn contiguous_exact_size_buffer_reaches_the_end() {
    let payload = lorem_corpus(3000);
    for stream in [encode_one_shot(&payload), known_size_stream(&payload)] {
        for in_chunk in [stream.len(), 1, 5, 64] {
            let mut dec = Decoder::new();
            let mut out = vec![0u8; payload.len()];
            let (mut filled, mut pos) = (0, 0);
            let mut ended = false;
            while pos < stream.len() && !ended {
                let end = (pos + in_chunk).min(stream.len());
                let (p, status) = dec
                    .decode_contiguous(&stream[pos..end], &mut out, filled)
                    .unwrap();
                pos += p.consumed;
                filled += p.written;
                assert_ne!(status, Status::OutputFull, "in {in_chunk} at {pos}");
                ended = status == Status::StreamEnd;
            }
            if !ended {
                let (p, status) = dec.finish_contiguous(&mut out, filled).unwrap();
                filled += p.written;
                assert_eq!(status, Status::StreamEnd);
            }
            assert_eq!(pos, stream.len());
            assert_eq!(filled, payload.len());
            assert!(out == payload);
            // After the end: nothing consumed, nothing written.
            let (p, status) = dec
                .decode_contiguous(&[0x55; 64], &mut out, filled)
                .unwrap();
            assert_eq!((p.consumed, p.written, status), (0, 0, Status::StreamEnd));
            let (p, status) = dec.finish_contiguous(&mut out, filled).unwrap();
            assert_eq!((p.written, status), (0, Status::StreamEnd));
        }
    }
}

/// A buffer that is too short stops the decoder with `OutputFull` in the
/// middle of the stream (here mostly inside a match) and nothing is lost
/// when the decoding goes on in a longer buffer at another address.
#[test]
fn contiguous_match_cut_by_the_end_of_the_buffer_resumes() {
    let payload = b"abcdefgh".repeat(40);
    let stream = encode_one_shot(&payload);
    // Bytes after the stream, so that `decode` has the lookahead to reach
    // the end by itself.
    let mut input = stream.clone();
    input.extend_from_slice(&[0x55; 64]);
    for cut in 0..payload.len() {
        let mut dec = Decoder::new();
        let mut small = vec![0u8; cut];
        let (p, status) = dec.decode_contiguous(&input, &mut small, 0).unwrap();
        assert_eq!((p.written, status), (cut, Status::OutputFull), "cut {cut}");
        assert_eq!(small[..], payload[..cut]);
        // Asking again without room changes nothing.
        let (p2, status) = dec
            .decode_contiguous(&input[p.consumed..], &mut small, cut)
            .unwrap();
        assert_eq!((p2.written, status), (0, Status::OutputFull), "cut {cut}");
        let (p3, status) = dec.finish_contiguous(&mut small, cut).unwrap();
        assert_eq!((p3.written, status), (0, Status::OutputFull), "cut {cut}");
        let pos = p.consumed + p2.consumed;

        let mut big = vec![0xEEu8; payload.len() + 5];
        big[..cut].copy_from_slice(&small);
        drop(small);
        let (p, status) = dec.decode_contiguous(&input[pos..], &mut big, cut).unwrap();
        assert_eq!(status, Status::StreamEnd, "cut {cut}");
        assert_eq!(pos + p.consumed, stream.len(), "cut {cut}");
        assert_eq!(cut + p.written, payload.len(), "cut {cut}");
        assert_eq!(big[..payload.len()], payload[..], "cut {cut}");
        assert_eq!(big[payload.len()..], [0xEE; 5], "cut {cut}: overrun");
    }
}

/// Every damaged or cut stream gets the same verdict from both paths.
#[test]
fn contiguous_rejects_what_windowed_rejects() {
    let check = |stream: &[u8], n: usize, ctx: &str| {
        let whole = stream.len().max(1);
        let shapes = [(whole, n + 64, 0), (whole, 0, 5), (1, 0, 7), (7, 3, 64)];
        assert_paths_agree(&Decoder::new, stream, &shapes, ctx).map(|r| r.0)
    };

    // Header and range-coder initialisation.
    let hello = hex(FIX_HELLO);
    let mut s = hello.clone();
    s[0] = 0xFF;
    assert_eq!(check(&s, 11, "props"), Err(Error::BadHeader));
    let mut s = hello.clone();
    s[0] = 4 * 9 + 8; // lc = 8, lp = 4: lc + lp > 4
    assert_eq!(check(&s, 11, "lc+lp"), Err(Error::BadHeader));
    let mut s = hello.clone();
    s[13] = 0x01;
    assert_eq!(check(&s, 11, "init byte"), Err(Error::Corrupt));

    // Truncation at every length.
    let payload = lorem_corpus(600);
    for stream in [
        hello.clone(),
        encode_one_shot(&payload),
        known_size_stream(&payload),
    ] {
        for cut in 0..stream.len() {
            let ctx = format!("cut {cut}/{}", stream.len());
            assert_eq!(
                check(&stream[..cut], 600, &ctx),
                Err(Error::UnexpectedEnd),
                "{ctx}"
            );
        }
    }

    // Declared size against what the stream holds.
    let mut s = hello.clone();
    s[5..13].copy_from_slice(&5u64.to_le_bytes());
    assert_eq!(check(&s, 11, "data past size"), Err(Error::Corrupt));
    let mut s = hello.clone();
    s[5..13].copy_from_slice(&12u64.to_le_bytes());
    assert_eq!(check(&s, 12, "marker before size"), Err(Error::Corrupt));
    let data = b"abcabcabcabcabcabcabcabcabcabc";
    let good = encode_one_shot(data);
    for (size, ok) in [
        (30u64, true),
        (29, false),
        (26, false),
        (4, false),
        (31, false),
    ] {
        let mut s = good.clone();
        s[5..13].copy_from_slice(&size.to_le_bytes());
        let r = check(&s, 31, &format!("size {size}"));
        if ok {
            assert_eq!(r.unwrap(), data);
        } else {
            assert_eq!(r, Err(Error::Corrupt), "size {size}");
        }
    }
    // A declared size the marker-less stream has no data for.
    let mut s = known_size_stream(&payload);
    s[5..13].copy_from_slice(&601u64.to_le_bytes());
    assert!(check(&s, 601, "size too large").is_err());

    // Every byte of a small stream changed: whatever the windowed path
    // makes of it (an error, or some other output), so does the contiguous
    // one. The dictionary limit is lifted so that a changed dictionary
    // size field is not what makes the difference.
    let unlimited = || Decoder::new().with_max_dict_size(MAX_DICT_SIZE);
    let stream = encode_at_level(&mixed_corpus()[..1500], 6);
    let mut errors = 0;
    for i in 0..stream.len() {
        for flip in [0x01u8, 0x80] {
            let mut s = stream.clone();
            s[i] ^= flip;
            let shapes = [(s.len(), 0, 997), (5, 0, 4096)];
            let r = assert_paths_agree(&unlimited, &s, &shapes, &format!("flip {i}"));
            errors += r.is_err() as usize;
        }
    }
    assert!(errors > stream.len(), "only {errors} flips were errors");
}

/// A match may not reach further back than the dictionary size in the
/// header, even though in contiguous mode the bytes are still there: the
/// same streams are rejected as with a real window.
#[test]
fn contiguous_enforces_the_declared_dictionary_size() {
    // 12 KiB of noise twice: the second copy is matches at distance 12288.
    let noise = flush_noise(12 * 1024, 9);
    let mut payload = noise.clone();
    payload.extend_from_slice(&noise);
    let stream = encode_at_level(&payload, 6);
    assert!(stream.len() < 14 * 1024, "second half must be matches");
    let shapes = contiguous_shapes(payload.len(), stream.len());

    // Dictionaries that cover the distance: fine in both.
    for dict in [12 * 1024, 16 * 1024, 1 << 20] {
        let s = with_header_dict(&stream, dict);
        let ctx = format!("dict {dict}");
        let (out, _) = assert_paths_agree(&Decoder::new, &s, &shapes, &ctx).unwrap();
        assert!(out == payload, "{ctx}");
    }
    // Dictionaries that do not (0 means the 4 KiB minimum): corrupt in both.
    for dict in [0, 4096, 8192, 12 * 1024 - 1] {
        let s = with_header_dict(&stream, dict);
        let ctx = format!("dict {dict}");
        let r = assert_paths_agree(&Decoder::new, &s, &shapes, &ctx);
        assert_eq!(r, Err(Error::Corrupt), "{ctx}");
    }
}

/// A header declaring a 1 GiB (or 4 GiB − 1) dictionary costs nothing in
/// contiguous mode — and `max_dict_size`, the dictionary's memory budget,
/// is not applied there, since there is no dictionary.
#[test]
fn contiguous_allocates_no_dictionary() {
    let payload = mixed_corpus();
    for dict in [1u32 << 30, u32::MAX] {
        for (plain, stream) in [
            (b"hello world".to_vec(), hex(FIX_HELLO)),
            (payload.clone(), encode_at_level(&payload, 1)),
        ] {
            let mut stream = with_header_dict(&stream, dict);
            let stream_len = stream.len();
            stream.extend_from_slice(&[0x55; 64]);
            // The windowed path refuses it under the default 64 MiB limit …
            let mut dec = Decoder::new();
            assert_eq!(
                windowed_run(&mut dec, &stream, stream.len()),
                Err(Error::Unsupported)
            );
            // … the contiguous one decodes it, whatever the limit.
            for limit in [0, DEFAULT_MAX_DICT_SIZE, MAX_DICT_SIZE] {
                let ctx = format!("dict {dict} limit {limit}");
                let mut dec = Decoder::new().with_max_dict_size(limit);
                assert_eq!(dec.dict_allocated(), 0, "{ctx}");
                // Header, range-coder start and the first bytes.
                let mut out = vec![0u8; 4];
                let (p, status) = dec.decode_contiguous(&stream, &mut out, 0).unwrap();
                assert_eq!((p.written, status), (4, Status::OutputFull), "{ctx}");
                assert_eq!(out[..], plain[..4], "{ctx}");
                assert_eq!(dec.dict_allocated(), 0, "{ctx}");
                // The whole stream, with the buffer growing.
                dec.reset();
                let (got, consumed) =
                    contiguous_run(&mut dec, &stream, stream.len(), 64, 4096).unwrap();
                assert!(got == plain, "{ctx}");
                assert_eq!(consumed, stream_len, "{ctx}");
                assert_eq!(dec.dict_allocated(), 0, "{ctx}");
            }
        }
    }
}

/// A stream is decoded one way or the other; the other way's calls, and a
/// `filled` that is not what the decoder wrote, are `Unsupported` and
/// change nothing. `reset` allows either way again.
#[test]
fn contiguous_and_windowed_calls_do_not_mix() {
    let payload = mixed_corpus()[..3000].to_vec();
    let stream = encode_one_shot(&payload);
    let half = stream.len() / 2;
    let mut scratch = vec![0u8; 4096];
    let mut dec = Decoder::new();

    // Begun contiguous: the windowed calls are refused, and the stream
    // carries on unharmed.
    let mut out = vec![0u8; 100];
    let (p, status) = dec.decode_contiguous(&stream[..half], &mut out, 0).unwrap();
    assert_eq!((p.written, status), (100, Status::OutputFull));
    let pos = p.consumed;
    assert_eq!(
        dec.decode(&stream[pos..], &mut scratch),
        Err(Error::Unsupported)
    );
    assert_eq!(dec.finish(&mut scratch), Err(Error::Unsupported));
    assert_eq!(
        dec.discard_output(&stream[pos..], 10),
        Err(Error::Unsupported)
    );

    // A `filled` that disagrees with what was written, or does not fit.
    out.resize(4000, 0);
    for bad in [0, 99, 101, 4000, 4001, usize::MAX] {
        assert_eq!(
            dec.decode_contiguous(&stream[pos..], &mut out, bad),
            Err(Error::Unsupported),
            "filled {bad}"
        );
        assert_eq!(
            dec.finish_contiguous(&mut out, bad),
            Err(Error::Unsupported),
            "filled {bad}"
        );
    }
    assert_eq!(
        dec.decode_contiguous(&stream[pos..], &mut out[..50], 100),
        Err(Error::Unsupported)
    );
    let (p, status) = dec
        .decode_contiguous(&stream[pos..], &mut out, 100)
        .unwrap();
    assert_eq!(status, Status::InputEmpty);
    assert_eq!(pos + p.consumed, stream.len());
    let (p2, status) = dec.finish_contiguous(&mut out, 100 + p.written).unwrap();
    assert_eq!(status, Status::StreamEnd);
    assert_eq!(out[..100 + p.written + p2.written], payload[..]);
    // Still a contiguous stream after its end.
    assert_eq!(dec.decode(&[], &mut scratch), Err(Error::Unsupported));
    assert_eq!(dec.finish(&mut scratch), Err(Error::Unsupported));

    // After a reset: windowed, and now the contiguous calls are refused.
    dec.reset();
    let (p, status) = dec.decode(&stream[..half], &mut scratch[..100]).unwrap();
    assert_eq!((p.written, status), (100, Status::OutputFull));
    let pos = p.consumed;
    for filled in [0, 100] {
        assert_eq!(
            dec.decode_contiguous(&stream[pos..], &mut out, filled),
            Err(Error::Unsupported)
        );
        assert_eq!(
            dec.finish_contiguous(&mut out, filled),
            Err(Error::Unsupported)
        );
    }
    let (p, status) = dec.decode(&stream[pos..], &mut scratch[100..]).unwrap();
    assert_eq!(status, Status::InputEmpty);
    let (p2, status) = dec.finish(&mut scratch[100 + p.written..]).unwrap();
    assert_eq!(status, Status::StreamEnd);
    assert_eq!(scratch[..100 + p.written + p2.written], payload[..]);
    assert_eq!(dec.finish_contiguous(&mut out, 0), Err(Error::Unsupported));

    // A refused first call does not pick a path.
    dec.reset();
    assert_eq!(
        dec.decode_contiguous(&stream, &mut out, 1),
        Err(Error::Unsupported)
    );
    assert_eq!(
        decode_chunked_with(&mut dec, &stream, 100, 100).unwrap(),
        payload
    );

    // Reset, one way then the other, on the same decoder.
    for _ in 0..3 {
        dec.reset();
        let (got, consumed) = contiguous_run(&mut dec, &stream, 300, 10, 500).unwrap();
        assert_eq!((got, consumed), (payload.clone(), stream.len()));
        dec.reset();
        assert_eq!(
            decode_chunked_with(&mut dec, &stream, 300, 500).unwrap(),
            payload
        );
    }
}

/// Through `Box<dyn ContiguousDecoder>`, as the factory hands it out.
#[test]
fn contiguous_through_the_trait_object() {
    let payload = lorem_corpus(5000);
    let stream = encode_one_shot(&payload);
    let mut dec: Box<dyn ContiguousDecoder> = Box::new(Decoder::new());
    let mut out = vec![0u8; payload.len()];
    let (p, status) = dec.decode_contiguous(&stream, &mut out, 0).unwrap();
    assert_eq!((p.consumed, status), (stream.len(), Status::InputEmpty));
    let (p2, status) = dec.finish_contiguous(&mut out, p.written).unwrap();
    assert_eq!(status, Status::StreamEnd);
    assert_eq!(p.written + p2.written, payload.len());
    assert!(out == payload);
    assert_eq!(dec.decode(&[], &mut out), Err(Error::Unsupported));
    dec.reset();
    let (p, _) = dec.decode(&stream, &mut out).unwrap();
    let (p2, status) = dec.finish(&mut out[p.written..]).unwrap();
    assert_eq!(status, Status::StreamEnd);
    assert_eq!(p.written + p2.written, payload.len());
}
