//! Streaming round-trip tests for the XPress Huffman codec.
//!
//! Canonical (Progress, Status) driver. Encoder and decoder are
//! exercised at chunk granularity and via the runtime factory.

#![cfg(feature = "xpress_huffman")]

use compcol::xpress_huffman::{Decoder, Encoder, EncoderConfig, XpressHuffman};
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
                    panic!("xpress huffman encoder finish stalled");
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
                    panic!("xpress huffman decoder finish stalled");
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

/// Pack `bits` (MSB-first) into MS-XCA 16-bit little-endian words, padded
/// with zero words up to `words` total.
fn pack_words(bits: &[bool], words: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for w in 0..words {
        let mut v = 0u16;
        for i in 0..16 {
            if bits.get(w * 16 + i).copied().unwrap_or(false) {
                v |= 1 << (15 - i);
            }
        }
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// MS-XCA §2.2.4 checks `OutputPosition >= BlockEnd` only before each
/// symbol, so a match may run past the 65,536-byte block end and the next
/// block's `BlockEnd` is counted from wherever that match stopped. The
/// decoder used to cut such a match short at the block end, losing bytes.
#[test]
fn match_may_cross_block_end() {
    // Block 1: nine literal 'a's (code 0), then 3855 matches of length 17,
    // offset 1 (symbol 256 + 14, code 1) → 9 + 3855 * 17 = 65544 bytes; the
    // last match starts 9 bytes before the block end and runs 8 past it.
    let mut table1 = [0u8; 256];
    table1[97 / 2] |= 1 << 4; // symbol 97 ('a'), odd → high nibble
    table1[270 / 2] |= 1; // symbol 270, even → low nibble
    let mut bits = vec![false; 9];
    bits.extend(std::iter::repeat_n(true, 3855));
    // Words the decoder consumes: the 2-word prefill plus one refill per
    // 16 bits beyond the first 16.
    let words1 = 2 + (bits.len() - 16).div_ceil(16);
    // Block 2: a single 'b' (symbol 98, code 0; symbol 256 fills the tree).
    let mut table2 = [0u8; 256];
    table2[98 / 2] |= 1;
    table2[256 / 2] |= 1;

    let total = 65544 + 1;
    let mut stream = (total as u32).to_le_bytes().to_vec();
    stream.extend_from_slice(&table1);
    stream.extend_from_slice(&pack_words(&bits, words1));
    stream.extend_from_slice(&table2);
    stream.extend_from_slice(&pack_words(&[false], 3));

    let mut expected = vec![b'a'; 65544];
    expected.push(b'b');
    let decoded = decode_chunked(&stream, stream.len(), 1 << 20).unwrap();
    assert!(
        decoded == expected,
        "decoded {} bytes, first diff {:?}",
        decoded.len(),
        decoded.iter().zip(&expected).position(|(a, b)| a != b)
    );
    let decoded = decode_chunked(&stream, 7, 1000).unwrap();
    assert!(
        decoded == expected,
        "decoded {} bytes, first diff {:?}",
        decoded.len(),
        decoded.iter().zip(&expected).position(|(a, b)| a != b)
    );
}

// ─── algorithm metadata ─────────────────────────────────────────────────

#[test]
fn name_is_xpress_huffman() {
    assert_eq!(<XpressHuffman as Algorithm>::NAME, "xpress-huffman");
}

#[test]
fn default_config_level_is_zero() {
    assert_eq!(EncoderConfig::default().level, 0);
}

// ─── round-trip tests ──────────────────────────────────────────────────

#[test]
fn round_trip_empty() {
    let encoded = encode_all(b"");
    // 4-byte length header + no block payload.
    assert_eq!(encoded.len(), 4);
    assert_eq!(&encoded[..4], &[0, 0, 0, 0]);
    let decoded = decode_chunked(&encoded, 4096, 4096).unwrap();
    assert_eq!(decoded, b"");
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
fn round_trip_repeating_short() {
    round_trip(b"abcabcabcabcabcabc");
}

#[test]
fn round_trip_repeating_64kib() {
    // Exactly one full 64 KiB block of repeating phrase.
    let phrase = b"the quick brown fox jumps over the lazy dog ";
    let mut input = Vec::new();
    while input.len() < 64 * 1024 {
        input.extend_from_slice(phrase);
    }
    input.truncate(64 * 1024);
    round_trip(&input);
}

#[test]
fn round_trip_mixed_corpus() {
    let mut input = Vec::new();
    input.extend(core::iter::repeat_n(b'a', 10));
    input.extend(b"and a quick fox jumps over");
    input.extend(core::iter::repeat_n(b'z', 200));
    input.extend(b"final tail");
    round_trip(&input);
}

#[test]
fn round_trip_pseudo_random_8kib() {
    // 8 KiB of LCG output: low compressibility. Verifies that the
    // encoder's match search and Huffman table handle skewed/uneven
    // distributions correctly.
    let mut state: u32 = 0xC0FFEEu32;
    let mut input = Vec::with_capacity(8 * 1024);
    for _ in 0..(8 * 1024) {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        input.push((state >> 16) as u8);
    }
    round_trip(&input);
}

#[test]
fn round_trip_long_match_escape() {
    // A run of 1000 'a' bytes after a single 'a' literal exercises the
    // long-match escape path (length - 3 > 14 triggers length_class=15).
    let mut input = Vec::new();
    input.push(b'a');
    input.extend(core::iter::repeat_n(b'a', 1000));
    round_trip(&input);
}

#[test]
fn round_trip_multi_block() {
    // 130 KiB → 2 full blocks + a tail. Verifies the inter-block
    // boundary on both sides.
    let mut state: u32 = 0xDEAD_BEEFu32;
    let mut input = Vec::with_capacity(130 * 1024);
    let phrases: &[&[u8]] = &[
        b"alpha alpha alpha ",
        b"bravo bravo bravo ",
        b"charlie delta echo ",
    ];
    let mut p = 0;
    while input.len() < 130 * 1024 {
        for _ in 0..16 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            input.push((state >> 16) as u8);
        }
        input.extend_from_slice(phrases[p % phrases.len()]);
        p += 1;
    }
    input.truncate(130 * 1024);
    round_trip(&input);
}

// ─── cross-drain back-reference regression ─────────────────────────────

/// Regression for the cross-block / cross-drain back-reference underflow
/// (DoS panic). The decoder's `decoded` buffer is cleared every time it
/// is fully drained to the caller; back-references that reach across such
/// a drain boundary must read from the retained history, not the cleared
/// buffer. Decoding a multi-block, highly back-referential stream through
/// a 1-byte output buffer forces a drain after essentially every emitted
/// byte, so any match looking further back than the (cleared) `decoded`
/// length would previously underflow `decoded.len() - match_offset` and
/// panic. With the fix it must decode correctly.
#[test]
fn cross_drain_back_reference_does_not_panic() {
    // ~3 full 64 KiB blocks of a repeating phrase: matches routinely
    // reach back across drain and block boundaries.
    let phrase = b"the quick brown fox jumps over the lazy dog 0123456789 ";
    let mut input = Vec::new();
    while input.len() < 3 * 64 * 1024 + 1234 {
        input.extend_from_slice(phrase);
    }
    let encoded = encode_all(&input);

    // out_chunk == 1 forces a drain (and `decoded.clear()`) on every byte.
    let decoded = decode_chunked(&encoded, 4096, 1).expect("must not panic/error");
    assert_eq!(decoded, input, "cross-drain round-trip mismatch");
}

/// Regression for the `decode_loop` output back-pressure bound (H5 OOM).
/// Feeding the *entire* multi-block compressed stream in a single `decode`
/// call previously let `decode_loop` decode every buffered block into the
/// internal `decoded` buffer before a single byte was drained (a tiny input
/// could balloon to gigabytes resident). Draining through a 1-byte output
/// buffer means the decoder must bound its backlog and resume across many
/// calls; the round-trip must still be byte-exact.
#[test]
fn whole_stream_one_byte_output_is_bounded_and_correct() {
    let phrase = b"the quick brown fox jumps over the lazy dog 0123456789 ";
    let mut input = Vec::new();
    while input.len() < 4 * 64 * 1024 + 777 {
        input.extend_from_slice(phrase);
    }
    let encoded = encode_all(&input);

    // in_chunk == whole stream: all blocks are buffered before decoding.
    // out_chunk == 1: forces the back-pressure return path every byte.
    let decoded = decode_chunked(&encoded, encoded.len(), 1).expect("must decode");
    assert_eq!(decoded, input, "whole-stream/1-byte round-trip mismatch");
}

// ─── streaming chunk sizes ─────────────────────────────────────────────

#[test]
fn round_trip_streaming_one_byte() {
    let input = b"streaming bytes one at a time".to_vec();
    let mut enc = Encoder::new();
    let encoded = encode_chunked(&mut enc, &input, 1, 1);
    let decoded = decode_chunked(&encoded, 1, 1).unwrap();
    assert_eq!(decoded, input);
}

// ─── reset / reuse ─────────────────────────────────────────────────────

#[test]
fn reset_preserves_config_and_allows_reuse() {
    let input_a = b"alpha alpha alpha alpha".as_slice();
    let input_b = b"bravo bravo bravo bravo".as_slice();

    let mut enc = Encoder::with_config(EncoderConfig { level: 0 });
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

// ─── decoder error cases ───────────────────────────────────────────────

#[test]
fn decoder_truncated_header() {
    // Less than 4 bytes for the length header: decoder waits for more
    // (no error).
    let mut dec = Decoder::new();
    let mut buf = vec![0u8; 64];
    let (p, status) = dec.decode(&[0x10, 0x00], &mut buf).unwrap();
    assert_eq!(p.written, 0);
    assert_eq!(status, Status::InputEmpty);
}

#[test]
fn decoder_truncated_table_after_header() {
    // Header says 10 bytes expected, but no block payload follows.
    // `finish` should report UnexpectedEnd.
    let mut dec = Decoder::new();
    let mut buf = vec![0u8; 64];
    let _ = dec.decode(&[10, 0, 0, 0], &mut buf).unwrap();
    let res = dec.finish(&mut buf);
    assert!(matches!(res, Err(Error::UnexpectedEnd)));
}

#[test]
fn decoder_bad_huffman_table() {
    // 4-byte length header (1 byte expected) followed by a 256-byte
    // zero table (no symbols → invalid). The decoder must reject.
    let mut input = vec![1u8, 0, 0, 0];
    input.extend(core::iter::repeat_n(0u8, 256));
    input.extend(core::iter::repeat_n(0u8, 4)); // bogus prefill bytes
    let mut dec = Decoder::new();
    let mut buf = vec![0u8; 64];
    let res = dec.decode(&input, &mut buf);
    assert!(matches!(res, Err(Error::InvalidHuffmanTree)));
}

/// `finish` on a stream that stops short must report `UnexpectedEnd`, not
/// return `Ok` with no progress forever. The decoder used to raise the error
/// only when its input buffer was fully consumed, so leftover bytes that
/// cannot form a header, a table or a symbol stalled `finish` indefinitely.
#[test]
fn finish_errors_on_truncated_input_with_leftover_bytes() {
    let complete = encode_all(b"the quick brown fox jumps over the lazy dog. ");
    let cases: Vec<Vec<u8>> = vec![
        // Header plus two bytes of a table.
        vec![0x00, 0x00, 0x9c, 0x66, 0x23, 0x00],
        // Partial header.
        vec![1],
        // Header plus most of a table.
        complete[..200].to_vec(),
        // Table complete, register prefill incomplete.
        complete[..4 + 256 + 3].to_vec(),
    ];
    for (n, case) in cases.iter().enumerate() {
        let mut dec = Decoder::new();
        let mut out = [0u8; 4096];
        dec.decode(case, &mut out).unwrap();
        let mut result = None;
        for _ in 0..1000 {
            match dec.finish(&mut out) {
                Err(e) => {
                    result = Some(e);
                    break;
                }
                Ok((_, Status::StreamEnd)) => panic!("case {n}: truncated stream accepted"),
                Ok(_) => {}
            }
        }
        assert_eq!(
            result,
            Some(Error::UnexpectedEnd),
            "case {n}: finish() never reported the truncation"
        );
    }
}

/// `finish` with an empty output slice while decoded bytes are still pending
/// is a "not done yet", never an error: the bytes must stay retrievable.
#[test]
fn finish_with_empty_output_keeps_pending_bytes() {
    let input: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
    let encoded = encode_all(&input);
    let mut dec = Decoder::new();
    let mut got = Vec::new();
    // A 16-byte output leaves almost everything pending inside the decoder.
    let mut small = [0u8; 16];
    let (p, _) = dec.decode(&encoded, &mut small).unwrap();
    got.extend_from_slice(&small[..p.written]);
    for _ in 0..3 {
        let (p, status) = dec.finish(&mut []).unwrap();
        assert_eq!(p.written, 0);
        assert_ne!(status, Status::StreamEnd);
    }
    let mut buf = [0u8; 700];
    loop {
        let (p, status) = dec.finish(&mut buf).unwrap();
        got.extend_from_slice(&buf[..p.written]);
        if status == Status::StreamEnd {
            break;
        }
        assert_ne!(p.written, 0, "finish stalled");
    }
    assert_eq!(got, input);
}

/// One-shot decode through `decode` + `finish`, the way a caller holding the
/// whole (possibly truncated) stream would drive it.
fn decode_then_finish(encoded: &[u8]) -> Result<Vec<u8>, Error> {
    let mut dec = Decoder::new();
    let mut out = Vec::new();
    let mut buf = vec![0u8; 1 << 16];
    let mut pos = 0;
    while pos < encoded.len() {
        let (p, status) = dec.decode(&encoded[pos..], &mut buf)?;
        out.extend_from_slice(&buf[..p.written]);
        pos += p.consumed;
        if status == Status::StreamEnd {
            return Ok(out);
        }
    }
    for _ in 0..100_000 {
        let (p, status) = dec.finish(&mut buf)?;
        out.extend_from_slice(&buf[..p.written]);
        if status == Status::StreamEnd {
            return Ok(out);
        }
    }
    panic!("finish() never terminated");
}

/// A truncated stream must never be reported as a successful decode of
/// different data. Once `finish` was called the decoder used to substitute
/// zeros for every missing refill word without limit, emitting whichever
/// symbol owns the all-zero code until the declared length was reached and
/// then reporting `StreamEnd` — fabricated output with no error.
#[test]
fn truncation_never_fabricates_output() {
    let phrase = b"the quick brown fox jumps over the lazy dog. ";
    let text: Vec<u8> = (0..300).map(|i| phrase[i % phrase.len()]).collect();
    let mut noise = Vec::new();
    let mut state = 0x1234_5678u32;
    for _ in 0..600 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        noise.push((state >> 24) as u8);
    }
    let mut long_match = vec![b'q'; 2000];
    long_match.extend_from_slice(b"tail bytes after the run");
    for plain in [&text, &noise, &long_match] {
        let enc = encode_all(plain);
        assert_eq!(decode_then_finish(&enc).unwrap(), *plain);
        let mut rejected = 0;
        for cut in 0..enc.len() {
            match decode_then_finish(&enc[..cut]) {
                Ok(got) => assert!(got == *plain, "cut {cut} accepted with wrong output"),
                Err(e) => {
                    assert_eq!(e, Error::UnexpectedEnd, "cut {cut}");
                    rejected += 1;
                }
            }
            // Same verdict when the truncated stream arrives in small pieces.
            match decode_chunked(&enc[..cut], 5, 7) {
                Ok(got) => assert!(got == *plain, "cut {cut} (chunked) wrong output"),
                Err(e) => assert_eq!(e, Error::UnexpectedEnd, "cut {cut} (chunked)"),
            }
        }
        // Only the trailing lookahead padding may be dropped harmlessly.
        assert!(rejected + 8 >= enc.len(), "only {rejected} cuts rejected");
    }
}

/// Once the two-word prefill is present the decoder tolerates one
/// missing lookahead word at EOF. Use literal codes so the last word
/// is pure lookahead, with no interleaved match length bytes after it.
#[test]
fn missing_trailing_lookahead_word_is_accepted() {
    let mut table = [0u8; 256];
    table[97 / 2] = 1 << 4; // 'a' = 0
    table[98 / 2] = 1; // 'b' = 1
    for len in [17usize, 31, 32, 33, 300, 4097] {
        let mut wire = (len as u32).to_le_bytes().to_vec();
        wire.extend_from_slice(&table);
        let bits: Vec<bool> = (0..len).map(|i| i % 3 == 0).collect();
        let plain: Vec<u8> = bits.iter().map(|&b| if b { b'b' } else { b'a' }).collect();
        wire.extend(pack_words(&bits, len.div_ceil(16)));
        assert_eq!(decode_then_finish(&wire).unwrap(), plain, "len {len}");
        // Dropping a second word loses real data.
        assert_eq!(
            decode_then_finish(&wire[..wire.len() - 2]),
            Err(Error::UnexpectedEnd)
        );
    }
}

/// Every stream the encoder produces decodes, at sizes around the edges that
/// matter: empty, tiny, and exact / off-by-one multiples of the 64 KiB block.
#[test]
fn encoder_streams_decode_at_block_edge_sizes() {
    let mut state = 0x0BAD_5EEDu32;
    let mut source = Vec::with_capacity(2 * 65536 + 32);
    while source.len() < 2 * 65536 + 2 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Mix of literals and repeats so both symbol kinds appear.
        if state & 0x30000 == 0 {
            source.extend_from_slice(b"repeat repeat repeat ");
        } else {
            source.push((state >> 24) as u8 & 0x3f);
        }
    }
    for len in [
        0usize,
        1,
        2,
        3,
        4,
        15,
        16,
        17,
        255,
        4096,
        65535,
        65536,
        65537,
        2 * 65536 - 1,
        2 * 65536,
        2 * 65536 + 1,
    ] {
        let plain = &source[..len];
        let enc = encode_all(plain);
        assert!(decode_then_finish(&enc).unwrap() == plain, "len {len}");
        assert!(
            decode_chunked(&enc, 4096, 4096).unwrap() == plain,
            "len {len}"
        );
    }
}

/// MS-XCA §2.2.4 reads another block whenever 256 bytes are left, and
/// rejects a table whose codes do not fill the decoding table. The encoder
/// used to end whole 64 KiB blocks of data with a block for the EOF marker
/// alone, whose single code fills half of it. The marker belongs in the last
/// block that has data.
#[test]
fn whole_block_carries_the_eof_marker_itself() {
    let encoded = encode_all(&[b'a'; 65536]);
    let payload = &encoded[4..];
    assert!(payload.len() < 2 * 256, "room for a second table");
    assert_ne!(payload[256 / 2] & 0x0f, 0, "no code for symbol 256");
}

/// MS-XCA §2.2.4 recognizes symbol 256 as EOF only when the decoder
/// has read the entire input. The bit reader takes two words initially
/// and refills with one more word after consuming more than 16 bits.
#[test]
fn eof_consumes_the_last_word() {
    // Literal 'a' has code 0 and EOF has code 1. The two bits are
    // followed by zero padding and exactly one lookahead word.
    let one = encode_all(b"a");
    assert_eq!(&one[4 + 256..], &[0x00, 0x40, 0, 0]);

    // These literal runs take 16 and 18 bits including EOF. The marker
    // lands right on the first word boundary or just past it.
    for (plain, words) in [(b"abcacba".as_slice(), 2), (b"abcacbab".as_slice(), 3)] {
        let wire = encode_all(plain);
        assert_eq!(wire.len(), 4 + 256 + words * 2);
        assert_eq!(decode_chunked(&wire, 1, 1).unwrap(), plain);
    }
}

// ─── resumable decoding ────────────────────────────────────────────────

/// Deterministic test inputs covering literals-only, match-heavy and mixed
/// data, at sizes from sub-block to several 64 KiB blocks.
fn differential_corpus() -> Vec<(&'static str, Vec<u8>)> {
    let mut state = 0x9E37_79B9u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    };
    let phrase = b"the quick brown fox jumps over the lazy dog. ";
    let text = |n: usize| -> Vec<u8> { (0..n).map(|i| phrase[i % phrase.len()]).collect() };
    let random_small: Vec<u8> = (0..5000).map(|_| next()).collect();
    let random_blocks: Vec<u8> = (0..65536 + 9000).map(|_| next()).collect();
    // Long runs with occasional breaks: exercises the one- and three-byte
    // length escapes and matches straddling block ends.
    let mut runs = Vec::new();
    while runs.len() < 2 * 65536 + 500 {
        let b = next();
        let n = 1 + (next() as usize) * 9;
        runs.extend(core::iter::repeat_n(b, n));
    }
    // Text with random bytes sprinkled in: literals and short matches mixed.
    let mut mixed = text(65536 + 3000);
    for i in (0..mixed.len()).step_by(37) {
        mixed[i] = next();
    }
    vec![
        ("empty", Vec::new()),
        ("one", vec![b'x']),
        ("text-small", text(300)),
        ("text-blocks", text(3 * 65536 + 123)),
        ("random-small", random_small),
        ("random-blocks", random_blocks),
        ("zeros-block", vec![0u8; 65536]),
        ("zeros-blocks", vec![0u8; 2 * 65536 + 77]),
        ("runs", runs),
        ("mixed", mixed),
    ]
}

/// Drive a decoder with caller-chosen input and output chunk sizes (an
/// output size of 0 is a legal "no room right now" call), then `finish`.
fn decode_with_schedule(
    encoded: &[u8],
    mut next_in: impl FnMut() -> usize,
    mut next_out: impl FnMut() -> usize,
) -> Vec<u8> {
    let mut dec = Decoder::new();
    let mut out = Vec::new();
    let mut buf = vec![0u8; 1 << 17];
    let mut pos = 0;
    let mut ended = false;
    let mut idle = 0;
    while pos < encoded.len() && !ended {
        let end = (pos + next_in().max(1)).min(encoded.len());
        let room = next_out().min(buf.len());
        let (p, status) = dec.decode(&encoded[pos..end], &mut buf[..room]).unwrap();
        out.extend_from_slice(&buf[..p.written]);
        pos += p.consumed;
        ended = status == Status::StreamEnd;
        idle = if p.consumed == 0 && p.written == 0 {
            idle + 1
        } else {
            0
        };
        assert!(idle < 10_000, "decode made no progress");
    }
    idle = 0;
    while !ended {
        let room = next_out().min(buf.len());
        let (p, status) = dec.finish(&mut buf[..room]).unwrap();
        out.extend_from_slice(&buf[..p.written]);
        ended = status == Status::StreamEnd;
        idle = if p.written == 0 { idle + 1 } else { 0 };
        assert!(idle < 10_000, "finish made no progress");
    }
    out
}

/// However the stream is sliced on the way in and however the output room
/// is sliced on the way out, the decoder must produce the same bytes as a
/// one-shot decode.
#[test]
fn chunking_never_changes_the_output() {
    for (name, plain) in differential_corpus() {
        let enc = encode_all(&plain);
        let one_shot = decode_with_schedule(&enc, || usize::MAX, || usize::MAX);
        assert!(one_shot == plain, "{name}: one-shot mismatch");

        let got = decode_with_schedule(&enc, || 1, || usize::MAX);
        assert!(got == plain, "{name}: 1-byte input mismatch");

        let mut seed = 0x2545_F491u32 ^ plain.len() as u32;
        let mut rnd = move |limit: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as usize % limit
        };
        let mut rnd_out = rnd;
        let got = decode_with_schedule(&enc, || 1 + rnd(700), || rnd_out(3000));
        assert!(got == plain, "{name}: random chunk mismatch");

        // Tiny output buffers are per-byte work; keep those to inputs that
        // stay quick in a debug build.
        if plain.len() <= 70_000 {
            let got = decode_with_schedule(&enc, || usize::MAX, || 1);
            assert!(got == plain, "{name}: 1-byte output mismatch");
            let got = decode_with_schedule(&enc, || 1, || 1);
            assert!(got == plain, "{name}: 1-byte in/out mismatch");
            // Alternate "no room" and "one byte of room" calls.
            let mut flip = false;
            let got = decode_with_schedule(
                &enc,
                || 3,
                || {
                    flip = !flip;
                    flip as usize
                },
            );
            assert!(got == plain, "{name}: 0/1-byte output mismatch");
        }
    }
}

/// A complete encoder stream reaches `StreamEnd` through `decode` alone, even
/// one byte at a time: waiting for "enough input for the next symbol" must
/// use the symbol's real needs, not a worst-case bound that the tail of the
/// stream can never satisfy.
#[test]
fn trickled_complete_stream_ends_without_finish() {
    for (name, plain) in differential_corpus() {
        if plain.len() > 70_000 {
            continue;
        }
        let enc = encode_all(&plain);
        let mut dec = Decoder::new();
        let mut buf = vec![0u8; 1 << 17];
        let mut got = Vec::new();
        let mut ended = false;
        for b in &enc {
            let (p, status) = dec.decode(core::slice::from_ref(b), &mut buf).unwrap();
            got.extend_from_slice(&buf[..p.written]);
            ended = status == Status::StreamEnd;
            if ended {
                break;
            }
        }
        assert!(ended, "{name}: decode never reported StreamEnd");
        assert!(got == plain, "{name}: mismatch");
    }
}

/// Output must be committed as symbols become decodable, not held back until
/// a whole 64 KiB-output block is buffered. The decoder used to re-decode
/// the block from its start on every call and roll everything back when the
/// input ran out mid-symbol, so trickled input produced nothing until the
/// block was complete (and cost quadratic time getting there).
#[test]
fn trickled_input_commits_output_incrementally() {
    let mut state = 0x00C0_FFEEu32;
    let plain: Vec<u8> = (0..8192)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8 & 0x1f
        })
        .collect();
    let enc = encode_all(&plain);
    let half = enc.len() / 2;
    let mut dec = Decoder::new();
    let mut buf = vec![0u8; 16384];
    let mut got = Vec::new();
    for b in &enc[..half] {
        let (p, _) = dec.decode(core::slice::from_ref(b), &mut buf).unwrap();
        assert_eq!(p.consumed, 1);
        got.extend_from_slice(&buf[..p.written]);
    }
    // Half of the compressed block is in; a good share of its output must
    // already be out, and it must be a prefix of the real data.
    assert!(
        got.len() > plain.len() / 4,
        "only {} of {} bytes committed after half the input",
        got.len(),
        plain.len()
    );
    assert_eq!(got, plain[..got.len()]);
    // The rest of the stream completes it.
    let (p, _) = dec.decode(&enc[half..], &mut buf).unwrap();
    got.extend_from_slice(&buf[..p.written]);
    loop {
        let (p, status) = dec.finish(&mut buf).unwrap();
        got.extend_from_slice(&buf[..p.written]);
        if status == Status::StreamEnd {
            break;
        }
    }
    assert_eq!(got, plain);
}

// ─── ms-xca spec fixtures ──────────────────────────────────────────────

/// The MS-XCA §2.1.5 worked example: `abcdefghijklmnopqrstuvwxyz`
/// compressed to 276 bytes. Prepend our 4-byte length prefix to the
/// raw stream from the specification.
#[test]
fn ms_xca_alphabet_example() {
    // 256-byte length table followed by 20 bytes of bit-stream from the spec.
    let spec_blob: &[u8] = &[
        // 256-byte packed length table (most zeros)
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x50, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x45,
        0x44, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, // 20-byte payload encoding the alphabet + EOF.
        0xd8, 0x52, 0x3e, 0xd7, 0x94, 0x11, 0x5b, 0xe9, 0x19, 0x5f, 0xf9, 0xd6, 0x7c, 0xdf, 0x8d,
        0x04, 0x00, 0x00, 0x00, 0x00,
    ];
    // Prepend 4-byte length header (26 = 0x1A).
    let mut framed = Vec::with_capacity(4 + spec_blob.len());
    framed.extend_from_slice(&26u32.to_le_bytes());
    framed.extend_from_slice(spec_blob);
    let decoded = decode_chunked(&framed, 4096, 4096).unwrap();
    assert_eq!(decoded, b"abcdefghijklmnopqrstuvwxyz");
    assert_eq!(encode_all(&decoded), framed);
}

#[test]
fn ms_xca_long_match_example() {
    // Spec §2.1.6 worked example: `abc` repeated 100 times = 300 bytes.
    let spec_blob: &[u8] = &[
        // 256-byte packed length table
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x30, 0x23, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, // Payload: abc[match 3..297][EOF]
        0xa8, 0xdc, 0x00, 0x00, 0xff, 0x26, 0x01,
    ];
    let mut framed = Vec::with_capacity(4 + spec_blob.len());
    framed.extend_from_slice(&300u32.to_le_bytes());
    framed.extend_from_slice(spec_blob);
    let decoded = decode_chunked(&framed, 4096, 4096).unwrap();
    let mut expected = Vec::new();
    for _ in 0..100 {
        expected.extend_from_slice(b"abc");
    }
    assert_eq!(decoded, expected);
    assert_eq!(encode_all(&expected), framed);
}

// ─── factory wiring ────────────────────────────────────────────────────

#[cfg(feature = "factory")]
mod factory {
    use super::*;
    use compcol::factory::{decoder_by_name, encoder_by_name, extension, names};

    #[test]
    fn encoder_decoder_by_name() {
        let mut enc = encoder_by_name("xpress-huffman").expect("encoder");
        let mut dec = decoder_by_name("xpress-huffman").expect("decoder");
        let input = b"factory round trip test";
        let mut out = vec![0u8; 1024];
        let (p, _) = enc.encode(input, &mut out).unwrap();
        let written = p.written;
        let mut tail = vec![0u8; 1024];
        let (p2, _) = enc.finish(&mut tail).unwrap();
        let mut encoded = Vec::new();
        encoded.extend_from_slice(&out[..written]);
        encoded.extend_from_slice(&tail[..p2.written]);

        let mut decoded = Vec::new();
        let mut buf = vec![0u8; 1024];
        let (p3, _) = dec.decode(&encoded, &mut buf).unwrap();
        decoded.extend_from_slice(&buf[..p3.written]);
        loop {
            let (p4, status) = dec.finish(&mut buf).unwrap();
            decoded.extend_from_slice(&buf[..p4.written]);
            if matches!(status, Status::StreamEnd) {
                break;
            }
            if p4.written == 0 {
                break;
            }
        }
        assert_eq!(decoded, input);
    }

    #[test]
    fn extension_is_xph() {
        assert_eq!(extension("xpress-huffman"), Some("xph"));
    }

    #[test]
    fn name_appears_in_list() {
        assert!(names().contains(&"xpress-huffman"));
    }
}
