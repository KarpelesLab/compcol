//! Streaming round-trip + decoder-fixture tests for Amiga LZX.
//!
//! The encoder in this build only emits uncompressed BLOCKTYPE=3 blocks, so
//! the round-trip tests exercise:
//!   - The 4-byte standalone stream header (LE total uncompressed length).
//!   - The LZX 16-bit-LE-MSB-first bit reader on uncompressed-block headers.
//!   - The R0/R1/R2 dump and word-aligned raw payload path on the decoder side.
//!
//! The verbatim-block decoder is exercised through a hand-built fixture
//! ([`fixture_verbatim_decoder_only`]) since the encoder cannot produce
//! verbatim blocks itself.

#![cfg(feature = "amiga_lzx")]

use compcol::amiga_lzx::{AmigaLzx, Decoder, Encoder};
use compcol::{Algorithm, Decoder as _, Encoder as _, Error, Status};

// ─── small chunked-IO helpers ────────────────────────────────────────────

fn encode_chunked(input: &[u8], in_chunk: usize, out_chunk: usize) -> Vec<u8> {
    let mut enc = Encoder::new();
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

fn decode_chunked(encoded: &[u8], in_chunk: usize, out_chunk: usize) -> Vec<u8> {
    let mut dec = Decoder::new();
    let mut decoded = Vec::new();
    let mut buf = vec![0u8; out_chunk.max(1)];
    let mut i = 0;

    while i < encoded.len() {
        let end = (i + in_chunk).min(encoded.len());
        let chunk = &encoded[i..end];
        let mut consumed = 0;
        while consumed < chunk.len() {
            let (p, status) = dec.decode(&chunk[consumed..], &mut buf).unwrap();
            decoded.extend_from_slice(&buf[..p.written]);
            consumed += p.consumed;
            match status {
                Status::InputEmpty | Status::StreamEnd => break,
                Status::OutputFull => continue,
            }
        }
        i = end;
    }

    loop {
        let (p, status) = dec.finish(&mut buf).unwrap();
        decoded.extend_from_slice(&buf[..p.written]);
        match status {
            Status::StreamEnd => break,
            Status::OutputFull | Status::InputEmpty => {
                if p.written == 0 {
                    panic!("decoder finish stalled (decoded {} so far)", decoded.len());
                }
            }
        }
    }
    decoded
}

fn round_trip(input: &[u8]) {
    let encoded = encode_chunked(input, input.len().max(1), input.len().max(64) * 2 + 64);
    let decoded = decode_chunked(&encoded, encoded.len().max(1), input.len().max(1));
    assert_eq!(decoded, input, "round-trip mismatch");
}

// ─── identity ────────────────────────────────────────────────────────────

#[test]
fn name_is_amiga_lzx() {
    assert_eq!(<AmigaLzx as Algorithm>::NAME, "amiga_lzx");
}

// ─── empty + small inputs ────────────────────────────────────────────────

#[test]
fn round_trip_empty() {
    round_trip(&[]);
}

#[test]
fn round_trip_single_byte() {
    round_trip(&[0x42]);
}

#[test]
fn round_trip_hello() {
    round_trip(b"hello, world!");
}

#[test]
fn round_trip_two_bytes() {
    round_trip(&[0xAA, 0xBB]);
}

// ─── larger payloads ─────────────────────────────────────────────────────

fn lorem(target_bytes: usize) -> Vec<u8> {
    let base: &[u8] = b"Lorem ipsum dolor sit amet, consectetur adipiscing elit, \
        sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. ";
    let mut out = Vec::with_capacity(target_bytes + base.len());
    while out.len() < target_bytes {
        out.extend_from_slice(base);
    }
    out.truncate(target_bytes);
    out
}

#[test]
fn round_trip_lorem_4kib() {
    round_trip(&lorem(4 * 1024));
}

#[test]
fn round_trip_64kib_window_boundary() {
    // 64 KiB hits the Amiga LZX fixed window size exactly. The repeating
    // pattern would back-reference across the window if the encoder used
    // matches; here the test simply makes sure two adjacent 32 KiB
    // uncompressed blocks round-trip across the window-size boundary.
    let mut data = Vec::with_capacity(64 * 1024);
    let chunk: &[u8] = b"AmigaLZX/64KiB/window-boundary;";
    while data.len() < 64 * 1024 {
        data.extend_from_slice(chunk);
    }
    data.truncate(64 * 1024);
    round_trip(&data);
}

#[test]
fn round_trip_pseudorandom_256kib() {
    let mut data = Vec::with_capacity(256 * 1024);
    let mut x: u32 = 0xCAFE_BABE;
    while data.len() < 256 * 1024 {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        data.push((x >> 16) as u8);
    }
    round_trip(&data);
}

#[test]
fn round_trip_mixed_corpus() {
    // Lorem-style + binary noise + zero run, all in one buffer; large enough
    // to span multiple 32 KiB encoder chunks.
    let mut data = Vec::new();
    data.extend_from_slice(&lorem(20 * 1024));
    data.extend(core::iter::repeat_n(0u8, 8 * 1024));
    let mut x: u32 = 0xDEAD_BEEF;
    for _ in 0..(40 * 1024) {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        data.push((x >> 16) as u8);
    }
    data.extend_from_slice(&lorem(10 * 1024));
    round_trip(&data);
}

// ─── streaming ───────────────────────────────────────────────────────────

#[test]
fn one_byte_streaming_round_trip() {
    let input = b"streaming, one byte at a time, both directions.".to_vec();
    let encoded = encode_chunked(&input, 1, 1);
    let decoded = decode_chunked(&encoded, 1, 1);
    assert_eq!(decoded, input);
}

// ─── reset ───────────────────────────────────────────────────────────────

#[test]
fn encoder_reset_round_trip() {
    let mut enc = Encoder::new();
    let mut buf = vec![0u8; 1024];

    for input in [b"abc".as_ref(), b"defgh".as_ref(), b"".as_ref()] {
        enc.reset();
        let mut encoded = Vec::new();
        let (p, _status) = enc.encode(input, &mut buf).unwrap();
        encoded.extend_from_slice(&buf[..p.written]);
        assert_eq!(p.consumed, input.len());
        loop {
            let (p, status) = enc.finish(&mut buf).unwrap();
            encoded.extend_from_slice(&buf[..p.written]);
            if matches!(status, Status::StreamEnd) {
                break;
            }
        }
        let decoded = decode_chunked(&encoded, encoded.len().max(1), 1024);
        assert_eq!(decoded, input);
    }
}

#[test]
fn decoder_reset_round_trip() {
    let mut dec = Decoder::new();
    for input in [b"abc".as_ref(), b"longer message here".as_ref()] {
        let encoded = encode_chunked(input, input.len().max(1), 1024);
        dec.reset();
        let mut decoded = Vec::new();
        let mut buf = vec![0u8; 1024];
        let mut i = 0;
        while i < encoded.len() {
            let (p, status) = dec.decode(&encoded[i..], &mut buf).unwrap();
            decoded.extend_from_slice(&buf[..p.written]);
            i += p.consumed;
            match status {
                Status::InputEmpty | Status::StreamEnd => break,
                Status::OutputFull => continue,
            }
        }
        loop {
            let (p, status) = dec.finish(&mut buf).unwrap();
            decoded.extend_from_slice(&buf[..p.written]);
            if matches!(status, Status::StreamEnd) {
                break;
            }
        }
        assert_eq!(decoded, input);
    }
}

// ─── error rejection ─────────────────────────────────────────────────────

#[test]
fn truncated_header() {
    // Only 2 bytes of the 4-byte LE length header — finish() must reject.
    let bad: &[u8] = &[0x10, 0x00];
    let mut dec = Decoder::new();
    let mut out = [0u8; 16];
    let (p, _status) = dec.decode(bad, &mut out).unwrap();
    assert_eq!(p.consumed, 2);
    let err = dec.finish(&mut out).unwrap_err();
    assert_eq!(err, Error::UnexpectedEnd);
}

#[test]
fn truncated_stream_after_header() {
    // Valid 4-byte header declaring 10 bytes uncompressed; no payload.
    let header: &[u8] = &[10, 0, 0, 0];
    let mut dec = Decoder::new();
    let mut out = [0u8; 16];
    let (p, _status) = dec.decode(header, &mut out).unwrap();
    assert_eq!(p.consumed, 4);
    assert_eq!(p.written, 0);
    let err = dec.finish(&mut out).unwrap_err();
    assert_eq!(err, Error::UnexpectedEnd);
}

/// The documented block format pads an odd-sized uncompressed block with
/// one zero byte; another block may follow. The decoder used to return
/// `Unsupported` on reaching that pad.
#[test]
fn odd_uncompressed_block_followed_by_another() {
    fn block(bytes: &mut Vec<u8>, data: &[u8]) {
        // 27-bit header (BLOCKTYPE=3, BLOCK_SIZE) + 5 pad bits = two words.
        let padded32 = ((3u32 << 24) | data.len() as u32) << 5;
        for w in [(padded32 >> 16) as u16, padded32 as u16] {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        for _ in 0..3 {
            bytes.extend_from_slice(&1u32.to_le_bytes());
        }
        bytes.extend_from_slice(data);
        if data.len() % 2 == 1 {
            bytes.push(0);
        }
    }
    let data: Vec<u8> = (0..301u32).map(|i| (i * 7) as u8).collect();
    let mut bytes = (data.len() as u32).to_le_bytes().to_vec();
    block(&mut bytes, &data[..101]);
    block(&mut bytes, &data[101..]);
    assert_eq!(decode_chunked(&bytes, bytes.len(), 4096), data);
    assert_eq!(decode_chunked(&bytes, 1, 1), data);
}

#[test]
fn truncated_block_payload() {
    // 4-byte header (total=4), then a block declaring BLOCK_SIZE=4 but
    // truncated mid-payload.
    let header: &[u8] = &[4, 0, 0, 0];
    // BLOCKTYPE=3 (uncompressed), BLOCK_SIZE=4 → 27-bit header padded with
    // 5 zero bits to two LE words. Then 12 R-bytes 0/0/0, then the first
    // two payload bytes only (instead of four).
    let header27: u32 = (3u32 << 24) | 4;
    let padded32 = header27 << 5;
    let w0 = ((padded32 >> 16) & 0xFFFF) as u16;
    let w1 = (padded32 & 0xFFFF) as u16;
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(header);
    bytes.push((w0 & 0xFF) as u8);
    bytes.push((w0 >> 8) as u8);
    bytes.push((w1 & 0xFF) as u8);
    bytes.push((w1 >> 8) as u8);
    for r in [0u32, 0, 0] {
        bytes.extend_from_slice(&r.to_le_bytes());
    }
    bytes.push(b'a');
    bytes.push(b'b');
    // Two more bytes would be needed to finish.

    let mut dec = Decoder::new();
    let mut out = [0u8; 16];
    // Feed everything we have. We may emit a partial output (2 bytes), but
    // finish() will reject because more is owed.
    let (_p, _status) = dec.decode(&bytes, &mut out).unwrap();
    let err = dec.finish(&mut out).unwrap_err();
    assert_eq!(err, Error::UnexpectedEnd);
}

#[test]
fn invalid_block_type_zero() {
    // Header total=10, then a block with BLOCKTYPE=0. The Amiga bitstream
    // begins directly with the 3-bit BLOCKTYPE field (no leading flag bit).
    let mut bytes: Vec<u8> = vec![10, 0, 0, 0];
    // BLOCKTYPE = 0 in the high 3 bits, BLOCK_SIZE = 10 in the next 24 bits.
    // 27 bits + 5 zero pad → 32 bits split into two 16-bit MSB-first words.
    let header27: u32 = 10; // BLOCKTYPE = 0 means the BLOCK_SIZE bits are alone.
    let padded32 = header27 << 5;
    let w0 = ((padded32 >> 16) & 0xFFFF) as u16;
    let w1 = (padded32 & 0xFFFF) as u16;
    bytes.push((w0 & 0xFF) as u8);
    bytes.push((w0 >> 8) as u8);
    bytes.push((w1 & 0xFF) as u8);
    bytes.push((w1 >> 8) as u8);

    let mut dec = Decoder::new();
    let mut out = [0u8; 32];
    let res = dec.decode(&bytes, &mut out);
    assert_eq!(res, Err(Error::InvalidBlockType));
}

#[test]
fn invalid_block_type_four() {
    // BLOCKTYPE = 4 is also outside the 1..=3 legal range.
    let mut bytes: Vec<u8> = vec![10, 0, 0, 0];
    let header27: u32 = (4u32 << 24) | 10;
    let padded32 = header27 << 5;
    let w0 = ((padded32 >> 16) & 0xFFFF) as u16;
    let w1 = (padded32 & 0xFFFF) as u16;
    bytes.push((w0 & 0xFF) as u8);
    bytes.push((w0 >> 8) as u8);
    bytes.push((w1 & 0xFF) as u8);
    bytes.push((w1 >> 8) as u8);

    let mut dec = Decoder::new();
    let mut out = [0u8; 32];
    let res = dec.decode(&bytes, &mut out);
    assert_eq!(res, Err(Error::InvalidBlockType));
}

#[test]
fn header_lies_about_length() {
    // Header declares total = 100 bytes, but the block only contains 4.
    // finish() must reject because we can't reach the declared length.
    let mut bytes: Vec<u8> = vec![100, 0, 0, 0];
    let header27: u32 = (3u32 << 24) | 4;
    let padded32 = header27 << 5;
    let w0 = ((padded32 >> 16) & 0xFFFF) as u16;
    let w1 = (padded32 & 0xFFFF) as u16;
    bytes.push((w0 & 0xFF) as u8);
    bytes.push((w0 >> 8) as u8);
    bytes.push((w1 & 0xFF) as u8);
    bytes.push((w1 >> 8) as u8);
    for r in [0u32, 0, 0] {
        bytes.extend_from_slice(&r.to_le_bytes());
    }
    bytes.extend_from_slice(b"abcd");

    let mut dec = Decoder::new();
    let mut out = [0u8; 256];
    let (_p, _status) = dec.decode(&bytes, &mut out).unwrap();
    let err = dec.finish(&mut out).unwrap_err();
    assert_eq!(err, Error::UnexpectedEnd);
}

// ─── decoder fixture: hand-built uncompressed-block stream ──────────────

#[test]
fn fixture_uncompressed_block_layout() {
    // Encode "hi" (2 bytes) and verify the on-wire byte sequence.
    //   [02 00 00 00]                       framing header (LE u32 = 2)
    //   then the LZX bitstream:
    //     3 bits  BLOCKTYPE = 011 (uncompressed)
    //     24 bits BLOCK_SIZE = 2
    //     5 bits  zero pad to reach a 16-bit-word boundary
    //   = two 16-bit MSB-first words: 0x6000, 0x0040
    //   then 12 R-bytes = 00 00 00 00 00 00 00 00 00 00 00 00
    //   then payload "hi" = 0x68 0x69
    let encoded = encode_chunked(b"hi", 2, 64);
    let expected: &[u8] = &[
        0x02, 0, 0, 0, // framing header
        0x00, 0x60, // first LZX word (0x6000) on wire as LE
        0x40, 0x00, // second LZX word (0x0040)
        0x00, 0x00, 0x00, 0x00, // R0
        0x00, 0x00, 0x00, 0x00, // R1
        0x00, 0x00, 0x00, 0x00, // R2
        0x68, 0x69, // payload "hi"
    ];
    assert_eq!(encoded, expected);
}

#[test]
fn fixture_uncompressed_decoder_only() {
    // Decoder-only round trip against a stream we constructed by hand.
    let fixture: &[u8] = &[
        0x02, 0, 0, 0, 0x00, 0x60, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, b'h', b'i',
    ];
    let out = decode_chunked(fixture, 4, 4);
    assert_eq!(out, b"hi");
}

// ─── decoder fixture: hand-built verbatim block ─────────────────────────
//
// Validates the BLOCKTYPE=1 (verbatim) path even though our encoder cannot
// produce verbatim output. The stream decodes to a single 'X' byte. The bit
// layout is reasoned about in the module-level comment of this test; the
// MSB-first bit stream is packed into 16-bit little-endian words by the
// [`BitPacker`] helper below.

/// MSB-first into 16-bit-LE-on-the-wire bit packer. LZX feeds 16 bits per
/// word into the decoder; we accumulate into a u64 from the high end and
/// flush 16-bit words once enough bits are queued.
#[derive(Default)]
struct BitPacker {
    buf: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitPacker {
    fn push(&mut self, value: u32, bits: u32) {
        assert!(bits <= 32);
        if bits == 0 {
            return;
        }
        let mask = if bits == 32 {
            u32::MAX
        } else {
            (1u32 << bits) - 1
        };
        let value = value & mask;
        // Place into the high end of the accumulator below the existing bits.
        self.acc |= (value as u64) << (64 - self.nbits - bits);
        self.nbits += bits;
        while self.nbits >= 16 {
            let word = (self.acc >> 48) as u16;
            // Wire byte order: low byte of word first.
            self.buf.push((word & 0xFF) as u8);
            self.buf.push((word >> 8) as u8);
            self.acc <<= 16;
            self.nbits -= 16;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            // Pad with zero bits up to the next 16-bit word boundary.
            let pad = 16 - self.nbits;
            self.push(0, pad);
        }
        self.buf
    }
}

#[test]
fn fixture_verbatim_decoder_only() {
    // We build a single verbatim block that decodes to one byte 'X' (0x58 = 88).
    //
    // Outline of what we emit, in order:
    //   1. 3 bits BLOCKTYPE = 1 (verbatim)
    //   2. 24 bits BLOCK_SIZE = 1
    //   3. Pretree #1: 20 × 4-bit code lengths. We use a five-symbol code
    //      (syms 0, 1, 16, 17, 18 each of length 3); canonical codes are
    //        sym 0  → 000
    //        sym 1  → 001
    //        sym 16 → 010
    //        sym 17 → 011
    //        sym 18 → 100
    //   4. Pretree-coded main_lens[0..256]:
    //        - sym 18 + N=31 → 51 zeros (cursor 0..51)
    //        - sym 18 + N=17 → 37 zeros (cursor 51..88)
    //        - sym 16 → main_lens[88] = (0 - 16) mod 17 = 1 (cursor 89)
    //        - sym 1  → main_lens[89] = (1 - 1) mod 17 = 0 (cursor 90)
    //        - sym 18 + N=31 → 51 zeros (cursor 90..141)
    //        - sym 18 + N=31 → 51 zeros (cursor 141..192)
    //        - sym 18 + N=31 → 51 zeros (cursor 192..243)
    //        - sym 17 + N=9  → 13 zeros (cursor 243..256)
    //   5. Pretree #2: 20 × 4-bit code lengths. Two-symbol code (syms 17, 18
    //      each length 1); canonical codes: sym 17 → 0, sym 18 → 1.
    //   6. Pretree-coded main_lens[256..512] (all zeros, prev_len = 0):
    //        - 5 × (sym 18 + N=29) → 5 × 49 = 245 zeros
    //        - 1 × (sym 17 + N=7)  → 11 zeros
    //   7. Pretree #3 (LENGTH_TREE): 20 × 4-bit lengths. Single-symbol code
    //      sym 18 length 1 → code 0.
    //   8. Pretree-coded length_lens[..249] (all zeros):
    //        - 4 × (sym 18 + N=31) → 4 × 51 = 204 zeros
    //        - 1 × (sym 18 + N=25) → 45 zeros
    //   9. Block payload: one main-tree symbol = 88 (single-symbol main tree,
    //      sym 88 length 1 → code 0). One bit.
    let mut bp = BitPacker::default();

    // Block header.
    bp.push(1, 3); // BLOCKTYPE = 1 (verbatim)
    bp.push(1, 24); // BLOCK_SIZE = 1

    // Pretree #1 lengths (20 × 4 bits): nonzero at indices 0, 16, 17, 18.
    let mut pre1 = [0u8; 20];
    pre1[0] = 3;
    pre1[16] = 3;
    pre1[17] = 3;
    pre1[18] = 3;
    for &v in &pre1 {
        bp.push(v as u32, 4);
    }

    // Pre-tree #1 canonical codes (canonical-order: by length-then-symbol-id;
    // four length-3 codes assigned starting from 0):
    let p1_sym0: u32 = 0b000;
    let p1_sym16: u32 = 0b001;
    let p1_sym17: u32 = 0b010;
    let p1_sym18: u32 = 0b011;

    // Main pass 1 data (cursor 0..256).
    bp.push(p1_sym18, 3);
    bp.push(31, 5); // 51 zeros (0..51)
    bp.push(p1_sym18, 3);
    bp.push(17, 5); // 37 zeros (51..88)
    bp.push(p1_sym16, 3); // delta 16 at index 88 → length 1
    // prev_len for each pretree symbol comes from main_lens[cursor] (i.e.
    // the previous block's value at the same index, not a rolling
    // accumulator). Since this is the first block, main_lens starts at
    // all-zero, so a delta of 0 at index 89 yields length 0.
    bp.push(p1_sym0, 3); // delta 0 at index 89 → length 0
    bp.push(p1_sym18, 3);
    bp.push(31, 5); // 51 zeros (90..141)
    bp.push(p1_sym18, 3);
    bp.push(31, 5); // 51 zeros (141..192)
    bp.push(p1_sym18, 3);
    bp.push(31, 5); // 51 zeros (192..243)
    bp.push(p1_sym17, 3);
    bp.push(9, 4); // 13 zeros (243..256)

    // Pretree #2 lengths (20 × 4 bits): syms 17 and 18 each length 1.
    let mut pre2 = [0u8; 20];
    pre2[17] = 1;
    pre2[18] = 1;
    for &v in &pre2 {
        bp.push(v as u32, 4);
    }

    let p2_sym17: u32 = 0b0;
    let p2_sym18: u32 = 0b1;

    // Main pass 2 data (cursor 256..512 = 256 zeros).
    for _ in 0..5 {
        bp.push(p2_sym18, 1);
        bp.push(29, 5); // 49 zeros each, 5 × 49 = 245
    }
    bp.push(p2_sym17, 1);
    bp.push(7, 4); // 11 zeros, total = 256

    // Pretree #3 (LENGTH_TREE) lengths: sym 18 length 1.
    let mut pre3 = [0u8; 20];
    pre3[18] = 1;
    for &v in &pre3 {
        bp.push(v as u32, 4);
    }

    let p3_sym18: u32 = 0b0;

    // Length tree data (cursor 0..249 zeros).
    for _ in 0..4 {
        bp.push(p3_sym18, 1);
        bp.push(31, 5); // 51 zeros, 4 × 51 = 204
    }
    bp.push(p3_sym18, 1);
    bp.push(25, 5); // 45 zeros, total 249.

    // Block payload: one main-tree symbol = 88 ('X'). Single-symbol main
    // tree (sym 88 length 1) → code 0. One bit.
    bp.push(0, 1);

    let bitstream = bp.finish();

    // Prepend the 4-byte LE total length header (total = 1).
    let mut wire = vec![1u8, 0, 0, 0];
    wire.extend_from_slice(&bitstream);

    let out = decode_chunked(&wire, wire.len(), 16);
    assert_eq!(out, b"X");
}

// ─── audit regressions: end of input, declared total, finish ────────────

/// Like `decode_chunked`, but returns the decoder's error instead of
/// panicking on it.
fn try_decode(stream: &[u8], in_chunk: usize, out_chunk: usize) -> Result<Vec<u8>, Error> {
    let mut dec = Decoder::new();
    let mut decoded = Vec::new();
    let mut buf = vec![0u8; out_chunk.max(1)];
    for chunk in stream.chunks(in_chunk.max(1)) {
        let mut consumed = 0;
        while consumed < chunk.len() {
            let (p, status) = dec.decode(&chunk[consumed..], &mut buf)?;
            decoded.extend_from_slice(&buf[..p.written]);
            consumed += p.consumed;
            match status {
                Status::StreamEnd => return Ok(decoded),
                Status::InputEmpty => break,
                Status::OutputFull => {}
            }
        }
    }
    loop {
        let (p, status) = dec.finish(&mut buf)?;
        decoded.extend_from_slice(&buf[..p.written]);
        if status == Status::StreamEnd {
            return Ok(decoded);
        }
        assert_ne!(p.written, 0, "finish stalled after {} bytes", decoded.len());
    }
}

/// Every chunking must agree on the result, error or not.
fn try_decode_all_ways(stream: &[u8]) -> Result<Vec<u8>, Error> {
    let whole = try_decode(stream, stream.len(), 1 << 20);
    for (i, o) in [(1, 1), (1, 4096), (3, 7), (4096, 1)] {
        let got = try_decode(stream, i, o);
        match (&whole, &got) {
            (Ok(a), Ok(b)) => assert_eq!(a, b, "chunking {i}/{o}"),
            (Err(_), Err(_)) => {}
            _ => panic!("chunking {i}/{o}: {got:?} vs one-shot {whole:?}"),
        }
    }
    whole
}

/// Pretree with all 20 lengths = 5 (so code == symbol), then one 5-bit
/// delta per code length (first block: the previous lengths are all 0).
fn put_lens_fixed5(w: &mut BitPacker, lens: &[u8]) {
    for _ in 0..20 {
        w.push(5, 4);
    }
    for &l in lens {
        w.push((17 - u32::from(l)) % 17, 5);
    }
}

/// Header of a verbatim block whose main tree has the given code lengths
/// for the listed symbols. No length tree.
fn put_verbatim_header(w: &mut BitPacker, block_size: u32, lens: &[(usize, u8)]) {
    w.push(1, 3);
    w.push(block_size, 24);
    let mut main = vec![0u8; 512];
    for &(sym, len) in lens {
        main[sym] = len;
    }
    put_lens_fixed5(w, &main[..256]);
    put_lens_fixed5(w, &main[256..]);
    put_lens_fixed5(w, &[0u8; 249]);
}

fn framed(total: usize, bitstream: &[u8]) -> Vec<u8> {
    let mut s = (total as u32).to_le_bytes().to_vec();
    s.extend_from_slice(bitstream);
    s
}

/// The declared total ends the stream, even inside a block whose
/// BLOCK_SIZE runs past it. The symbol loop used to keep decoding as long
/// as bits were buffered, so garbage after the last byte was an error when
/// it arrived in the same `decode` call and ignored when it did not.
#[test]
fn total_reached_mid_block_ignores_what_follows() {
    // Main tree: literal 0 = "0", `sym10` = "10"; "11" is not a code.
    // `lead` bits of symbols, then a lone "1", must end on a word boundary
    // so that a decoder reading on is one bit short of a symbol.
    let build = |sym10: usize, tail_bits: u32| -> (Vec<u8>, u32) {
        let mut probe = BitPacker::default();
        put_verbatim_header(&mut probe, 5, &[(0, 1), (sym10, 2)]);
        let fill = 16 - probe.nbits;
        let k = if fill > tail_bits {
            fill - tail_bits
        } else {
            fill + 16 - tail_bits
        };
        let mut w = BitPacker::default();
        put_verbatim_header(&mut w, k + 7, &[(0, 1), (sym10, 2)]);
        for _ in 0..k {
            w.push(0, 1);
        }
        if tail_bits == 3 {
            w.push(0b10, 2);
        }
        w.push(1, 1);
        assert_eq!(w.nbits, 0);
        let mut bits = w.finish();
        bits.extend_from_slice(&[0xFF; 8]);
        (bits, k)
    };

    // Total reached by a literal.
    let (bits, k) = build(1, 1);
    let s = framed(k as usize, &bits);
    assert_eq!(try_decode_all_ways(&s), Ok(vec![0u8; k as usize]));

    // Total reached inside a match (symbol 256: slot 0 = R0 = 1, length
    // 2): its surplus byte is dropped and nothing after it is read.
    let (bits, k) = build(256, 3);
    let s = framed(k as usize + 1, &bits);
    assert_eq!(try_decode_all_ways(&s), Ok(vec![0u8; k as usize + 1]));
}

/// No proper prefix of `stream` may decode successfully to anything but
/// `want` (a prefix that only loses tolerated trailing padding may still
/// decode in full). Returns how many prefixes decoded.
fn check_prefixes(stream: &[u8], want: &[u8]) -> usize {
    let mut ok = 0;
    // From 1: zero bytes of input is, by design, the empty stream.
    for cut in 1..stream.len() {
        if let Ok(got) = try_decode_all_ways(&stream[..cut]) {
            assert_eq!(got, want, "prefix of {cut}/{} bytes", stream.len());
            ok += 1;
        }
    }
    ok
}

/// A Huffman decode looks ahead by the tree's longest code. Here the last
/// symbols are 1-bit codes but the tree's longest code is 16 bits, so near
/// the end of the stream fewer bits remain than the lookahead wants. The
/// decoder used to wait for bits that never come and `finish` failed with
/// `UnexpectedEnd` (two extra zero bytes made the stream decode). `finish`
/// now pads the input, like the CAB decoder and libmspack.
#[test]
fn long_max_code_near_end_of_stream() {
    for n in 1..=40u32 {
        let mut w = BitPacker::default();
        put_verbatim_header(&mut w, n, &[(0, 1), (1, 2), (2, 16)]);
        for _ in 0..n {
            w.push(0, 1);
        }
        let s = framed(n as usize, &w.finish());
        assert_eq!(try_decode_all_ways(&s), Ok(vec![0u8; n as usize]), "n={n}");
    }
}

/// The end-of-input padding is lookahead only: a stream that really is
/// missing its tail must not decode the padding as data.
#[test]
fn truncated_streams_are_still_rejected() {
    // Zero literals coded as "0" look exactly like the padding.
    for n in [1u32, 7, 16, 17, 33, 40] {
        let mut w = BitPacker::default();
        put_verbatim_header(&mut w, n, &[(0, 1), (1, 2), (2, 16)]);
        for _ in 0..n {
            w.push(0, 1);
        }
        let s = framed(n as usize, &w.finish());
        assert_eq!(
            try_decode_all_ways(&s[..s.len() - 2]),
            Err(Error::UnexpectedEnd),
            "n={n}"
        );
        assert_eq!(check_prefixes(&s, &vec![0u8; n as usize]), 0, "n={n}");
    }

    // Literals 0 ("10") and 1 ("0"), mixed.
    let data: Vec<u8> = (0..29u32).map(|i| (i % 3 == 0) as u8).collect();
    let mut w = BitPacker::default();
    put_verbatim_header(&mut w, data.len() as u32, &[(0, 2), (1, 1), (2, 16)]);
    for &b in &data {
        if b == 1 {
            w.push(0, 1);
        } else {
            w.push(0b10, 2);
        }
    }
    let s = framed(data.len(), &w.finish());
    assert_eq!(try_decode_all_ways(&s).as_deref(), Ok(&data[..]));
    assert_eq!(check_prefixes(&s, &data), 0);

    // Uncompressed blocks, from the encoder.
    let data = b"hello world, this is the LZX tail!";
    let enc = encode_chunked(data, data.len(), 256);
    assert_eq!(try_decode_all_ways(&enc).as_deref(), Ok(&data[..]));
    assert_eq!(
        try_decode_all_ways(&enc[..enc.len() - 2]),
        Err(Error::UnexpectedEnd)
    );
    assert_eq!(check_prefixes(&enc, data), 0);
}

/// An odd-sized final uncompressed block does not need its pad byte: there
/// is nothing after it to align. Same rule as the CAB decoder. Dropping a
/// data byte is still an error.
#[test]
fn odd_final_uncompressed_block_without_pad_byte() {
    let data: Vec<u8> = (0..41u32).map(|i| (i * 11 + 3) as u8).collect();
    let mut w = BitPacker::default();
    w.push(3, 3);
    w.push(data.len() as u32, 24);
    let mut s = framed(data.len(), &w.finish());
    for _ in 0..3 {
        s.extend_from_slice(&1u32.to_le_bytes());
    }
    s.extend_from_slice(&data);
    let mut padded = s.clone();
    padded.push(0);
    assert_eq!(try_decode_all_ways(&padded).as_deref(), Ok(&data[..]));
    assert_eq!(try_decode_all_ways(&s).as_deref(), Ok(&data[..]));
    assert_eq!(
        try_decode_all_ways(&s[..s.len() - 1]),
        Err(Error::UnexpectedEnd)
    );
    assert_eq!(check_prefixes(&padded, &data), 1);
}

/// Every chunking of input and output gives the same result, and no proper
/// prefix of a small stream decodes to anything but the full output.
#[test]
fn chunking_and_truncation_differential() {
    let mut cases: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for n in [0usize, 1, 2, 3, 100, 101, 4096, 40_001, 70_000] {
        let data = lorem(n);
        let enc = encode_chunked(&data, data.len().max(1), 4096);
        cases.push((enc, data));
    }
    // Verbatim blocks: 1- and 2-bit literals under a 16-bit longest code,
    // then an uncompressed block.
    for n in [5usize, 64, 333] {
        let data: Vec<u8> = (0..n).map(|i| (i % 5 == 1) as u8).collect();
        let mut w = BitPacker::default();
        put_verbatim_header(&mut w, n as u32, &[(0, 1), (1, 2), (2, 16)]);
        for &b in &data {
            if b == 0 {
                w.push(0, 1);
            } else {
                w.push(0b10, 2);
            }
        }
        cases.push((framed(n, &w.finish()), data.clone()));

        let tail: Vec<u8> = (0..37u32).map(|i| (i * 3) as u8).collect();
        let mut w = BitPacker::default();
        put_verbatim_header(&mut w, n as u32, &[(0, 1), (1, 2), (2, 16)]);
        for &b in &data {
            if b == 0 {
                w.push(0, 1);
            } else {
                w.push(0b10, 2);
            }
        }
        w.push(3, 3);
        w.push(tail.len() as u32, 24);
        let mut bits = w.finish();
        for _ in 0..3 {
            bits.extend_from_slice(&1u32.to_le_bytes());
        }
        bits.extend_from_slice(&tail);
        bits.push(0);
        let mut want = data;
        want.extend_from_slice(&tail);
        cases.push((framed(want.len(), &bits), want));
    }
    for (stream, want) in &cases {
        assert_eq!(
            try_decode_all_ways(stream).as_deref(),
            Ok(&want[..]),
            "{} bytes",
            want.len()
        );
        if stream.len() <= 400 {
            check_prefixes(stream, want);
        }
    }
}

/// `finish` with no room for output is not an error while bytes are still
/// owed: it used to report `UnexpectedEnd` and poison a healthy decoder.
/// On a stream that really is truncated it must still fail, not stall.
#[test]
fn finish_with_empty_output_on_a_healthy_stream() {
    let data: Vec<u8> = (0..100u32).map(|i| (i * 5 + 1) as u8).collect();
    let enc = encode_chunked(&data, data.len(), 256);
    for out_chunk in [1usize, 7, 4096] {
        let mut dec = Decoder::new();
        let mut got = Vec::new();
        let mut buf = vec![0u8; out_chunk];
        let mut pos = 0;
        while pos < enc.len() {
            let (p, _) = dec.decode(&enc[pos..], &mut buf).unwrap();
            pos += p.consumed;
            got.extend_from_slice(&buf[..p.written]);
        }
        let mut ended = false;
        for _ in 0..3 {
            let (p, status) = dec.finish(&mut []).unwrap();
            assert_eq!(p.written, 0);
            ended = status == Status::StreamEnd;
        }
        while !ended {
            let (p, status) = dec.finish(&mut buf).unwrap();
            got.extend_from_slice(&buf[..p.written]);
            ended = status == Status::StreamEnd;
            assert!(ended || p.written > 0, "finish stalled");
        }
        assert_eq!(got, data, "out_chunk {out_chunk}");
    }

    // Truncated: whatever is still owed can be drained, then it is an error.
    let mut dec = Decoder::new();
    let mut buf = [0u8; 4096];
    let cut = &enc[..enc.len() - 2];
    let (p, _) = dec.decode(cut, &mut buf).unwrap();
    assert_eq!(p.consumed, cut.len());
    assert_eq!(dec.finish(&mut []).unwrap_err(), Error::UnexpectedEnd);
}

// ─── factory ─────────────────────────────────────────────────────────────

#[cfg(feature = "factory")]
mod factory {
    use compcol::Status;
    use compcol::factory;

    #[test]
    fn lookup_known() {
        assert!(factory::encoder_by_name("amiga_lzx").is_some());
        assert!(factory::decoder_by_name("amiga_lzx").is_some());
    }

    #[test]
    fn names_contains_amiga_lzx() {
        assert!(factory::names().contains(&"amiga_lzx"));
    }

    #[test]
    fn boxed_round_trip() {
        // The encoder emits uncompressed blocks; round-trip via the boxed
        // trait objects to confirm the factory hooks up correctly.
        let mut enc = factory::encoder_by_name("amiga_lzx").unwrap();
        let mut dec = factory::decoder_by_name("amiga_lzx").unwrap();
        let input = b"factory round-trip";
        let mut buf = vec![0u8; 256];
        let mut encoded = Vec::new();
        let (p, _) = enc.encode(input, &mut buf).unwrap();
        encoded.extend_from_slice(&buf[..p.written]);
        assert_eq!(p.consumed, input.len());
        loop {
            let (pf, status) = enc.finish(&mut buf).unwrap();
            encoded.extend_from_slice(&buf[..pf.written]);
            if matches!(status, Status::StreamEnd) {
                break;
            }
        }

        let mut decoded = Vec::new();
        let mut i = 0;
        while i < encoded.len() {
            let (pd, status) = dec.decode(&encoded[i..], &mut buf).unwrap();
            decoded.extend_from_slice(&buf[..pd.written]);
            i += pd.consumed;
            match status {
                Status::InputEmpty | Status::StreamEnd => break,
                Status::OutputFull => continue,
            }
        }
        loop {
            let (pdf, status) = dec.finish(&mut buf).unwrap();
            decoded.extend_from_slice(&buf[..pdf.written]);
            if matches!(status, Status::StreamEnd) {
                break;
            }
        }
        assert_eq!(decoded, input);
    }

    #[test]
    fn lzx_extension_still_points_at_cab() {
        // Even though both codecs share the .lzx extension, the factory's
        // extension table intentionally maps `.lzx` to the MS-CAB codec.
        // This guards against accidental reassignment.
        if cfg!(feature = "lzx") {
            assert_eq!(factory::extension("lzx"), Some("lzx"));
            assert_eq!(factory::extension("amiga_lzx"), None);
        }
    }
}

/// LZX bit writer: 16-bit little-endian words, bits MSB-first.
struct BitW {
    out: Vec<u8>,
    acc: u32,
    n: u32,
}

impl BitW {
    fn put(&mut self, bits: u32, v: u32) {
        for i in (0..bits).rev() {
            self.acc = (self.acc << 1) | ((v >> i) & 1);
            self.n += 1;
            if self.n == 16 {
                self.out.push(self.acc as u8);
                self.out.push((self.acc >> 8) as u8);
                self.acc = 0;
                self.n = 0;
            }
        }
    }
}

// ─── Bulk decoding: many literal and match tokens in a row ──────────────

fn next_rand(s: &mut u32) -> u32 {
    *s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
    *s >> 8
}

fn canonical_codes(lens: &[u8]) -> Vec<u32> {
    let mut count = [0u32; 17];
    for &l in lens {
        count[usize::from(l)] += 1;
    }
    count[0] = 0;
    let mut next = [0u32; 17];
    let mut code = 0;
    for l in 1..17 {
        code = (code + count[l - 1]) << 1;
        next[l] = code;
    }
    lens.iter()
        .map(|&l| {
            let c = next[usize::from(l)];
            next[usize::from(l)] += u32::from(l > 0);
            c
        })
        .collect()
}

/// Code lengths through the pretree, as deltas from zero (a stream's first
/// block). Pretree: delta symbol 0 at 1 bit, symbols 1..=16 at 5 bits.
fn put_pretree_lens(w: &mut BitW, lens: &[u8]) {
    for sym in 0..20u32 {
        w.put(
            4,
            [1, 5][usize::from((1..=16).contains(&sym))] * u32::from(sym <= 16),
        );
    }
    for &l in lens {
        let sym = (17 - u32::from(l)) % 17;
        if sym == 0 {
            w.put(1, 0);
        } else {
            w.put(5, 0b10000 | (sym - 1));
        }
    }
}

/// One verbatim (`btype` 1) or aligned-offset (2) block of `n` bytes, window
/// 16, made of pseudo-random literals and matches: new offsets near and far
/// (overlapping copies, offsets reaching across the window wrap), the three
/// repeat offsets, lengths through the length tree, and main-tree codes both
/// inside and beyond the decoder's 10-bit lookup table. Returns the
/// bitstream (after any stream header the caller wrote) and the expected
/// output. `frames`: realign at every 32 KiB of output, as MS-CAB does.
fn put_random_tokens(w: &mut BitW, btype: u32, n: usize, seed: u32, frames: bool) -> Vec<u8> {
    const SLOTS: usize = 32;
    let mut base = [0u32; SLOTS];
    let extra = |s: usize| -> u32 { if s < 4 { 0 } else { (s as u32 - 2) / 2 } };
    for s in 1..SLOTS {
        base[s] = base[s - 1] + (1 << extra(s - 1));
    }
    let mut main_lens = vec![0u8; 256 + SLOTS * 8];
    for (s, l) in main_lens.iter_mut().enumerate() {
        *l = match s {
            0..16 => 5,
            16..256 => 12,
            256..320 => 8,
            _ => 11,
        };
    }
    let len_lens = [8u8; 249];
    let main_codes = canonical_codes(&main_lens);
    let len_codes = canonical_codes(&len_lens);
    w.put(3, btype);
    w.put(24, n as u32);
    if btype == 2 {
        for _ in 0..8 {
            w.put(3, 3);
        }
    }
    put_pretree_lens(w, &main_lens[..256]);
    put_pretree_lens(w, &main_lens[256..]);
    put_pretree_lens(w, &len_lens);
    let sym = |w: &mut BitW, s: usize| w.put(u32::from(main_lens[s]), main_codes[s]);

    let mut s = seed;
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let mut r = [1usize; 3];
    let mut next_frame = 32_768;
    while out.len() < n {
        let left = n - out.len();
        let pick = next_rand(&mut s);
        if out.is_empty() || left < 2 || pick.is_multiple_of(4) {
            let b = if pick.is_multiple_of(5) {
                (pick >> 8) as u8
            } else {
                (pick >> 8) as u8 & 15
            };
            sym(w, usize::from(b));
            out.push(b);
        } else {
            let len = match (pick >> 4) % 8 {
                0 => 2 + (pick >> 8) as usize % 256,
                1 => 2 + (pick >> 8) as usize % 40,
                _ => 2 + (pick >> 8) as usize % 9,
            }
            .min(left);
            let k = (pick >> 20) % 8;
            let (slot, footer, dist) = if k < 3 && r[k as usize] <= out.len() {
                r.swap(0, k as usize);
                (k as usize, 0, r[0])
            } else {
                let far = (pick >> 24).is_multiple_of(4);
                let max = out.len().min(65_533);
                let dist = 1 + next_rand(&mut s) as usize % if far { max } else { max.min(20) };
                let f = dist as u32 + 2;
                let slot = (3..SLOTS).rev().find(|&s| base[s] <= f).unwrap();
                r = [dist, r[0], r[1]];
                (slot, f - base[slot], dist)
            };
            let lh = (len - 2).min(7);
            sym(w, 256 + slot * 8 + lh);
            if lh == 7 {
                w.put(u32::from(len_lens[len - 9]), len_codes[len - 9]);
            }
            let eb = extra(slot);
            if slot >= 3 {
                if btype == 2 && eb >= 3 {
                    w.put(eb - 3, footer >> 3);
                    w.put(3, footer & 7);
                } else {
                    w.put(eb, footer);
                }
            }
            for _ in 0..len {
                out.push(out[out.len() - dist]);
            }
        }
        if frames && out.len() >= next_frame {
            if w.n != 0 {
                w.put(16 - w.n, 0);
            }
            next_frame += 32_768;
        }
    }
    if w.n != 0 {
        w.put(16 - w.n, 0);
    }
    out
}

/// The bulk symbol loop and the one-symbol-at-a-time state machine must
/// agree: whole input takes the former, 1-byte input chunks the latter.
#[test]
fn bulk_tokens_decode_alike_every_way() {
    for (btype, seed) in [(1, 1), (2, 2), (1, 3), (2, 4)] {
        let mut w = BitW {
            out: Vec::new(),
            acc: 0,
            n: 0,
        };
        let want = put_random_tokens(&mut w, btype, 150_000, seed, false);
        let mut stream = (want.len() as u32).to_le_bytes().to_vec();
        stream.extend_from_slice(&w.out);
        assert_eq!(
            try_decode_all_ways(&stream).as_deref(),
            Ok(&want[..]),
            "btype {btype} seed {seed}"
        );
    }
}

// ─── Pretree code 19 over non-zero previous lengths ─────────────────────

/// Two verbatim blocks, framed with the 4-byte LE total (38); no E8 flag
/// bit, window 16, otherwise the same as tests/lzx.rs's
/// `PRETREE_19_SAME_RUN`:
///
///   block 1: verbatim, BLOCK_SIZE 19. Pretree: symbols 0..=11 four bits,
///            12..=19 five bits (the same pretree for every pass below).
///            Main pass 1 over all-zero previous lengths: 18-runs of zeros
///            up to 'a' (0x61), codes 16, 15, 14, 14 (lengths 1, 2, 3, 3
///            for 'a'..'d'), zero runs to 256. Pass 2 and the length tree:
///            zero runs only. Data: "abcdabcdabcdabcdaab".
///   block 2: verbatim, BLOCK_SIZE 19. Main pass 1: zero runs up to 'a',
///            then ONE code 19 + extra bit 0 (run of 4) + second code 16,
///            zero runs to 256. Pass 2 / length tree as before. Data:
///            "dcbadcbadcbadcbaddc" with 2-bit codes.
///
/// Code 19 sets the whole run to `(prev[first] - z) mod 17` =
/// `(1 - 16) mod 17` = 2: lengths 2, 2, 2, 2, a complete code. Applying the
/// delta per position instead gives 2, 3, 4, 4 (from 1, 2, 3, 3), an
/// incomplete code the decoder used to reject with `InvalidHuffmanTree`.
/// Only a tree redefined over non-zero previous lengths tells the two
/// readings apart, so a stream's first block never shows it.
const PRETREE_19_SAME_RUN: [u8; 126] = [
    0x26, 0x00, 0x00, 0x00, 0x00, 0x20, 0x68, 0x02, 0x88, 0x88, 0x88, 0x88, 0x8a, 0x88, 0xaa, 0xaa,
    0xbe, 0xaa, 0xb5, 0xff, 0xeb, 0xcd, 0xff, 0x5e, 0xef, 0xbf, 0x22, 0x80, 0x22, 0x22, 0x22, 0x22,
    0x2a, 0x22, 0xaa, 0xaa, 0xfb, 0xaa, 0xff, 0xfe, 0xef, 0xbf, 0xe0, 0xfb, 0x88, 0x88, 0x88, 0x88,
    0x88, 0x88, 0xaa, 0xaa, 0xab, 0xaa, 0xfb, 0xef, 0xff, 0xfe, 0xec, 0xbf, 0xd6, 0xad, 0x75, 0xeb,
    0x10, 0xb9, 0x01, 0x00, 0x44, 0x34, 0x44, 0x44, 0x44, 0x44, 0x55, 0x45, 0x55, 0x55, 0x7f, 0x5f,
    0xfb, 0xda, 0xff, 0x9e, 0xef, 0xbf, 0x22, 0x80, 0x22, 0x22, 0x22, 0x22, 0x2a, 0x22, 0xaa, 0xaa,
    0xfb, 0xaa, 0xff, 0xfe, 0xef, 0xbf, 0xe0, 0xfb, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0xaa, 0xaa,
    0xab, 0xaa, 0xfb, 0xef, 0xff, 0xfe, 0xec, 0xbf, 0x72, 0xf2, 0x72, 0x72, 0x00, 0x7c,
];

#[test]
fn pretree_19_repeats_one_length_for_the_run() {
    assert_eq!(
        try_decode_all_ways(&PRETREE_19_SAME_RUN).as_deref(),
        Ok(&b"abcdabcdabcdabcdaabdcbadcbadcbadcbaddc"[..])
    );
}
