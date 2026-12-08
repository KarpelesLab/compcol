//! RFC 7541 Appendix C worked-example vectors + round-trip / error tests.

use super::*;
use alloc::vec;

fn f(name: &[u8], value: &[u8]) -> HeaderField {
    HeaderField::new(name, value)
}

/// RFC 7541 C.3 — request sequence WITHOUT Huffman. Asserts byte-exact
/// encoding (with the dynamic table evolving across the three blocks) and
/// that a decoder reproduces the field lists.
#[test]
fn rfc_c3_request_sequence_raw() {
    let mut enc = HpackEncoder::new();
    enc.set_huffman(false);
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);

    // C.3.1
    let req1 = [
        f(b":method", b"GET"),
        f(b":scheme", b"http"),
        f(b":path", b"/"),
        f(b":authority", b"www.example.com"),
    ];
    let b1 = enc.encode(&req1);
    assert_eq!(
        b1,
        [
            0x82, 0x86, 0x84, 0x41, 0x0f, 0x77, 0x77, 0x77, 0x2e, 0x65, 0x78, 0x61, 0x6d, 0x70,
            0x6c, 0x65, 0x2e, 0x63, 0x6f, 0x6d
        ]
    );
    assert_eq!(dec.decode(&b1).unwrap(), req1);

    // C.3.2
    let req2 = [
        f(b":method", b"GET"),
        f(b":scheme", b"http"),
        f(b":path", b"/"),
        f(b":authority", b"www.example.com"),
        f(b"cache-control", b"no-cache"),
    ];
    let b2 = enc.encode(&req2);
    assert_eq!(
        b2,
        [
            0x82, 0x86, 0x84, 0xbe, 0x58, 0x08, 0x6e, 0x6f, 0x2d, 0x63, 0x61, 0x63, 0x68, 0x65
        ]
    );
    assert_eq!(dec.decode(&b2).unwrap(), req2);

    // C.3.3
    let req3 = [
        f(b":method", b"GET"),
        f(b":scheme", b"https"),
        f(b":path", b"/index.html"),
        f(b":authority", b"www.example.com"),
        f(b"custom-key", b"custom-value"),
    ];
    let b3 = enc.encode(&req3);
    assert_eq!(
        b3,
        [
            0x82, 0x87, 0x85, 0xbf, 0x40, 0x0a, 0x63, 0x75, 0x73, 0x74, 0x6f, 0x6d, 0x2d, 0x6b,
            0x65, 0x79, 0x0c, 0x63, 0x75, 0x73, 0x74, 0x6f, 0x6d, 0x2d, 0x76, 0x61, 0x6c, 0x75,
            0x65
        ]
    );
    assert_eq!(dec.decode(&b3).unwrap(), req3);
}

/// RFC 7541 C.4 — the same request sequence WITH Huffman string coding.
#[test]
fn rfc_c4_request_sequence_huffman() {
    let mut enc = HpackEncoder::new(); // Huffman on by default
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);

    let req1 = [
        f(b":method", b"GET"),
        f(b":scheme", b"http"),
        f(b":path", b"/"),
        f(b":authority", b"www.example.com"),
    ];
    let b1 = enc.encode(&req1);
    assert_eq!(
        b1,
        [
            0x82, 0x86, 0x84, 0x41, 0x8c, 0xf1, 0xe3, 0xc2, 0xe5, 0xf2, 0x3a, 0x6b, 0xa0, 0xab,
            0x90, 0xf4, 0xff
        ]
    );
    assert_eq!(dec.decode(&b1).unwrap(), req1);

    let req2 = [
        f(b":method", b"GET"),
        f(b":scheme", b"http"),
        f(b":path", b"/"),
        f(b":authority", b"www.example.com"),
        f(b"cache-control", b"no-cache"),
    ];
    let b2 = enc.encode(&req2);
    assert_eq!(
        b2,
        [
            0x82, 0x86, 0x84, 0xbe, 0x58, 0x86, 0xa8, 0xeb, 0x10, 0x64, 0x9c, 0xbf
        ]
    );
    assert_eq!(dec.decode(&b2).unwrap(), req2);

    let req3 = [
        f(b":method", b"GET"),
        f(b":scheme", b"https"),
        f(b":path", b"/index.html"),
        f(b":authority", b"www.example.com"),
        f(b"custom-key", b"custom-value"),
    ];
    let b3 = enc.encode(&req3);
    assert_eq!(
        b3,
        [
            0x82, 0x87, 0x85, 0xbf, 0x40, 0x88, 0x25, 0xa8, 0x49, 0xe9, 0x5b, 0xa9, 0x7d, 0x7f,
            0x89, 0x25, 0xa8, 0x49, 0xe9, 0x5b, 0xb8, 0xe8, 0xb4, 0xbf
        ]
    );
    assert_eq!(dec.decode(&b3).unwrap(), req3);
}

/// Dynamic-table eviction at a small bound (the scenario RFC 7541 C.5/C.6
/// exercise): each response entry is ~63–98 bytes, so a 256-byte table holds
/// at most a few. Verified behaviorally through a shared encoder/decoder.
#[test]
fn eviction_at_table_size_256() {
    let mut enc = HpackEncoder::with_max_table_size(256);
    let mut dec = HpackDecoder::with_limits(256, DEFAULT_MAX_HEADER_LIST_SIZE);

    let resp = [
        f(b":status", b"302"),
        f(b"cache-control", b"private"),
        f(b"date", b"Mon, 21 Oct 2013 20:13:21 GMT"),
        f(b"location", b"https://www.example.com"),
    ];
    let block = enc.encode(&resp);
    // First byte is the queued size update (001 prefix → 0x3f continuation
    // since 256 > 31): 0x3f 0xe1 0x01.
    assert_eq!(&block[..3], &[0x3f, 0xe1, 0x01]);
    assert_eq!(dec.decode(&block).unwrap(), resp);
    assert_eq!(dec.table_max_size(), 256);

    // A second, identical response must still round-trip after eviction
    // churn (entries indexed from the dynamic table where they survived).
    let block2 = enc.encode(&resp);
    assert_eq!(dec.decode(&block2).unwrap(), resp);
}

#[test]
fn round_trip_many_fields() {
    let mut enc = HpackEncoder::new();
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    let fields: vec::Vec<HeaderField> = (0..50)
        .map(|i| {
            let name = alloc::format!("x-header-{i}");
            let val = alloc::format!("value-{}-{}", i, "blahblah".repeat(i % 4));
            f(name.as_bytes(), val.as_bytes())
        })
        .collect();
    let block = enc.encode(&fields);
    assert_eq!(dec.decode(&block).unwrap(), fields);
}

#[test]
fn sensitive_field_never_indexed() {
    let mut enc = HpackEncoder::new();
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    let fields = [HeaderField::sensitive(b"authorization", b"secret-token")];
    let block = enc.encode(&fields);
    // 0001 pattern with name index 23 (authorization) → 0x10 | 23 = 0x1f...
    // (23 < 15? no: 4-bit prefix max is 15, so 0x1f then continuation 0x08).
    assert_eq!(block[0], 0x1f);
    let out = dec.decode(&block).unwrap();
    assert_eq!(out, fields);
    assert!(out[0].sensitive);
}

#[test]
fn decode_rejects_bad_index() {
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    // Indexed header field, index 0 → invalid.
    assert!(matches!(dec.decode(&[0x80]), Err(Error::Corrupt)));
    // Indexed header field, index 99 (no such dynamic entry) → invalid.
    assert!(matches!(dec.decode(&[0xe3]), Err(Error::Corrupt)));
}

#[test]
fn decode_rejects_oversized_size_update() {
    let mut dec = HpackDecoder::with_limits(256, DEFAULT_MAX_HEADER_LIST_SIZE);
    // Size update to 4096 (> 256 connection limit): 0x3f 0xe1 0x1f.
    assert!(matches!(
        dec.decode(&[0x3f, 0xe1, 0x1f]),
        Err(Error::Corrupt)
    ));
}

#[test]
fn decode_rejects_truncated_string() {
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    // Literal, new name, length 5 but only 2 bytes follow.
    assert!(matches!(
        dec.decode(&[0x40, 0x05, b'a', b'b']),
        Err(Error::UnexpectedEnd)
    ));
}

// ─── decoded-size budget (header-list amplification) ─────────────────────

/// A header block that inserts one entry of RFC 7541 §4.1 size 4096 (name
/// "a", 4063-byte value) and then references it `refs` times with one-byte
/// indexed fields (dynamic index 62).
fn amplifying_block(refs: usize) -> Vec<u8> {
    let vlen = 4096 - 32 - 1;
    let mut b = vec![0x40, 0x01, b'a'];
    encode_int(&mut b, vlen, 7, 0x00);
    b.extend(core::iter::repeat_n(b'x', vlen));
    b.extend(core::iter::repeat_n(0x80 | 62, refs));
    b
}

#[test]
fn decode_rejects_indexed_amplification() {
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    // ~1 KB on the wire would decode to ~4 MB: stopped at the default cap.
    assert!(matches!(
        dec.decode(&amplifying_block(1000)),
        Err(Error::OutputLimitExceeded)
    ));
}

#[test]
fn decode_rejects_literal_name_ref_amplification() {
    // Insert an entry with a 4063-byte name, then literals (without
    // indexing) that reuse that name with an empty value: three wire bytes
    // per 4 KiB name copy.
    let nlen = 4096 - 32 - 1;
    let mut b = vec![0x40];
    encode_int(&mut b, nlen, 7, 0x00);
    b.extend(core::iter::repeat_n(b'n', nlen));
    b.push(0x00);
    // 0000 idx(4+): index 62 = 15 + 47.
    b.extend((0..1000).flat_map(|_| [0x0f, 47, 0x00]));
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    assert!(matches!(dec.decode(&b), Err(Error::OutputLimitExceeded)));
}

#[test]
fn header_list_size_cap_is_inclusive_and_configurable() {
    // Insert (4096) + 3 refs (3 × 4096) = 16384 exactly.
    let block = amplifying_block(3);
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    dec.set_max_header_list_size(16384);
    assert_eq!(dec.decode(&block).unwrap().len(), 4);

    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    dec.set_max_header_list_size(16383);
    assert!(matches!(
        dec.decode(&block),
        Err(Error::OutputLimitExceeded)
    ));

    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    dec.set_max_header_list_size(usize::MAX);
    assert_eq!(dec.decode(&amplifying_block(100)).unwrap().len(), 101);
}

/// Regression: a continuation byte whose bits are shifted out of `usize` was
/// silently truncated (`checked_shl` only rejects an over-wide shift *count*),
/// so an integer far beyond `usize::MAX` decoded as a small wrapped value.
#[test]
fn decode_rejects_integer_overflow_in_string_length() {
    // Literal without indexing, new name; the 7-bit-prefix name length
    // continues with nine `80` and a `02` (2 << 63): the wrapped value was
    // 127, i.e. a 127-byte name of 'a's.
    let mut block = vec![0x00, 0x7f];
    block.extend(core::iter::repeat_n(0x80, 9));
    block.push(0x02);
    block.extend(core::iter::repeat_n(b'a', 127));
    block.push(0x00);
    let mut dec = HpackDecoder::with_limits(4096, 65536);
    assert!(matches!(dec.decode(&block), Err(Error::Corrupt)));
}

// ─── state export / import ───────────────────────────────────────────────

/// Header blocks that fill a small table, re-reference existing entries,
/// and force evictions.
fn handover_blocks() -> Vec<Vec<HeaderField>> {
    let mut blocks = Vec::new();
    for i in 0..12u32 {
        let v = alloc::format!("value-{i:04}-{}", "x".repeat(i as usize * 7));
        blocks.push(vec![
            f(b":method", b"GET"),
            f(b":authority", b"www.example.com"),
            f(b"custom-key", v.as_bytes()),
            f(b"x-request-id", alloc::format!("{}", i * 31).as_bytes()),
            HeaderField::sensitive(b"cookie", b"secret"),
        ]);
    }
    blocks
}

#[test]
fn decoder_state_round_trip_mid_session() {
    let mut enc = HpackEncoder::with_max_table_size(256);
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    let blocks = handover_blocks();
    let (before, after) = blocks.split_at(4);
    for b in before {
        assert_eq!(&dec.decode(&enc.encode(b)).unwrap(), b);
    }
    assert!(dec.table.size() > 0);

    let blob = dec.export_state();
    let mut moved = HpackDecoder::import_state(&blob, DEFAULT_MAX_HEADER_LIST_SIZE).unwrap();
    assert_eq!(moved.export_state(), blob);

    for b in after {
        // The repeat hits existing entries; the next block's inserts evict.
        for block in [enc.encode(b), enc.encode(b)] {
            assert_eq!(&moved.decode(&block).unwrap(), b);
            assert_eq!(&dec.decode(&block).unwrap(), b);
        }
    }
    assert_eq!(moved.export_state(), dec.export_state());
}

#[test]
fn encoder_state_round_trip_mid_session() {
    let mut enc = HpackEncoder::with_max_table_size(300);
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    let blocks = handover_blocks();
    let (before, after) = blocks.split_at(5);
    for b in before {
        dec.decode(&enc.encode(b)).unwrap();
    }

    let blob = enc.export_state();
    let mut moved = HpackEncoder::import_state(&blob).unwrap();
    assert_eq!(moved.export_state(), blob);

    for b in after {
        let out = moved.encode(b);
        assert_eq!(out, enc.encode(b));
        // The peer's decoder never saw the handover.
        assert_eq!(&dec.decode(&out).unwrap(), b);
    }
}

#[test]
fn encoder_state_keeps_pending_size_update_and_huffman() {
    let mut enc = HpackEncoder::with_max_table_size(128);
    enc.set_huffman(false);
    let mut moved = HpackEncoder::import_state(&enc.export_state()).unwrap();
    let fields = [f(b"custom-key", b"custom-value")];
    let out = moved.encode(&fields);
    assert_eq!(out, enc.encode(&fields));
    // 001 size-update prefix, then a raw (non-Huffman) literal.
    assert_eq!(out[0] & 0xe0, 0x20);
    assert!(out.windows(12).any(|w| w == b"custom-value"));

    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    dec.decode(&out).unwrap();
    assert_eq!(dec.table_max_size(), 128);

    // Once emitted, the update isn't repeated.
    let mut moved = HpackEncoder::import_state(&enc.export_state()).unwrap();
    assert_eq!(moved.encode(&fields), [0xbe]);
}

#[test]
fn decoder_state_after_table_size_change() {
    let mut enc = HpackEncoder::new();
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    for b in &handover_blocks()[..3] {
        dec.decode(&enc.encode(b)).unwrap();
    }
    // Peer shrinks the table to 100 bytes (§6.3), evicting all but the newest.
    dec.decode(&[0x3f, 0x45]).unwrap();
    assert_eq!(dec.table_max_size(), 100);

    let mut moved =
        HpackDecoder::import_state(&dec.export_state(), DEFAULT_MAX_HEADER_LIST_SIZE).unwrap();
    assert_eq!(moved.table_max_size(), 100);
    assert_eq!(moved.table.size(), dec.table.size());
    // The ceiling is still the advertised 4096: growing back is legal, past it isn't.
    let mut grow = Vec::new();
    integer::encode_int(&mut grow, DEFAULT_TABLE_SIZE, 5, 0x20);
    assert!(moved.decode(&grow).is_ok());
    let mut too_big = Vec::new();
    integer::encode_int(&mut too_big, DEFAULT_TABLE_SIZE + 1, 5, 0x20);
    assert_eq!(moved.decode(&too_big), Err(Error::Corrupt));
}

#[test]
fn imported_decoder_uses_the_given_list_cap() {
    let mut enc = HpackEncoder::new();
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    let fields = [f(b"custom-key", b"custom-value")];
    dec.decode(&enc.encode(&fields)).unwrap();
    let mut moved = HpackDecoder::import_state(&dec.export_state(), 10).unwrap();
    assert_eq!(
        moved.decode(&enc.encode(&fields)),
        Err(Error::OutputLimitExceeded)
    );
}

/// A decoder blob with some entries, for corrupting.
fn sample_decoder_blob() -> Vec<u8> {
    let mut enc = HpackEncoder::new();
    let mut dec = HpackDecoder::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE);
    dec.decode(&enc.encode(&handover_blocks()[1])).unwrap();
    dec.export_state()
}

fn import_dec(blob: &[u8]) -> Result<HpackDecoder, Error> {
    HpackDecoder::import_state(blob, DEFAULT_MAX_HEADER_LIST_SIZE)
}

#[test]
fn import_rejects_unknown_version() {
    let mut blob = sample_decoder_blob();
    blob[4] = 2;
    assert_eq!(import_dec(&blob).err(), Some(Error::Unsupported));
    let mut blob = HpackEncoder::new().export_state();
    blob[4] = 0;
    assert_eq!(
        HpackEncoder::import_state(&blob).err(),
        Some(Error::Unsupported)
    );
}

#[test]
fn import_rejects_wrong_magic_or_kind() {
    let mut blob = sample_decoder_blob();
    blob[0] ^= 1;
    assert_eq!(import_dec(&blob).err(), Some(Error::Corrupt));
    // An encoder blob isn't a decoder blob, and vice versa.
    let enc_blob = HpackEncoder::new().export_state();
    assert_eq!(import_dec(&enc_blob).err(), Some(Error::Corrupt));
    assert_eq!(
        HpackEncoder::import_state(&sample_decoder_blob()).err(),
        Some(Error::Corrupt)
    );
    assert_eq!(import_dec(&[]).err(), Some(Error::Corrupt));
}

#[test]
fn import_rejects_every_truncation_and_trailing_bytes() {
    let blob = sample_decoder_blob();
    for n in 0..blob.len() {
        assert!(import_dec(&blob[..n]).is_err(), "truncated to {n}");
    }
    let mut long = blob.clone();
    long.push(0);
    assert_eq!(import_dec(&long).err(), Some(Error::Corrupt));

    let blob = HpackEncoder::import_state(&HpackEncoder::new().export_state())
        .unwrap()
        .export_state();
    for n in 0..blob.len() {
        assert!(
            HpackEncoder::import_state(&blob[..n]).is_err(),
            "truncated to {n}"
        );
    }
}

// Decoder blob layout: magic(4) version(1) kind(1) limit(8) max(8) size(8) count(4).
const DEC_LIMIT: usize = 6;
const DEC_MAX: usize = 14;
const DEC_SIZE: usize = 22;
const DEC_COUNT: usize = 30;

fn put(blob: &mut [u8], at: usize, v: u64) {
    blob[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn import_rejects_inconsistent_sizes() {
    let blob = sample_decoder_blob();
    let size = u64::from_le_bytes(blob[DEC_SIZE..DEC_SIZE + 8].try_into().unwrap());

    // Recorded size doesn't match the entries.
    let mut b = blob.clone();
    put(&mut b, DEC_SIZE, size + 1);
    assert_eq!(import_dec(&b).err(), Some(Error::Corrupt));

    // Entries exceed the table max.
    let mut b = blob.clone();
    put(&mut b, DEC_MAX, size - 1);
    assert_eq!(import_dec(&b).err(), Some(Error::Corrupt));

    // Table max exceeds the size-update ceiling.
    let mut b = blob.clone();
    put(&mut b, DEC_LIMIT, size);
    put(&mut b, DEC_MAX, size + 1);
    assert_eq!(import_dec(&b).err(), Some(Error::Corrupt));

    // Exactly full and at the ceiling is fine.
    let mut b = blob.clone();
    put(&mut b, DEC_LIMIT, size);
    put(&mut b, DEC_MAX, size);
    assert!(import_dec(&b).is_ok());
}

#[test]
fn import_rejects_huge_counts_and_lengths_without_allocating() {
    let blob = sample_decoder_blob();
    let mut b = blob.clone();
    b[DEC_COUNT..DEC_COUNT + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(import_dec(&b).err(), Some(Error::Corrupt));
    // First entry's name length.
    let mut b = blob.clone();
    b[DEC_COUNT + 4..DEC_COUNT + 8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(import_dec(&b).err(), Some(Error::Corrupt));
}

#[test]
fn encoder_import_rejects_bad_flags() {
    let blob = HpackEncoder::new().export_state();
    // flags at 6, pending at 7..15.
    let mut b = blob.clone();
    b[6] |= 0x80;
    assert_eq!(HpackEncoder::import_state(&b).err(), Some(Error::Corrupt));
    // Pending value without the pending flag.
    let mut b = blob.clone();
    b[7] = 1;
    assert_eq!(HpackEncoder::import_state(&b).err(), Some(Error::Corrupt));
}
