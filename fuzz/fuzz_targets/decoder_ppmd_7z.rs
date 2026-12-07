#![no_main]
use compcol::Decoder as _;
use compcol::ppmd::SevenZDecoder;
use libfuzzer_sys::fuzz_target;

// Smoke property: the 7z PPMd coder decoder must not panic on arbitrary
// properties and streams. Layout: 5 property bytes, 2 bytes of unpack size
// (scaled), 1 byte picking the input/output chunk sizes, then the packed
// stream. The arena is capped at 4 MiB so a run doesn't allocate the
// default 256 MiB.
fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }
    let (props, rest) = data.split_at(5);
    let unpack = u16::from_le_bytes([rest[0], rest[1]]) as u64 * 7;
    let steps = rest[2];
    let stream = &rest[3..];
    let Ok(dec) = SevenZDecoder::new(props, unpack) else {
        return;
    };
    let mut dec = dec.with_max_memory(4 << 20);
    let in_step = 1 + (steps & 0xF) as usize * 97;
    let out_len = 1 + (steps >> 4) as usize * 401;
    let mut out = vec![0u8; out_len];
    let mut consumed = 0;
    let mut n = 0;
    while consumed < stream.len() {
        let end = (consumed + in_step).min(stream.len());
        match dec.decode(&stream[consumed..end], &mut out) {
            Ok((p, status)) => {
                assert!(p.written <= out.len());
                if matches!(status, compcol::Status::StreamEnd) {
                    return;
                }
                if p.consumed == 0 && p.written == 0 {
                    break;
                }
                consumed += p.consumed;
            }
            Err(_) => return,
        }
        n += 1;
        if n > 1 << 16 {
            return;
        }
    }
    let mut n = 0;
    while let Ok((p, status)) = dec.finish(&mut out) {
        assert!(p.written <= out.len());
        if matches!(status, compcol::Status::StreamEnd) || p.written == 0 {
            return;
        }
        n += 1;
        if n > 1 << 16 {
            return;
        }
    }
});
