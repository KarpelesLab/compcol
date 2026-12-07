//! Round-trip tests for the public BCJ2 4-stream filter API.
//!
//! `compcol::bcj2::decode(main, call, jump, rc, out_len)` recombines the four
//! streams produced by `compcol::bcj2::encode(input)` back into `input`.

#![cfg(feature = "bcj2")]

use compcol::bcj2;

fn lcg(seed: &mut u64) -> u8 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 33) as u8
}

fn rand_bytes(n: usize, mut seed: u64) -> Vec<u8> {
    (0..n).map(|_| lcg(&mut seed)).collect()
}

fn roundtrip(input: &[u8]) {
    let (main, call, jump, rc) = bcj2::encode(input);
    let got = bcj2::decode(&main, &call, &jump, &rc, input.len()).expect("decode ok");
    assert_eq!(got, input, "BCJ2 round-trip mismatch (len={})", input.len());
}

#[test]
fn random_payloads() {
    for (n, seed) in [
        (0usize, 1u64),
        (1, 2),
        (7, 3),
        (256, 4),
        (4096, 5),
        (65537, 6),
    ] {
        roundtrip(&rand_bytes(n, seed));
    }
}

#[test]
fn synthetic_x86_with_branches() {
    // A stream peppered with E8/E9/0F8x branches and varied operands.
    let mut v = Vec::new();
    let mut s = 99u64;
    for k in 0..400u32 {
        // some filler
        for _ in 0..(lcg(&mut s) % 5) {
            v.push(lcg(&mut s));
        }
        match k % 3 {
            0 => {
                v.push(0xE8);
                v.extend_from_slice(&k.wrapping_mul(13).to_le_bytes());
            }
            1 => {
                v.push(0xE9);
                v.extend_from_slice(&(0xDEAD_0000u32 ^ k).to_le_bytes());
            }
            _ => {
                v.push(0x0F);
                v.push(0x80 | (lcg(&mut s) & 0x0F));
                v.extend_from_slice(&k.to_le_bytes());
            }
        }
    }
    v.extend_from_slice(&[0u8; 8]);
    roundtrip(&v);
}

#[test]
fn errors_on_truncation() {
    let (main, call, jump, rc) = bcj2::encode(b"hello world payload");
    // Asking for more output than the streams can supply must error, not panic.
    assert!(bcj2::decode(&main, &call, &jump, &rc, 10_000).is_err());
    // A too-short rc stream must error.
    assert!(bcj2::decode(&main, &call, &jump, &[0u8; 2], 5).is_err());
}

#[test]
fn huge_out_len_errors_without_allocating() {
    // `out_len` comes from an archive header (the 7z unpack size) and is
    // attacker-controlled. Output can never exceed the summed stream
    // lengths, so a larger claim must be rejected before allocating
    // (`usize::MAX` used to panic with a capacity overflow).
    let rc = [0u8; 5];
    assert!(bcj2::decode(b"abc", &[], &[], &rc, usize::MAX).is_err());
    assert!(bcj2::decode(b"abc", &[], &[], &rc, 1 << 40).is_err());
}

// ─── streaming decoder (#182) ───────────────────────────────────────────────

use compcol::Error;
use compcol::bcj2::{Bcj2Decoder, Bcj2Status, Bcj2Stream};

fn stream_index(s: Bcj2Stream) -> usize {
    match s {
        Bcj2Stream::Main => 0,
        Bcj2Stream::Call => 1,
        Bcj2Stream::Jump => 2,
        Bcj2Stream::Rc => 3,
    }
}

/// Drive `Bcj2Decoder` over the four streams, revealing each stream in
/// random-sized pieces (0..=max_chunk bytes) and draining a randomly sized
/// output buffer. A stream's end is marked only once all of it was shown.
fn stream_decode(
    streams: [&[u8]; 4],
    out_len: u64,
    seed: &mut u64,
    max_chunk: usize,
    max_out: usize,
) -> Result<Vec<u8>, Error> {
    let mut dec = Bcj2Decoder::new(out_len);
    let mut have = [0usize; 4];
    let mut used = [0usize; 4];
    let mut out = Vec::new();
    let mut buf = vec![0u8; max_out];
    loop {
        let n = 1 + (lcg(seed) as usize % max_out);
        let s = |i: usize| &streams[i][used[i]..have[i]];
        let (p, status) = dec.decode(s(0), s(1), s(2), s(3), &mut buf[..n])?;
        assert!(p.written <= n);
        for (u, c) in used.iter_mut().zip([p.main, p.call, p.jump, p.rc]) {
            *u += c;
        }
        for i in 0..4 {
            assert!(used[i] <= have[i]);
        }
        out.extend_from_slice(&buf[..p.written]);
        assert_eq!(dec.position(), out.len() as u64);
        match status {
            Bcj2Status::StreamEnd => {
                assert!(dec.is_finished());
                assert_eq!(out.len() as u64, out_len);
                // Further calls are no-ops.
                let (p2, st2) = dec.decode(&[1], &[2], &[3], &[4], &mut buf)?;
                assert_eq!(
                    (p2.main, p2.call, p2.jump, p2.rc, p2.written),
                    (0, 0, 0, 0, 0)
                );
                assert_eq!(st2, Bcj2Status::StreamEnd);
                return Ok(out);
            }
            Bcj2Status::OutputFull => assert_eq!(p.written, n),
            Bcj2Status::NeedInput(which) => {
                let i = stream_index(which);
                assert_eq!(used[i], have[i], "NeedInput with bytes left");
                if have[i] == streams[i].len() {
                    dec.mark_end(which);
                } else {
                    let step = lcg(seed) as usize % (max_chunk + 1);
                    have[i] = (have[i] + step).min(streams[i].len());
                }
            }
        }
    }
}

/// The one-shot `decode` is the oracle: identical output, and identical
/// error whenever `out_len` fits the summed main/call/jump lengths (the one
/// check `decode` makes up front that a streaming decoder cannot).
fn check_against_oracle(streams: [&[u8]; 4], out_len: usize, seed: &mut u64) {
    let want = bcj2::decode(streams[0], streams[1], streams[2], streams[3], out_len);
    let fits = out_len <= streams[0].len() + streams[1].len() + streams[2].len();
    for (max_chunk, max_out) in [(1, 1), (3, 5), (17, 64), (4096, 4096)] {
        let got = stream_decode(streams, out_len as u64, seed, max_chunk, max_out);
        match (&want, &got) {
            (Ok(w), Ok(g)) => assert_eq!(w, g),
            (Err(w), Err(g)) if fits => assert_eq!(w, g),
            (Err(_), Err(g)) => assert!(matches!(g, Error::UnexpectedEnd | Error::Corrupt)),
            _ => panic!("oracle {want:?} vs streaming {got:?} (out_len {out_len})"),
        }
    }
}

fn branchy(n_branches: u32, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut v = Vec::new();
    for k in 0..n_branches {
        for _ in 0..(lcg(&mut s) % 6) {
            v.push(lcg(&mut s));
        }
        match lcg(&mut s) % 4 {
            0 => v.push(0xE8),
            1 => v.push(0xE9),
            2 => v.extend_from_slice(&[0x0F, 0x80 | (lcg(&mut s) & 0x0F)]),
            _ => {}
        }
        v.extend_from_slice(&k.wrapping_mul(0x9E37_79B9).to_le_bytes());
    }
    v
}

#[test]
fn streaming_matches_oneshot_on_valid_input() {
    let mut seed = 1u64;
    let mut inputs = vec![
        Vec::new(),
        vec![0xE8],
        vec![0x0F, 0x85],
        vec![0xE8, 1, 2, 3, 4],
        rand_bytes(5000, 7),
    ];
    for k in 0..8 {
        inputs.push(branchy(50 + 40 * k, k as u64));
    }
    for input in &inputs {
        let (m, c, j, r) = bcj2::encode(input);
        let streams = [&m[..], &c[..], &j[..], &r[..]];
        check_against_oracle(streams, input.len(), &mut seed);
        // Shorter and longer out_len too.
        for d in [1usize, 3, 4, 5] {
            if let Some(l) = input.len().checked_sub(d) {
                check_against_oracle(streams, l, &mut seed);
            }
            check_against_oracle(streams, input.len() + d, &mut seed);
        }
    }
}

#[test]
fn streaming_matches_oneshot_on_damaged_input() {
    let mut seed = 42u64;
    let input = branchy(120, 9);
    let (m, c, j, r) = bcj2::encode(&input);
    let orig = [m, c, j, r];
    for round in 0..600usize {
        let mut st = orig.clone();
        let which = round % 4;
        match lcg(&mut seed) % 3 {
            // Truncate one stream.
            0 => {
                let len = st[which].len();
                if len > 0 {
                    let cut = lcg(&mut seed) as usize % len;
                    st[which].truncate(cut);
                }
            }
            // Flip a byte.
            1 => {
                let len = st[which].len();
                if len > 0 {
                    let at = (lcg(&mut seed) as usize * 131 + round) % len;
                    st[which][at] ^= 1 + lcg(&mut seed) % 255;
                }
            }
            // Replace with garbage.
            _ => {
                let len = lcg(&mut seed) as usize;
                st[which] = rand_bytes(len, round as u64);
            }
        }
        let streams = [&st[0][..], &st[1][..], &st[2][..], &st[3][..]];
        check_against_oracle(streams, input.len(), &mut seed);
    }
}

#[test]
fn streaming_truncated_streams_are_errors() {
    let input = branchy(100, 3);
    let (m, c, j, r) = bcj2::encode(&input);
    assert!(!c.is_empty() && !j.is_empty());
    let mut seed = 5u64;
    for which in 0..4 {
        let mut st = [m.clone(), c.clone(), j.clone(), r.clone()];
        let half = st[which].len() / 2;
        st[which].truncate(half);
        let streams = [&st[0][..], &st[1][..], &st[2][..], &st[3][..]];
        let got = stream_decode(streams, input.len() as u64, &mut seed, 9, 33);
        assert_eq!(got, Err(Error::UnexpectedEnd), "stream {which}");
    }
}

#[test]
fn streaming_empty_output_still_needs_rc_header() {
    let mut dec = Bcj2Decoder::new(0);
    let mut out = [0u8; 4];
    let (_, st) = dec.decode(&[], &[], &[], &[0, 0], &mut out).unwrap();
    assert_eq!(st, Bcj2Status::NeedInput(Bcj2Stream::Rc));
    dec.mark_end(Bcj2Stream::Rc);
    assert_eq!(
        dec.decode(&[], &[], &[], &[], &mut out),
        Err(Error::UnexpectedEnd)
    );
    // Poisoned: keeps failing.
    assert_eq!(
        dec.decode(&[], &[], &[], &[0, 0, 0], &mut out),
        Err(Error::UnexpectedEnd)
    );

    let mut dec = Bcj2Decoder::new(0);
    let (p, st) = dec.decode(&[], &[], &[], &[0; 5], &mut out).unwrap();
    assert_eq!((p.rc, st), (5, Bcj2Status::StreamEnd));
}

#[test]
fn streaming_huge_out_len_is_bounded() {
    // An attacker-sized out_len needs no allocation; it just runs out of input.
    let mut dec = Bcj2Decoder::new(u64::MAX);
    assert_eq!(dec.out_len(), u64::MAX);
    let mut out = [0u8; 16];
    let (p, st) = dec.decode(b"abc", &[], &[], &[0; 5], &mut out).unwrap();
    assert_eq!(p.written, 3);
    assert_eq!(st, Bcj2Status::NeedInput(Bcj2Stream::Main));
    dec.mark_end(Bcj2Stream::Main);
    assert_eq!(
        dec.decode(&[], &[], &[], &[], &mut out),
        Err(Error::UnexpectedEnd)
    );
}

#[cfg(feature = "std")]
mod reader {
    use super::*;
    use compcol::bcj2::Bcj2Reader;
    use std::io::{self, Read};

    /// A reader that returns at most `max` bytes per call and sometimes
    /// fails with `Interrupted`, which must not lose data.
    struct Dribble<'a> {
        data: &'a [u8],
        max: usize,
        tick: usize,
    }

    impl Read for Dribble<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.tick += 1;
            if self.tick.is_multiple_of(7) {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let n = self.data.len().min(buf.len()).min(self.max);
            buf[..n].copy_from_slice(&self.data[..n]);
            self.data = &self.data[n..];
            Ok(n)
        }
    }

    fn dribble(data: &[u8], max: usize) -> Dribble<'_> {
        Dribble { data, max, tick: 0 }
    }

    #[test]
    fn reader_roundtrip() {
        let input = branchy(3000, 11);
        let (m, c, j, r) = bcj2::encode(&input);
        for max in [1usize, 3, 1000, 1 << 20] {
            let mut rd = Bcj2Reader::new(
                dribble(&m, max),
                dribble(&c, max + 1),
                dribble(&j, max + 2),
                dribble(&r, max),
                input.len() as u64,
            );
            let mut out = Vec::new();
            // read_to_end retries Interrupted.
            rd.read_to_end(&mut out).unwrap();
            assert_eq!(out, input);
            assert_eq!(rd.decoder().position(), input.len() as u64);
        }
    }

    #[test]
    fn reader_truncated_stream_is_error() {
        let input = branchy(500, 12);
        let (m, c, j, r) = bcj2::encode(&input);
        for which in 0..4 {
            let mut st = [m.clone(), c.clone(), j.clone(), r.clone()];
            let half = st[which].len() / 2;
            st[which].truncate(half);
            let mut rd = Bcj2Reader::new(
                &st[0][..],
                &st[1][..],
                &st[2][..],
                &st[3][..],
                input.len() as u64,
            );
            let mut out = Vec::new();
            let err = rd.read_to_end(&mut out).unwrap_err();
            let inner = err.get_ref().and_then(|e| e.downcast_ref::<Error>());
            assert_eq!(inner, Some(&Error::UnexpectedEnd), "stream {which}");
            assert!(out.len() < input.len());
        }
    }
}
