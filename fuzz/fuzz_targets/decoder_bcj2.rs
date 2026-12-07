#![no_main]
use compcol::bcj2::{self, Bcj2Decoder, Bcj2Status, Bcj2Stream};
use libfuzzer_sys::fuzz_target;

// Differential target for the streaming BCJ2 decoder (#182).
//
// The input is split into an output length, the four BCJ2 streams and a
// chunking seed. The streams go through `Bcj2Decoder` in seed-chosen
// pieces with a seed-sized output buffer, and through the one-shot
// `bcj2::decode`. Neither may panic; both must agree on the output, and on
// the error whenever `out_len` fits the summed main/call/jump lengths (the
// one check `decode` makes up front that a streaming decoder cannot).
//
// Layout: [out_len:u16][main_len:u16][call_len:u16][jump_len:u16][seed:u8]
// then main, call, jump, and the rest is rc (all lengths clamped).

fn take<'a>(data: &mut &'a [u8], n: usize) -> &'a [u8] {
    let n = n.min(data.len());
    let (a, b) = data.split_at(n);
    *data = b;
    a
}

fn u16_at(data: &mut &[u8]) -> usize {
    let b = take(data, 2);
    match b {
        [x, y] => u16::from_le_bytes([*x, *y]) as usize,
        [x] => *x as usize,
        _ => 0,
    }
}

fn stream_decode(streams: [&[u8]; 4], out_len: usize, seed: u8) -> Result<Vec<u8>, compcol::Error> {
    let mut rng = seed as u32 | 1;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    let mut dec = Bcj2Decoder::new(out_len as u64);
    let mut have = [0usize; 4];
    let mut used = [0usize; 4];
    let mut out = Vec::new();
    let mut buf = [0u8; 97];
    for _ in 0..1_000_000 {
        let n = 1 + (next() as usize % buf.len());
        let s = |i: usize| &streams[i][used[i]..have[i]];
        let (p, status) = dec.decode(s(0), s(1), s(2), s(3), &mut buf[..n])?;
        for (u, c) in used.iter_mut().zip([p.main, p.call, p.jump, p.rc]) {
            *u += c;
        }
        out.extend_from_slice(&buf[..p.written]);
        match status {
            Bcj2Status::StreamEnd => return Ok(out),
            Bcj2Status::OutputFull => assert_eq!(p.written, n),
            Bcj2Status::NeedInput(which) => {
                let i = match which {
                    Bcj2Stream::Main => 0,
                    Bcj2Stream::Call => 1,
                    Bcj2Stream::Jump => 2,
                    Bcj2Stream::Rc => 3,
                };
                assert_eq!(used[i], have[i]);
                if have[i] == streams[i].len() {
                    dec.mark_end(which);
                } else {
                    have[i] = (have[i] + next() as usize % 9).min(streams[i].len());
                }
            }
        }
    }
    panic!("streaming decoder made no progress");
}

fuzz_target!(|data: &[u8]| {
    let mut d = data;
    let out_len = u16_at(&mut d);
    let main_len = u16_at(&mut d);
    let call_len = u16_at(&mut d);
    let jump_len = u16_at(&mut d);
    let seed = take(&mut d, 1).first().copied().unwrap_or(0);
    let main = take(&mut d, main_len);
    let call = take(&mut d, call_len);
    let jump = take(&mut d, jump_len);
    let rc = d;

    let want = bcj2::decode(main, call, jump, rc, out_len);
    let got = stream_decode([main, call, jump, rc], out_len, seed);
    let fits = out_len <= main.len() + call.len() + jump.len();
    match (&want, &got) {
        (Ok(w), Ok(g)) => assert_eq!(w, g),
        (Err(w), Err(g)) if fits => assert_eq!(w, g),
        (Err(_), Err(_)) => {}
        _ => panic!("oneshot {want:?} vs streaming {got:?}"),
    }
});
