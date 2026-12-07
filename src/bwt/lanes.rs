//! The inverse BWT walk as many chains at once.
//!
//! Shared by the standalone `bwt` codec and bzip2 (bzip2 includes this
//! file with `#[path]`, so either can be built alone).

extern crate alloc;
use alloc::vec::Vec;

/// The most rows [`lanes`] handles: a link keeps the row in its low 20
/// bits, which leaves bit 23 for the visited mark. (bzip2 blocks have at
/// most 900 000.)
pub(crate) const LANE_ROWS: usize = 1 << 20;
/// Walks [`lanes`] keeps going at once.
const LANES: usize = 12;
const ROW: u32 = 0x000F_FFFF;
const VISITED: u32 = 1 << 23;

/// A run of rows one walk of [`lanes`] went through.
pub(crate) struct Segment {
    /// Where its bytes are in the lane buffer, in walk order.
    at: u32,
    len: u32,
    /// The segment whose first row follows its last.
    next: u32,
}

/// One chain of [`lanes`].
struct Lane {
    /// The link of the row it stands on.
    link: u32,
    /// Its segment, and where its next byte goes.
    seg: u32,
    wpos: usize,
    live: bool,
}

impl Lane {
    /// Start a segment at unvisited row `row`.
    fn start(&mut self, row: usize, links: &mut [u32], segments: &mut Vec<Segment>) {
        let id = segments.len() as u32;
        segments.push(Segment {
            at: self.wpos as u32,
            len: 0,
            next: 0,
        });
        self.link = links[row];
        // A start carries its segment instead of its link, which is
        // never read again.
        links[row] = VISITED | id;
        self.seg = id;
        self.live = true;
    }
}

/// The first unvisited row from `*scan` on, if any, moving `*scan` to it.
fn unvisited(links: &[u32], scan: &mut usize) -> Option<usize> {
    while *scan < links.len() && links[*scan] & VISITED != 0 {
        *scan += 1;
    }
    (*scan < links.len()).then_some(*scan)
}

/// The inverse walk as [`LANES`] independent chains, for that much
/// memory parallelism: each step of a chain waits on its previous load,
/// a cache miss on a large block.
///
/// `links[i]` is `LF(i)` with `l[i]` in the top byte. Only the walk
/// from the origin row has a known place in the output, so each chain
/// starts at a row no chain has visited yet (the origin first), marks
/// the rows it goes through as visited, and records its bytes; it stops
/// on reaching a visited row, which can only be where another chain
/// started (that row's LF predecessor is the stopping chain's own row,
/// and LF is a permutation), and starts afresh. Once every row has been
/// visited, following the segments from the origin's, each to the one
/// starting where it stopped, gives the walk from the origin, one cycle
/// of the permutation, and the output is laid out from it.
///
/// For a genuine BWT that cycle has all `n` rows, and the output is the
/// walk backwards from the last byte. A corrupt column may map to
/// several cycles; the output is then garbage (and the block CRC
/// rejects it), but it is the same garbage the two-way walk of earlier
/// versions gave, from the origin forwards for the first half and
/// backwards for the rest.
pub(crate) fn lanes(
    links: &mut [u32],
    origin: usize,
    bytes: &mut Vec<u8>,
    segments: &mut Vec<Segment>,
    out: &mut [u8],
) {
    let n = links.len();
    debug_assert!(n <= LANE_ROWS && origin < n);
    // Lane `k` writes its bytes in `bytes[k * n..]`.
    if bytes.len() < LANES * n {
        bytes.resize(LANES * n, 0);
    }
    segments.clear();
    let mut lane: [Lane; LANES] = core::array::from_fn(|k| Lane {
        link: 0,
        seg: 0,
        wpos: k * n,
        live: false,
    });
    // Rows below `scan` have all been visited.
    let mut scan = 0usize;
    lane[0].start(origin, links, segments);
    let mut running = 1;
    for ln in &mut lane[1..] {
        let Some(row) = unvisited(links, &mut scan) else {
            break;
        };
        ln.start(row, links, segments);
        running += 1;
    }
    while running > 0 {
        for ln in &mut lane {
            if !ln.live {
                continue;
            }
            let x = ln.link;
            bytes[ln.wpos] = (x >> 24) as u8;
            ln.wpos += 1;
            let next = (x & ROW) as usize;
            let y = links[next];
            if y & VISITED == 0 {
                links[next] = y | VISITED;
                ln.link = y;
                continue;
            }
            // `next` started segment `y & !VISITED`.
            let sg = &mut segments[ln.seg as usize];
            sg.len = ln.wpos as u32 - sg.at;
            sg.next = y & !VISITED;
            match unvisited(links, &mut scan) {
                Some(row) => ln.start(row, links, segments),
                None => {
                    ln.live = false;
                    running -= 1;
                }
            }
        }
    }
    // The cycle through the origin, laid out backwards from the end.
    let mut len = 0usize;
    let mut id = 0usize;
    loop {
        let sg = &segments[id];
        let src = &bytes[sg.at as usize..][..sg.len as usize];
        let dst = &mut out[n - len - src.len()..n - len];
        for (d, &b) in dst.iter_mut().rev().zip(src) {
            *d = b;
        }
        len += src.len();
        id = sg.next as usize;
        if id == 0 {
            break;
        }
    }
    if len < n {
        // Corrupt: a cycle of `len` rows. `cycle[j]` is the byte of
        // the row `j` LF steps from the origin.
        let cycle: Vec<u8> = out[n - len..].iter().rev().copied().collect();
        let half = n / 2;
        for (k, o) in out[half..].iter_mut().rev().enumerate() {
            *o = cycle[k % len];
        }
        for (k, o) in out[..half].iter_mut().enumerate() {
            *o = cycle[len - 1 - k % len];
        }
    }
}
