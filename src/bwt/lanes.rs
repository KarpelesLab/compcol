//! The inverse BWT walk as many chains at once.
//!
//! Shared by the standalone `bwt` codec and bzip2 (bzip2 includes this
//! file with `#[path]`, so either can be built alone).

extern crate alloc;
use alloc::vec::Vec;

/// The most rows [`lanes`] handles: a link keeps the row in its low 24
/// bits. (bzip2 blocks have at most 900 000.) [`lanes_wide`] takes the
/// larger blocks.
pub(crate) const LANE_ROWS: usize = 1 << 24;
/// Walks [`lanes`] keeps going at once.
const LANES: usize = 12;
/// Bytes a chain takes from the lane buffer at a time.
const CHUNK: usize = 4096;

/// A run of rows one walk of [`lanes`] went through.
#[derive(Debug)]
pub(crate) struct Segment {
    /// Where its bytes are in the lane buffer, in walk order.
    at: usize,
    len: usize,
    /// The segment whose first row follows its last.
    next: u32,
}

/// The working memory of [`lanes`], kept by the caller from block to
/// block.
#[derive(Debug, Default)]
pub(crate) struct LaneBufs {
    /// Where the chains write their bytes.
    bytes: Vec<u8>,
    segments: Vec<Segment>,
    /// The row each segment but the continuations started at, and the
    /// segment: the origin's first, then ascending rows.
    starts: Vec<(u32, u32)>,
}

/// The link format: how a link gives the row it leads to and the byte
/// to emit at the row it belongs to.
trait Form {
    fn row(link: u32) -> usize;
    fn byte(col: &[u8], row: usize, link: u32) -> u8;
}

/// `l[i]` in the top byte of the link: a step is one random access.
struct Tagged;
impl Form for Tagged {
    #[inline(always)]
    fn row(link: u32) -> usize {
        (link & 0x00FF_FFFF) as usize
    }
    #[inline(always)]
    fn byte(_: &[u8], _: usize, link: u32) -> u8 {
        (link >> 24) as u8
    }
}

/// The byte is read from the column: a second access per step, but off
/// the chain of dependent loads, and rows of up to 32 bits.
struct Wide;
impl Form for Wide {
    #[inline(always)]
    fn row(link: u32) -> usize {
        link as usize
    }
    #[inline(always)]
    fn byte(col: &[u8], row: usize, _: u32) -> u8 {
        col[row]
    }
}

/// The value [`lanes`] marks a visited row's link with, for a block of
/// `n` rows of which `zeros` have a zero byte: never a link. A link
/// carrying byte 0 leads to one of the first `zeros` rows, so row
/// `zeros` with byte 0 is not one, unless every row has byte 0; then
/// no link carries byte 1.
pub(crate) fn tagged_mark(zeros: usize, n: usize) -> u32 {
    debug_assert!(zeros <= n && n <= LANE_ROWS);
    if zeros < n { zeros as u32 } else { 1 << 24 }
}

/// One chain of [`lanes`].
struct Lane {
    /// The row it stands on, and that row's link.
    row: usize,
    link: u32,
    /// Its segment, where its next byte goes, and the end of the chunk
    /// of the lane buffer it writes in.
    seg: u32,
    wpos: usize,
    wend: usize,
    live: bool,
}

impl Lane {
    /// Start a segment at unvisited row `row`.
    fn start(&mut self, row: usize, links: &mut [u32], mark: u32, bufs: &mut LaneBufs) {
        let id = bufs.segments.len() as u32;
        bufs.segments.push(Segment {
            at: self.wpos,
            len: 0,
            next: 0,
        });
        bufs.starts.push((row as u32, id));
        self.row = row;
        self.link = links[row];
        links[row] = mark;
        self.seg = id;
        self.live = true;
    }

    /// The chunk is full: carry on in a fresh one, `*fresh`, as a new
    /// segment following the current one.
    #[cold]
    fn refill(&mut self, fresh: &mut usize, segments: &mut Vec<Segment>) {
        let id = segments.len() as u32;
        let sg = &mut segments[self.seg as usize];
        sg.len = self.wpos - sg.at;
        sg.next = id;
        self.wpos = *fresh;
        self.wend = *fresh + CHUNK;
        *fresh += CHUNK;
        segments.push(Segment {
            at: self.wpos,
            len: 0,
            next: 0,
        });
        self.seg = id;
    }
}

/// The first unvisited row from `*scan` on, if any, moving `*scan` to it.
fn unvisited(links: &[u32], mark: u32, scan: &mut usize) -> Option<usize> {
    while *scan < links.len() && links[*scan] == mark {
        *scan += 1;
    }
    (*scan < links.len()).then_some(*scan)
}

/// The inverse walk as [`LANES`] independent chains, for that much
/// memory parallelism: each step of a chain waits on its previous load,
/// a cache miss on a large block.
///
/// `links[i]` is `LF(i)` with `l[i]` in the top byte, and `mark` is
/// [`tagged_mark`]. Only the walk from the origin row has a known place
/// in the output, so each chain starts at a row no chain has visited
/// yet (the origin first), marks the rows it goes through as visited,
/// and records its bytes; it stops on reaching a visited row, which can
/// only be where another chain started (that row's LF predecessor is
/// the stopping chain's own row, and LF is a permutation), and starts
/// afresh. Once every row has been visited, following the segments from
/// the origin's, each to the one starting where it stopped, gives the
/// walk from the origin, one cycle of the permutation, and the output
/// is laid out from it.
///
/// The chains write their bytes [`CHUNK`] bytes at a time (a chain
/// whose chunk fills up goes on in a new one, as a new segment
/// following the old), so the lane buffer needs only `LANES * CHUNK`
/// more than the block.
///
/// For a genuine BWT that cycle has all `n` rows, and the output is the
/// walk backwards from the last byte. A corrupt column may map to
/// several cycles; the output is then garbage (and the block CRC
/// rejects it), but it is the same garbage the two-way walk of earlier
/// versions gave, from the origin forwards for the first half and
/// backwards for the rest.
pub(crate) fn lanes(
    links: &mut [u32],
    mark: u32,
    origin: usize,
    bufs: &mut LaneBufs,
    out: &mut [u8],
) {
    debug_assert!(links.len() <= LANE_ROWS);
    walk::<Tagged>(links, &[], mark, origin, bufs, out);
}

/// [`lanes`] for blocks of up to `2^32 - 1` rows: `links[i]` is `LF(i)`
/// alone, and the bytes are read from `col`, the last column.
#[allow(dead_code)] // bzip2 blocks always fit `lanes`
pub(crate) fn lanes_wide(
    links: &mut [u32],
    col: &[u8],
    origin: usize,
    bufs: &mut LaneBufs,
    out: &mut [u8],
) {
    debug_assert!(col.len() == links.len() && links.len() <= u32::MAX as usize);
    // Rows are below `n`, so no link is `u32::MAX`.
    walk::<Wide>(links, col, u32::MAX, origin, bufs, out);
}

fn walk<F: Form>(
    links: &mut [u32],
    col: &[u8],
    mark: u32,
    origin: usize,
    bufs: &mut LaneBufs,
    out: &mut [u8],
) {
    let n = links.len();
    debug_assert!(origin < n && out.len() == n);
    // Every chunk but the `LANES` the chains are writing in is full, so
    // the chunks hold at most `n + LANES * CHUNK` bytes.
    let need = n + LANES * CHUNK;
    if bufs.bytes.len() < need {
        bufs.bytes.resize(need, 0);
    }
    bufs.segments.clear();
    bufs.starts.clear();
    let mut lane: [Lane; LANES] = core::array::from_fn(|k| Lane {
        row: 0,
        link: 0,
        seg: 0,
        wpos: k * CHUNK,
        wend: (k + 1) * CHUNK,
        live: false,
    });
    let mut fresh = LANES * CHUNK;
    // Rows below `scan` have all been visited.
    let mut scan = 0usize;
    lane[0].start(origin, links, mark, bufs);
    let mut running = 1;
    for ln in &mut lane[1..] {
        let Some(row) = unvisited(links, mark, &mut scan) else {
            break;
        };
        ln.start(row, links, mark, bufs);
        running += 1;
    }
    while running > 0 {
        for ln in &mut lane {
            if !ln.live {
                continue;
            }
            if ln.wpos == ln.wend {
                ln.refill(&mut fresh, &mut bufs.segments);
            }
            let x = ln.link;
            bufs.bytes[ln.wpos] = F::byte(col, ln.row, x);
            ln.wpos += 1;
            let next = F::row(x);
            let y = links[next];
            if y != mark {
                links[next] = mark;
                ln.row = next;
                ln.link = y;
                continue;
            }
            // `next` started a segment: the origin's, or one of the
            // others, which started at ascending rows.
            let to = if next == origin {
                0
            } else {
                let rest = &bufs.starts[1..];
                match rest.binary_search_by_key(&(next as u32), |&(r, _)| r) {
                    Ok(k) => rest[k].1,
                    // Unreachable: every visited row a chain reaches
                    // is a start.
                    Err(_) => 0,
                }
            };
            let sg = &mut bufs.segments[ln.seg as usize];
            sg.len = ln.wpos - sg.at;
            sg.next = to;
            match unvisited(links, mark, &mut scan) {
                Some(row) => ln.start(row, links, mark, bufs),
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
        let sg = &bufs.segments[id];
        let src = &bufs.bytes[sg.at..][..sg.len];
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
