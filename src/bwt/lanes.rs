//! The inverse BWT walk as many chains at once.
//!
//! Shared by the standalone `bwt` codec and bzip2 (bzip2 includes this
//! file with `#[path]`, so either can be built alone).

extern crate alloc;
use alloc::vec::Vec;

/// Blocks of up to this many rows keep the byte in the top 8 bits of
/// their links (rows in the low 24): a step of the walk is then one
/// random access. Longer ones read it from the column.
const TAGGED_ROWS: usize = 1 << 24;
/// Walks [`lanes`] keeps going at once.
const LANES: usize = 12;
/// Bytes a chain takes from the lane buffer at a time.
const CHUNK: usize = 4096;
/// The most rows [`lanes`] walks as several chains: lane buffer offsets
/// must fit a `u32`.
const LANE_ROWS: usize = u32::MAX as usize - LANES * CHUNK;

/// A run of rows one walk of [`lanes`] went through.
#[derive(Debug)]
struct Segment {
    /// Where its bytes are in the lane buffer, in walk order.
    at: u32,
    len: u32,
    /// The segment whose first row follows its last.
    next: u32,
}

/// The working memory of [`lanes`], kept by the caller from block to
/// block: fresh multi-megabyte buffers would be zero-filled (and
/// page-faulted in) again for every block.
#[derive(Debug, Default)]
pub(crate) struct LaneBufs {
    links: Vec<u32>,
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
    /// The bits of the byte in a link.
    const TAG: u32;
    fn row(link: u32) -> usize;
    fn byte(col: &[u8], row: usize, link: u32) -> u8;
}

/// `l[i]` in the top byte of the link.
struct Tagged;
impl Form for Tagged {
    const TAG: u32 = !0;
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
    const TAG: u32 = 0;
    #[inline(always)]
    fn row(link: u32) -> usize {
        link as usize
    }
    #[inline(always)]
    fn byte(col: &[u8], row: usize, _: u32) -> u8 {
        col[row]
    }
}

/// `links[i]` = `LF(i)`, tagged with `l[i]` as `F` has it. `start[c]` is
/// the first row of byte `c` in the first column.
fn build<F: Form>(l: &[u8], start: &[u32; 256], links: &mut [u32]) {
    let mut cursor = *start;
    // The cursor of the current byte stays in a register through a run
    // of it (BWT output is full of runs), rather than making each step
    // wait for the previous one's store to `cursor`.
    let mut cur_b = l[0];
    let mut cur = cursor[cur_b as usize];
    for (t, &b) in links.iter_mut().zip(l) {
        if b != cur_b {
            cursor[cur_b as usize] = cur;
            cur_b = b;
            cur = cursor[b as usize];
        }
        *t = cur | (u32::from(b) << 24) & F::TAG;
        cur += 1;
    }
}

/// The value marking a visited row's link: never a link. For tagged
/// links, a link carrying byte 0 leads to one of the `zeros` rows that
/// have it, so row `zeros` with byte 0 is not one, unless every row has
/// byte 0; then no link carries byte 1. Wide links are rows, below
/// `n <= u32::MAX`.
fn mark<F: Form>(zeros: usize, n: usize) -> u32 {
    if F::TAG == 0 {
        u32::MAX
    } else if zeros < n {
        zeros as u32
    } else {
        1 << 24
    }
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
    fn start(&mut self, row: usize, links: &mut [u32], mark: u32, bufs: &mut Book) {
        let id = bufs.segments.len() as u32;
        bufs.segments.push(Segment {
            at: self.wpos as u32,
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
        sg.len = self.wpos as u32 - sg.at;
        sg.next = id;
        self.wpos = *fresh;
        self.wend = *fresh + CHUNK;
        *fresh += CHUNK;
        segments.push(Segment {
            at: self.wpos as u32,
            len: 0,
            next: 0,
        });
        self.seg = id;
    }
}

/// The segment bookkeeping of [`LaneBufs`], borrowed apart from its
/// links.
struct Book<'a> {
    segments: &'a mut Vec<Segment>,
    starts: &'a mut Vec<(u32, u32)>,
}

/// The first unvisited row from `*scan` on, if any, moving `*scan` to it.
fn unvisited(links: &[u32], mark: u32, scan: &mut usize) -> Option<usize> {
    while *scan < links.len() && links[*scan] == mark {
        *scan += 1;
    }
    (*scan < links.len()).then_some(*scan)
}

/// The inverse BWT of the last column `l` (`start[c]` being the first
/// row of byte `c` in the first column) from row `origin`, into `out`
/// (as long as `l`), walked as [`LANES`] independent chains for that
/// much memory parallelism: each step of a chain waits on its previous
/// load, a cache miss on a large block.
///
/// Only the walk from the origin row has a known place in the output,
/// so each chain starts at a row no chain has visited yet (the origin
/// first), marks the rows it goes through as visited, and records its
/// bytes; it stops on reaching a visited row, which can only be where
/// another chain started (that row's LF predecessor is the stopping
/// chain's own row, and LF is a permutation), and starts afresh. Once
/// every row has been visited, following the segments from the
/// origin's, each to the one starting where it stopped, gives the walk
/// from the origin, one cycle of the permutation, and the output is
/// laid out from it.
///
/// The chains write their bytes [`CHUNK`] bytes at a time (a chain
/// whose chunk fills up goes on in a new one, as a new segment
/// following the old), so the lane buffer needs only `LANES * CHUNK`
/// more than the block.
///
/// For a genuine BWT that cycle has all `n` rows (and the chains start
/// some `LANES * ln n` segments), and the output is the walk backwards
/// from the last byte. A corrupt column may map to many cycles; the
/// output is then garbage (which a block CRC rejects), the same the
/// two-way walk of earlier versions gave, from the origin forwards for
/// the first half and backwards for the rest. A column of more than
/// `n / 64 + 4096` cycles makes the chains give up, and a single walk
/// takes over, so that the bookkeeping stays a fraction of the block.
pub(crate) fn lanes(
    l: &[u8],
    start: &[u32; 256],
    origin: usize,
    bufs: &mut LaneBufs,
    out: &mut [u8],
) {
    if l.len() <= TAGGED_ROWS {
        inverse::<Tagged>(l, start, origin, bufs, out);
    } else {
        inverse::<Wide>(l, start, origin, bufs, out);
    }
}

fn inverse<F: Form>(
    l: &[u8],
    start: &[u32; 256],
    origin: usize,
    bufs: &mut LaneBufs,
    out: &mut [u8],
) {
    let n = l.len();
    debug_assert!(n >= 1 && origin < n && out.len() == n && n <= u32::MAX as usize);
    if bufs.links.len() < n {
        bufs.links.resize(n, 0);
    }
    let links = &mut bufs.links[..n];
    build::<F>(l, start, links);
    let zeros = start[1].wrapping_sub(start[0]) as usize;
    let mark = mark::<F>(zeros, n);
    let mut book = Book {
        segments: &mut bufs.segments,
        starts: &mut bufs.starts,
    };
    if n <= LANE_ROWS && walk::<F>(links, l, mark, origin, &mut bufs.bytes, &mut book, out) {
        return;
    }
    // One chain from the origin, round its cycle.
    build::<F>(l, start, links);
    let mut row = origin;
    let mut len = 0;
    loop {
        let x = links[row];
        len += 1;
        out[n - len] = F::byte(l, row, x);
        row = F::row(x);
        if row == origin || len == n {
            break;
        }
    }
    spread(out, len);
}

/// `out[n - len..]` holds the cycle through the origin, backwards: if
/// it is shorter than the block, lay the block out from it as the
/// two-way walk would.
fn spread(out: &mut [u8], len: usize) {
    let n = out.len();
    if len < n {
        // `cycle[j]` is the byte of the row `j` LF steps from the origin.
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

/// The many-chain walk of [`lanes`]; `false` if it gave up.
fn walk<F: Form>(
    links: &mut [u32],
    col: &[u8],
    mark: u32,
    origin: usize,
    bytes: &mut Vec<u8>,
    book: &mut Book,
    out: &mut [u8],
) -> bool {
    let n = links.len();
    // Every chunk but the `LANES` the chains are writing in is full, so
    // the chunks hold at most `n + LANES * CHUNK` bytes.
    let need = n + LANES * CHUNK;
    if bytes.len() < need {
        bytes.resize(need, 0);
    }
    let most_starts = n / 64 + 4096;
    book.segments.clear();
    book.starts.clear();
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
    lane[0].start(origin, links, mark, book);
    let mut running = 1;
    for ln in &mut lane[1..] {
        let Some(row) = unvisited(links, mark, &mut scan) else {
            break;
        };
        ln.start(row, links, mark, book);
        running += 1;
    }
    while running > 0 {
        for ln in &mut lane {
            if !ln.live {
                continue;
            }
            if ln.wpos == ln.wend {
                ln.refill(&mut fresh, book.segments);
            }
            let x = ln.link;
            bytes[ln.wpos] = F::byte(col, ln.row, x);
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
                let rest = &book.starts[1..];
                match rest.binary_search_by_key(&(next as u32), |&(r, _)| r) {
                    Ok(k) => rest[k].1,
                    // Unreachable: every visited row a chain reaches
                    // is a start.
                    Err(_) => return false,
                }
            };
            let sg = &mut book.segments[ln.seg as usize];
            sg.len = ln.wpos as u32 - sg.at;
            sg.next = to;
            if book.starts.len() >= most_starts {
                return false;
            }
            match unvisited(links, mark, &mut scan) {
                Some(row) => ln.start(row, links, mark, book),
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
        let sg = &book.segments[id];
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
    spread(out, len);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn starts_of(l: &[u8]) -> [u32; 256] {
        let mut count = [0u32; 256];
        for &b in l {
            count[b as usize] += 1;
        }
        let mut start = [0u32; 256];
        let mut acc = 0;
        for (s, &c) in start.iter_mut().zip(&count) {
            *s = acc;
            acc += c;
        }
        start
    }

    /// The tagged and wide walks, the many-chain walk and the single
    /// one, all give the same, on genuine-looking and arbitrary (corrupt)
    /// columns, including columns of many cycles, with the buffers
    /// reused from call to call.
    #[test]
    fn forms_and_fallback_agree() {
        let mut x = 0x2545_F491u32;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut cols: Vec<Vec<u8>> = Vec::new();
        for (len, alpha) in [
            (1usize, 256u32),
            (2, 2),
            (4096, 256),
            (5000, 2),
            (5000, 1),
            (70_001, 40),
        ] {
            cols.push((0..len).map(|_| (rnd() % alpha) as u8).collect());
        }
        // Sorted: LF is the identity, a cycle per row.
        let mut sorted: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        sorted.sort_unstable();
        cols.push(sorted);
        let mut bufs = LaneBufs::default();
        for l in &cols {
            let n = l.len();
            let start = starts_of(l);
            let origin = rnd() as usize % n;
            let mut want = vec![0u8; n];
            // The single walk, as the fallback runs it.
            {
                let mut links = vec![0u32; n];
                build::<Wide>(l, &start, &mut links);
                let mut row = origin;
                let mut len = 0;
                loop {
                    len += 1;
                    want[n - len] = l[row];
                    row = links[row] as usize;
                    if row == origin || len == n {
                        break;
                    }
                }
                spread(&mut want, len);
            }
            let mut got = vec![1u8; n];
            inverse::<Tagged>(l, &start, origin, &mut bufs, &mut got);
            assert!(got == want, "tagged, len {n}");
            let mut got = vec![2u8; n];
            inverse::<Wide>(l, &start, origin, &mut bufs, &mut got);
            assert!(got == want, "wide, len {n}");
        }
    }
}
