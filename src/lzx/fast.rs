//! Bulk symbol loop for verbatim and aligned-offset blocks, shared by the
//! MS-CAB ([`crate::lzx`]) and Amiga ([`crate::amiga_lzx`]) decoders.
//!
//! The decoders' state machines take one sub-step at a time so that any
//! symbol can stop for want of input, output room or a frame boundary.
//! While none of those can happen within the next whole match, this loop
//! decodes literal and match tokens back to back instead: the bit buffer
//! lives in registers and is refilled up to four words at a time straight
//! from the input, and output goes to the linear frame (or stage) buffer,
//! whose slack past the end lets matches be copied 16 bytes at a time.
//! The window, which holds the history as of the start of the run, is
//! brought up to date once at the end.
//!
//! It decodes exactly what the state machine would. Each token is
//! decoded in full before anything is committed; at anything unusual — a
//! code no tree resolves, an empty length or aligned tree, a zero or
//! out-of-range distance — the loop puts the token back and returns, and
//! the state machine decodes it (and reports the error) itself.

use alloc::vec;
use alloc::vec::Vec;

use super::bitreader::BitReader;
use super::huffman::LzxHuffman;
use super::tables::{
    ALIGNED_NUM_ELEMENTS, EXTRA_BITS, MAIN_TREE_MAX, MAX_MATCH, MIN_MATCH, NUM_CHARS,
    NUM_PRIMARY_LENGTHS, NUM_SECONDARY_LENGTHS, POSITION_BASE,
};

/// Scratch bytes kept past the end of an [`OutBuf`]'s capacity: a match
/// copy may store up to 15 bytes past its end.
const SLACK: usize = 32;

/// A byte buffer of fixed capacity, with scratch room past its end that
/// [`decode_run`] may scribble on. Used like a `Vec<u8>` that is filled,
/// drained and cleared, never growing past `capacity` in practice (it
/// grows if asked to).
pub(crate) struct OutBuf {
    buf: Vec<u8>,
    len: usize,
}

impl OutBuf {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            buf: vec![0u8; capacity + SLACK],
            len: 0,
        }
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub(crate) fn push(&mut self, b: u8) {
        if self.len + SLACK >= self.buf.len() {
            self.buf.resize(self.len + 1 + SLACK, 0);
        }
        self.buf[self.len] = b;
        self.len += 1;
    }

    #[inline]
    pub(crate) fn extend_from_slice(&mut self, data: &[u8]) {
        let end = self.len + data.len();
        if end + SLACK > self.buf.len() {
            self.buf.resize(end + SLACK, 0);
        }
        self.buf[self.len..end].copy_from_slice(data);
        self.len = end;
    }
}

impl core::ops::Deref for OutBuf {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl core::ops::DerefMut for OutBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.buf[..self.len]
    }
}

/// Trees of the current block. `aligned` is `Some` in aligned-offset
/// blocks only.
pub(crate) struct Trees<'a> {
    pub main: &'a LzxHuffman<MAIN_TREE_MAX>,
    pub length: Option<&'a LzxHuffman<NUM_SECONDARY_LENGTHS>>,
    pub aligned: Option<&'a LzxHuffman<ALIGNED_NUM_ELEMENTS>>,
}

/// Decode whole tokens onto the end of `out` until fewer than a longest
/// match's worth of `room` bytes remain, the input runs low, or a token
/// needs the state machine, then append what was decoded to the window
/// too. `room` must keep every token clear of the block end, the frame or
/// stage end and the declared total, so that the state machine would carry
/// straight on after each of them. `window[*window_pos]` is where the next
/// byte goes in the window, which holds everything before it (bytes
/// already in `out` included). `history` is how far back a match may reach
/// on top of the window bound (`u64::MAX` for no further limit). `r` holds
/// R0, R1, R2. Returns the number of bytes produced.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_run(
    reader: &mut BitReader,
    input: &[u8],
    consumed: &mut usize,
    window: &mut [u8],
    window_pos: &mut usize,
    out: &mut OutBuf,
    room: usize,
    history: u64,
    trees: &Trees<'_>,
    r: &mut [u32; 3],
) -> usize {
    let Some((mut acc, mut nbits)) = reader.raw_state() else {
        return 0;
    };
    let win_size = window.len();
    let wpos0 = *window_pos;
    let f0 = out.len;
    if wpos0 >= win_size || room <= MAX_MATCH as usize || input.len() < *consumed + 16 {
        return 0;
    }
    let end = f0 + room;
    if end + SLACK > out.buf.len() {
        out.buf.resize(end + SLACK, 0);
    }
    let buf = &mut out.buf[..end + SLACK];
    let win: &[u8] = window;
    // A token reads at most 16 + 16 bits for its main and length codes
    // and at most 17 verbatim offset bits, or 14 + 7 aligned ones. It
    // starts with at least 32 bits buffered and tops up before its offset
    // if need be; a refill leaves at least 49 bits buffered and reads (at
    // most) 8 input bytes.
    let mut ip = *consumed;
    // Tokens start while at least 16 input bytes remain.
    let ip_max = input.len() - 16;
    let mut f = f0;
    let f_end = end - MAX_MATCH as usize;
    // How far back from `f` the window starts to hold the source: bytes
    // `f0 - back..` of the frame are at `wpos0 - back..` of the window.
    let hist_base = history.saturating_sub(f0 as u64);
    let (mut r0, mut r1, mut r2) = (r[0], r[1], r[2]);

    macro_rules! refill {
        () => {
            if nbits <= 48 {
                let mut b = [0u8; 8];
                b.copy_from_slice(&input[ip..ip + 8]);
                // Four little-endian 16-bit words, the first on top.
                let y = u64::from_be_bytes(b);
                let v = ((y & 0x00FF_00FF_00FF_00FF) << 8) | ((y >> 8) & 0x00FF_00FF_00FF_00FF);
                // As many whole words as fit below the buffered bits.
                let add = (64 - nbits) & !15;
                let keep = !(u64::MAX >> 1 >> (add - 1));
                acc |= (v & keep) >> nbits;
                nbits += add;
                ip += (add / 8) as usize;
            }
        };
    }
    macro_rules! take {
        ($n:expr) => {{
            let n: u32 = $n;
            debug_assert!(n <= 32 && n <= nbits);
            let v = ((acc >> 32) >> (32 - n)) as u32;
            acc <<= n;
            nbits -= n;
            v
        }};
    }

    'tokens: while f < f_end && ip <= ip_max {
        if nbits < 32 {
            refill!();
        }
        // Where to go back to if this token turns out to need the state
        // machine (a refill only moves whole words into the buffer).
        let mut saved = (acc, nbits, ip);
        let Some((mut sym, mut len)) = trees.main.decode_top(acc) else {
            break;
        };
        // Runs of literals: while one leaves a whole token's worth (32 bits)
        // buffered, the next code can be decoded straight away.
        while (sym as usize) < NUM_CHARS {
            take!(len);
            buf[f] = sym as u8;
            f += 1;
            if nbits < 32 || f >= f_end {
                continue 'tokens;
            }
            saved = (acc, nbits, ip);
            let Some(next) = trees.main.decode_top(acc) else {
                break 'tokens;
            };
            (sym, len) = next;
        }
        take!(len);
        let m = sym - NUM_CHARS as u16;
        let pos_slot = (m >> 3) as usize;
        let mut length = MIN_MATCH + (m & NUM_PRIMARY_LENGTHS);
        if m & NUM_PRIMARY_LENGTHS == NUM_PRIMARY_LENGTHS {
            let Some((lsym, llen)) = trees.length.and_then(|t| t.decode_top(acc)) else {
                (acc, nbits, ip) = saved;
                break;
            };
            take!(llen);
            length += lsym;
        }
        // The new R0, R1, R2 once the offset is known; committed only with
        // the match.
        let (n0, n1, n2) = match pos_slot {
            0 => (r0, r1, r2),
            1 => (r1, r0, r2),
            2 => (r2, r1, r0),
            _ => {
                let base = POSITION_BASE.get(pos_slot).copied().unwrap_or(0);
                let extra = EXTRA_BITS.get(pos_slot).copied().unwrap_or(17) as u32;
                let offset = match trees.aligned {
                    Some(at) if extra >= 3 => {
                        if nbits < 21 {
                            refill!();
                        }
                        let high = take!(extra - 3);
                        let Some((asym, alen)) = at.decode_top(acc) else {
                            (acc, nbits, ip) = saved;
                            break;
                        };
                        take!(alen);
                        base.wrapping_sub(2)
                            .wrapping_add(high << 3)
                            .wrapping_add(asym as u32)
                    }
                    _ => {
                        if nbits < 17 {
                            refill!();
                        }
                        base.wrapping_sub(2).wrapping_add(take!(extra))
                    }
                };
                (offset, r0, r1)
            }
        };
        let dist = n0 as usize;
        // 1 <= dist <= min(window, history so far).
        let reach = (win_size as u64).min(hist_base.saturating_add(f as u64));
        if (n0 as u64).wrapping_sub(1) >= reach {
            (acc, nbits, ip) = saved;
            break;
        }
        (r0, r1, r2) = (n0, n1, n2);
        let len = length as usize;
        copy_match(buf, f, dist, len, win, wpos0, f0);
        f += len;
    }

    let n = f - f0;
    // Bring the window up to date.
    let first = n.min(win_size - wpos0);
    window[wpos0..wpos0 + first].copy_from_slice(&out.buf[f0..f0 + first]);
    window[..n - first].copy_from_slice(&out.buf[f0 + first..f]);
    *window_pos = if first < win_size - wpos0 {
        wpos0 + first
    } else {
        n - first
    };
    out.len = f;
    reader.set_raw_state(acc, nbits);
    *consumed = ip;
    *r = [r0, r1, r2];
    n
}

/// Copy a match of `len` bytes from `dist` back to `buf[f..]`, as a
/// forward byte-by-byte copy would. Bytes before the run's start `f0` are
/// also in the window, up to `window[wpos0]` exclusive.
#[inline(always)]
fn copy_match(
    buf: &mut [u8],
    f: usize,
    dist: usize,
    len: usize,
    win: &[u8],
    wpos0: usize,
    f0: usize,
) {
    if dist <= f {
        copy_within_out(buf, f, dist, len);
    } else {
        copy_from_history(buf, f, dist, len, win, wpos0, f0);
    }
}

/// [`copy_match`] for a match that starts before `buf[..f]`.
#[inline(never)]
fn copy_from_history(
    buf: &mut [u8],
    f: usize,
    dist: usize,
    len: usize,
    win: &[u8],
    wpos0: usize,
    f0: usize,
) {
    // Starts before the frame: in the window, `back` bytes before the
    // run's first window byte (`back <= dist <= win.len()`).
    let win_size = win.len();
    let back = dist - (f - f0);
    if len <= back {
        let w = if wpos0 >= back {
            wpos0 - back
        } else {
            wpos0 + win_size - back
        };
        copy_from_window(win, w, buf, f, len);
    } else {
        // Runs on from the window into the run's own output.
        for k in 0..len {
            let b = if k < back {
                win[(wpos0 + win_size - back + k) % win_size]
            } else {
                buf[f0 + k - back]
            };
            buf[f + k] = b;
        }
    }
}

#[inline(always)]
fn load16(s: &[u8]) -> [u8; 16] {
    let mut v = [0u8; 16];
    v.copy_from_slice(&s[..16]);
    v
}

/// `buf[f..f + len]` from `dist` bytes back in `buf` (`dist <= f`), as a
/// forward byte-by-byte copy would have it; may store up to 15 bytes of
/// junk past `f + len` (within the slack).
#[inline(always)]
fn copy_within_out(buf: &mut [u8], f: usize, dist: usize, len: usize) {
    let src = f - dist;
    if dist >= 16 || dist >= len {
        // Every byte a 16-byte step reads that ends up in the match is
        // final by then: `dist >= 16`, or the step is the only one.
        let v = load16(&buf[src..]);
        buf[f..f + 16].copy_from_slice(&v);
        let mut i = 16;
        while i < len {
            let v = load16(&buf[src + i..]);
            buf[f + i..f + i + 16].copy_from_slice(&v);
            i += 16;
        }
    } else if dist == 1 {
        let b = buf[src];
        buf[f..f + len].fill(b);
    } else {
        for i in 0..len {
            buf[f + i] = buf[src + i];
        }
    }
}

/// `buf[f..f + len]` from `win[w..]`, wrapping at the window end.
#[inline(always)]
fn copy_from_window(win: &[u8], w: usize, buf: &mut [u8], f: usize, len: usize) {
    let win_size = win.len();
    let chunks = len.div_ceil(16) * 16;
    if chunks <= win_size - w {
        let mut i = 0;
        while i < len {
            let v = load16(&win[w + i..]);
            buf[f + i..f + i + 16].copy_from_slice(&v);
            i += 16;
        }
    } else {
        let mut s = w;
        for k in 0..len {
            buf[f + k] = win[s];
            s += 1;
            if s == win_size {
                s = 0;
            }
        }
    }
}
