//! The LZMA decoder kernel shared by every LZMA-based decoder in the crate:
//! the `.lzma` / ZIP method-14 decoder (`crate::lzma::Decoder`) and the
//! LZMA2 chunk decoder behind `crate::lzma2` and `crate::xz`.
//!
//! The kernel is the range decoder, the probability model and the LZ
//! state, plus the one loop that decodes packets (literals, matches, the
//! repeated-distance forms and the end marker). Everything specific to a
//! framing stays with the caller and reaches the loop as [`Limits`]: how
//! much compressed input must be buffered before a packet is started, how
//! many bytes the stream may still produce, whether the end marker is
//! allowed, and whether a packet is decoded when the output has no room
//! (the `.lzma` decoder does, so that a buffer of exactly the decoded size
//! can still see the end marker; the decoded byte is then kept for the
//! next call).
//!
//! Decoded bytes go to an [`Out`]: a byte buffer that is also the history
//! matches copy from. It is either the decoder's own sliding [`Window`]
//! (the streaming paths copy each run's new bytes to the caller's buffer
//! afterwards, see [`run_window`]) or the caller's whole output buffer
//! (the [`ContiguousDecoder`](crate::ContiguousDecoder) paths, see
//! [`run_contiguous`]), in which case no window exists at all. Both answer
//! the same validity question — a distance is valid when it is below both
//! the bytes decoded since the last dictionary reset and the dictionary
//! size — so both accept and reject exactly the same streams.
//!
//! The loop keeps the range coder, the LZ state and the output position in
//! locals. Input bytes are read without a per-bit "is there more input"
//! branch: a byte past the end of the buffered input reads as zero and the
//! overrun is noticed once the packet is complete (or fails), when it
//! becomes [`Error::UnexpectedEnd`] and nothing of the packet is written.
//! Callers that must not fail that way gate each packet on
//! [`Limits::margin`] buffered bytes, at least the most one packet can
//! read.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;

// ─── constants ───────────────────────────────────────────────────────────

use super::{
    ALIGN_BITS, DIST_MODEL_END, DIST_MODEL_START, LIT_STATES, MATCH_LEN_MIN, PROB_INIT,
    RC_BIT_MODEL_TOTAL, RC_BIT_MODEL_TOTAL_BITS, RC_MOVE_BITS, RC_TOP_VALUE,
};

/// Size of one literal coder's probability set.
const LIT_CODER_SIZE: usize = 0x300;

/// Slots one literal coder takes in the decoder's table: its probabilities
/// padded to a power of two, so that the tree walks (which load both
/// children of a node before its bit is known, the last step's beyond the
/// coder's end) index it with a mask instead of a bounds check.
const LIT_STRIDE: usize = 0x400;

/// Smallest step the lazily grown window buffer is extended by.
const DICT_GROW_MIN: usize = 4096;

/// Bytes a [`Window`]'s ring holds beyond the dictionary size. They are the
/// oldest bytes, further back than any match may reach, so a match copy may
/// write a few bytes past its end into them (see [`copy_match`]): with at
/// least the longest match (273) plus the widest overrun (16) to spare, every
/// copy in a full window can take the fast path.
const WINDOW_SLACK: usize = 512;

/// Longest match.
const MAX_MATCH_LEN: usize = 273;

/// Literal state after a literal, indexed by the state before it.
const NEXT_LIT: [u8; 16] = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 4, 5, 0, 0, 0, 0];

// ─── test instrumentation ────────────────────────────────────────────────
//
// Allocation counters for the regression tests guarding against a crafted
// stream making a decoder rebuild or re-zero its dictionary over and over.
// Per thread, so concurrently running tests do not disturb each other.

#[cfg(test)]
pub(crate) mod test_stats {
    extern crate std;

    use core::cell::Cell;

    std::thread_local! {
        /// LZMA2 cores constructed on this thread.
        static CORES_BUILT: Cell<u64> = const { Cell::new(0) };
        /// Window bytes allocated (and zero-filled) on this thread.
        static DICT_BYTES: Cell<u64> = const { Cell::new(0) };
    }

    #[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
    pub(crate) fn reset() {
        CORES_BUILT.with(|c| c.set(0));
        DICT_BYTES.with(|c| c.set(0));
    }

    #[allow(dead_code)]
    pub(crate) fn cores_built() -> u64 {
        CORES_BUILT.with(|c| c.get())
    }

    #[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
    pub(crate) fn dict_bytes() -> u64 {
        DICT_BYTES.with(|c| c.get())
    }

    #[allow(dead_code)]
    pub(crate) fn add_core() {
        CORES_BUILT.with(|c| c.set(c.get() + 1));
    }

    pub(super) fn add_dict_bytes(n: usize) {
        DICT_BYTES.with(|c| c.set(c.get() + n as u64));
    }
}

// ─── properties ──────────────────────────────────────────────────────────

/// The three LZMA parameters: literal context bits, literal position bits
/// and position bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Props {
    pub lc: u32,
    pub lp: u32,
    pub pb: u32,
}

impl Props {
    /// Decode a properties byte, `(pb * 5 + lp) * 9 + lc`, with the LZMA2
    /// constraint `lc + lp <= 4` (which the `.lzma` decoder applies too: it
    /// bounds the literal tables a tiny header can make us allocate).
    /// [`Error::Corrupt`] otherwise.
    pub fn parse(byte: u8) -> Result<Self, Error> {
        if byte >= 9 * 5 * 5 {
            return Err(Error::Corrupt);
        }
        let lc = (byte as u32) % 9;
        let r = (byte as u32) / 9;
        let lp = r % 5;
        let pb = r / 5;
        if lc + lp > 4 {
            return Err(Error::Corrupt);
        }
        Ok(Self { lc, lp, pb })
    }
}

// ─── probability model ───────────────────────────────────────────────────

/// One length coder (match lengths, or repeated-match lengths).
#[derive(Clone)]
struct LenProbs {
    choice: u16,
    choice2: u16,
    low: [[u16; 8]; 16],
    mid: [[u16; 8]; 16],
    high: [u16; 256],
}

/// Every probability but the literal coders. The arrays indexed by a
/// computed value are sized to a power of two, so that masking the index
/// keeps it in bounds without a check.
#[derive(Clone)]
struct Probs {
    /// `[state][pos_state]`.
    is_match: [u16; 256],
    /// `[state][pos_state]`.
    is_rep0_long: [u16; 256],
    is_rep: [u16; 16],
    is_rep0: [u16; 16],
    is_rep1: [u16; 16],
    is_rep2: [u16; 16],
    dist_slot: [[u16; 64]; 4],
    /// Reverse bit trees of the distance slots 4..=13, indexed by the
    /// running distance value (as in the LZMA SDK's `SpecPos`). Only the
    /// first 128 are used: the rest is room for the loads ahead of the
    /// last bit (at most index 159).
    dist_special: [u16; 256],
    dist_align: [u16; 16],
    len: LenProbs,
    rep_len: LenProbs,
}

impl LenProbs {
    const INIT: Self = Self {
        choice: PROB_INIT,
        choice2: PROB_INIT,
        low: [[PROB_INIT; 8]; 16],
        mid: [[PROB_INIT; 8]; 16],
        high: [PROB_INIT; 256],
    };
}

impl Probs {
    const INIT: Self = Self {
        is_match: [PROB_INIT; 256],
        is_rep0_long: [PROB_INIT; 256],
        is_rep: [PROB_INIT; 16],
        is_rep0: [PROB_INIT; 16],
        is_rep1: [PROB_INIT; 16],
        is_rep2: [PROB_INIT; 16],
        dist_slot: [[PROB_INIT; 64]; 4],
        dist_special: [PROB_INIT; 256],
        dist_align: [PROB_INIT; 16],
        len: LenProbs::INIT,
        rep_len: LenProbs::INIT,
    };
}

// ─── output / history ────────────────────────────────────────────────────

/// Where a run of the decoder writes and what its matches read: `buf`,
/// written from `pos` up to `end`, holding the history behind `pos`.
///
/// For the [`Window`] `buf` is a ring of `ring` bytes (the read of a byte
/// further back than `pos` wraps around); for a contiguous buffer `ring`
/// is unused, as nothing valid lies before index 0.
///
/// Bytes from `pos` to the end of `buf` are dead — not yet written, or
/// (in a full window) older than any match may reach — so a match copy
/// may scribble a few bytes past its end into them.
pub(crate) struct Out<'a> {
    buf: &'a mut [u8],
    pos: usize,
    end: usize,
    /// Added to `pos` (wrapping) to get the position since the last
    /// dictionary reset; only its low bits matter (`pb`, `lp`).
    pos_off: usize,
    /// `pos - vfloor` (wrapping) is at least the history length while that
    /// is below `dict_size`, and at least `dict_size` otherwise.
    vfloor: usize,
    dict_size: usize,
    ring: usize,
}

/// Why [`LzmaDec::run`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stop {
    /// Fewer than [`Limits::margin`] compressed bytes are left unread.
    Input,
    /// No more room in the output, or (with
    /// [`Limits::decode_when_full`]) a decoded byte waits for room.
    Full,
    /// [`Limits::hard_left`] reached zero with
    /// [`Limits::stop_at_limit`] set.
    Limit,
    /// The end-of-stream marker was decoded.
    Marker,
}

/// The rules of a framing for one [`LzmaDec::run`].
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    /// A packet is started only with at least this many compressed bytes
    /// unread (0: decode whatever is there, running out is an error).
    pub margin: usize,
    /// Bytes the stream (or chunk) may still produce. A packet that would
    /// go past it is [`Error::Corrupt`].
    pub hard_left: u64,
    /// Stop once `hard_left` bytes are written, rather than decode on
    /// (to find an end marker exactly there).
    pub stop_at_limit: bool,
    /// The end marker is valid only where `hard_left` reaches zero.
    pub exact_end: bool,
    /// The end marker is allowed at all (`.lzma`), or is corrupt (LZMA2).
    pub marker_ok: bool,
    /// Decode a packet even when the output has no room left, keeping its
    /// bytes for the next run.
    pub decode_when_full: bool,
}

// ─── decoder state ───────────────────────────────────────────────────────

/// The LZMA decoder state: model, LZ state, range coder and the bytes of a
/// packet not yet written for lack of room.
pub(crate) struct LzmaDec {
    probs: Box<Probs>,
    /// One [`LIT_STRIDE`]-slot set per literal context.
    lit: Vec<[u16; LIT_STRIDE]>,
    lc: u32,
    lp_mask: u32,
    pb_mask: u32,

    state: usize,
    reps: [u32; 4],

    range: u32,
    code: u32,
    /// Read position in the caller's compressed buffer.
    pub in_pos: usize,

    /// Bytes still owed of the last match (at distance `reps[0]`).
    pending_len: u32,
    /// A decoded literal (or short rep) still owed.
    pending_lit: Option<u8>,
}

impl LzmaDec {
    pub fn new(props: Props) -> Self {
        let mut d = Self {
            probs: Box::new(Probs::INIT),
            lit: Vec::new(),
            lc: 0,
            lp_mask: 0,
            pb_mask: 0,
            state: 0,
            reps: [0; 4],
            range: 0,
            code: 0,
            in_pos: 0,
            pending_len: 0,
            pending_lit: None,
        };
        d.set_props(props);
        d
    }

    /// Switch to new `lc`/`lp`/`pb`, resizing the literal tables if needed.
    /// To be followed by [`Self::reset_state`].
    pub fn set_props(&mut self, props: Props) {
        self.lc = props.lc;
        self.lp_mask = (1u32 << props.lp) - 1;
        self.pb_mask = (1u32 << props.pb) - 1;
        let coders = 1usize << (props.lc + props.lp);
        if self.lit.len() != coders {
            self.lit = vec![[PROB_INIT; LIT_STRIDE]; coders];
        }
    }

    /// Reset the probabilities and the LZ state (not the range coder).
    #[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
    pub fn reset_state(&mut self) {
        *self.probs = Probs::INIT;
        self.lit
            .iter_mut()
            .for_each(|c| c[..LIT_CODER_SIZE].fill(PROB_INIT));
        self.state = 0;
        self.reps = [0; 4];
        self.pending_len = 0;
        self.pending_lit = None;
    }

    /// Start the range coder on `buf[0..5]` (the first byte must be zero).
    /// `Ok(false)` if fewer than 5 bytes are there.
    pub fn init_range(&mut self, buf: &[u8]) -> Result<bool, Error> {
        let Some(b) = buf.get(..5) else {
            return Ok(false);
        };
        if b[0] != 0 {
            return Err(Error::Corrupt);
        }
        self.code = u32::from_be_bytes([b[1], b[2], b[3], b[4]]);
        self.range = 0xFFFF_FFFF;
        self.in_pos = 5;
        Ok(true)
    }

    /// End-of-data check: normalise once more so that the last byte the
    /// encoder flushed is read, then report whether `code` is zero, as a
    /// cleanly flushed encoder leaves it. `None` if that byte has not
    /// arrived (with `at_eof`, [`Error::UnexpectedEnd`]).
    pub fn finish_range(&mut self, buf: &[u8], at_eof: bool) -> Result<Option<bool>, Error> {
        if self.range < RC_TOP_VALUE {
            let Some(&b) = buf.get(self.in_pos) else {
                return if at_eof {
                    Err(Error::UnexpectedEnd)
                } else {
                    Ok(None)
                };
            };
            self.range <<= 8;
            self.code = (self.code << 8) | b as u32;
            self.in_pos += 1;
        }
        Ok(Some(self.code == 0))
    }

    /// Whether bytes of an already decoded packet wait for room.
    pub fn has_pending(&self) -> bool {
        self.pending_len != 0 || self.pending_lit.is_some()
    }

    /// Decode from `input` (from [`Self::in_pos`]) into `o` until one of
    /// the [`Stop`] conditions. On an error, `o.pos` still covers exactly
    /// the packets that were completed.
    ///
    /// Packets are decoded by one of two copies of the same code: while at
    /// least [`FAST_IN`] input bytes and [`FAST_OUT`] bytes of output room
    /// (and of the hard limit) are left, nothing a packet does can run out
    /// of either, and the fast copy skips those checks; near the ends, the
    /// checked copy decodes one packet at a time.
    #[inline(never)]
    pub fn run(&mut self, input: &[u8], o: &mut Out<'_>, lim: &Limits) -> Result<Stop, Error> {
        let mut hard_left = lim.hard_left;
        // Bytes of a packet decoded by an earlier run.
        if let Some(b) = self.pending_lit {
            if o.pos >= o.end {
                return Ok(Stop::Full);
            }
            o.buf[o.pos] = b;
            o.pos += 1;
            hard_left = hard_left.saturating_sub(1);
            self.pending_lit = None;
        }
        if self.pending_len != 0 {
            let n = (self.pending_len as usize).min(o.end - o.pos);
            let dist1 = self.reps[0] as usize + 1;
            copy_match(o.buf, o.pos, dist1, n, o.ring);
            o.pos += n;
            hard_left = hard_left.saturating_sub(n as u64);
            self.pending_len -= n as u32;
            if self.pending_len != 0 {
                return Ok(Stop::Full);
            }
        }

        let buf: &mut [u8] = o.buf;
        let mut pos = o.pos;
        let end = o.end;
        let ring = o.ring;
        let dict_size = o.dict_size;
        let vfloor = o.vfloor;
        let pos_off = o.pos_off;
        // Where the hard limit is reached.
        let limit = pos.saturating_add(usize::try_from(hard_left).unwrap_or(usize::MAX));
        let in_len = input.len();
        // The fast copy runs while `ip <= ip_fast && pos <= pos_fast`.
        let fast = match (
            in_len.checked_sub(FAST_IN),
            end.min(limit).min(buf.len()).checked_sub(FAST_OUT),
        ) {
            (Some(i), Some(p)) => Some((i, p)),
            _ => None,
        };

        let mut ip = self.in_pos;
        let mut range = self.range;
        let mut code = self.code;
        let mut state = self.state;
        let [mut rep0, mut rep1, mut rep2, mut rep3] = self.reps;
        let lc = self.lc;
        let lp_mask = self.lp_mask;
        let pb_mask = self.pb_mask;
        let p: &mut Probs = &mut self.probs;
        let lit: &mut [[u16; LIT_STRIDE]] = &mut self.lit;
        let mut pending_lit = None;
        let mut pending_len = 0u32;

        // The number of history bytes a match may reach back into.
        macro_rules! valid {
            () => {
                pos.wrapping_sub(vfloor).min(dict_size)
            };
        }
        // Index of the byte `dist1` back from `pos`.
        macro_rules! back {
            ($dist1:expr) => {{
                let d1: usize = $dist1;
                if d1 <= pos { pos - d1 } else { pos + ring - d1 }
            }};
        }
        // The previous byte (the literal context).
        let mut prev: u32 = if valid!() > 0 {
            buf[back!(1)] as u32
        } else {
            0
        };

        // One input byte; past the end of `input` a zero, the overrun
        // showing as `ip > in_len`.
        macro_rules! normalize {
            () => {
                if range < RC_TOP_VALUE {
                    let b = match input.get(ip) {
                        Some(&b) => b,
                        None => 0,
                    };
                    range <<= 8;
                    code = (code << 8) | b as u32;
                    ip += 1;
                }
            };
        }
        // One probability-coded bit, branching on the result.
        macro_rules! bit {
            ($prob:expr) => {{
                normalize!();
                let pr = $prob as u32;
                let bound = (range >> RC_BIT_MODEL_TOTAL_BITS) * pr;
                if code < bound {
                    range = bound;
                    $prob = (pr + ((RC_BIT_MODEL_TOTAL - pr) >> RC_MOVE_BITS)) as u16;
                    0u32
                } else {
                    range -= bound;
                    code -= bound;
                    $prob = (pr - (pr >> RC_MOVE_BITS)) as u16;
                    1u32
                }
            }};
        }
        // The arithmetic of one branch-free bit with probability `pr`
        // (normalized already): updates `range` and `code`, gives whether
        // the bit is a 0 and the updated probability. Returning the 0
        // rather than the bit lets the tree index take it with one
        // subtract-with-borrow. The update is the usual one written as a
        // single shift: `pr - pr / 32` after a 1, and after a 0
        // `pr - (pr - PROB_ZERO_BIAS) / 32` with the division rounding
        // toward minus infinity, which is `pr + (RC_BIT_MODEL_TOTAL - pr) /
        // 32`; in wrapping `u32` arithmetic a negative `pr -
        // PROB_ZERO_BIAS` shifts to that value plus a multiple of `1 << 16`,
        // which the truncation to `u16` drops.
        macro_rules! sel_step {
            ($pr:expr) => {{
                let pr: u32 = $pr;
                let bound = (range >> RC_BIT_MODEL_TOTAL_BITS) * pr;
                let r1 = range.wrapping_sub(bound);
                let (c1, zero) = code.overflowing_sub(bound);
                range = sel(zero, bound, r1);
                code = sel(zero, code, c1);
                let t = sel(zero, pr.wrapping_sub(PROB_ZERO_BIAS), pr);
                let np = pr.wrapping_sub(t >> RC_MOVE_BITS) as u16;
                (zero, np)
            }};
        }
        // One probability-coded bit without a branch on the result, for
        // bits that are hard to predict (literals, tree bits), with the
        // probability's value `$pr` already loaded; the updated value is
        // stored to `$slot`.
        macro_rules! bitsel_p {
            ($pr:expr, $slot:expr) => {{
                normalize!();
                let pr: u32 = $pr;
                let (zero, np) = sel_step!(pr);
                $slot = np;
                zero
            }};
        }
        // A `$bits`-bit tree in the array `$arr` (of at least `1 << $bits`
        // probabilities). Both children's probabilities are loaded while a
        // bit is being decoded, so that the next bit does not wait for a
        // load that depends on this one (but for the last bit, which has
        // none to load). The compiler sees that the node index has `k + 1`
        // bits after `k` steps, so the indexing needs neither a mask nor a
        // bounds check: the load addresses come straight from the index.
        macro_rules! tree {
            ($arr:expr, $bits:expr) => {{
                let t = $arr;
                let mut i = 1usize;
                let mut pr = t[1] as u32;
                for _ in 1..$bits {
                    let c = 2 * i;
                    let p0 = t[c] as u32;
                    let p1 = t[c | 1] as u32;
                    let z = bitsel_p!(pr, t[i]);
                    i = 2 * i + 1 - z as usize;
                    pr = sel(z, p0, p1);
                }
                let z = bitsel_p!(pr, t[i]);
                2 * i + 1 - z as usize - (1 << $bits)
            }};
        }
        macro_rules! length {
            ($lp:expr, $ps:expr) => {{
                let lp: &mut LenProbs = $lp;
                let ps = $ps as usize & 15;
                if bit!(lp.choice) == 0 {
                    tree!(&mut lp.low[ps], 3) as u32 + MATCH_LEN_MIN
                } else if bit!(lp.choice2) == 0 {
                    tree!(&mut lp.mid[ps], 3) as u32 + 8 + MATCH_LEN_MIN
                } else {
                    tree!(&mut lp.high, 8) as u32 + 16 + MATCH_LEN_MIN
                }
            }};
        }

        // One packet. `$fast`: the bounds of the fast copy hold, so input,
        // room and hard limit cannot run out. A completed packet goes on
        // with `continue $next`; anything else leaves the loop `$out`.
        macro_rules! packet {
            ($fast:expr, $next:lifetime, $out:lifetime) => {{
                // A packet cannot be completed: an overrun of the input
                // takes precedence, as reading stopped there.
                macro_rules! fail {
                    ($e:expr) => {
                        break $out Err(if !$fast && ip > in_len {
                            Error::UnexpectedEnd
                        } else {
                            $e
                        })
                    };
                }
                // The packet's bits are all read: was any of them missing?
                macro_rules! check_input {
                    () => {
                        if !$fast && ip > in_len {
                            break $out Err(Error::UnexpectedEnd);
                        }
                    };
                }
                // Write one byte (a literal or a short rep).
                macro_rules! put {
                    ($b:expr) => {{
                        let b: u8 = $b;
                        if !$fast && pos >= limit {
                            fail!(Error::Corrupt);
                        }
                        if !$fast && pos >= end {
                            pending_lit = Some(b);
                            break $out Ok(Stop::Full);
                        }
                        buf[pos] = b;
                        pos += 1;
                        prev = b as u32;
                        continue $next;
                    }};
                }

                let ppos = pos.wrapping_add(pos_off) as u32;
                let ps = (ppos & pb_mask) as usize;
                let sp = (state << 4 | ps) & 255;

                if bit!(p.is_match[sp]) == 0 {
                    // ── literal ──
                    let ctx = (((ppos & lp_mask) << lc) + (prev >> (8 - lc))) as usize;
                    let Some(probs) = lit.get_mut(ctx) else {
                        fail!(Error::Corrupt);
                    };
                    let sym;
                    if state < LIT_STATES {
                        sym = tree!(&mut *probs, 8) as u32;
                    } else {
                        if rep0 as usize >= valid!() {
                            fail!(Error::Corrupt);
                        }
                        // Matched literal: while the bits agree with the
                        // byte at rep0 (`offs` 0x100), the other half of
                        // the probabilities is used. As in `tree!`, the
                        // next probability is loaded for both outcomes.
                        let mb0 = buf[back!(rep0 as usize + 1)] as u32;
                        let mut s = 1u32;
                        let mut offs = 0x100u32;
                        let mut mbit = (mb0 << 1) & offs;
                        let mut idx = (offs + mbit + s) as usize;
                        let mut pr = probs[idx] as u32;
                        for k in 2..=9u32 {
                            let mb = mb0 << k;
                            let offs0 = offs & !mbit;
                            let offs1 = offs & mbit;
                            let i0 = (offs0 + (mb & offs0) + 2 * s) as usize;
                            let i1 = (offs1 + (mb & offs1) + 2 * s + 1) as usize;
                            let p0 = probs[i0] as u32;
                            let p1 = probs[i1] as u32;
                            let z = bitsel_p!(pr, probs[idx]);
                            s = 2 * s + 1 - z as u32;
                            offs = sel(z, offs0, offs1);
                            mbit = mb & offs;
                            idx = sel(z, i0, i1);
                            pr = sel(z, p0, p1);
                        }
                        sym = s;
                    }
                    state = NEXT_LIT[state & 15] as usize;
                    check_input!();
                    put!(sym as u8);
                }

                // ── match family ──
                let len;
                if bit!(p.is_rep[state & 15]) != 0 {
                    if bit!(p.is_rep0[state & 15]) == 0 {
                        if bit!(p.is_rep0_long[sp]) == 0 {
                            // Short rep: one byte from distance rep0.
                            if rep0 as usize >= valid!() {
                                fail!(Error::Corrupt);
                            }
                            state = if state < LIT_STATES { 9 } else { 11 };
                            check_input!();
                            put!(buf[back!(rep0 as usize + 1)]);
                        }
                    } else {
                        let d;
                        if bit!(p.is_rep1[state & 15]) == 0 {
                            d = rep1;
                        } else {
                            if bit!(p.is_rep2[state & 15]) == 0 {
                                d = rep2;
                            } else {
                                d = rep3;
                                rep3 = rep2;
                            }
                            rep2 = rep1;
                        }
                        rep1 = rep0;
                        rep0 = d;
                    }
                    len = length!(&mut p.rep_len, ps);
                    state = if state < LIT_STATES { 8 } else { 11 };
                } else {
                    len = length!(&mut p.len, ps);
                    // Distance.
                    let ls = (len - MATCH_LEN_MIN).min(3) as usize;
                    let slot = tree!(&mut p.dist_slot[ls], 6) as u32;
                    let dist = if slot < DIST_MODEL_START {
                        slot
                    } else {
                        let nd = (slot >> 1) - 1;
                        let base = (2 | (slot & 1)) << nd;
                        if slot < DIST_MODEL_END {
                            // Reverse bit tree; `i` runs from `base + 1`
                            // and the distance bits accumulate inside it.
                            // As in `tree!`, the next probability is
                            // loaded for both outcomes (b = 0: `i += m`;
                            // b = 1: `i += 2 * m`).
                            let ds = &mut p.dist_special;
                            let mut i = base as usize + 1;
                            let mut m = 1usize;
                            let mut pr = ds[i] as u32;
                            for _ in 0..nd {
                                let p0 = ds[i + m] as u32;
                                let p1 = ds[i + 2 * m] as u32;
                                let z = bitsel_p!(pr, ds[i]);
                                i += sel(z, m, 2 * m);
                                pr = sel(z, p0, p1);
                                m <<= 1;
                            }
                            (i - m) as u32
                        } else {
                            // Direct bits, MSB first, then the 4 align
                            // bits in reverse.
                            let mut direct = 0u32;
                            for _ in 0..nd - ALIGN_BITS {
                                normalize!();
                                range >>= 1;
                                let t = code.wrapping_sub(range);
                                let zero = (t as i32) < 0;
                                code = sel(zero, code, t);
                                direct = (direct << 1) | !zero as u32;
                            }
                            let da = &mut p.dist_align;
                            let mut i = 1usize;
                            let mut a = 0u32;
                            let mut pr = da[1] as u32;
                            for k in 0..ALIGN_BITS - 1 {
                                let c = 2 * i;
                                let p0 = da[c] as u32;
                                let p1 = da[c | 1] as u32;
                                let z = bitsel_p!(pr, da[i]);
                                i = 2 * i + 1 - z as usize;
                                pr = sel(z, p0, p1);
                                a |= (!z as u32) << k;
                            }
                            a |= (!bitsel_p!(pr, da[i]) as u32) << (ALIGN_BITS - 1);
                            base.wrapping_add(direct << ALIGN_BITS).wrapping_add(a)
                        }
                    };
                    if dist == 0xFFFF_FFFF {
                        check_input!();
                        if !lim.marker_ok || (lim.exact_end && pos != limit) {
                            fail!(Error::Corrupt);
                        }
                        break $out Ok(Stop::Marker);
                    }
                    rep3 = rep2;
                    rep2 = rep1;
                    rep1 = rep0;
                    rep0 = dist;
                    state = if state < LIT_STATES { 7 } else { 10 };
                }
                check_input!();
                if rep0 as usize >= valid!() || (!$fast && len as usize > limit - pos) {
                    fail!(Error::Corrupt);
                }
                let len = len as usize;
                let dist1 = rep0 as usize + 1;
                if $fast {
                    copy_fast(buf, pos, dist1, len, ring);
                    pos += len;
                } else {
                    let n = len.min(end - pos);
                    copy_match(buf, pos, dist1, n, ring);
                    pos += n;
                    if n < len {
                        pending_len = (len - n) as u32;
                        break $out Ok(Stop::Full);
                    }
                }
                prev = buf[pos - 1] as u32;
                continue $next;
            }};
        }

        let result: Result<Stop, Error> = 'run: loop {
            if let Some((ip_fast, pos_fast)) = fast {
                'fast: while ip <= ip_fast && pos <= pos_fast {
                    packet!(true, 'fast, 'run);
                }
            }
            if pos >= limit && lim.stop_at_limit {
                break Ok(Stop::Limit);
            }
            if in_len.saturating_sub(ip) < lim.margin {
                break Ok(Stop::Input);
            }
            if pos >= end && !lim.decode_when_full {
                break Ok(Stop::Full);
            }
            packet!(false, 'run, 'run);
        };

        o.pos = pos;
        self.in_pos = ip;
        self.range = range;
        self.code = code;
        self.state = state;
        self.reps = [rep0, rep1, rep2, rep3];
        if pending_lit.is_some() {
            self.pending_lit = pending_lit;
        }
        if pending_len != 0 {
            self.pending_len = pending_len;
        }
        result
    }
}

/// `if c { a } else { b }`, compiled without a branch: for the outcomes of
/// decoded bits, which a branch predictor cannot guess.
#[inline(always)]
fn sel<T>(c: bool, a: T, b: T) -> T {
    core::hint::select_unpredictable(c, a, b)
}

/// See `sel_step!` in [`LzmaDec::run`].
const PROB_ZERO_BIAS: u32 = RC_BIT_MODEL_TOTAL - (1 << RC_MOVE_BITS) + 1;

/// Input bytes the fast copy of the packet code needs left unread: more
/// than one packet can read (21, see `IN_REQUIRED` of the LZMA2 decoder).
const FAST_IN: usize = 24;

/// Output room (and hard limit) the fast copy needs: the longest match
/// plus the overrun of [`copy_fast`].
const FAST_OUT: usize = MAX_MATCH_LEN + 16;

/// [`copy_match`] for the fast copy of the packet code: `n` is at most
/// [`MAX_MATCH_LEN`] and at least 16 more bytes of `buf` follow the match,
/// dead ones that may be scribbled over.
#[inline(always)]
fn copy_fast(buf: &mut [u8], pos: usize, dist1: usize, n: usize, ring: usize) {
    if dist1 >= 16 && dist1 <= pos {
        let src = pos - dist1;
        if n <= 16 {
            let mut t = [0u8; 16];
            t.copy_from_slice(&buf[src..src + 16]);
            buf[pos..pos + 16].copy_from_slice(&t);
            return;
        }
        if n <= dist1 && n > 64 {
            // Long and not overlapping: one block move.
            buf.copy_within(src..src + n, pos);
            return;
        }
        // Each 16-byte step reads bytes already final.
        let mut i = 0;
        while i < n {
            let mut t = [0u8; 16];
            t.copy_from_slice(&buf[src + i..src + i + 16]);
            buf[pos + i..pos + i + 16].copy_from_slice(&t);
            i += 16;
        }
        return;
    }
    copy_match(buf, pos, dist1, n, ring);
}

/// Copy `n` bytes of a match `dist1` bytes back to `buf[pos..]`, where
/// `dist1` is valid (see [`Out`]) and `pos + n` within the run's end.
#[inline(never)]
fn copy_match(buf: &mut [u8], pos: usize, dist1: usize, n: usize, ring: usize) {
    if n == 0 {
        return;
    }
    if dist1 > pos {
        // The source starts before the wrap-around of a full window.
        let src = pos + ring - dist1;
        let first = n.min(ring - src);
        buf.copy_within(src..src + first, pos);
        if first < n {
            copy_linear(buf, pos + first, dist1, n - first);
        }
        return;
    }
    copy_linear(buf, pos, dist1, n);
}

/// [`copy_match`] for a source that does not wrap (`dist1 <= pos`).
#[inline(always)]
fn copy_linear(buf: &mut [u8], pos: usize, dist1: usize, n: usize) {
    let src = pos - dist1;
    // Bytes past `pos + n` are dead (see `Out`), so a copy may run over.
    let room = buf.len() - pos;
    if dist1 >= n {
        // No overlap.
        if n <= 16 && room >= 16 {
            let mut t = [0u8; 16];
            t.copy_from_slice(&buf[src..src + 16]);
            buf[pos..pos + 16].copy_from_slice(&t);
        } else {
            buf.copy_within(src..src + n, pos);
        }
    } else if dist1 >= 8 && room >= n + 8 {
        // Overlapping, but by at least 8: each 8-byte step reads bytes
        // already final.
        let mut i = 0;
        while i < n {
            let mut t = [0u8; 8];
            t.copy_from_slice(&buf[src + i..src + i + 8]);
            buf[pos + i..pos + i + 8].copy_from_slice(&t);
            i += 8;
        }
    } else if dist1 == 1 {
        let b = buf[src];
        buf[pos..pos + n].fill(b);
    } else {
        // A short period: replicate it in doubling steps.
        let mut filled = dist1;
        buf.copy_within(src..pos, pos);
        while filled < n {
            let take = filled.min(n - filled);
            buf.copy_within(pos..pos + take, pos + filled);
            filled += take;
        }
    }
}

// ─── the sliding window ──────────────────────────────────────────────────

/// The dictionary of the streaming decoders: a ring of the last decoded
/// bytes, which matches read from and decoding writes into before the new
/// bytes are copied out to the caller.
///
/// The buffer is grown with the bytes actually produced, up to the ring
/// size (the dictionary size plus [`WINDOW_SLACK`]), so that a stream that
/// merely *declares* a large dictionary commits no memory for it. Invariants:
///   * `pos < buf.len()` or `pos == buf.len() == ring` (then wrapped at
///     once): the ring is only wrapped when fully grown;
///   * only bytes written since the last reset are read: reads are guarded
///     by the validity rule of [`Out`], which before the first wrap admits
///     only distances below `pos`. Bytes left over from before a reset (the
///     buffer is neither cleared nor shrunk) are unreachable.
pub(crate) struct Window {
    buf: Vec<u8>,
    dict_size: usize,
    /// Ring bytes beyond `dict_size`: [`WINDOW_SLACK`], plus room for
    /// bytes decoded ahead of the caller (see [`Self::with_lead`]).
    slack: usize,
    pos: usize,
    /// Wrapped since the last reset: every distance below `dict_size` is
    /// history.
    full: bool,
    /// Ring lengths wrapped over since the last reset (wrapping), so that
    /// `pos + pos_off` is the position since the reset.
    pos_off: usize,
}

impl Window {
    /// A window for distances below `dict_size` (at least 1); allocates
    /// nothing yet.
    pub const fn new(dict_size: usize) -> Self {
        Self::with_lead(dict_size, 0)
    }

    /// A window that can also hold up to `lead` bytes decoded but not yet
    /// handed out (see [`run_window_ahead`]): its ring is `lead` bytes
    /// longer, so that writing them overwrites neither history nor the
    /// bytes still waiting.
    pub const fn with_lead(dict_size: usize, lead: usize) -> Self {
        Self {
            buf: Vec::new(),
            dict_size: if dict_size == 0 { 1 } else { dict_size },
            slack: WINDOW_SLACK.saturating_add(lead),
            pos: 0,
            full: false,
            pos_off: 0,
        }
    }

    /// The dictionary size (distance bound) this window was made for.
    #[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
    pub fn dict_size(&self) -> usize {
        self.dict_size
    }

    /// Bytes allocated.
    pub fn allocated(&self) -> usize {
        self.buf.capacity()
    }

    fn ring(&self) -> usize {
        self.dict_size.saturating_add(self.slack)
    }

    /// The first contiguous piece of the `n` bytes that start `back` bytes
    /// behind the write position (`n <= back`, and `back` at most the
    /// bytes written since the last reset and below the ring size). Shorter
    /// than `n` when those bytes wrap around the ring's end.
    #[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
    pub fn recent(&self, back: usize, n: usize) -> &[u8] {
        if back <= self.pos {
            let s = self.pos - back;
            &self.buf[s..s + n]
        } else {
            // Wrapped, so the ring is fully grown.
            let s = self.pos + self.buf.len() - back;
            &self.buf[s..s + n.min(self.buf.len() - s)]
        }
    }

    /// Forget the contents (a dictionary reset), keeping the allocation.
    #[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
    pub fn reset(&mut self) {
        self.pos = 0;
        self.full = false;
        self.pos_off = 0;
    }

    /// Give the memory back (and forget the contents).
    #[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
    pub fn release(&mut self) {
        self.buf = Vec::new();
        self.reset();
    }

    /// Make room for the next `n` writes (`pos + n <= ring`).
    #[inline]
    fn reserve(&mut self, n: usize) {
        if self.buf.len() < self.ring() {
            self.grow(n);
        }
    }

    /// Slow path of [`Self::reserve`]: grow the buffer geometrically (so
    /// the zero-fill and copying stay proportional to the bytes produced),
    /// never past the ring size.
    #[cold]
    fn grow(&mut self, n: usize) {
        let ring = self.ring();
        // A spare byte keeps `pos` below `buf.len()` after the writes
        // unless the ring is fully grown.
        let need = self.pos.saturating_add(n).saturating_add(1).min(ring);
        let have = self.buf.len();
        if need <= have {
            return;
        }
        let new_len = need
            .max(have.saturating_mul(2))
            .max(DICT_GROW_MIN)
            .min(ring);
        #[cfg(test)]
        test_stats::add_dict_bytes(new_len - have);
        self.buf.reserve_exact(new_len - have);
        self.buf.resize(new_len, 0);
    }

    /// Step past `n` bytes just written; wrap at the end of the ring.
    #[inline]
    fn advance(&mut self, n: usize) {
        self.pos += n;
        if self.pos >= self.ring() {
            self.pos = 0;
            self.full = true;
            self.pos_off = self.pos_off.wrapping_add(self.ring());
        }
    }

    /// Append bytes that did not come from the decoder (an LZMA2
    /// uncompressed chunk) to the history.
    #[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
    pub fn append(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            let seg = bytes.len().min(self.ring() - self.pos);
            self.reserve(seg);
            self.buf[self.pos..self.pos + seg].copy_from_slice(&bytes[..seg]);
            self.advance(seg);
            bytes = &bytes[seg..];
        }
    }
}

/// Run `dec` into `win`, copying the new bytes to `out[*written..]` (all of
/// which is room) and advancing `*written`; see [`LzmaDec::run`]. The
/// ring's end splits the work into runs that each write contiguously.
#[inline]
pub(crate) fn run_window(
    dec: &mut LzmaDec,
    input: &[u8],
    win: &mut Window,
    out: &mut [u8],
    written: &mut usize,
    lim: &Limits,
) -> Result<Stop, Error> {
    let room = out.len() - *written;
    let (_, r) = run_window_with(dec, input, win, room, lim, |new| {
        out[*written..*written + new.len()].copy_from_slice(new);
        *written += new.len();
    });
    r
}

/// Run `dec` into `win` without handing the new bytes out: they stay in
/// the window for the caller to read with [`Window::recent`]. Decodes at
/// most `room` bytes, which together with those the caller has not read
/// yet must fit in the window's lead (see [`Window::with_lead`]). Returns
/// how many bytes were decoded (also with an error: the completed
/// packets').
#[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
#[inline]
pub(crate) fn run_window_ahead(
    dec: &mut LzmaDec,
    input: &[u8],
    win: &mut Window,
    room: usize,
    lim: &Limits,
) -> (usize, Result<Stop, Error>) {
    run_window_with(dec, input, win, room, lim, |_| {})
}

/// The loop of [`run_window`] and [`run_window_ahead`]: up to `room` bytes
/// decoded into `win`, each run's new bytes passed to `emit`.
#[inline(always)]
fn run_window_with(
    dec: &mut LzmaDec,
    input: &[u8],
    win: &mut Window,
    mut room: usize,
    lim: &Limits,
    mut emit: impl FnMut(&[u8]),
) -> (usize, Result<Stop, Error>) {
    let mut lim = *lim;
    let mut total = 0usize;
    loop {
        let ring = win.ring();
        let start = win.pos;
        // The window grows as bytes are produced (by doubling, see
        // `grow`), not by the caller's room: the run is cut where the
        // buffer ends and goes on once it has grown. Nothing is grown for
        // a run that cannot decode anything.
        let idle = !dec.has_pending()
            && ((lim.hard_left == 0 && lim.stop_at_limit)
                || input.len().saturating_sub(dec.in_pos) < lim.margin);
        let mut seg = room.min(ring - start);
        if !idle && seg > 0 {
            win.reserve(seg.min(MAX_MATCH_LEN + 16));
        }
        seg = seg.min(win.buf.len().saturating_sub(start));
        let mut o = Out {
            pos: start,
            end: start + seg,
            pos_off: win.pos_off,
            vfloor: if win.full {
                start.wrapping_sub(win.dict_size)
            } else {
                0
            },
            dict_size: win.dict_size,
            ring,
            buf: &mut win.buf,
        };
        let r = dec.run(input, &mut o, &lim);
        let n = o.pos - start;
        emit(&win.buf[start..start + n]);
        total += n;
        win.advance(n);
        lim.hard_left = lim.hard_left.saturating_sub(n as u64);
        // A run cut by the ring's end or the buffer's goes on after the
        // wrap or the growth.
        if matches!(r, Ok(Stop::Full)) && seg < room {
            room -= n;
            continue;
        }
        return (total, r);
    }
}

/// Run `dec` straight into the caller's buffer `out`, which holds the
/// stream's history up to `*pos` from `floor` (the last dictionary reset)
/// on, and may be written up to `end`; see [`LzmaDec::run`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_contiguous(
    dec: &mut LzmaDec,
    input: &[u8],
    out: &mut [u8],
    pos: &mut usize,
    floor: usize,
    end: usize,
    dict_size: usize,
    lim: &Limits,
) -> Result<Stop, Error> {
    let mut o = Out {
        pos: *pos,
        end,
        pos_off: 0usize.wrapping_sub(floor),
        vfloor: floor,
        dict_size: dict_size.max(1),
        ring: 0,
        buf: out,
    };
    let r = dec.run(input, &mut o, lim);
    *pos = o.pos;
    r
}
