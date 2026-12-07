//! The LZMA encoding engine shared by the `.lzma` encoder (`super::encoder`)
//! and the LZMA2 chunk encoder behind the `xz` and raw `lzma2` codecs: the
//! range encoder, the adaptive probability model, the price model, and the
//! greedy and cost-based optimal parsers.
//!
//! ## Parse strategy
//!
//! The optimal parse is modelled on the LZMA SDK's `GetOptimum`. For each
//! window of input it builds a forward dynamic-programming table over an
//! "optimum" buffer: every reachable position records the minimum range-coder
//! bit price to arrive there and a back-pointer to the decision (literal /
//! match / rep0..rep3 / short-rep) that produced it. Prices come from a
//! snapshot of the live probability model — the same probabilities the range
//! coder is about to use — so the parser optimises the *actual* encoded size
//! rather than a length heuristic. Its match finder is the binary tree of
//! [`super::match_finder`], which reports, for each achievable length, a
//! distance achieving it, plus the four repeat-distance matches.
//!
//! The lowest levels use a fast greedy parse over a hash chain instead.
//!
//! Callers own the sliding window and the match finders; the parsers encode
//! a span of absolute positions `[pos_start, pos_end)` of that window into a
//! [`LzmaEncCore`], whose range coder output the caller drains.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

pub(crate) use super::match_finder::MAX_MATCH_LEN;
use super::match_finder::match_len_at;
pub(crate) use super::match_finder::{BinTree, HashChain};
use super::{
    ALIGN_BITS, ALIGN_SIZE, DIST_MODEL_END, DIST_MODEL_START, DIST_SLOT_BITS, DIST_SLOTS,
    DIST_STATES, FULL_DISTANCES, LEN_HIGH_BITS, LEN_HIGH_SYMBOLS, LEN_LOW_BITS, LEN_LOW_SYMBOLS,
    LEN_MID_BITS, LEN_MID_SYMBOLS, LIT_STATES, MATCH_LEN_MIN, POS_STATES_MAX, PROB_INIT,
    RC_BIT_MODEL_TOTAL, RC_BIT_MODEL_TOTAL_BITS, RC_MOVE_BITS, RC_TOP_VALUE, STATES,
    state_after_literal, state_after_match, state_after_rep, state_after_short_rep,
};

const LEN_SYMBOLS: usize = LEN_LOW_SYMBOLS + LEN_MID_SYMBOLS + LEN_HIGH_SYMBOLS;

// ─── encoder parameters ──────────────────────────────────────────────────

/// Properties byte = `(pb*5 + lp)*9 + lc` per the LZMA spec; (3, 0, 2) packs
/// to 0x5d — the canonical default that xz-utils emits at its standard
/// presets.
const ENC_LC: u32 = 3;
const ENC_LP: u32 = 0;
const ENC_PB: u32 = 2;
/// Packed LZMA properties byte: lc=3, lp=0, pb=2 → 0x5d.
pub(crate) const PROPS_BYTE: u8 = (ENC_PB * 5 + ENC_LP) as u8 * 9 + ENC_LC as u8;

/// Match-finder + optimal-parser tuning expanded from the user-facing `level`
/// byte. Higher levels widen `max_chain` (more hash-chain links walked per
/// probe at the greedy levels, a deeper binary-tree search at the optimal
/// ones), raise `nice_match` (the length at which the search gives up and
/// accepts the current match), and enlarge `opt_window` (how far ahead the
/// optimal parser looks before committing a parse). This is the same
/// speed-vs-ratio knob xz-utils exposes — we expose a small subset.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EncoderParams {
    pub max_chain: usize,
    pub nice_match: u32,
    /// Length at which the optimal parser early-commits the current window
    /// (a match this long is almost certainly taken). Keeping this modest
    /// keeps committed segments short and the price snapshot fresh.
    pub nice_len: u32,
    /// Optimal-parser look-ahead window (number of optimum-buffer slots). When
    /// `0` the parser falls back to a fast greedy/lazy parse (used by the
    /// lowest levels so they stay genuinely fast).
    pub opt_window: u32,
}

impl EncoderParams {
    /// Binary-tree nodes the optimal parser's match finder visits per
    /// position. A tree walk narrows in on the longest match in far fewer
    /// steps than a hash chain needs links, so this is a fraction of the
    /// chain budget.
    pub fn bt_depth(self) -> u32 {
        (self.max_chain / 8).max(16) as u32
    }

    /// How far the binary tree compares strings. Matches reaching it are
    /// then extended to the full `MAX_MATCH_LEN` for the chosen distance, so
    /// this only bounds the tree work spent on long repeats.
    pub fn bt_nice(self) -> u32 {
        self.nice_match.min(64)
    }

    /// How many positions at each end of a long skipped span the binary
    /// tree still inserts (see `BinTree::thin_skips`): thinned up to level 6,
    /// every position above, where ratio matters more than speed.
    pub fn bt_skip_keep(self) -> Option<u64> {
        (self.max_chain <= 256).then_some(32)
    }

    /// Expand a `0..=9` level into match-finder + parser knobs.
    ///
    /// The mapping is monotonic: higher level = deeper chain walk, longer
    /// nice-match cutoff, and a larger optimal-parse window. Values outside
    /// `0..=9` are clamped — we keep the public surface infallible.
    #[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
    pub fn from_level(level: u8) -> Self {
        let level = level.min(9);
        match level {
            0 => Self {
                max_chain: 4,
                nice_match: 8,
                nice_len: 8,
                opt_window: 0,
            },
            1 => Self {
                max_chain: 8,
                nice_match: 16,
                nice_len: 16,
                opt_window: 0,
            },
            2 => Self {
                max_chain: 16,
                nice_match: 32,
                nice_len: 32,
                opt_window: 0,
            },
            3 => Self {
                max_chain: 32,
                nice_match: 64,
                nice_len: 16,
                opt_window: 512,
            },
            4 => Self {
                max_chain: 64,
                nice_match: 128,
                nice_len: 24,
                opt_window: 1024,
            },
            5 => Self {
                max_chain: 128,
                nice_match: 192,
                nice_len: 32,
                opt_window: 2048,
            },
            6 => Self {
                max_chain: 256,
                nice_match: 273,
                nice_len: 48,
                opt_window: 4096,
            },
            7 => Self {
                max_chain: 512,
                nice_match: 273,
                nice_len: 64,
                opt_window: 4096,
            },
            8 => Self {
                max_chain: 1024,
                nice_match: 273,
                nice_len: 96,
                opt_window: 4096,
            },
            // 9 (and clamp-from-above)
            _ => Self {
                max_chain: 2048,
                nice_match: MAX_MATCH_LEN,
                nice_len: 128,
                opt_window: 4096,
            },
        }
    }
}

// ─── range encoder ───────────────────────────────────────────────────────

pub(crate) struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    pub(crate) out: Vec<u8>,
}

impl RangeEncoder {
    fn new() -> Self {
        Self {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            cache_size: 1,
            out: Vec::new(),
        }
    }

    fn shift_low(&mut self) {
        let top_bits = (self.low >> 32) as u32;
        if self.low < 0xFF00_0000 || top_bits != 0 {
            let carry = top_bits as u8;
            let mut byte = self.cache.wrapping_add(carry);
            self.out.push(byte);
            byte = if carry == 0 { 0xFF } else { 0x00 };
            while self.cache_size > 1 {
                self.out.push(byte);
                self.cache_size -= 1;
            }
            self.cache = (self.low >> 24) as u8;
            self.cache_size = 1;
        } else {
            self.cache_size += 1;
        }
        self.low = (self.low << 8) & 0xFFFF_FFFFu64;
    }

    fn normalize(&mut self) {
        if self.range < RC_TOP_VALUE {
            self.range <<= 8;
            self.shift_low();
        }
    }

    /// Selects rather than branches on `bit` (0 or 1): on incompressible
    /// data the bits are coin tosses.
    #[inline(always)]
    fn encode_bit(&mut self, prob: &mut u16, bit: u32) {
        let p = *prob as u32;
        let bound = (self.range >> RC_BIT_MODEL_TOTAL_BITS) * p;
        let one = bit != 0;
        self.low = self.low.wrapping_add(if one { bound as u64 } else { 0 });
        self.range = if one { self.range - bound } else { bound };
        let up = p + ((RC_BIT_MODEL_TOTAL - p) >> RC_MOVE_BITS);
        let down = p - (p >> RC_MOVE_BITS);
        *prob = if one { down } else { up } as u16;
        self.normalize();
    }

    fn encode_direct_bit(&mut self, bit: u32) {
        self.range >>= 1;
        if bit != 0 {
            self.low = self.low.wrapping_add(self.range as u64);
        }
        self.normalize();
    }

    /// Encode `value` as `bits` direct (uniform) bits, **MSB-first**: bit
    /// `(value >> (bits-1)) & 1` first, bit 0 last, as the LZMA format (and
    /// both decoders in this crate, and liblzma) read them.
    fn encode_direct_bits(&mut self, value: u32, bits: u32) {
        let mut i = bits;
        while i > 0 {
            i -= 1;
            self.encode_direct_bit((value >> i) & 1);
        }
    }

    pub(crate) fn flush(&mut self) {
        for _ in 0..5 {
            self.shift_low();
        }
    }
}

// ─── bit-tree encoders ───────────────────────────────────────────────────

fn bittree_encode(rc: &mut RangeEncoder, probs: &mut [u16], bits: u32, symbol: u32) {
    let mut idx: u32 = 1;
    let mut i = bits;
    while i > 0 {
        i -= 1;
        let bit = (symbol >> i) & 1;
        rc.encode_bit(&mut probs[idx as usize], bit);
        idx = (idx << 1) | bit;
    }
}

fn bittree_reverse_encode(rc: &mut RangeEncoder, probs: &mut [u16], bits: u32, symbol: u32) {
    let mut idx: u32 = 1;
    for i in 0..bits {
        let bit = (symbol >> i) & 1;
        rc.encode_bit(&mut probs[idx as usize], bit);
        idx = (idx << 1) | bit;
    }
}

fn dist_special_encode(
    rc: &mut RangeEncoder,
    probs: &mut [u16],
    base_idx: usize,
    num_direct_bits: u32,
    extra: u32,
) {
    let mut idx = base_idx;
    let mut m: u32 = 1;
    for i in 0..num_direct_bits {
        let bit = (extra >> i) & 1;
        rc.encode_bit(&mut probs[idx], bit);
        if bit == 0 {
            idx += m as usize;
            m += m;
        } else {
            m += m;
            idx += m as usize;
        }
    }
}

// ─── price model ──────────────────────────────────────────────────────────
//
// The optimal parser needs the *bit cost* of encoding a given symbol with the
// current probability model. LZMA prices in 1/16-bit units: the cost of
// coding a bit against probability `p` is a fixed-point `-log2` of the
// matching probability. We replicate the SDK's `ProbPrices` table.

const PRICE_SHIFT_BITS: u32 = 4;
const PRICE_TABLE_SIZE: usize = (RC_BIT_MODEL_TOTAL >> PRICE_SHIFT_BITS) as usize;

/// Precomputed price table: `prices[p >> 4]` is the cost in 1/16-bit units of
/// coding a 0-bit against probability `p`. Generated the same way as the LZMA
/// SDK's price table (a fixed-point `-log2` approximation).
fn build_prob_prices() -> [u32; PRICE_TABLE_SIZE] {
    let mut prices = [0u32; PRICE_TABLE_SIZE];
    // `kCyclesBits` in the SDK: the squaring loop runs exactly this many times
    // (it equals the price shift, 4 — NOT the model-bit count). Getting this
    // wrong makes `bit_count` overflow the subtraction and yields garbage
    // prices.
    let cycles_bits = PRICE_SHIFT_BITS;
    let mut i: usize = (1usize << PRICE_SHIFT_BITS) >> 1;
    while i < (PRICE_TABLE_SIZE << PRICE_SHIFT_BITS) {
        let mut w = i as u32;
        let mut bit_count = 0u32;
        let mut j = 0;
        while j < cycles_bits {
            w = w.wrapping_mul(w);
            bit_count <<= 1;
            while w >= (1u32 << 16) {
                w >>= 1;
                bit_count += 1;
            }
            j += 1;
        }
        let idx = i >> PRICE_SHIFT_BITS;
        prices[idx] = (RC_BIT_MODEL_TOTAL_BITS << PRICE_SHIFT_BITS) - 15 - bit_count;
        i += 1 << PRICE_SHIFT_BITS;
    }
    prices
}

#[inline]
fn price_bit(prices: &[u32; PRICE_TABLE_SIZE], prob: u16, bit: u32) -> u32 {
    let p = if bit == 0 {
        prob as u32
    } else {
        RC_BIT_MODEL_TOTAL - prob as u32
    };
    prices[(p >> PRICE_SHIFT_BITS) as usize]
}

#[inline]
fn price_bit0(prices: &[u32; PRICE_TABLE_SIZE], prob: u16) -> u32 {
    prices[(prob as u32 >> PRICE_SHIFT_BITS) as usize]
}

#[inline]
fn price_bit1(prices: &[u32; PRICE_TABLE_SIZE], prob: u16) -> u32 {
    prices[((RC_BIT_MODEL_TOTAL - prob as u32) >> PRICE_SHIFT_BITS) as usize]
}

fn bittree_reverse_price(
    prices: &[u32; PRICE_TABLE_SIZE],
    probs: &[u16],
    bits: u32,
    symbol: u32,
) -> u32 {
    let mut total = 0u32;
    let mut idx: u32 = 1;
    for i in 0..bits {
        let bit = (symbol >> i) & 1;
        total += price_bit(prices, probs[idx as usize], bit);
        idx = (idx << 1) | bit;
    }
    total
}

// ─── length coder ────────────────────────────────────────────────────────

struct LengthCoderEnc {
    choice: u16,
    choice2: u16,
    low: Vec<u16>,
    mid: Vec<u16>,
    high: Vec<u16>,
}

impl LengthCoderEnc {
    fn new() -> Self {
        Self {
            choice: PROB_INIT,
            choice2: PROB_INIT,
            low: vec![PROB_INIT; POS_STATES_MAX * LEN_LOW_SYMBOLS],
            mid: vec![PROB_INIT; POS_STATES_MAX * LEN_MID_SYMBOLS],
            high: vec![PROB_INIT; LEN_HIGH_SYMBOLS],
        }
    }

    fn encode(&mut self, rc: &mut RangeEncoder, pos_state: u32, length: u32) {
        if length < LEN_LOW_SYMBOLS as u32 {
            rc.encode_bit(&mut self.choice, 0);
            let base = (pos_state as usize) * LEN_LOW_SYMBOLS;
            let probs = &mut self.low[base..base + LEN_LOW_SYMBOLS];
            bittree_encode(rc, probs, LEN_LOW_BITS, length);
        } else if length < (LEN_LOW_SYMBOLS + LEN_MID_SYMBOLS) as u32 {
            rc.encode_bit(&mut self.choice, 1);
            rc.encode_bit(&mut self.choice2, 0);
            let base = (pos_state as usize) * LEN_MID_SYMBOLS;
            let probs = &mut self.mid[base..base + LEN_MID_SYMBOLS];
            bittree_encode(rc, probs, LEN_MID_BITS, length - LEN_LOW_SYMBOLS as u32);
        } else {
            rc.encode_bit(&mut self.choice, 1);
            rc.encode_bit(&mut self.choice2, 1);
            bittree_encode(
                rc,
                &mut self.high,
                LEN_HIGH_BITS,
                length - (LEN_LOW_SYMBOLS + LEN_MID_SYMBOLS) as u32,
            );
        }
    }
}

// ─── encoder core ────────────────────────────────────────────────────────

pub(crate) struct LzmaEncCore {
    is_match: Box<[u16; STATES * POS_STATES_MAX]>,
    is_rep: Box<[u16; STATES]>,
    is_rep0: Box<[u16; STATES]>,
    is_rep1: Box<[u16; STATES]>,
    is_rep2: Box<[u16; STATES]>,
    is_rep0_long: Box<[u16; STATES * POS_STATES_MAX]>,
    dist_slot: Box<[u16; DIST_STATES * DIST_SLOTS]>,
    dist_special: Box<[u16; FULL_DISTANCES]>,
    dist_align: Box<[u16; ALIGN_SIZE]>,
    lit: Vec<u16>,

    len_coder: LengthCoderEnc,
    rep_len_coder: LengthCoderEnc,

    state: usize,
    rep0: u32,
    rep1: u32,
    rep2: u32,
    rep3: u32,

    pos_mask: u32,
    lit_pos_mask: u32,
    lc: u32,

    pub(crate) rc: RangeEncoder,

    pub(crate) output_pos: u64,
}

impl LzmaEncCore {
    pub(crate) fn new() -> Self {
        let lit_size = 0x300_usize << (ENC_LC + ENC_LP);
        Self {
            is_match: Box::new([PROB_INIT; STATES * POS_STATES_MAX]),
            is_rep: Box::new([PROB_INIT; STATES]),
            is_rep0: Box::new([PROB_INIT; STATES]),
            is_rep1: Box::new([PROB_INIT; STATES]),
            is_rep2: Box::new([PROB_INIT; STATES]),
            is_rep0_long: Box::new([PROB_INIT; STATES * POS_STATES_MAX]),
            dist_slot: Box::new([PROB_INIT; DIST_STATES * DIST_SLOTS]),
            dist_special: Box::new([PROB_INIT; FULL_DISTANCES]),
            dist_align: Box::new([PROB_INIT; ALIGN_SIZE]),
            lit: vec![PROB_INIT; lit_size],
            len_coder: LengthCoderEnc::new(),
            rep_len_coder: LengthCoderEnc::new(),
            state: 0,
            rep0: 0,
            rep1: 0,
            rep2: 0,
            rep3: 0,
            pos_mask: (1u32 << ENC_PB) - 1,
            lit_pos_mask: (1u32 << ENC_LP) - 1,
            lc: ENC_LC,
            rc: RangeEncoder::new(),
            output_pos: 0,
        }
    }

    fn pos_state(&self) -> u32 {
        (self.output_pos as u32) & self.pos_mask
    }

    /// Reset the LZMA *state* for a new continued chunk: re-initialise every
    /// probability table, the LZMA state, the four rep distances, and a fresh
    /// range coder — but deliberately keep `output_pos` running so the
    /// `pos_state` derivation stays continuous across chunks (matching the
    /// decoder, whose `output_pos` only resets on a dictionary reset, not a
    /// state reset). The LZ history (match finder) is owned outside the core and
    /// is likewise preserved, so matches in this chunk can reference data from
    /// earlier chunks. This is the encoder counterpart of the LZMA2 `0xC0`
    /// "reset state + new props, dictionary continues" control byte.
    #[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
    pub(crate) fn reset_state_keep_pos(&mut self) {
        self.is_match.fill(PROB_INIT);
        self.is_rep.fill(PROB_INIT);
        self.is_rep0.fill(PROB_INIT);
        self.is_rep1.fill(PROB_INIT);
        self.is_rep2.fill(PROB_INIT);
        self.is_rep0_long.fill(PROB_INIT);
        self.dist_slot.fill(PROB_INIT);
        self.dist_special.fill(PROB_INIT);
        self.dist_align.fill(PROB_INIT);
        self.lit.fill(PROB_INIT);
        self.len_coder = LengthCoderEnc::new();
        self.rep_len_coder = LengthCoderEnc::new();
        self.state = 0;
        self.rep0 = 0;
        self.rep1 = 0;
        self.rep2 = 0;
        self.rep3 = 0;
        self.rc = RangeEncoder::new();
    }

    /// Reset **only** the range coder for a continued chunk (LZMA2 `0x80`):
    /// the probability model, LZMA `state`, and the four rep distances all
    /// carry over, so the adaptive model keeps warming across chunk boundaries
    /// exactly as native `xz` does. Each LZMA2 chunk is still an independently
    /// range-coded blob (its own 5-byte init + flush), so the range coder alone
    /// must start fresh; `output_pos` is likewise left running.
    #[cfg_attr(not(any(feature = "xz", feature = "lzma2")), allow(dead_code))]
    pub(crate) fn reset_range_coder(&mut self) {
        self.rc = RangeEncoder::new();
    }

    fn encode_literal_full(&mut self, byte: u8, prev_byte: u8, match_byte: Option<u8>) {
        let lp_state = ((self.output_pos as u32) & self.lit_pos_mask) << self.lc;
        let prev_high = (prev_byte as u32) >> (8 - self.lc);
        let probs_idx = (lp_state + prev_high) as usize * 0x300;
        let probs = &mut self.lit[probs_idx..probs_idx + 0x300];

        let mut symbol: u32 = 1;
        let target = byte as u32;
        match match_byte {
            Some(mb) => {
                let mut match_byte_w = mb as u32;
                let mut mismatched = false;
                let mut i: i32 = 8;
                while symbol < 0x100 {
                    i -= 1;
                    let bit = (target >> i) & 1;
                    match_byte_w <<= 1;
                    let match_bit = match_byte_w & 0x100;
                    if !mismatched {
                        let idx = (0x100 + match_bit + symbol) as usize;
                        rc_encode_bit(&mut self.rc, &mut probs[idx], bit);
                        symbol = (symbol << 1) | bit;
                        if (match_bit >> 8) != bit {
                            mismatched = true;
                        }
                    } else {
                        rc_encode_bit(&mut self.rc, &mut probs[symbol as usize], bit);
                        symbol = (symbol << 1) | bit;
                    }
                }
            }
            None => {
                let mut i: i32 = 8;
                while symbol < 0x100 {
                    i -= 1;
                    let bit = (target >> i) & 1;
                    rc_encode_bit(&mut self.rc, &mut probs[symbol as usize], bit);
                    symbol = (symbol << 1) | bit;
                }
            }
        }
    }

    /// Price of coding the literal `byte` at output offset `out_pos` with the
    /// given previous byte, optional match byte (rep0 byte), and literal
    /// state. Reads the live `lit` probabilities (snapshot at call time).
    fn literal_price(
        &self,
        prices: &[u32; PRICE_TABLE_SIZE],
        out_pos: u64,
        byte: u8,
        prev_byte: u8,
        match_byte: Option<u8>,
    ) -> u32 {
        let lp_state = ((out_pos as u32) & self.lit_pos_mask) << self.lc;
        let prev_high = (prev_byte as u32) >> (8 - self.lc);
        let probs_idx = (lp_state + prev_high) as usize * 0x300;
        let probs = &self.lit[probs_idx..probs_idx + 0x300];

        let mut total = 0u32;
        let mut symbol: u32 = 1;
        let target = byte as u32;
        match match_byte {
            Some(mb) => {
                let mut match_byte_w = mb as u32;
                let mut mismatched = false;
                let mut i: i32 = 8;
                while symbol < 0x100 {
                    i -= 1;
                    let bit = (target >> i) & 1;
                    match_byte_w <<= 1;
                    let match_bit = match_byte_w & 0x100;
                    if !mismatched {
                        let idx = (0x100 + match_bit + symbol) as usize;
                        total += price_bit(prices, probs[idx], bit);
                        symbol = (symbol << 1) | bit;
                        if (match_bit >> 8) != bit {
                            mismatched = true;
                        }
                    } else {
                        total += price_bit(prices, probs[symbol as usize], bit);
                        symbol = (symbol << 1) | bit;
                    }
                }
            }
            None => {
                let mut i: i32 = 8;
                while symbol < 0x100 {
                    i -= 1;
                    let bit = (target >> i) & 1;
                    total += price_bit(prices, probs[symbol as usize], bit);
                    symbol = (symbol << 1) | bit;
                }
            }
        }
        total
    }

    fn encode_distance(&mut self, length: u32, distance: u32) {
        let dist_state_idx =
            (length.min(DIST_STATES as u32 + MATCH_LEN_MIN - 1) - MATCH_LEN_MIN) as usize;
        let slot = get_dist_slot(distance);
        let slot_base = dist_state_idx * DIST_SLOTS;
        let probs = &mut self.dist_slot[slot_base..slot_base + DIST_SLOTS];
        bittree_encode(&mut self.rc, probs, DIST_SLOT_BITS, slot);

        if slot < DIST_MODEL_START {
            return;
        }

        let num_direct_bits = (slot >> 1) - 1;
        let base = (2 | (slot & 1)) << num_direct_bits;
        let extra = distance.wrapping_sub(base);

        if slot < DIST_MODEL_END {
            let base_idx = base as usize + 1;
            dist_special_encode(
                &mut self.rc,
                self.dist_special.as_mut_slice(),
                base_idx,
                num_direct_bits,
                extra,
            );
        } else {
            let direct_count = num_direct_bits - ALIGN_BITS;
            let direct = extra >> ALIGN_BITS;
            self.rc.encode_direct_bits(direct, direct_count);
            let align = extra & (ALIGN_SIZE as u32 - 1);
            bittree_reverse_encode(
                &mut self.rc,
                self.dist_align.as_mut_slice(),
                ALIGN_BITS,
                align,
            );
        }
    }

    /// Emit the literal at absolute position `pos`, reading bytes from the
    /// sliding window `win` (whose first byte is absolute offset `base`).
    fn emit_literal(&mut self, win: &[u8], base: u64, pos: u64) {
        let pos_state = self.pos_state();
        let idx = self.state * POS_STATES_MAX + pos_state as usize;
        rc_encode_bit(&mut self.rc, &mut self.is_match[idx], 0);

        let i = (pos - base) as usize;
        let prev_byte = if i > 0 { win[i - 1] } else { 0 };
        let match_byte = if self.state < LIT_STATES {
            None
        } else {
            let d = self.rep0 as usize + 1;
            if d <= i { Some(win[i - d]) } else { None }
        };
        self.encode_literal_full(win[i], prev_byte, match_byte);

        self.state = state_after_literal(self.state);
        self.output_pos += 1;
    }

    fn emit_match(&mut self, distance: u32, length: u32) {
        let pos_state = self.pos_state();
        let is_match_idx = self.state * POS_STATES_MAX + pos_state as usize;
        rc_encode_bit(&mut self.rc, &mut self.is_match[is_match_idx], 1);
        rc_encode_bit(&mut self.rc, &mut self.is_rep[self.state], 0);

        let len_sym = length - MATCH_LEN_MIN;
        encode_len(&mut self.len_coder, &mut self.rc, pos_state, len_sym);
        self.encode_distance(length, distance);

        self.rep3 = self.rep2;
        self.rep2 = self.rep1;
        self.rep1 = self.rep0;
        self.rep0 = distance;
        self.state = state_after_match(self.state);
        self.output_pos += length as u64;
    }

    fn emit_short_rep(&mut self) {
        let pos_state = self.pos_state();
        let is_match_idx = self.state * POS_STATES_MAX + pos_state as usize;
        rc_encode_bit(&mut self.rc, &mut self.is_match[is_match_idx], 1);
        rc_encode_bit(&mut self.rc, &mut self.is_rep[self.state], 1);
        rc_encode_bit(&mut self.rc, &mut self.is_rep0[self.state], 0);
        rc_encode_bit(&mut self.rc, &mut self.is_rep0_long[is_match_idx], 0);

        self.state = state_after_short_rep(self.state);
        self.output_pos += 1;
    }

    fn emit_long_rep(&mut self, rep_idx: u32, length: u32) {
        let pos_state = self.pos_state();
        let is_match_idx = self.state * POS_STATES_MAX + pos_state as usize;
        rc_encode_bit(&mut self.rc, &mut self.is_match[is_match_idx], 1);
        rc_encode_bit(&mut self.rc, &mut self.is_rep[self.state], 1);

        match rep_idx {
            0 => {
                rc_encode_bit(&mut self.rc, &mut self.is_rep0[self.state], 0);
                rc_encode_bit(&mut self.rc, &mut self.is_rep0_long[is_match_idx], 1);
            }
            1 => {
                rc_encode_bit(&mut self.rc, &mut self.is_rep0[self.state], 1);
                rc_encode_bit(&mut self.rc, &mut self.is_rep1[self.state], 0);
            }
            2 => {
                rc_encode_bit(&mut self.rc, &mut self.is_rep0[self.state], 1);
                rc_encode_bit(&mut self.rc, &mut self.is_rep1[self.state], 1);
                rc_encode_bit(&mut self.rc, &mut self.is_rep2[self.state], 0);
            }
            _ => {
                rc_encode_bit(&mut self.rc, &mut self.is_rep0[self.state], 1);
                rc_encode_bit(&mut self.rc, &mut self.is_rep1[self.state], 1);
                rc_encode_bit(&mut self.rc, &mut self.is_rep2[self.state], 1);
            }
        }
        let len_sym = length - MATCH_LEN_MIN;
        let pos_state2 = pos_state;
        encode_len(&mut self.rep_len_coder, &mut self.rc, pos_state2, len_sym);

        match rep_idx {
            0 => {}
            1 => core::mem::swap(&mut self.rep0, &mut self.rep1),
            2 => {
                let d = self.rep2;
                self.rep2 = self.rep1;
                self.rep1 = self.rep0;
                self.rep0 = d;
            }
            _ => {
                let d = self.rep3;
                self.rep3 = self.rep2;
                self.rep2 = self.rep1;
                self.rep1 = self.rep0;
                self.rep0 = d;
            }
        }
        self.state = state_after_rep(self.state);
        self.output_pos += length as u64;
    }

    /// Emit the EOS marker (a new-match packet with distance=0xFFFFFFFF and
    /// length=MATCH_LEN_MIN). The decoder's `decode_distance` returns
    /// 0xFFFFFFFF when slot=63 with maxed-out direct bits; we replicate that
    /// here.
    pub(crate) fn emit_eos_marker(&mut self) {
        let pos_state = self.pos_state();
        let is_match_idx = self.state * POS_STATES_MAX + pos_state as usize;
        rc_encode_bit(&mut self.rc, &mut self.is_match[is_match_idx], 1);
        rc_encode_bit(&mut self.rc, &mut self.is_rep[self.state], 0);
        encode_len(&mut self.len_coder, &mut self.rc, pos_state, 0);

        // Force slot 63 (all-ones). Slot 63 in dist_state 0.
        let slot_base = 0;
        let probs = &mut self.dist_slot[slot_base..slot_base + DIST_SLOTS];
        bittree_encode(&mut self.rc, probs, DIST_SLOT_BITS, (DIST_SLOTS as u32) - 1);
        // num_direct_bits for slot 63: (63 >> 1) - 1 = 30. direct_count =
        // 30 - 4 = 26. The "extra" portion that makes the distance come out
        // 0xFFFFFFFF is all-ones.
        let num_direct_bits = ((DIST_SLOTS as u32 - 1) >> 1) - 1;
        let direct_count = num_direct_bits - ALIGN_BITS;
        // Upper bits = all ones (26 bits), low align bits = all ones (4 bits).
        let upper = (1u32 << direct_count) - 1;
        self.rc.encode_direct_bits(upper, direct_count);
        bittree_reverse_encode(
            &mut self.rc,
            self.dist_align.as_mut_slice(),
            ALIGN_BITS,
            (ALIGN_SIZE as u32) - 1,
        );
    }
}

/// Bit prices of the per-decision flags, read straight off the model. The
/// optimal parser holds the core immutably for a whole window, so these are
/// the prices the window's decisions will be coded at (until the window is
/// committed and replayed).
struct PriceSnapshot<'a> {
    core: &'a LzmaEncCore,
    prices: &'a [u32; PRICE_TABLE_SIZE],
}

impl PriceSnapshot<'_> {
    #[inline]
    fn bit(&self, prob: u16, bit: u32) -> u32 {
        price_bit(self.prices, prob, bit)
    }

    #[inline]
    fn is_match(&self, idx: usize, bit: u32) -> u32 {
        self.bit(self.core.is_match[idx], bit)
    }

    #[inline]
    fn is_rep(&self, state: usize, bit: u32) -> u32 {
        self.bit(self.core.is_rep[state], bit)
    }

    #[inline]
    fn is_rep0(&self, state: usize, bit: u32) -> u32 {
        self.bit(self.core.is_rep0[state], bit)
    }

    #[inline]
    fn is_rep0_long(&self, idx: usize, bit: u32) -> u32 {
        self.bit(self.core.is_rep0_long[idx], bit)
    }

    /// Price of the rep-flag prefix selecting rep index `rep_idx` from `state`
    /// (the `is_rep`=1 bit plus the rep0/rep1/rep2 selector bits, but NOT the
    /// length and NOT the is_rep0_long bit for rep0).
    fn rep_choice_price(&self, state: usize, rep_idx: u32) -> u32 {
        let c = self.core;
        let mut p = self.is_rep(state, 1);
        match rep_idx {
            0 => p += self.is_rep0(state, 0),
            1 => p += self.is_rep0(state, 1) + self.bit(c.is_rep1[state], 0),
            2 => {
                p += self.is_rep0(state, 1)
                    + self.bit(c.is_rep1[state], 1)
                    + self.bit(c.is_rep2[state], 0)
            }
            _ => {
                p += self.is_rep0(state, 1)
                    + self.bit(c.is_rep1[state], 1)
                    + self.bit(c.is_rep2[state], 1)
            }
        }
        p
    }
}

fn rc_encode_bit(rc: &mut RangeEncoder, prob: &mut u16, bit: u32) {
    rc.encode_bit(prob, bit);
}
fn encode_len(lc: &mut LengthCoderEnc, rc: &mut RangeEncoder, pos_state: u32, len_sym: u32) {
    lc.encode(rc, pos_state, len_sym);
}

fn get_dist_slot(distance: u32) -> u32 {
    if distance < DIST_MODEL_START {
        return distance;
    }
    let n = 31 - distance.leading_zeros();
    2 * n + ((distance >> (n - 1)) & 1)
}

// ─── match finder ────────────────────────────────────────────────────────

// ─── rep-match helpers ───────────────────────────────────────────────────

/// Length of a repeat match at absolute `pos` against 0-based LZ distance
/// `dist`, reading from the sliding window `win` (first byte = absolute `base`).
///
/// A distance reaching before `base` is unusable: during normal streaming the
/// window keeps at least `dict_size` bytes of history (so this only rejects
/// what the dictionary could not hold anyway), and after a dictionary reset
/// `base` is the reset point, which no match may cross.
fn rep_match_len(win: &[u8], base: u64, pos: u64, dist: u32) -> u32 {
    let d = dist as usize + 1;
    let pi = (pos - base) as usize;
    if d > pi {
        return 0;
    }
    let max_len = MAX_MATCH_LEN.min((win.len() - pi) as u32) as usize;
    match_len_at(win, pi - d, pi, max_len)
}

// ─── parse decision replay ────────────────────────────────────────────────

/// One parser decision, replayed through the real (probability-updating)
/// emit functions after the optimal parse has chosen it.
#[derive(Clone, Copy)]
enum Decision {
    Literal,
    /// New match: `(distance0based, length)`.
    Match(u32, u32),
    /// Long rep: `(rep_index, length)`.
    Rep(u32, u32),
    ShortRep,
}

// ─── optimal parser ────────────────────────────────────────────────────────

/// A node in the optimum DP buffer. `price` is the cheapest known cost (in
/// 1/16-bit units) to reach this input offset; the back-pointer fields encode
/// the decision that produced the cheapest arrival.
#[derive(Clone, Copy)]
struct OptNode {
    price: u32,
    /// Offset of the previous node this arrival came from.
    prev_pos: u32,
    /// Decision taken from `prev_pos` to here.
    decision: Decision,
}

/// The LZ state and rep distances at a node of the optimum buffer, derived
/// from its predecessor's and its decision once the node is visited (its
/// cheapest arrival is then final), rather than written with every arrival.
#[derive(Clone, Copy)]
struct NodeState {
    state: usize,
    reps: [u32; 4],
}

const INFINITY_PRICE: u32 = u32::MAX;

/// Scratch buffers for the optimal parser.
struct Optimizer {
    opt: Vec<OptNode>,
    st: Vec<NodeState>,
    matches: Vec<(u32, u32)>,
    decisions: Vec<Decision>,
}

impl Optimizer {
    fn new(window: usize) -> Self {
        let cap = window + MAX_MATCH_LEN as usize + 2;
        Self {
            opt: vec![
                OptNode {
                    price: INFINITY_PRICE,
                    prev_pos: 0,
                    decision: Decision::Literal,
                };
                cap
            ],
            st: vec![
                NodeState {
                    state: 0,
                    reps: [0; 4],
                };
                cap
            ],
            matches: Vec::with_capacity(64),
            decisions: Vec::with_capacity(window + 1),
        }
    }
}

/// Prices of every symbol of a `bits`-bit tree over `probs` (index 1 is the
/// root), plus `add`, into `out[..1 << bits]`: one pass down the tree, each
/// node's price being its parent's plus one bit, instead of a walk from the
/// root per symbol.
fn fill_tree_prices(
    prices: &[u32; PRICE_TABLE_SIZE],
    probs: &[u16],
    bits: u32,
    add: u32,
    out: &mut [u32],
) {
    let n = 1usize << bits;
    // `acc[i]`: price of reaching node `i` (`1..2n`).
    let mut acc = [0u32; 2 * LEN_HIGH_SYMBOLS];
    acc[1] = add;
    for i in 1..n {
        let p = probs[i];
        acc[2 * i] = acc[i] + price_bit0(prices, p);
        acc[2 * i + 1] = acc[i] + price_bit1(prices, p);
    }
    out[..n].copy_from_slice(&acc[n..2 * n]);
}

/// Fill `row[len_sym]` with the price of every length symbol `0..LEN_SYMBOLS`
/// for the given length coder and `pos_state`: the choice bits plus the
/// low/mid/high bit-tree price of each symbol. The optimal parser indexes the
/// same `(pos_state, len)` cell many times per window, so one row build
/// replaces hundreds of repeated bit-tree walks. `high` holds the high-tree
/// part, which does not depend on `pos_state` (see [`LenPriceCache`]).
fn fill_len_row(
    row: &mut [u32; LEN_SYMBOLS],
    lc: &LengthCoderEnc,
    prices: &[u32; PRICE_TABLE_SIZE],
    pos_state: u32,
    high: &[u32; LEN_HIGH_SYMBOLS],
) {
    let c0 = price_bit0(prices, lc.choice);
    let c1 = price_bit1(prices, lc.choice);
    let c2_0 = price_bit0(prices, lc.choice2);

    let low_base = pos_state as usize * LEN_LOW_SYMBOLS;
    let low = &lc.low[low_base..low_base + LEN_LOW_SYMBOLS];
    fill_tree_prices(prices, low, LEN_LOW_BITS, c0, &mut row[..LEN_LOW_SYMBOLS]);

    let mid_base = pos_state as usize * LEN_MID_SYMBOLS;
    let mid = &lc.mid[mid_base..mid_base + LEN_MID_SYMBOLS];
    fill_tree_prices(
        prices,
        mid,
        LEN_MID_BITS,
        c1 + c2_0,
        &mut row[LEN_LOW_SYMBOLS..LEN_LOW_SYMBOLS + LEN_MID_SYMBOLS],
    );

    row[LEN_LOW_SYMBOLS + LEN_MID_SYMBOLS..].copy_from_slice(high);
}

/// The high-tree part of a length coder's symbol prices (with the two choice
/// bits that lead to it), shared by every `pos_state`.
fn fill_len_high(
    out: &mut [u32; LEN_HIGH_SYMBOLS],
    lc: &LengthCoderEnc,
    prices: &[u32; PRICE_TABLE_SIZE],
) {
    let pref = price_bit1(prices, lc.choice) + price_bit1(prices, lc.choice2);
    fill_tree_prices(prices, &lc.high, LEN_HIGH_BITS, pref, out);
}

/// Per-window cache of length-symbol prices, one row per `pos_state`, built
/// lazily on first use. Valid only while the live length-coder probabilities
/// are frozen — i.e. within a single `parse_window`, where `core` is borrowed
/// immutably. `reset` invalidates every row at the start of each window.
struct LenPriceCache {
    match_len: Box<[[u32; LEN_SYMBOLS]; POS_STATES_MAX]>,
    rep_len: Box<[[u32; LEN_SYMBOLS]; POS_STATES_MAX]>,
    match_valid: [bool; POS_STATES_MAX],
    rep_valid: [bool; POS_STATES_MAX],
    /// High-tree parts of the rows (see [`fill_len_high`]), built with the
    /// first row after a reset.
    match_high: [u32; LEN_HIGH_SYMBOLS],
    rep_high: [u32; LEN_HIGH_SYMBOLS],
    match_high_valid: bool,
    rep_high_valid: bool,
    /// Distance prices, rebuilt with the length rows (see
    /// [`Self::dist_price`]): `[len_state][distance]` for distances below
    /// `FULL_DISTANCES`, the slot part (with the direct bits) per
    /// `[len_state][slot]` and the align bits for the others.
    dist_full: Box<[[u32; FULL_DISTANCES]; DIST_STATES]>,
    dist_slot: Box<[[u32; DIST_SLOTS]; DIST_STATES]>,
    dist_align: [u32; ALIGN_SIZE],
    dist_valid: bool,
}

impl LenPriceCache {
    fn new() -> Self {
        Self {
            match_len: Box::new([[0u32; LEN_SYMBOLS]; POS_STATES_MAX]),
            rep_len: Box::new([[0u32; LEN_SYMBOLS]; POS_STATES_MAX]),
            match_valid: [false; POS_STATES_MAX],
            rep_valid: [false; POS_STATES_MAX],
            match_high: [0; LEN_HIGH_SYMBOLS],
            rep_high: [0; LEN_HIGH_SYMBOLS],
            match_high_valid: false,
            rep_high_valid: false,
            dist_full: Box::new([[0u32; FULL_DISTANCES]; DIST_STATES]),
            dist_slot: Box::new([[0u32; DIST_SLOTS]; DIST_STATES]),
            dist_align: [0u32; ALIGN_SIZE],
            dist_valid: false,
        }
    }

    /// Rebuild the distance price tables from the live model.
    fn fill_dist(&mut self, core: &LzmaEncCore, prices: &[u32; PRICE_TABLE_SIZE]) {
        for (a, cell) in self.dist_align.iter_mut().enumerate() {
            *cell = bittree_reverse_price(prices, &core.dist_align[..], ALIGN_BITS, a as u32);
        }
        for ls in 0..DIST_STATES {
            let probs = &core.dist_slot[ls * DIST_SLOTS..(ls + 1) * DIST_SLOTS];
            let row = &mut self.dist_slot[ls];
            fill_tree_prices(prices, probs, DIST_SLOT_BITS, 0, row);
            for (slot, cell) in row.iter_mut().enumerate().skip(DIST_MODEL_END as usize) {
                *cell += ((slot as u32 >> 1) - 1 - ALIGN_BITS) << PRICE_SHIFT_BITS;
            }
            for d in 0..FULL_DISTANCES as u32 {
                let slot = get_dist_slot(d);
                let mut p = row[slot as usize];
                if slot >= DIST_MODEL_START {
                    let nd = (slot >> 1) - 1;
                    let base = (2 | (slot & 1)) << nd;
                    let extra = d - base;
                    let mut idx = base as usize + 1;
                    let mut m = 1usize;
                    for i in 0..nd {
                        let bit = (extra >> i) & 1;
                        p += price_bit(prices, core.dist_special[idx], bit);
                        if bit == 0 {
                            idx += m;
                            m += m;
                        } else {
                            m += m;
                            idx += m;
                        }
                    }
                }
                self.dist_full[ls][d as usize] = p;
            }
        }
        self.dist_valid = true;
    }

    /// Price of distance `dist` for a match of length `len` (the same as
    /// `LzmaEncCore::distance_price` at the last rebuild).
    #[inline]
    fn dist_price(&self, len: u32, dist: u32) -> u32 {
        let ls = ((len - MATCH_LEN_MIN) as usize).min(DIST_STATES - 1);
        if (dist as usize) < FULL_DISTANCES {
            self.dist_full[ls][dist as usize]
        } else {
            self.dist_slot[ls][get_dist_slot(dist) as usize & (DIST_SLOTS - 1)]
                + self.dist_align[dist as usize & (ALIGN_SIZE - 1)]
        }
    }

    /// Invalidate all rows; call once per `parse_window` before reuse.
    fn reset(&mut self) {
        self.match_valid = [false; POS_STATES_MAX];
        self.rep_valid = [false; POS_STATES_MAX];
        self.match_high_valid = false;
        self.rep_high_valid = false;
        self.dist_valid = false;
    }

    /// The match-length price row for `pos_state`, built if needed.
    #[inline]
    fn match_row(
        &mut self,
        core: &LzmaEncCore,
        prices: &[u32; PRICE_TABLE_SIZE],
        pos_state: u32,
    ) -> &[u32; LEN_SYMBOLS] {
        let ps = pos_state as usize;
        if !self.match_valid[ps] {
            if !self.match_high_valid {
                fill_len_high(&mut self.match_high, &core.len_coder, prices);
                self.match_high_valid = true;
            }
            fill_len_row(
                &mut self.match_len[ps],
                &core.len_coder,
                prices,
                pos_state,
                &self.match_high,
            );
            self.match_valid[ps] = true;
        }
        &self.match_len[ps]
    }

    /// The rep-length price row for `pos_state`, built if needed.
    #[inline]
    fn rep_row(
        &mut self,
        core: &LzmaEncCore,
        prices: &[u32; PRICE_TABLE_SIZE],
        pos_state: u32,
    ) -> &[u32; LEN_SYMBOLS] {
        let ps = pos_state as usize;
        if !self.rep_valid[ps] {
            if !self.rep_high_valid {
                fill_len_high(&mut self.rep_high, &core.rep_len_coder, prices);
                self.rep_high_valid = true;
            }
            fill_len_row(
                &mut self.rep_len[ps],
                &core.rep_len_coder,
                prices,
                pos_state,
                &self.rep_high,
            );
            self.rep_valid[ps] = true;
        }
        &self.rep_len[ps]
    }
}

/// Compute the price of a literal at absolute `pos` given the encoder's live
/// state, reading bytes from the sliding window `win` (first byte = `base`).
#[allow(clippy::too_many_arguments)]
fn literal_price_at(
    core: &LzmaEncCore,
    prices: &[u32; PRICE_TABLE_SIZE],
    snap: &PriceSnapshot<'_>,
    win: &[u8],
    base: u64,
    pos: u64,
    out_pos: u64,
    state: usize,
    rep0: u32,
) -> u32 {
    let pos_state = (out_pos as u32) & core.pos_mask;
    let im_idx = state * POS_STATES_MAX + pos_state as usize;
    let i = (pos - base) as usize;
    let prev_byte = if i > 0 { win[i - 1] } else { 0 };
    let match_byte = if state < LIT_STATES {
        None
    } else {
        let d = rep0 as usize + 1;
        if d <= i { Some(win[i - d]) } else { None }
    };
    snap.is_match(im_idx, 0) + core.literal_price(prices, out_pos, win[i], prev_byte, match_byte)
}

/// Greedy/lazy parse — used by the lowest levels where speed matters most and
/// the optimal-parse overhead isn't worth it.
///
/// Encodes `input[pos_start..pos_end]`. Match finding may reference any earlier
/// position in `input` (the LZ history is the whole buffer up to `pos`), but
/// emitted match/rep lengths are clamped so the parse stops exactly at
/// `pos_end` — this lets a continuous encoder slice the output into chunks
/// without ever crossing a chunk's uncompressed-size boundary.
/// Returns the position reached (`<= pos_end`). Stops early — at a packet
/// boundary — once the range-coded output reaches `comp_cap` bytes, so the
/// caller can keep every LZMA2 chunk's compressed body under the 16-bit
/// `comp_size` field while still packing a large uncompressed span into one
/// chunk when the data compresses well.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_greedy(
    core: &mut LzmaEncCore,
    hc: &mut HashChain,
    win: &[u8],
    base: u64,
    pos_start: u64,
    pos_end: u64,
    dict_size: u32,
    params: EncoderParams,
    comp_cap: usize,
) -> u64 {
    let win_end = base + win.len() as u64;
    let mut pos = pos_start;
    while pos < pos_end {
        // Bytes left until this chunk's boundary; emitted lengths never exceed
        // it so the chunk ends exactly at `pos_end`.
        let cap = (pos_end - pos).min(u32::MAX as u64) as u32;
        let rep_lens = [
            rep_match_len(win, base, pos, core.rep0).min(cap),
            rep_match_len(win, base, pos, core.rep1).min(cap),
            rep_match_len(win, base, pos, core.rep2).min(cap),
            rep_match_len(win, base, pos, core.rep3).min(cap),
        ];

        let new_match = hc
            .find_longest(
                win,
                base,
                pos,
                dict_size,
                params.max_chain,
                params.nice_match,
            )
            .map(|(l, d)| (l.min(cap), d));

        let best_rep_len = rep_lens.iter().copied().max().unwrap_or(0);
        let best_rep_idx = rep_lens
            .iter()
            .enumerate()
            .max_by_key(|&(_, &l)| l)
            .map(|(i, _)| i as u32)
            .unwrap_or(0);

        let new_match_len = new_match.map(|(l, _)| l).unwrap_or(0);

        let emit_new = new_match_len > best_rep_len && new_match_len >= MATCH_LEN_MIN;
        let emit_rep_long = !emit_new && best_rep_len >= MATCH_LEN_MIN;
        let emit_short_rep = !emit_new && !emit_rep_long && rep_lens[0] >= 1;

        hc.insert(win, base, pos);

        if emit_new {
            let (len, dist) = new_match.unwrap();
            for j in 1..(len as usize) {
                let p = pos + j as u64;
                if p + 3 <= win_end {
                    hc.insert(win, base, p);
                }
            }
            core.emit_match(dist, len);
            pos += len as u64;
        } else if emit_rep_long {
            for j in 1..(best_rep_len as usize) {
                let p = pos + j as u64;
                if p + 3 <= win_end {
                    hc.insert(win, base, p);
                }
            }
            core.emit_long_rep(best_rep_idx, best_rep_len);
            pos += best_rep_len as u64;
        } else if emit_short_rep {
            core.emit_short_rep();
            pos += 1;
        } else {
            core.emit_literal(win, base, pos);
            pos += 1;
        }

        // Cut the chunk here (a clean packet boundary) once its compressed
        // body has grown large enough that continuing risks overrunning the
        // 16-bit comp_size field.
        if core.rc.out.len() >= comp_cap {
            break;
        }
    }
    pos
}

/// Cost-based optimal parse: forward DP over a look-ahead window, committing
/// the cheapest path through the optimum buffer, then replaying decisions
/// through the real (probability-updating) emit functions.
///
/// Encodes `input[pos_start..pos_end]`; matches still reference the whole LZ
/// history before `pos`, but the parse never advances past `pos_end`, so the
/// chunk ends exactly there.
/// Returns the position reached (`<= pos_end`). Stops early — at a committed
/// window boundary — once the range-coded output reaches `comp_cap` bytes (see
/// [`encode_greedy`] for why).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_optimal(
    core: &mut LzmaEncCore,
    bt: &mut BinTree,
    win: &[u8],
    base: u64,
    pos_start: u64,
    pos_end: u64,
    params: EncoderParams,
    comp_cap: usize,
) -> u64 {
    let prob_prices = build_prob_prices();
    let window = params.opt_window as usize;
    let mut opt = Optimizer::new(window);
    let mut lpc = LenPriceCache::new();

    let mut pos = pos_start;
    // The length-price rows in `lpc` are recomputed from the live model only
    // every `LEN_PRICE_REFRESH` committed *decisions*, not every window:
    // early-commit on long matches makes windows as short as a single (long)
    // match decision, so a per-window rebuild of the 272-entry rows never
    // amortises (it dominated the profile). Counting decisions — as the LZMA SDK
    // counts length encodes — makes the refresh interval span many windows on
    // match-heavy input while staying frequent on literal-heavy input, and
    // leaves prices close enough to the live model that the ratio is unchanged.
    const LEN_PRICE_REFRESH: usize = 128;
    let mut since_refresh = LEN_PRICE_REFRESH; // force a build before the first window
    // The distance tables (see `LenPriceCache::dist_price`) are rebuilt
    // sooner, once this many new matches have adapted the distance model.
    const DIST_PRICE_REFRESH: usize = DIST_REFRESH_MATCHES;
    let mut matches_since = 0usize;
    // Refresh the price snapshot once per committed window. Prices drift as
    // the model adapts; refreshing each window keeps them close to the live
    // model without recomputing per byte.
    while pos < pos_end {
        if since_refresh >= LEN_PRICE_REFRESH {
            lpc.reset();
            since_refresh = 0;
            matches_since = 0;
        } else if matches_since >= DIST_PRICE_REFRESH {
            lpc.dist_valid = false;
            matches_since = 0;
        }
        let snap = PriceSnapshot {
            core,
            prices: &prob_prices,
        };
        let parsed = parse_window(
            core,
            bt,
            win,
            base,
            pos,
            pos_end,
            params,
            window,
            &prob_prices,
            &snap,
            &mut opt,
            &mut lpc,
        );
        debug_assert!(parsed > 0);
        // Replay the chosen decisions through the real emit path. `pos`
        // advances by exactly `parsed` bytes.
        replay(core, win, base, pos, &opt.decisions);
        pos += parsed as u64;
        // The parse searched (and so inserted) a prefix of the window; add
        // the positions the chosen matches skipped over.
        bt.skip_to(win, base, pos);
        since_refresh += opt.decisions.len();
        matches_since += opt
            .decisions
            .iter()
            .filter(|d| matches!(d, Decision::Match(..)))
            .count();

        // Cut the chunk at this committed-window boundary once the compressed
        // body is large enough (keeps it under the 16-bit comp_size field).
        if core.rc.out.len() >= comp_cap {
            break;
        }
    }
    pos
}

/// Output offset below which the parser treats the model as cold (see the
/// short-rep transition in [`parse_window`]).
const COLD_START: u64 = 4096;

/// New matches after which the distance price tables are rebuilt.
const DIST_REFRESH_MATCHES: usize = 64;

/// Parse a single look-ahead window starting at `start`. Fills
/// `opt.decisions` with the cheapest sequence of decisions covering the
/// reachable commit boundary, and returns the number of input bytes the
/// decisions consume. The match finder inserts every position it searches,
/// in order; the caller inserts the rest of the committed span afterwards.
#[allow(clippy::too_many_arguments)]
fn parse_window(
    core: &LzmaEncCore,
    bt: &mut BinTree,
    win: &[u8],
    base: u64,
    start: u64,
    pos_end: u64,
    params: EncoderParams,
    window: usize,
    prices: &[u32; PRICE_TABLE_SIZE],
    snap: &PriceSnapshot<'_>,
    opt: &mut Optimizer,
    lpc: &mut LenPriceCache,
) -> usize {
    // `avail` is bounded by the chunk boundary, not the end of input, so the
    // DP never produces a decision that would carry past `pos_end`.
    let avail = usize::try_from(pos_end - start).unwrap_or(usize::MAX);
    let limit = window.min(avail);

    // Initialize node 0 with the encoder's current live state.
    opt.opt[0] = OptNode {
        price: 0,
        prev_pos: 0,
        decision: Decision::Literal,
    };
    opt.st[0] = NodeState {
        state: core.state,
        reps: [core.rep0, core.rep1, core.rep2, core.rep3],
    };
    // Nodes past `inited` hold stale prices from an earlier window; each is
    // reset to "unreached" just before the first transition that can land
    // on it, rather than resetting the whole look-ahead buffer up front
    // (most windows commit after a few hundred bytes, or after one long
    // match, and touch a small fraction of it).
    let mut inited = 0usize;

    // `reached` is the furthest offset we've filled a finite price for.
    let mut reached = 0usize;
    // When a long match is found at some position we stop extending the DP and
    // commit up to that match's end, keeping the committed segment short so the
    // price snapshot stays close to the live model. `None` means run to the
    // window limit.
    let mut commit_end: Option<usize> = None;

    let mut cur = 0usize;
    while cur < limit {
        if let Some(ce) = commit_end
            && cur >= ce
        {
            break;
        }
        // No path crosses `cur` without stopping on it: the decisions up to
        // here are final, so commit them and parse on with prices refreshed
        // from the updated model. (In literal runs this commits byte by byte,
        // the way the LZMA SDK's optimum parser does.)
        if cur > 0 && cur >= reached {
            break;
        }
        if cur > inited || opt.opt[cur].price == INFINITY_PRICE {
            cur += 1;
            continue;
        }
        let node = opt.opt[cur];
        let pos = start + cur as u64;
        let out_pos = core.output_pos + cur as u64;
        if cur > 0 {
            let from = opt.st[node.prev_pos as usize];
            opt.st[cur] = match node.decision {
                Decision::Literal => NodeState {
                    state: state_after_literal(from.state),
                    reps: from.reps,
                },
                Decision::ShortRep => NodeState {
                    state: state_after_short_rep(from.state),
                    reps: from.reps,
                },
                Decision::Match(d, _) => NodeState {
                    state: state_after_match(from.state),
                    reps: [d, from.reps[0], from.reps[1], from.reps[2]],
                },
                Decision::Rep(i, _) => NodeState {
                    state: state_after_rep(from.state),
                    reps: reorder_reps(from.reps, i),
                },
            };
        }
        let NodeState { state, reps } = opt.st[cur];
        let pos_state = (out_pos as u32) & core.pos_mask;
        let im_idx = state * POS_STATES_MAX + pos_state as usize;
        // Longest match (rep or new) seen at this position; drives the
        // early-commit decision below.
        let mut best_here: u32 = 0;

        let rep_lens: [u32; 4] = core::array::from_fn(|i| rep_match_len(win, base, pos, reps[i]));
        let longest = bt.find(win, base, pos, &mut opt.matches);
        let reach = rep_lens
            .iter()
            .copied()
            .filter(|&l| l >= MATCH_LEN_MIN)
            .fold(longest.max(1), u32::max) as usize;
        // At the window's start with nothing but a literal to take — no
        // match, no rep, not even a short rep — the parse is that literal
        // (pricing it would only rank it against nothing). Most positions
        // of incompressible data end here.
        if cur == 0
            && reach == 1
            && !(rep_lens[0] >= 1 && (state >= LIT_STATES || out_pos >= COLD_START))
        {
            opt.decisions.clear();
            opt.decisions.push(Decision::Literal);
            return 1;
        }
        // A long match or rep starts here: the window is committed up to
        // its end (see the early commit below) once this position is done,
        // so of the arrivals this position offers, only the one at that end
        // can be on the chosen path. Offer just those, in the order the
        // full relaxation below would (literal and short rep reach no
        // further than the next byte; then rep0..rep3; then the match whose
        // band covers the length), and stop.
        if reach >= params.nice_len as usize && (cur + reach).min(limit) >= cur + 2 {
            let end = (cur + reach).min(limit);
            let t = (end - cur) as u32;
            if end > inited {
                opt.opt[end].price = INFINITY_PRICE;
            }
            let offer = |opt: &mut Optimizer, price: u32, decision: Decision| {
                if price < opt.opt[end].price {
                    opt.opt[end] = OptNode {
                        price,
                        prev_pos: cur as u32,
                        decision,
                    };
                }
            };
            let pos_state = (out_pos as u32) & core.pos_mask;
            let im_idx = state * POS_STATES_MAX + pos_state as usize;
            let match_flag = snap.is_match(im_idx, 1);
            for rep_idx in 0..4u32 {
                let rlen = rep_lens[rep_idx as usize];
                if rlen < MATCH_LEN_MIN {
                    continue;
                }
                let choice = match_flag + snap.rep_choice_price(state, rep_idx);
                let rep0_long = if rep_idx == 0 {
                    snap.is_rep0_long(im_idx, 1)
                } else {
                    0
                };
                let row = lpc.rep_row(core, prices, pos_state);
                if rlen >= t {
                    let len_price = row[(t - MATCH_LEN_MIN) as usize];
                    let np = node.price.saturating_add(choice + rep0_long + len_price);
                    offer(opt, np, Decision::Rep(rep_idx, t));
                }
            }
            if longest >= MATCH_LEN_MIN {
                let match_choice = match_flag + snap.is_rep(state, 0);
                if !lpc.dist_valid {
                    lpc.fill_dist(core, prices);
                }
                lpc.match_row(core, prices, pos_state);
                let mut prev_len = MATCH_LEN_MIN - 1;
                for mi in 0..opt.matches.len() {
                    let (mlen, mdist) = opt.matches[mi];
                    if prev_len < t && t <= mlen {
                        let len_price =
                            lpc.match_len[pos_state as usize][(t - MATCH_LEN_MIN) as usize];
                        let dist_price = lpc.dist_price(t, mdist);
                        let np = node
                            .price
                            .saturating_add(match_choice + len_price + dist_price);
                        offer(opt, np, Decision::Match(mdist, t));
                        break;
                    }
                    prev_len = mlen;
                }
            }
            reached = reached.max(end);
            commit_end = Some(end);
            break;
        }
        let need = (cur + reach).min(limit);
        while inited < need {
            inited += 1;
            opt.opt[inited].price = INFINITY_PRICE;
        }

        // ── literal transition ──────────────────────────────────────────
        {
            let lp = literal_price_at(core, prices, snap, win, base, pos, out_pos, state, reps[0]);
            let np = node.price.saturating_add(lp);
            let to = cur + 1;
            if to <= limit && np < opt.opt[to].price {
                opt.opt[to] = OptNode {
                    price: np,
                    prev_pos: cur as u32,
                    decision: Decision::Literal,
                };
                if to > reached {
                    reached = to;
                }
            }
        }

        // Base price of choosing "match" (is_match=1).
        let match_flag = snap.is_match(im_idx, 1);

        // ── rep matches (rep0..rep3) ────────────────────────────────────
        for rep_idx in 0..4u32 {
            let rlen = rep_lens[rep_idx as usize];
            if rlen < 1 {
                continue;
            }
            // Short-rep (length 1, rep0 only). While the model is cold, the
            // rep flags' untrained 50/50 probabilities make a short rep
            // straight after a literal look much cheaper than it ends up
            // being; skip that case for the first few KiB.
            if rep_idx == 0 && (state >= LIT_STATES || out_pos >= COLD_START) {
                let sp = match_flag
                    + snap.is_rep(state, 1)
                    + snap.is_rep0(state, 0)
                    + snap.is_rep0_long(im_idx, 0);
                let np = node.price.saturating_add(sp);
                let to = cur + 1;
                if to <= limit && np < opt.opt[to].price {
                    opt.opt[to] = OptNode {
                        price: np,
                        prev_pos: cur as u32,
                        decision: Decision::ShortRep,
                    };
                    if to > reached {
                        reached = to;
                    }
                }
            }
            if rlen < MATCH_LEN_MIN {
                continue;
            }
            if rlen > best_here {
                best_here = rlen;
            }
            let choice = match_flag + snap.rep_choice_price(state, rep_idx);
            let rep0_long = if rep_idx == 0 {
                snap.is_rep0_long(im_idx, 1)
            } else {
                0
            };
            let cap = (limit - cur) as u32;
            let maxr = rlen.min(cap);
            let row = lpc.rep_row(core, prices, pos_state);
            let mut l = MATCH_LEN_MIN;
            while l <= maxr {
                let len_price = row[(l - MATCH_LEN_MIN) as usize];
                let np = node.price.saturating_add(choice + rep0_long + len_price);
                let to = cur + l as usize;
                if np < opt.opt[to].price {
                    opt.opt[to] = OptNode {
                        price: np,
                        prev_pos: cur as u32,
                        decision: Decision::Rep(rep_idx, l),
                    };
                    if to > reached {
                        reached = to;
                    }
                }
                l += 1;
            }
        }

        // ── new matches ─────────────────────────────────────────────────
        if longest >= MATCH_LEN_MIN {
            if longest > best_here {
                best_here = longest;
            }
            let match_choice = match_flag + snap.is_rep(state, 0);
            let cap = (limit - cur) as u32;
            let mut prev_len = MATCH_LEN_MIN - 1;
            if !lpc.dist_valid {
                lpc.fill_dist(core, prices);
            }
            lpc.match_row(core, prices, pos_state);
            let lpc: &LenPriceCache = lpc;
            let row = &lpc.match_len[pos_state as usize];
            let nmatches = opt.matches.len();
            for mi in 0..nmatches {
                let (mlen, mdist) = opt.matches[mi];
                let band_end = mlen.min(cap);
                // The distance price depends on length only through the
                // length→dist-state bucket, which is non-decreasing in length and
                // saturates at `DIST_STATES - 1` (every length ≥ `DIST_STATES +
                // MATCH_LEN_MIN - 1` shares one price). Recompute it only when that
                // bucket actually changes — a band starting at length ≥ 5 (the
                // common case) needs a single dist-slot bittree walk instead of
                // one per length. This recompute was ~20% of the realistic-input
                // profile.
                let mut l = (prev_len + 1).max(MATCH_LEN_MIN);
                let mut dist_state = usize::MAX;
                let mut dist_price = 0u32;
                while l <= band_end {
                    let len_price = row[(l - MATCH_LEN_MIN) as usize];
                    let ds = ((l - MATCH_LEN_MIN) as usize).min(DIST_STATES - 1);
                    if ds != dist_state {
                        dist_price = lpc.dist_price(l, mdist);
                        dist_state = ds;
                    }
                    let np = node
                        .price
                        .saturating_add(match_choice + len_price + dist_price);
                    let to = cur + l as usize;
                    if np < opt.opt[to].price {
                        opt.opt[to] = OptNode {
                            price: np,
                            prev_pos: cur as u32,
                            decision: Decision::Match(mdist, l),
                        };
                        if to > reached {
                            reached = to;
                        }
                    }
                    l += 1;
                }
                prev_len = mlen;
            }
        }

        // Early-commit: once a long match is reachable from this position, the
        // optimal path almost certainly takes it, and there's little value in
        // extending the DP past it with increasingly stale prices. Commit up
        // to its end. This mirrors the SDK's `nice_len` cut-off in GetOptimum.
        if commit_end.is_none() && best_here >= params.nice_len {
            let bounded = (cur + best_here as usize).min(limit);
            commit_end = Some(bounded);
            // The long match from this node already writes the cheapest known
            // arrival at `bounded` (a single match decision). Stop extending the
            // DP now instead of grinding through every position the match spans
            // — on long-match runs (highly repetitive input) that band would
            // otherwise cost O(nice..273) work per covered byte, turning the
            // parse quadratic. Committing the match here matches the SDK's
            // greedy `nice_len` acceptance and leaves ratio essentially
            // unchanged.
            break;
        }

        cur += 1;
    }

    // Commit boundary. If an early long match capped the DP, commit exactly to
    // its end; otherwise commit the furthest reached offset (always `limit`,
    // since literals reach every offset). `max(1)` guards `limit == 0`.
    let end = match commit_end {
        Some(ce) => ce.max(1).min(reached.max(1)),
        None => reached.max(1),
    }
    .min(avail);
    trace_back(opt, end);
    end
}

/// Reorder rep distances for a long rep referencing index `rep_idx`.
fn reorder_reps(reps: [u32; 4], rep_idx: u32) -> [u32; 4] {
    match rep_idx {
        0 => reps,
        1 => [reps[1], reps[0], reps[2], reps[3]],
        2 => [reps[2], reps[0], reps[1], reps[3]],
        _ => [reps[3], reps[0], reps[1], reps[2]],
    }
}

/// Trace back the cheapest path from offset `end` to 0, filling
/// `opt.decisions` in forward order.
fn trace_back(opt: &mut Optimizer, end: usize) {
    opt.decisions.clear();
    let mut cur = end;
    while cur > 0 {
        let node = opt.opt[cur];
        opt.decisions.push(node.decision);
        cur = node.prev_pos as usize;
    }
    opt.decisions.reverse();
}

/// Replay chosen decisions through the real emit path, updating the live
/// probability model.
fn replay(core: &mut LzmaEncCore, win: &[u8], base: u64, start: u64, decisions: &[Decision]) {
    let mut pos = start;
    for &d in decisions {
        match d {
            Decision::Literal => {
                core.emit_literal(win, base, pos);
                pos += 1;
            }
            Decision::ShortRep => {
                core.emit_short_rep();
                pos += 1;
            }
            Decision::Match(dist, len) => {
                core.emit_match(dist, len);
                pos += len as u64;
            }
            Decision::Rep(idx, len) => {
                core.emit_long_rep(idx, len);
                pos += len as u64;
            }
        }
    }
}
