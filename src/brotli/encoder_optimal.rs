//! Iterative, statistics-driven optimal LZ77 parse for the brotli
//! encoder (a zopfli-style forward dynamic program).
//!
//! The greedy parse in `mod.rs` picks one match per position. This module
//! instead computes a least-cost command sequence for a whole meta-block
//! via forward DP, where the per-command bit cost comes from a
//! [`CostModel`]. The model is rebuilt from the *actual* command / literal
//! / distance histograms of the previous pass and the DP is re-run, so the
//! second pass optimises against the data's real statistics — the same
//! distance-reuse feedback loop that gives reference brotli q10/q11 its
//! edge over a single greedy pass.
//!
//! The output is a `Vec<Command>` in exactly the same shape the greedy
//! `lz77_to_commands` produces, so `plan_commands`, the ring-buffer
//! tracking, and the meta-block emitter are all unchanged and the stream
//! stays spec-valid. The chosen commands are re-planned by `plan_commands`
//! against the real distance ring afterwards, so an imperfect ring
//! approximation in the DP costs only a little ratio, never correctness.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use super::encoder_dict::{self, DictIndex};
use super::encoder_iac::{
    COPY_EXTRA, INS_EXTRA, copy_to_code, distance_to_normal_code, ic_command_sym, insert_to_code,
};
use super::encoder_lz77::{FinderParams, MAX_MATCH, MIN_MATCH, TreeFinder, match_len_at};
use super::{Command, CopyKind, DistRing, dictionary};

/// Copies at least this long are taken whole by the forward DP: shorter
/// lengths of the same candidates are not priced and no copy starts
/// inside it. Keeps the DP linear with a small constant on runs and
/// periodic data, where every position would otherwise relax thousands
/// of lengths; splitting such a copy almost never pays.
const LONG_COPY: usize = 256;

/// Entries per insert-length code in [`CostModel::len_cost`].
const LEN_ROW: usize = LONG_COPY + 24;

/// Positions at the end of a periodic copy taken whole that the tree
/// records (see `ParseTables::find_candidates`).
const LONG_COPY_TAIL: usize = 16;

/// Of the other positions inside a copy taken whole, the tree records
/// one in this many (see `ParseTables::find_candidates`).
const LONG_COPY_STRIDE: usize = 16;

/// Shortest copy the parse takes at a distance of the ring: the shortest
/// brotli has. (Copies at other distances are at least `MIN_MATCH`
/// long: short ones rarely pay for their distance.)
const MIN_REP: usize = 2;

/// `log2(x)` for positive, finite `x`, without `std`: `f32::log2` lives in
/// `std` (it calls into libm) and this crate is `no_std`, so using it broke
/// every build of the `brotli` feature without `std`. The exponent comes
/// from the float's bits and `log2` of the mantissa `m ∈ [1, 2)` from the
/// `atanh` series `ln m = 2·(y + y³/3 + y⁵/5 + y⁷/7)`, `y = (m-1)/(m+1) ≤
/// 1/3`, accurate to ~1e-5 bits — far below what the cost model resolves.
pub(crate) fn log2f(x: f32) -> f32 {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0 * y * (1.0 + y2 * (1.0 / 3.0 + y2 * (1.0 / 5.0 + y2 * (1.0 / 7.0))));
    exp as f32 + ln_m * core::f32::consts::LOG2_E
}

/// Per-symbol bit-cost model derived from a histogram. `cost[s]` is the
/// estimated code length (in bits) of symbol `s`.
struct SymCost {
    cost: Vec<f32>,
    /// Cost charged to a symbol that never appeared in the histogram.
    missing: f32,
}

impl SymCost {
    /// Shannon-style cost: `log2(total) - log2(count[s])`, floored at 1
    /// bit (a present symbol cannot be coded in less). Absent symbols get
    /// `log2(total) + 2` so the parse still considers them but pays a
    /// realistic penalty.
    fn from_hist(hist: &[u32]) -> Self {
        let total: u64 = hist.iter().map(|&h| h as u64).sum();
        let len = hist.len();
        if total == 0 {
            let flat = log2f((len as f32).max(2.0));
            return Self {
                cost: vec![flat; len],
                missing: flat,
            };
        }
        let log2_total = log2f(total as f32);
        let mut cost = vec![0.0f32; len];
        for (i, &h) in hist.iter().enumerate() {
            cost[i] = if h == 0 {
                log2_total + 2.0
            } else {
                let c = log2_total - log2f(h as f32);
                if c < 1.0 { 1.0 } else { c }
            };
        }
        Self {
            cost,
            missing: log2_total + 2.0,
        }
    }

    #[inline]
    fn get(&self, sym: usize) -> f32 {
        self.cost.get(sym).copied().unwrap_or(self.missing)
    }
}

/// Bit-cost model for one DP pass.
struct CostModel {
    lit: SymCost,
    dist: SymCost,
    /// `ic[ins_code][copy_code]`: the IC symbol (explicit distance) plus
    /// both lengths' extra bits.
    ic: [[f32; 24]; 24],
    /// For each insert-length code, the IC symbol and the extra bits of a
    /// copy of every length below [`LONG_COPY`], then of each copy-length
    /// code (`LONG_COPY + code`).
    len: Vec<f32>,
    /// The same for a copy at the last distance after fewer than 6
    /// literals (insert code below 8), distance included: the copy codes
    /// below 16 have insert-and-copy symbols that imply the last distance
    /// (no distance symbol follows); longer copies code it as short code 0.
    len_last: Vec<f32>,
}

impl CostModel {
    /// Seed an estimate before any commands have been chosen: literal
    /// costs from the raw byte histogram, command / distance costs flat
    /// (≈ reference brotli's `FastLog2(11)` / `FastLog2(20)` seeds).
    fn estimate(payload: &[u8]) -> Self {
        let mut lit_hist = [0u32; 256];
        for &b in payload {
            lit_hist[b as usize] += 1;
        }
        Self::new(
            SymCost::from_hist(&lit_hist),
            SymCost {
                cost: vec![log2f(11.0); 704],
                missing: log2f(11.0),
            },
            SymCost {
                cost: vec![log2f(20.0); 64],
                missing: log2f(20.0),
            },
        )
    }

    /// Build a model from the histograms of a previous pass's commands.
    fn from_hist(lit_hist: &[u32; 256], cmd_hist: &[u32; 704], dist_hist: &[u32; 64]) -> Self {
        Self::new(
            SymCost::from_hist(lit_hist),
            SymCost::from_hist(cmd_hist),
            SymCost::from_hist(dist_hist),
        )
    }

    fn new(lit: SymCost, cmd: SymCost, dist: SymCost) -> Self {
        let mut ic = [[0.0f32; 24]; 24];
        for (ins_code, row) in ic.iter_mut().enumerate() {
            for (copy_code, c) in row.iter_mut().enumerate() {
                let sym = ic_command_sym(ins_code as u32, copy_code as u32, false);
                *c = cmd.get(sym as usize)
                    + INS_EXTRA[ins_code] as f32
                    + COPY_EXTRA[copy_code] as f32;
            }
        }
        let mut len = Vec::with_capacity(24 * LEN_ROW);
        for row in &ic {
            len.extend((0..LONG_COPY).map(|l| match l {
                0..MIN_REP => f32::INFINITY,
                _ => row[copy_to_code(l as u32).0 as usize],
            }));
            len.extend_from_slice(row);
        }
        let dist0 = dist.get(0);
        let mut len_last = Vec::with_capacity(8 * LEN_ROW);
        for (ins_code, row) in ic.iter().enumerate().take(8) {
            let implied = |copy_code: usize| {
                let sym = ic_command_sym(ins_code as u32, copy_code as u32, true);
                cmd.get(sym as usize) + INS_EXTRA[ins_code] as f32 + COPY_EXTRA[copy_code] as f32
            };
            len_last.extend((0..LONG_COPY).map(|l| match l {
                0..MIN_REP => f32::INFINITY,
                _ => {
                    let cc = copy_to_code(l as u32).0 as usize;
                    if cc < 16 {
                        implied(cc).min(row[cc] + dist0)
                    } else {
                        row[cc] + dist0
                    }
                }
            }));
            len_last.extend((0..24).map(|cc| {
                if cc < 16 {
                    implied(cc).min(row[cc] + dist0)
                } else {
                    row[cc] + dist0
                }
            }));
        }
        Self {
            lit,
            dist,
            ic,
            len,
            len_last,
        }
    }

    /// The length part of the cost of a copy after `ins_code`'s inserts,
    /// by length (see [`Self::len`]).
    #[inline]
    fn len_cost(&self, ins_code: u32) -> &[f32] {
        &self.len[ins_code as usize * LEN_ROW..][..LEN_ROW]
    }

    /// [`Self::len_cost`] of a copy at the last distance, distance
    /// included, for an insert code below 8.
    #[inline]
    fn len_cost_last(&self, ins_code: u32) -> &[f32] {
        &self.len_last[ins_code as usize * LEN_ROW..][..LEN_ROW]
    }
}

/// A DP node: the cheapest way found to encode `payload[..pos]`, `pos`
/// being the node's index, through the last command of that way.
#[derive(Clone, Copy)]
struct Node {
    /// Cost in bits.
    cost: f32,
    /// Literals of the last command: those before its copy, or all of
    /// them so far when it has no copy (yet).
    insert_len: u32,
    /// Bytes the copy consumes (0: no copy), with [`DICT`] set for a
    /// dictionary word: the [`ParseTables::dict`] entry of the position
    /// the copy starts at.
    copy: u32,
    /// Distance of the copy (for a dictionary word, the distance that
    /// codes it).
    dist: u32,
}

/// [`Node::copy`] flag of a dictionary word.
const DICT: u32 = 1 << 31;

impl Node {
    const INF: Node = Node {
        cost: f32::INFINITY,
        insert_len: 0,
        copy: 0,
        dist: 0,
    };

    #[inline(always)]
    fn copy_len(self) -> u32 {
        self.copy & !DICT
    }

    #[inline(always)]
    fn is_dict(self) -> bool {
        self.copy & DICT != 0
    }
}

/// Command bit cost (everything except the literal run, already priced
/// incrementally): IC symbol + insert/copy extra bits + distance symbol +
/// distance extra bits. Takes the insert and copy length *codes*: every
/// length with the same code costs the same.
#[inline]
fn command_cost(
    model: &CostModel,
    ins_code: u32,
    copy_code: u32,
    dcode: u32,
    dextra_bits: u32,
) -> f32 {
    model.ic[ins_code as usize][copy_code as usize]
        + model.dist.get(dcode as usize)
        + dextra_bits as f32
}

/// The optimal parse's tables for one meta-block, kept from one block to
/// the next so that their memory is reused.
#[derive(Default)]
pub(crate) struct ParseTables {
    /// `n + 1` DP nodes.
    nodes: Vec<Node>,
    /// The four last distances (most recent first) of the path to each
    /// node, as the decoder would have them there.
    rings: Vec<[i32; 4]>,
    /// The explicit match candidates of every position, in position order.
    cand: Vec<Cand>,
    /// `cand[cand_off[p]..cand_off[p + 1]]` are position `p`'s.
    cand_off: Vec<u32>,
    /// The dictionary candidates, in position order (most positions have
    /// none).
    dict: Vec<DictCand>,
    /// Literal, command and distance histograms of the last block's
    /// parse, to price the first pass of the next.
    prev_hist: Option<Box<Hists>>,
}

/// Literal, command and distance histograms.
type Hists = ([u32; 256], [u32; 704], [u32; 64]);

impl ParseTables {
    /// Forget the statistics of the last block (new stream).
    pub(crate) fn forget(&mut self) {
        self.prev_hist = None;
    }
}

/// Choices of the optimal parse beyond its finder's.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ParseOptions {
    /// Whether to try the distances next to the last two (short codes 4
    /// to 15) at every position.
    pub(crate) near_reps: bool,
    /// Copies at least this long (at most [`LONG_COPY`]) are taken whole:
    /// no copy starts inside one, and shorter lengths of the same
    /// candidates are not priced.
    pub(crate) take_whole: usize,
}

/// An explicit match candidate.
#[derive(Clone, Copy)]
struct Cand {
    /// Length (17 bits), distance code (bits 17 to 23) and the number of
    /// extra bits of the distance (from bit 24).
    meta: u32,
    dist: u32,
}

impl Cand {
    #[inline(always)]
    fn len(self) -> usize {
        (self.meta & 0x1_FFFF) as usize
    }

    #[inline(always)]
    fn dcode(self) -> u32 {
        (self.meta >> 17) & 0x7F
    }

    #[inline(always)]
    fn dextra_bits(self) -> u32 {
        self.meta >> 24
    }
}

/// A dictionary-match candidate.
#[derive(Clone, Copy)]
struct DictCand {
    /// Position in the block.
    pos: u32,
    distance: u32,
    word_idx: u16,
    dcode: u8,
    dextra_bits: u8,
    emit_len: u8,
    tr_id: u8,
    word_len: u8,
}

/// Run the iterative optimal parse and append the chosen commands to
/// `cmds`. On any internal inconsistency `cmds` is cleared so the caller
/// can fall back to the greedy parse.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimal_parse(
    data: &[u8],
    start: usize,
    tree: &mut TreeFinder,
    tables: &mut ParseTables,
    dict_index: Option<&DictIndex>,
    prev_total_out: u64,
    max_dist: usize,
    ring_start: DistRing,
    iterations: u32,
    finder: FinderParams,
    opts: ParseOptions,
    cmds: &mut Vec<Command>,
    insert_pool: &mut Vec<Vec<u8>>,
) {
    let payload = &data[start..];
    let n = payload.len();
    if n == 0 {
        return;
    }

    // Find every position's match candidates *once*, filling the tree as
    // we go. They don't change between passes (only the cost model
    // does), so the extra passes cost only the DP relaxation.
    tables.find_candidates(
        data,
        start,
        tree,
        dict_index,
        prev_total_out,
        max_dist,
        finder,
        opts.take_whole,
    );

    tables.nodes.clear();
    tables.nodes.resize(n + 1, Node::INF);
    tables.rings.clear();
    tables.rings.resize(n + 1, [0; 4]);

    // The first pass prices commands by the statistics of the previous
    // block's parse when there is one (one pass fewer), else by an
    // estimate.
    let (mut model, passes) = match tables.prev_hist.take() {
        Some(h) if iterations > 1 => (CostModel::from_hist(&h.0, &h.1, &h.2), iterations - 1),
        _ => (CostModel::estimate(payload), iterations.max(1)),
    };
    for iter in 0..passes {
        forward_dp(data, start, max_dist, tables, ring_start, &model, opts);
        if !tables.nodes[n].cost.is_finite() {
            cmds.clear();
            return;
        }
        let h = histogram_path(payload, &tables.nodes, &tables.dict, ring_start);
        if iter + 1 == passes {
            tables.prev_hist = Some(Box::new(h));
            break;
        }
        model = CostModel::from_hist(&h.0, &h.1, &h.2);
    }

    emit_path(payload, &tables.nodes, &tables.dict, cmds, insert_pool);
}

impl ParseTables {
    /// Fill the candidate tables for the block `data[start..]`.
    #[allow(clippy::too_many_arguments)]
    fn find_candidates(
        &mut self,
        data: &[u8],
        start: usize,
        tree: &mut TreeFinder,
        dict_index: Option<&DictIndex>,
        prev_total_out: u64,
        max_dist: usize,
        finder: FinderParams,
        take_whole: usize,
    ) {
        let payload = &data[start..];
        let n = payload.len();
        self.cand.clear();
        self.cand_off.clear();
        self.dict.clear();
        self.cand_off.reserve(n + 1);

        let mut buf = [(0u32, 0u32); 16];
        // Positions before this lie inside a copy of at least `LONG_COPY`
        // bytes, which the parse takes whole (see `forward_dp`): it looks
        // for no copy there, so neither do we. The tree records the last
        // few of those positions, and of the others only every
        // `LONG_COPY_STRIDE`th, or none when that copy is from less than
        // `LONG_COPY` back (`periodic`: a run, or data repeating with a
        // short period): they repeat earlier positions, which later data
        // finds just as well (a little farther back), and a tree insertion
        // costs as much as a search.
        let mut skip_until = 0;
        let mut periodic = false;
        // A position inside such a copy that is looked at all the same
        // (see [`run_starts`]).
        let mut open_at = usize::MAX;
        for p in 0..n {
            self.cand_off.push(self.cand.len() as u32);
            if p < skip_until && p != open_at {
                if p + LONG_COPY_TAIL >= skip_until || (!periodic && p % LONG_COPY_STRIDE == 0) {
                    tree.insert_and_find(data, start + p, finder.max_chain, &mut []);
                }
                continue;
            }
            let first = self.cand.len();
            let cnt = tree.insert_and_find(data, start + p, finder.max_chain, &mut buf);
            for &(clen, cdist) in &buf[..cnt] {
                debug_assert!(clen as usize <= MAX_MATCH);
                if let Some((dcode, ndb, _)) = distance_to_normal_code(cdist) {
                    self.cand.push(Cand {
                        meta: clen | dcode << 17 | ndb << 24,
                        dist: cdist,
                    });
                }
            }
            let mut longest = 0;
            if let Some(c) = self.cand[first..].last() {
                longest = c.len().min(n - p);
                if longest >= take_whole && p != open_at {
                    skip_until = p + longest;
                    periodic = (c.dist as usize) < LONG_COPY;
                    if run_starts(data, start + p) {
                        open_at = p + 1;
                    }
                }
            }
            // A dictionary word is looked for only if it would be longer
            // than the longest match: a copy from the window that long
            // costs less (the words' distances are beyond the window).
            self.dict.extend(dict_candidate(
                payload,
                dict_index,
                prev_total_out,
                max_dist,
                p,
                longest,
            ));
        }
        self.cand_off.push(self.cand.len() as u32);
    }
}

/// The dictionary candidate at `pos` (a dictionary node's copy start has
/// one).
fn dict_at(dict: &[DictCand], pos: usize) -> DictCand {
    let i = dict.partition_point(|d| (d.pos as usize) < pos);
    debug_assert_eq!(dict[i].pos as usize, pos);
    dict[i]
}

/// Compute the single dictionary-match candidate at position `p` longer
/// than `longer_than` bytes, if any.
fn dict_candidate(
    payload: &[u8],
    dict_index: Option<&DictIndex>,
    prev_total_out: u64,
    max_dist: usize,
    p: usize,
    longer_than: usize,
) -> Option<DictCand> {
    let n = payload.len();
    if p + 4 > n {
        return None;
    }
    let min_emit = u32::try_from(longer_than + 1).ok()?.max(4);
    let dm = encoder_dict::find_dict_match(dict_index?, payload, p, min_emit)?;
    let total_out_at_pos: u64 = prev_total_out + p as u64;
    let max_dist: u64 = core::cmp::min(max_dist as u64, total_out_at_pos);
    let wl = dm.word_len as usize;
    let nwords_bits = dictionary::SIZE_BITS_BY_LENGTH[wl] as u32;
    let off = (dm.word_idx as u64) | ((dm.transform_id as u64) << nwords_bits);
    let distance = max_dist + 1 + off;
    if distance == 0 || distance > u32::MAX as u64 {
        return None;
    }
    let (dcode, ndb, _) = distance_to_normal_code(distance as u32)?;
    let emit_len = dm.emit_len as usize;
    if p + emit_len > n {
        return None;
    }
    Some(DictCand {
        pos: p as u32,
        distance: distance as u32,
        word_idx: u16::try_from(dm.word_idx).ok()?,
        dcode: dcode as u8,
        dextra_bits: ndb as u8,
        emit_len: u8::try_from(emit_len).ok().filter(|&l| l > 0)?,
        tr_id: dm.transform_id,
        word_len: dm.word_len,
    })
}

/// One forward DP pass: fill `nodes[1..=n]` with least-cost arrivals,
/// using the precomputed candidates.
fn forward_dp(
    data: &[u8],
    start: usize,
    max_dist: usize,
    tables: &mut ParseTables,
    ring_start: DistRing,
    model: &CostModel,
    opts: ParseOptions,
) {
    let payload = &data[start..];
    let n = payload.len();
    let ParseTables {
        nodes,
        rings,
        cand,
        cand_off,
        dict,
        ..
    } = tables;
    let nodes = &mut nodes[..=n];
    nodes.fill(Node::INF);
    nodes[0] = Node {
        cost: 0.0,
        ..Node::INF
    };

    // The distance part of the cost of the repeat codes 0..=3, and those
    // codes cheapest first (lowest code on ties): the order in which they
    // would win.
    let rep_dist_cost: [f32; 4] = core::array::from_fn(|k| model.dist.get(k));
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| rep_dist_cost[a].total_cmp(&rep_dist_cost[b]));

    // Positions before this lie inside a long copy taken whole (see
    // `LONG_COPY`): only the literal step is relaxed there.
    let mut skip_copies_until = 0usize;
    // A position inside such a copy whose copies are relaxed all the same
    // (see [`run_starts`]).
    let mut open_at = usize::MAX;
    // The first dictionary candidate not at an earlier position.
    let mut next_dict = 0;
    for p in 0..n {
        let here = nodes[p];
        if !here.cost.is_finite() {
            continue;
        }
        // The ring here: that where the last command started, with the
        // distance of its copy pushed (unless it is a dictionary word, or
        // repeats the last distance: short code 0).
        let slots = if p == 0 {
            core::array::from_fn(|k| ring_start.nth_last((k + 1) as u32))
        } else {
            let from = p - here.copy_len() as usize - here.insert_len as usize;
            let r = rings[from];
            if here.copy == 0 || here.is_dict() || here.dist as i32 == r[0] {
                r
            } else {
                [here.dist as i32, r[0], r[1], r[2]]
            }
        };
        rings[p] = slots;

        // The running literal-run length entering position `p` is the
        // accumulated insert for the *next* command. A copy-end node
        // restarts the run at 0; a literal-step node carries its count.
        let run_in = if here.copy == 0 { here.insert_len } else { 0 };

        // (a) Literal step: extend the running insert run by one byte. The
        //     per-literal cost is added incrementally so a copy starting
        //     later pays only its command overhead.
        {
            let lit_c = here.cost + model.lit.get(payload[p] as usize);
            let nx = &mut nodes[p + 1];
            if lit_c < nx.cost {
                *nx = Node {
                    cost: lit_c,
                    insert_len: run_in.wrapping_add(1),
                    copy: 0,
                    dist: 0,
                };
            }
        }

        // The insert run for a copy starting here is whatever literals we
        // have accumulated; its bits are already in `here.cost`.
        let insert_len = run_in;
        let copy_start_cost = here.cost;
        if p < skip_copies_until && p != open_at {
            continue;
        }
        let (ins_code, _, _) = insert_to_code(insert_len);

        // (b) Copy transitions.
        if p + MIN_REP <= n {
            // Repeat-distance match lengths, and whether any copy from
            // here (repeat or explicit) reaches `LONG_COPY`.
            let mut rep_len = [0usize; 4];
            for (rl, &d) in rep_len.iter_mut().zip(&slots) {
                if d <= 0 || d as usize > start + p || d as usize > max_dist {
                    continue;
                }
                let len = match_len_at(data, start + p, d as usize)
                    .min(MAX_MATCH)
                    .min(n - p);
                if len >= MIN_REP {
                    *rl = len;
                }
            }
            let rep_max = rep_len.iter().copied().max().unwrap_or(0);
            let cands = &cand[cand_off[p] as usize..cand_off[p + 1] as usize];
            let explicit_max = cands.last().map_or(0, |c| c.len());
            let longest = rep_max.max(explicit_max.min(MAX_MATCH).min(n - p));
            // A long copy is taken whole: each candidate is relaxed at its
            // full length only, and no copy starts inside the longest one.
            // Enumerating every length of every long candidate at every
            // position costs up to 4 x MAX_MATCH relaxations per byte on
            // runs and periodic data.
            let long = longest >= opts.take_whole;
            if long && p != open_at {
                skip_copies_until = p + longest;
                if run_starts(data, start + p) {
                    open_at = p + 1;
                }
            }

            // Repeat-distance candidates: cheap short codes 0..=3. We try
            // every length from MIN_MATCH up to the match length so the DP
            // can break a long copy when a better-aligned match starts a
            // few bytes in (the key zopfli win over greedy).
            //
            // A copy of a given length costs the IC symbol (the same for
            // every candidate) plus its distance part, so a candidate whose
            // distance part is no cheaper than that of an earlier-relaxed
            // one can only tie or lose at the lengths that one covers;
            // those lengths are skipped (ties keep the earlier arrival
            // anyway).
            //
            // Longest length covered by repeat candidates whose distance
            // part costs at most `c`.
            let rep_cover = |c: f32| -> usize {
                if rep_max == 0 {
                    return 0;
                }
                (0..4)
                    .filter(|&k| rep_dist_cost[k] <= c)
                    .map(|k| rep_len[k])
                    .max()
                    .unwrap_or(0)
            };
            let len_cost = model.len_cost(ins_code);
            let mut covered = MIN_REP - 1;
            for &k in &order {
                let maxl = rep_len[k];
                if maxl <= covered {
                    continue;
                }
                let first = if long { maxl } else { covered + 1 };
                covered = maxl;
                let (base, lc) = if k == 0 && ins_code < 8 {
                    (copy_start_cost, model.len_cost_last(ins_code))
                } else {
                    (copy_start_cost + rep_dist_cost[k], len_cost)
                };
                relax_lens(nodes, p, first, maxl, base, lc, insert_len, slots[k] as u32);
            }

            // Distances next to the last two (short codes 4..=15), at the
            // top quality: they find little.
            if opts.near_reps && !long {
                const NEAR: [(i32, usize); 6] = [(-1, 0), (1, 1), (-2, 2), (2, 3), (-3, 4), (3, 5)];
                for (slot, code0) in [(0usize, 4u32), (1, 10)] {
                    for &(off, k) in &NEAR {
                        let d = slots[slot] + off;
                        if d <= 0 || d as usize > start + p || d as usize > max_dist {
                            continue;
                        }
                        if slots.contains(&d) {
                            continue;
                        }
                        let len = match_len_at(data, start + p, d as usize)
                            .min(MAX_MATCH)
                            .min(n - p);
                        if !(MIN_MATCH..LONG_COPY).contains(&len) {
                            continue;
                        }
                        let dc = model.dist.get((code0 + k as u32) as usize);
                        let first = (rep_cover(dc) + 1).max(MIN_MATCH);
                        if first > len {
                            continue;
                        }
                        relax_lens(
                            nodes,
                            p,
                            first,
                            len,
                            copy_start_cost + dc,
                            len_cost,
                            insert_len,
                            d as u32,
                        );
                    }
                }
            }

            // Explicit matches (precomputed). Candidates have strictly
            // increasing length, each at the closest distance achieving
            // that length. For candidate `j` spanning lengths
            // `(prev_len, len_j]`, that distance is the cheapest available
            // for every length in the band, so we relax all of them.
            //
            // If an explicit distance coincides with a recent ring
            // distance it can be coded as a cheap short code instead of a
            // full distance symbol + extra bits — price it as the cheaper
            // of the two so the DP prefers ring-reusing matches.
            let mut prev_len = MIN_MATCH - 1;
            for &c in cands {
                let maxl = c.len().min(MAX_MATCH).min(n - p);
                if maxl <= prev_len {
                    continue;
                }
                let (dcode, ndb) = (c.dcode(), c.dextra_bits());
                let short = ring_short_code(&slots, c.dist);
                let mut dist_part = model.dist.get(dcode as usize);
                if let Some(sc) = short {
                    dist_part = dist_part.min(model.dist.get(sc as usize));
                }
                let dominated = rep_cover(dist_part);
                let first = if long {
                    maxl
                } else {
                    (prev_len + 1).max(dominated + 1)
                };
                prev_len = maxl;
                if maxl <= dominated {
                    continue;
                }
                // What the distance costs: its code and extra bits, or the
                // short code.
                let mut dist_cost = model.dist.get(dcode as usize) + ndb as f32;
                if let Some(sc) = short {
                    dist_cost = dist_cost.min(model.dist.get(sc as usize));
                }
                let base = copy_start_cost + dist_cost;
                relax_lens(nodes, p, first, maxl, base, len_cost, insert_len, c.dist);
            }
        }

        // (c) Dictionary reference (precomputed).
        while dict.get(next_dict).is_some_and(|d| (d.pos as usize) < p) {
            next_dict += 1;
        }
        if let Some(&dc) = dict.get(next_dict).filter(|d| d.pos as usize == p) {
            let dest = p + dc.emit_len as usize;
            let (copy_code, _, _) = copy_to_code(dc.word_len as u32);
            let cost = copy_start_cost
                + command_cost(
                    model,
                    ins_code,
                    copy_code,
                    dc.dcode as u32,
                    dc.dextra_bits as u32,
                );
            let nd = &mut nodes[dest];
            if cost < nd.cost {
                *nd = Node {
                    cost,
                    insert_len,
                    copy: dc.emit_len as u32 | DICT,
                    dist: dc.distance,
                };
            }
        }
    }
}

/// Whether a run starts at `pos` (`data[pos]` differs from the byte before
/// it and at least the next [`MIN_RUN`] repeat it), where the long copy
/// the parse takes whole is often one from the last run of the same byte,
/// far back: the byte as a literal and the rest of the run copied from one
/// byte back may well cost less, so the parse looks at copies from
/// `pos + 1` too (without taking a long one from there whole).
#[inline]
fn run_starts(data: &[u8], pos: usize) -> bool {
    let b = data[pos];
    pos + MIN_RUN < data.len()
        && data[pos + 1] == b
        && (pos == 0 || data[pos - 1] != b)
        && super::encoder_lz77::match_len_at_cold(data, pos + 1, 1) >= MIN_RUN
}

/// Shortest run [`run_starts`] looks at (after its first byte).
const MIN_RUN: usize = 32;

/// Return the short distance code (0..=15) for `dist` given the ring
/// `slots` (most recent first), or `None` if `dist` needs a full distance
/// symbol. Mirrors `DistRing::try_short_code`.
#[inline]
fn ring_short_code(slots: &[i32; 4], dist: u32) -> Option<u32> {
    let d = dist as i32;
    if let Some(k) = slots.iter().position(|&s| s == d) {
        return Some(k as u32);
    }
    if d <= 0 {
        return None;
    }
    // Codes 4..=9: the last distance -1, +1, -2, +2, -3, +3; 10..=15: the
    // same around the one before (an offset of 0 matched above).
    const NEAR: [u32; 7] = [8, 6, 4, 0, 5, 7, 9];
    let off = d.wrapping_sub(slots[0]).wrapping_add(3) as u32;
    if off < 7 {
        return Some(NEAR[off as usize]);
    }
    let off = d.wrapping_sub(slots[1]).wrapping_add(3) as u32;
    if off < 7 {
        return Some(NEAR[off as usize] + 6);
    }
    None
}

/// Relax the copies from `p` of every length in `first..=last`, all at
/// distance `dist`, costing `base` plus the length's part: `len_cost[len]`
/// ([`CostModel::len_cost`]) below [`LONG_COPY`].
#[allow(clippy::too_many_arguments)]
#[inline]
fn relax_lens(
    nodes: &mut [Node],
    p: usize,
    first: usize,
    last: usize,
    base: f32,
    len_cost: &[f32],
    insert_len: u32,
    dist: u32,
) {
    if last >= LONG_COPY {
        // Only a long copy, taken whole.
        debug_assert_eq!(first, last);
        let (code, _, _) = copy_to_code(last as u32);
        let cost = base + len_cost[LONG_COPY + code as usize];
        relax_one(nodes, p, last, cost, insert_len, dist);
        return;
    }
    for (len, (nd, &lc)) in (first..).zip(
        nodes[p + first..=p + last]
            .iter_mut()
            .zip(&len_cost[first..=last]),
    ) {
        let cost = base + lc;
        if cost < nd.cost {
            *nd = Node {
                cost,
                insert_len,
                copy: len as u32,
                dist,
            };
        }
    }
}

/// Relax the copy of `len` bytes from `p`.
#[inline]
fn relax_one(nodes: &mut [Node], p: usize, len: usize, cost: f32, insert_len: u32, dist: u32) {
    let nd = &mut nodes[p + len];
    if cost < nd.cost {
        *nd = Node {
            cost,
            insert_len,
            copy: len as u32,
            dist,
        };
    }
}

/// Walk the DP back-pointers to recover command boundaries: a list of
/// `(start, end, node)` in forward order.
fn collect_path(payload: &[u8], nodes: &[Node]) -> Option<Vec<(usize, usize, Node)>> {
    let n = payload.len();
    let mut bounds: Vec<(usize, usize, Node)> = Vec::new();
    let mut pos = n;
    let mut guard = 0usize;
    while pos > 0 {
        guard += 1;
        if guard > n + 4 {
            return None;
        }
        let node = nodes[pos];
        if !node.cost.is_finite() {
            return None;
        }
        let span = node.copy_len() as usize + node.insert_len as usize;
        if span == 0 || span > pos {
            return None;
        }
        bounds.push((pos - span, pos, node));
        pos -= span;
    }
    bounds.reverse();
    Some(bounds)
}

/// Tally literal / command / distance histograms for the chosen path so
/// the next iteration can reprice. Resolves distances against the real
/// ring (mirroring `plan_commands`) to get accurate short-code stats.
fn histogram_path(
    payload: &[u8],
    nodes: &[Node],
    dict: &[DictCand],
    ring_start: DistRing,
) -> Hists {
    let mut lit_hist = [0u32; 256];
    let mut cmd_hist = [0u32; 704];
    let mut dist_hist = [0u32; 64];

    let bounds = match collect_path(payload, nodes) {
        Some(b) => b,
        None => return (lit_hist, cmd_hist, dist_hist),
    };

    let mut ring = ring_start;
    for (start, _end, node) in bounds {
        let ins = node.insert_len as usize;
        let copy_start = start + ins;
        for &b in &payload[start..copy_start] {
            lit_hist[b as usize] += 1;
        }
        let (ins_code, _, _) = insert_to_code(ins as u32);
        if node.copy == 0 {
            cmd_hist[ic_command_sym(ins_code, 0, false) as usize] += 1;
            continue;
        }
        let copy_field = if node.is_dict() {
            dict_at(dict, copy_start).word_len as u32
        } else {
            node.copy_len()
        };
        let (copy_code, _, _) = copy_to_code(copy_field);
        if !node.is_dict() && node.dist as i32 == ring.nth_last(1) && ins_code < 8 && copy_code < 16
        {
            // The last distance, implied by the command symbol.
            cmd_hist[ic_command_sym(ins_code, copy_code, true) as usize] += 1;
            continue;
        }
        cmd_hist[ic_command_sym(ins_code, copy_code, false) as usize] += 1;

        if node.is_dict() {
            if let Some((dcode, _, _)) = distance_to_normal_code(node.dist) {
                dist_hist[dcode as usize] += 1;
            }
        } else {
            let d = node.dist;
            if let Some(short) = ring.try_short_code(d) {
                dist_hist[short as usize] += 1;
                if short != 0 {
                    ring.push(d as i32);
                }
            } else if let Some((dcode, _, _)) = distance_to_normal_code(d) {
                dist_hist[dcode as usize] += 1;
                ring.push(d as i32);
            }
        }
    }
    (lit_hist, cmd_hist, dist_hist)
}

/// Materialise the chosen path into `Command`s appended to `cmds`.
fn emit_path(
    payload: &[u8],
    nodes: &[Node],
    dict: &[DictCand],
    cmds: &mut Vec<Command>,
    insert_pool: &mut Vec<Vec<u8>>,
) {
    let bounds = match collect_path(payload, nodes) {
        Some(b) => b,
        None => {
            cmds.clear();
            return;
        }
    };

    for (start, _end, node) in bounds {
        let ins = node.insert_len as usize;
        let copy_start = start + ins;
        let mut buf = insert_pool.pop().unwrap_or_default();
        buf.clear();
        buf.extend_from_slice(&payload[start..copy_start]);
        if node.copy == 0 {
            cmds.push(Command {
                insert: buf,
                copy_len: 0,
                kind: CopyKind::None,
            });
        } else if node.is_dict() {
            let dc = dict_at(dict, copy_start);
            cmds.push(Command {
                insert: buf,
                copy_len: dc.word_len as u32,
                kind: CopyKind::Dict {
                    word_idx: dc.word_idx as u32,
                    transform_id: dc.tr_id,
                    emit_len: node.copy_len(),
                },
            });
        } else {
            cmds.push(Command {
                insert: buf,
                copy_len: node.copy_len(),
                kind: CopyKind::Backref {
                    distance: node.dist,
                },
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::log2f;

    #[test]
    fn log2f_matches_reference() {
        // Reference values (no `std` here, so no `f64::log2` to compare to).
        let cases: [(f32, f32); 10] = [
            (1.0, 0.0),
            (2.0, 1.0),
            (3.0, 1.584_962_5),
            (5.0, 2.321_928),
            (11.0, 3.459_432),
            (20.0, 4.321_928),
            (255.0, 7.994_353_4),
            (704.0, 9.459_432),
            (65_536.0, 16.0),
            (1_000_000.0, 19.931_568),
        ];
        for (x, want) in cases {
            let got = log2f(x);
            assert!((want - got).abs() < 1e-4, "log2({x}) = {got}, want {want}");
        }
    }
}
