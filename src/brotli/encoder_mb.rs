//! Large meta-blocks for qualities 4–11.
//!
//! The parse works through the input 256 KiB at a time; its commands are
//! gathered here, over several of those chunks, into one meta-block of up
//! to a few MiB, which is then entropy coded with what a meta-block
//! allows beyond one prefix code per alphabet (RFC 7932 §6, §7, §9.2):
//!
//! - **Block splitting** (qualities 9–11: it takes time). Each of the three symbol streams (literals,
//!   insert-and-copy commands, distances) is cut into blocks, each of one
//!   of up to 256 *block types* with prefix codes of their own. The cuts
//!   come from a Viterbi pass over the stream that weighs, symbol by
//!   symbol, the cost of every block type's statistics against the cost of
//!   a switch, refined a few times (the types' statistics are taken again
//!   from the blocks found). Similar types are then merged.
//! - **Context modelling.** Every literal is coded with a tree picked by
//!   its block type and the two bytes before it (64 contexts per type);
//!   every distance by its block type and the copy length (4 contexts).
//!   The (type, context) histograms are clustered into at most 256 trees,
//!   and the context maps are sent with zero-run coding and move-to-front.
//! - **Distance parameters.** `NPOSTFIX` and `NDIRECT` are chosen by the
//!   cost of the distances under each: on binaries, where distances are
//!   often multiples of 4 or 8, the postfix bits move the low bits of a
//!   distance from the extra bits into its (entropy-coded) symbol.
//!
//! Fewer, larger meta-blocks also send their prefix codes less often.

use alloc::vec;
use alloc::vec::Vec;

use super::context::{self, ContextMode};
use super::encoder_ctx::{self, NUM_CONTEXTS};
use super::encoder_iac::{copy_to_code, ic_command_sym, insert_to_code};
use super::encoder_optimal::log2f;
use super::{
    BLOCK_LEN_BASE, BLOCK_LEN_EXTRA, BitWriter, CodeTable, Command, CopyKind, DistRing, dictionary,
    emit_prefix_code, pick_huffman_strategy, pick_huffman_strategy_with, write_mlen,
    write_nbltypes,
};

/// A command of a pending meta-block, planned (its codes chosen against
/// the distance ring) but with an explicit distance kept as a distance,
/// to be coded once the distance parameters are known.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MbCmd {
    /// Literals before the copy.
    ins_len: u32,
    /// The copy-length field: the length of a copy, the word length of a
    /// dictionary word; 0 without a copy (only the meta-block's last
    /// command).
    copy_len: u32,
    /// Output bytes the copy produces.
    copy_bytes: u32,
    /// The short code ([`DK_SHORT`]) or the distance ([`DK_EXPLICIT`]).
    dist: u32,
    /// Insert-and-copy symbol.
    ic: u16,
    /// [`DK_NONE`], [`DK_SHORT`] or [`DK_EXPLICIT`].
    dkind: u8,
}

/// No distance is read: the last distance is implied, or there is no copy.
const DK_NONE: u8 = 0;
/// A short (ring) distance code, 0..=15.
const DK_SHORT: u8 = 1;
/// A distance coded by the distance parameters.
const DK_EXPLICIT: u8 = 2;

/// Commands gathered for the next meta-block.
#[derive(Debug, Default)]
pub(crate) struct PendingMb {
    cmds: Vec<MbCmd>,
    /// Buffer position of its first byte.
    pub(crate) start: usize,
    /// Bytes it covers.
    pub(crate) len: usize,
    /// Literals among them.
    pub(crate) literals: usize,
    /// The two bytes before it (the decoder's `p1`, `p2` at its start).
    prev1: u8,
    prev2: u8,
    /// The distance ring at its start, should it go out stored instead.
    pub(crate) ring: Option<DistRing>,
    /// The distance of the last command's copy (0: none, or a dictionary
    /// word).
    last_dist: u32,
}

/// Longest copy a command can make (RFC 7932 §5: copy length code 23).
const MAX_COPY: u64 = 2118 + (1 << 24) - 1;

impl PendingMb {
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn clear(&mut self) {
        self.cmds.clear();
        self.last_dist = 0;
        self.len = 0;
        self.literals = 0;
        self.ring = None;
    }

    /// Append the commands of the chunk `data[start..]` (one parse of
    /// it), choosing their codes as `plan_commands` does and advancing
    /// `ring` the same way. `prev_total_out` is the stream position of
    /// the chunk, `prev1`/`prev2` the two bytes before it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_chunk(
        &mut self,
        cmds: &[Command],
        data: &[u8],
        start: usize,
        ring: &mut DistRing,
        prev_total_out: u64,
        max_dist: usize,
        prev1: u8,
        prev2: u8,
    ) {
        if self.is_empty() {
            self.start = start;
            self.prev1 = prev1;
            self.prev2 = prev2;
            self.ring = Some(*ring);
        }
        debug_assert_eq!(self.start + self.len, start);
        // A copyless command can only end a meta-block: its literals go in
        // front of the next one.
        let mut carry = match self.cmds.last() {
            Some(c) if c.copy_len == 0 => {
                let c = self.cmds.pop().expect("just looked");
                c.ins_len
            }
            _ => 0,
        };
        let mut emitted: u64 = 0;
        for c in cmds {
            let own = c.insert.len() as u32;
            let ins_len = own + carry;
            carry = 0;
            // A copy right after one from the same distance (the parse
            // splits copies at `MAX_MATCH`, and at chunk ends) lengthens it.
            if let CopyKind::Backref { distance } = c.kind
                && ins_len == 0
                && distance == self.last_dist
                && let Some(prev) = self.cmds.last_mut()
                && prev.copy_len == prev.copy_bytes
                && prev.copy_len as u64 + c.copy_len as u64 <= MAX_COPY
            {
                debug_assert_eq!(ring.nth_last(1), distance as i32);
                prev.copy_len += c.copy_len;
                prev.copy_bytes = prev.copy_len;
                let (ins_code, _, _) = insert_to_code(prev.ins_len);
                let (copy_code, _, _) = copy_to_code(prev.copy_len);
                let implied = prev.dkind == DK_NONE && ins_code < 8 && copy_code < 16;
                if prev.dkind == DK_NONE && !implied {
                    // Short code 0, the last distance.
                    prev.dkind = DK_SHORT;
                    prev.dist = 0;
                }
                prev.ic = ic_command_sym(ins_code, copy_code, implied) as u16;
                emitted += c.copy_len as u64;
                continue;
            }
            let (ins_code, _, _) = insert_to_code(ins_len);
            let (copy_len, copy_bytes, dkind, dist, use_last) = match c.kind {
                CopyKind::Backref { distance } => {
                    let (cc, _, _) = copy_to_code(c.copy_len);
                    match ring.try_short_code(distance) {
                        Some(0) if ins_code < 8 && cc < 16 => {
                            (c.copy_len, c.copy_len, DK_NONE, 0, true)
                        }
                        Some(code) => {
                            if code != 0 {
                                ring.push(distance as i32);
                            }
                            (c.copy_len, c.copy_len, DK_SHORT, code, false)
                        }
                        None => {
                            ring.push(distance as i32);
                            (c.copy_len, c.copy_len, DK_EXPLICIT, distance, false)
                        }
                    }
                }
                CopyKind::Dict {
                    word_idx,
                    transform_id,
                    emit_len,
                } => {
                    let at = prev_total_out + emitted + own as u64;
                    let max_dist = (max_dist as u64).min(at);
                    let bits = dictionary::SIZE_BITS_BY_LENGTH[c.copy_len as usize] as u32;
                    let off = (word_idx as u64) | ((transform_id as u64) << bits);
                    let distance = max_dist + 1 + off;
                    debug_assert!(distance <= u32::MAX as u64);
                    (c.copy_len, emit_len, DK_EXPLICIT, distance as u32, false)
                }
                CopyKind::None => (0, 0, DK_NONE, 0, ins_code < 8),
            };
            let copy_code = if copy_len == 0 {
                0
            } else {
                copy_to_code(copy_len).0
            };
            self.cmds.push(MbCmd {
                ins_len,
                copy_len,
                copy_bytes,
                dist,
                ic: ic_command_sym(ins_code, copy_code, use_last) as u16,
                dkind,
            });
            self.literals += own as usize;
            emitted += own as u64 + copy_bytes as u64;
            self.last_dist = match c.kind {
                CopyKind::Backref { distance } => distance,
                _ => 0,
            };
        }
        self.len += emitted as usize;
        debug_assert_eq!(start + emitted as usize, data.len());
    }
}

/// How hard the meta-block coder works.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MbEffort {
    /// Refinement passes of the block splitting (0: no splitting).
    pub(crate) split_iters: u32,
}

/// `(NPOSTFIX, NDIRECT)`: the distance parameters (RFC 7932 §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DistParams {
    postfix: u32,
    direct: u32,
}

/// Largest distance alphabet (`NPOSTFIX` 3, `NDIRECT` 120).
const MAX_DIST_ALPHABET: usize = 16 + 120 + (48 << 3);

impl DistParams {
    /// Size of the distance alphabet.
    fn alphabet(self) -> usize {
        16 + self.direct as usize + (48 << self.postfix)
    }

    /// `(symbol, extra bits, extra value)` of distance `d` (≥ 1).
    #[inline]
    fn code(self, d: u32) -> (u32, u32, u32) {
        if d <= self.direct {
            return (15 + d, 0, 0);
        }
        let x = (d - self.direct - 1) as u64;
        let lcode = (x & ((1 << self.postfix) - 1)) as u32;
        let y = (x >> self.postfix) + 4;
        let nb = 63 - y.leading_zeros() - 1;
        let hbit = ((y >> nb) & 1) as u32;
        let hcode = 2 * (nb - 1) + hbit;
        let extra = (y - ((2 + hbit as u64) << nb)) as u32;
        (
            16 + self.direct + ((hcode << self.postfix) | lcode),
            nb,
            extra,
        )
    }
}

/// Write the pending meta-block `mb` (its bytes are in `data`) and clear
/// it.
pub(crate) fn write_meta_block(
    bw: &mut BitWriter,
    out: &mut Vec<u8>,
    data: &[u8],
    mb: &mut PendingMb,
    is_last: bool,
    effort: MbEffort,
) {
    debug_assert!(!mb.is_empty());
    let cmds = &mb.cmds;
    let start = mb.start;
    // The byte `k` (1 or 2) before buffer position `q` of the meta-block.
    let before = |q: usize, k: usize| -> u8 {
        if q >= start + k {
            data[q - k]
        } else if start + k - q == 1 {
            mb.prev1
        } else {
            mb.prev2
        }
    };
    // The three symbol streams.
    let mut lits: Vec<u8> = Vec::with_capacity(mb.literals);
    // The two bytes before each literal (`p1 | p2 << 8`).
    let mut lit_prev: Vec<u16> = Vec::with_capacity(mb.literals);
    let mut ics: Vec<u16> = Vec::with_capacity(cmds.len());
    let mut pos = start;
    for c in cmds {
        let run = pos..pos + c.ins_len as usize;
        for (q, &b) in run.clone().zip(&data[run]) {
            lits.push(b);
            let (p1, p2) = (before(q, 1), before(q, 2));
            lit_prev.push(p1 as u16 | (p2 as u16) << 8);
        }
        ics.push(c.ic);
        pos += c.ins_len as usize + c.copy_bytes as usize;
    }
    debug_assert_eq!(pos, start + mb.len);

    let dp = choose_dist_params(cmds);
    let dist_alpha = dp.alphabet();
    // Distance symbols, their contexts and extra bits.
    let mut dsyms: Vec<u16> = Vec::new();
    let mut dctx: Vec<u8> = Vec::new();
    let mut dextra: Vec<(u32, u32)> = Vec::new();
    for c in cmds {
        match c.dkind {
            DK_SHORT => {
                dsyms.push(c.dist as u16);
                dextra.push((0, 0));
            }
            DK_EXPLICIT => {
                let (s, nb, ex) = dp.code(c.dist);
                dsyms.push(s as u16);
                dextra.push((nb, ex));
            }
            _ => continue,
        }
        dctx.push(context::distance_context(c.copy_len.max(2)));
    }

    // Block splits.
    let lit_split = split(&LitSyms(&lits), 256, &LIT_SPLIT, effort);
    let ic_split = split(&WideSyms(&ics), 704, &CMD_SPLIT, effort);
    let dist_split = split(&WideSyms(&dsyms), dist_alpha, &DIST_SPLIT, effort);

    // Literal context model: the mode first (over the whole meta-block),
    // then the (type, context) histograms clustered into trees.
    let mode = choose_literal_mode(&lits, &lit_prev);
    let (lut1, lut2) = context::literal_context_luts(mode);
    let nlt = lit_split.ntypes;
    let mut lit_hists = vec![0u32; nlt * NUM_CONTEXTS * 256];
    for (i, (&b, &pp)) in lits.iter().zip(&lit_prev).enumerate() {
        let cid = (lut1[(pp & 0xFF) as usize] | lut2[(pp >> 8) as usize]) as usize & 63;
        let t = lit_split.ids[i] as usize;
        lit_hists[(t * NUM_CONTEXTS + cid) * 256 + b as usize] += 1;
    }
    let (cmapl, lit_trees, ntreesl) =
        cluster_contexts(&lit_hists, nlt * NUM_CONTEXTS, 256, NUM_CONTEXTS);

    // Distance context model.
    let ndt = dist_split.ntypes;
    let mut dist_hists = vec![0u32; ndt * 4 * dist_alpha];
    for (i, (&s, &cx)) in dsyms.iter().zip(&dctx).enumerate() {
        let t = dist_split.ids[i] as usize;
        dist_hists[(t * 4 + cx as usize) * dist_alpha + s as usize] += 1;
    }
    let (cmapd, dist_trees, ntreesd) = cluster_contexts(&dist_hists, ndt * 4, dist_alpha, 4);

    // Insert-and-copy codes: one per block type.
    let nit = ic_split.ntypes;
    let mut ic_trees = vec![0u32; nit * 704];
    for (i, &s) in ics.iter().enumerate() {
        ic_trees[ic_split.ids[i] as usize * 704 + s as usize] += 1;
    }

    // ── Header.
    let mlen = mb.len as u32;
    bw.write(is_last as u32, 1, out);
    if is_last {
        // ISLASTEMPTY = 0
        bw.write(0, 1, out);
    }
    write_mlen(bw, out, mlen);
    if !is_last {
        // ISUNCOMPRESSED = 0
        bw.write(0, 1, out);
    }
    let mut lit_blocks = BlockCoder::write_header(bw, out, &lit_split);
    let mut ic_blocks = BlockCoder::write_header(bw, out, &ic_split);
    let mut dist_blocks = BlockCoder::write_header(bw, out, &dist_split);
    bw.write(dp.postfix, 2, out);
    bw.write(dp.direct >> dp.postfix, 4, out);
    for _ in 0..nlt {
        bw.write(mode as u32, 2, out);
    }
    write_nbltypes(bw, out, ntreesl as u32);
    if ntreesl >= 2 {
        write_context_map(bw, out, &cmapl, ntreesl as u32);
    }
    write_nbltypes(bw, out, ntreesd as u32);
    if ntreesd >= 2 {
        write_context_map(bw, out, &cmapd, ntreesd as u32);
    }
    // The top qualities (those that split blocks) weigh codes of evened
    // out frequencies too.
    let even = effort.split_iters > 0;
    let mut code = |h: &[u32], alpha: usize| {
        emit_prefix_code(
            bw,
            out,
            &pick_huffman_strategy_with(h, alpha, even),
            alpha as u32,
        )
    };
    let lit_codes: Vec<CodeTable> = lit_trees.chunks(256).map(|h| code(h, 256)).collect();
    let ic_codes: Vec<CodeTable> = ic_trees.chunks(704).map(|h| code(h, 704)).collect();
    let dist_codes: Vec<CodeTable> = dist_trees
        .chunks(dist_alpha)
        .map(|h| code(h, dist_alpha))
        .collect();

    // ── Commands.
    let mut li = 0usize;
    let mut di = 0usize;
    for c in cmds {
        let t = ic_blocks.next(bw, out);
        bw.write_code(ic_codes[t][c.ic as usize], out);
        let (_, ieb, iev) = insert_to_code(c.ins_len);
        if ieb > 0 {
            bw.write(iev, ieb, out);
        }
        if c.copy_len != 0 {
            let (_, ceb, cev) = copy_to_code(c.copy_len);
            if ceb > 0 {
                bw.write(cev, ceb, out);
            }
        } else {
            // Copy code 0 has no extra bits.
        }
        for _ in 0..c.ins_len {
            let t = lit_blocks.next(bw, out);
            let pp = lit_prev[li];
            let cid = (lut1[(pp & 0xFF) as usize] | lut2[(pp >> 8) as usize]) as usize & 63;
            let tree = cmapl[t * NUM_CONTEXTS + cid] as usize;
            bw.write_code(lit_codes[tree][lits[li] as usize], out);
            li += 1;
        }
        if c.dkind != DK_NONE {
            let t = dist_blocks.next(bw, out);
            let tree = cmapd[t * 4 + dctx[di] as usize] as usize;
            bw.write_code(dist_codes[tree][dsyms[di] as usize], out);
            let (nb, ex) = dextra[di];
            if nb > 0 {
                bw.write(ex, nb, out);
            }
            di += 1;
        }
    }
    debug_assert_eq!(li, lits.len());
    debug_assert_eq!(di, dsyms.len());
    if is_last {
        bw.align(out);
    }
    mb.clear();
}

/// Pick the distance parameters under which the meta-block's distances
/// cost least: their extra bits plus the entropy of their symbols (and a
/// rough allowance for the prefix code of a wider alphabet).
fn choose_dist_params(cmds: &[MbCmd]) -> DistParams {
    let dists: Vec<u32> = cmds
        .iter()
        .filter(|c| c.dkind == DK_EXPLICIT)
        .map(|c| c.dist)
        .collect();
    let mut short = [0u32; 16];
    for c in cmds.iter().filter(|c| c.dkind == DK_SHORT) {
        short[c.dist as usize] += 1;
    }
    let base = DistParams {
        postfix: 0,
        direct: 0,
    };
    if dists.len() < 64 {
        return base;
    }
    let mut hist = vec![0u32; MAX_DIST_ALPHABET];
    let mut cost = |p: DistParams| -> u64 {
        let h = &mut hist[..p.alphabet()];
        h.fill(0);
        h[..16].copy_from_slice(&short);
        let mut extra = 0u64;
        for &d in &dists {
            let (s, nb, _) = p.code(d);
            h[s as usize] += 1;
            extra += nb as u64;
        }
        (extra << 8) + encoder_ctx::bits_x256(h) + header_x256(h)
    };
    let mut best = (cost(base), base);
    for postfix in 1..=3 {
        let p = DistParams { postfix, direct: 0 };
        let c = cost(p);
        if c < best.0 {
            best = (c, p);
        }
    }
    let postfix = best.1.postfix;
    for msb in [1u32, 2, 3, 4, 6, 8, 12, 15] {
        let p = DistParams {
            postfix,
            direct: msb << postfix,
        };
        let c = cost(p);
        if c < best.0 {
            best = (c, p);
        }
    }
    best.1
}

/// The literal context mode the meta-block's literals cost least under,
/// judged by clustering each mode's 64 context histograms.
fn choose_literal_mode(lits: &[u8], prev: &[u16]) -> ContextMode {
    if lits.len() < 1024 {
        return ContextMode::Utf8;
    }
    let mut best: Option<(u64, ContextMode)> = None;
    for &mode in &encoder_ctx::CANDIDATE_MODES {
        let (lut1, lut2) = context::literal_context_luts(mode);
        let mut h = vec![[0u32; 256]; NUM_CONTEXTS];
        for (&b, &pp) in lits.iter().zip(prev) {
            let cid = (lut1[(pp & 0xFF) as usize] | lut2[(pp >> 8) as usize]) as usize & 63;
            h[cid][b as usize] += 1;
        }
        let model = encoder_ctx::cluster(mode, h, encoder_ctx::MAX_LITERAL_TREES);
        if best.is_none_or(|(c, _)| model.est_cost_bits < c) {
            best = Some((model.est_cost_bits, mode));
        }
    }
    best.map_or(ContextMode::Utf8, |(_, m)| m)
}

// ─── block splitting ────────────────────────────────────────────────────

/// Shape of the block splitting of one symbol stream.
struct SplitShape {
    /// Streams shorter than this are not split.
    min_len: usize,
    /// One initial block type per this many symbols…
    per_type: usize,
    /// …and at most this many (≤ 64).
    max_types: usize,
    /// Estimated cost of a block switch, in bits.
    switch_bits: f32,
}

const LIT_SPLIT: SplitShape = SplitShape {
    min_len: 1024,
    per_type: 1024,
    max_types: 48,
    switch_bits: 28.0,
};
const CMD_SPLIT: SplitShape = SplitShape {
    min_len: 1024,
    per_type: 1024,
    max_types: 32,
    switch_bits: 13.5,
};
const DIST_SPLIT: SplitShape = SplitShape {
    min_len: 512,
    per_type: 1024,
    max_types: 32,
    switch_bits: 14.5,
};

/// A symbol stream to split.
trait Syms {
    fn len(&self) -> usize;
    fn get(&self, i: usize) -> usize;
}

struct LitSyms<'a>(&'a [u8]);
struct WideSyms<'a>(&'a [u16]);

impl Syms for LitSyms<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline(always)]
    fn get(&self, i: usize) -> usize {
        self.0[i] as usize
    }
}

impl Syms for WideSyms<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline(always)]
    fn get(&self, i: usize) -> usize {
        self.0[i] as usize
    }
}

/// The block type of every symbol of a stream.
struct Split {
    ids: Vec<u8>,
    ntypes: usize,
}

/// Split a symbol stream into blocks (see the module docs).
fn split(syms: &impl Syms, alpha: usize, shape: &SplitShape, effort: MbEffort) -> Split {
    let n = syms.len();
    let one = || Split {
        ids: vec![0; n],
        ntypes: 1,
    };
    if n < shape.min_len || effort.split_iters == 0 {
        return one();
    }
    let mut h = (n / shape.per_type).clamp(1, shape.max_types);
    if h == 1 {
        return one();
    }
    let mut ids: Vec<u8> = (0..n).map(|i| (i * h / n) as u8).collect();
    let mut hist = vec![0u32; h * alpha];
    let mut table = vec![0f32; alpha * padded(h)];
    let mut masks = vec![0u64; n];
    let mut from = vec![0u8; n];
    for _ in 0..effort.split_iters {
        h = refit(syms, &mut ids, &mut hist, alpha, h);
        if h == 1 {
            return one();
        }
        cost_table(&hist[..h * alpha], alpha, h, &mut table);
        viterbi(
            syms,
            &table,
            h,
            shape.switch_bits,
            &mut masks,
            &mut from,
            &mut ids,
        );
    }
    h = refit(syms, &mut ids, &mut hist, alpha, h);
    // Merge types whose statistics are alike: a type costs a prefix code.
    let (assign, merged) = cluster(&mut hist[..h * alpha], h, alpha, 256);
    if merged == 1 {
        return one();
    }
    for id in ids.iter_mut() {
        *id = assign[*id as usize] as u8;
    }
    if merged < h {
        // A last pass with the merged statistics.
        h = refit(syms, &mut ids, &mut hist, alpha, merged);
        if h == 1 {
            return one();
        }
        cost_table(&hist[..h * alpha], alpha, h, &mut table);
        viterbi(
            syms,
            &table,
            h,
            shape.switch_bits,
            &mut masks,
            &mut from,
            &mut ids,
        );
        h = refit(syms, &mut ids, &mut hist, alpha, h);
        if h == 1 {
            return one();
        }
    } else {
        h = merged;
    }
    // The first block has type 0 (the decoder starts there): number the
    // types in order of appearance.
    let mut order = [u8::MAX; 256];
    let mut next = 0u8;
    for id in ids.iter_mut() {
        if order[*id as usize] == u8::MAX {
            order[*id as usize] = next;
            next += 1;
        }
        *id = order[*id as usize];
    }
    debug_assert_eq!(next as usize, h);
    Split { ids, ntypes: h }
}

/// Rebuild the `h` histograms from `ids`, drop the empty ones (renumbering
/// `ids`), and return how many are left.
fn refit(syms: &impl Syms, ids: &mut [u8], hist: &mut [u32], alpha: usize, h: usize) -> usize {
    hist[..h * alpha].fill(0);
    for (i, &t) in ids.iter().enumerate() {
        hist[t as usize * alpha + syms.get(i)] += 1;
    }
    let mut remap = [0u8; 256];
    let mut kept = 0usize;
    for t in 0..h {
        if hist[t * alpha..(t + 1) * alpha].iter().any(|&c| c != 0) {
            if kept != t {
                hist.copy_within(t * alpha..(t + 1) * alpha, kept * alpha);
            }
            remap[t] = kept as u8;
            kept += 1;
        }
    }
    if kept != h {
        for t in ids.iter_mut() {
            *t = remap[*t as usize];
        }
    }
    kept.max(1)
}

/// `table[s * padded(h) + t]`: bits to code symbol `s` with type `t`'s
/// statistics.
fn cost_table(hist: &[u32], alpha: usize, h: usize, table: &mut [f32]) {
    let hp = padded(h);
    table[..alpha * hp].fill(f32::INFINITY);
    for t in 0..h {
        let row = &hist[t * alpha..(t + 1) * alpha];
        let total: u32 = row.iter().sum();
        let lt = log2f(total.max(1) as f32);
        for (s, &c) in row.iter().enumerate() {
            table[s * hp + t] = if c == 0 {
                lt + 2.0
            } else {
                lt - log2f(c as f32)
            };
        }
    }
}

/// Lanes the Viterbi pass works on at a time (the types are padded to a
/// multiple of this, the padding costing infinitely much).
const LANES: usize = 8;

/// The number of types `h` padded to [`LANES`].
fn padded(h: usize) -> usize {
    h.next_multiple_of(LANES)
}

/// The cheapest assignment of block types to the symbols (each symbol
/// costing what `table` says under its type, each change of type
/// `switch_bits`), written to `ids`. `table` has rows of [`padded`]`(h)`.
#[allow(clippy::too_many_arguments)]
fn viterbi(
    syms: &impl Syms,
    table: &[f32],
    h: usize,
    switch_bits: f32,
    masks: &mut [u64],
    from: &mut [u8],
    ids: &mut [u8],
) {
    let n = syms.len();
    let hp = padded(h);
    let mut cost = [0f32; 64];
    cost[h..].fill(f32::INFINITY);
    let cost = &mut cost[..hp];
    // The cheapest type so far, and its cost.
    let mut arg = 0usize;
    let mut min = 0f32;
    for i in 0..n {
        let row = &table[syms.get(i) * hp..][..hp];
        let cap = min + switch_bits;
        let mut mask = 0u64;
        let mut lane_min = [f32::INFINITY; LANES];
        for (k, (c, r)) in cost
            .as_chunks_mut::<LANES>()
            .0
            .iter_mut()
            .zip(row.as_chunks::<LANES>().0)
            .enumerate()
        {
            let mut m = 0u64;
            for l in 0..LANES {
                let switch = c[l] > cap;
                m |= (switch as u64) << l;
                let v = if switch { cap } else { c[l] } + r[l];
                c[l] = v;
                lane_min[l] = if v < lane_min[l] { v } else { lane_min[l] };
            }
            mask |= m << (k * LANES);
        }
        let best = lane_min.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        masks[i] = mask;
        from[i] = arg as u8;
        arg = cost.iter().position(|&c| c == best).unwrap_or(0);
        min = best;
        if min > 1.0e6 {
            cost[..h].iter_mut().for_each(|c| *c -= min);
            min = 0.0;
        }
    }
    let mut t = arg;
    for i in (0..n).rev() {
        ids[i] = t as u8;
        if masks[i] >> t & 1 != 0 {
            t = from[i] as usize;
        }
    }
}

/// Codes the block switches of one category as the stream goes.
struct BlockCoder {
    /// `(type, length)` of every block.
    blocks: Vec<(u8, u32)>,
    type_codes: CodeTable,
    len_codes: CodeTable,
    /// Index of the current block, and symbols left in it.
    cur: usize,
    left: u32,
    /// The decoder's last and second-to-last block types.
    last: u32,
    second: u32,
    ntypes: u32,
}

/// Block-count code of `len` (`1..=16625 + 2^24 - 1`): `(code, extra
/// bits, extra value)`.
fn block_len_code(len: u32) -> (u32, u32, u32) {
    let c = BLOCK_LEN_BASE.partition_point(|&b| b <= len) - 1;
    (c as u32, BLOCK_LEN_EXTRA[c], len - BLOCK_LEN_BASE[c])
}

/// Block-type code of switching to `t` after `last`, `second` (RFC 7932
/// §6).
fn block_type_code(t: u32, last: u32, second: u32, ntypes: u32) -> u32 {
    if t == second {
        0
    } else if t == (last + 1) % ntypes {
        1
    } else {
        t + 2
    }
}

impl BlockCoder {
    /// Write the category's part of the meta-block header (`NBLTYPES`,
    /// and with more than one type the two prefix codes and the first
    /// block's length).
    fn write_header(bw: &mut BitWriter, out: &mut Vec<u8>, split: &Split) -> Self {
        let ntypes = split.ntypes as u32;
        let mut blocks: Vec<(u8, u32)> = Vec::new();
        for &t in &split.ids {
            match blocks.last_mut() {
                Some((bt, len)) if *bt == t => *len += 1,
                _ => blocks.push((t, 1)),
            }
        }
        write_nbltypes(bw, out, ntypes);
        let mut coder = Self {
            blocks,
            type_codes: Vec::new(),
            len_codes: Vec::new(),
            cur: 0,
            left: u32::MAX,
            last: 0,
            second: 1,
            ntypes,
        };
        if ntypes < 2 {
            return coder;
        }
        debug_assert_eq!(coder.blocks[0].0, 0, "the first block has type 0");
        let mut type_freq = vec![0u32; ntypes as usize + 2];
        let mut len_freq = [0u32; 26];
        let (mut last, mut second) = (0u32, 1u32);
        for (i, &(t, len)) in coder.blocks.iter().enumerate() {
            if i > 0 {
                type_freq[block_type_code(t as u32, last, second, ntypes) as usize] += 1;
                second = last;
                last = t as u32;
            }
            len_freq[block_len_code(len).0 as usize] += 1;
        }
        coder.type_codes = emit_prefix_code(
            bw,
            out,
            &pick_huffman_strategy(&type_freq, ntypes as usize + 2),
            ntypes + 2,
        );
        coder.len_codes = emit_prefix_code(bw, out, &pick_huffman_strategy(&len_freq, 26), 26);
        let first = coder.blocks[0].1;
        coder.write_len(bw, out, first);
        coder.left = first;
        coder
    }

    fn write_len(&self, bw: &mut BitWriter, out: &mut Vec<u8>, len: u32) {
        let (c, nb, ex) = block_len_code(len);
        bw.write_code(self.len_codes[c as usize], out);
        if nb > 0 {
            bw.write(ex, nb, out);
        }
    }

    /// Count the next symbol of the category, writing a block switch first
    /// if one is due; returns the block type it is coded with.
    #[inline]
    fn next(&mut self, bw: &mut BitWriter, out: &mut Vec<u8>) -> usize {
        if self.left == 0 {
            self.cur += 1;
            let (t, len) = self.blocks[self.cur];
            let t = t as u32;
            let code = block_type_code(t, self.last, self.second, self.ntypes);
            bw.write_code(self.type_codes[code as usize], out);
            self.write_len(bw, out, len);
            self.second = self.last;
            self.last = t;
            self.left = len;
        }
        self.left -= 1;
        self.last as usize
    }
}

// ─── clustering ─────────────────────────────────────────────────────────

/// Estimated bits (× 256) of a prefix code with `used` symbols, with
/// `gaps` runs of unused ones between them.
fn header_bits_x256(used: u64, gaps: u64) -> u64 {
    let bits = match used {
        0 | 1 => 12,
        2 => 20,
        3 => 28,
        4 => 37,
        _ => 24 + 3 * used + 6 * gaps,
    };
    bits << 8
}

/// Estimated bits (× 256) of the prefix code of a histogram.
fn header_x256(h: &[u32]) -> u64 {
    cost_of(h.iter().copied()) - encoder_ctx::bits_x256(h)
}

/// Estimated bits (× 256) of coding the samples of a histogram (given as
/// its counts) with a prefix code of its own, the code included.
#[inline]
fn cost_of(counts: impl Iterator<Item = u32>) -> u64 {
    let (mut total, mut sum, mut used, mut gaps) = (0u32, 0u64, 0u64, 0u64);
    let mut prev_zero = false;
    for c in counts {
        if c != 0 {
            total += c;
            sum += encoder_ctx::count_log2(c);
            gaps += (prev_zero && used > 0) as u64;
            used += 1;
        }
        prev_zero = c == 0;
    }
    encoder_ctx::count_log2(total) - sum + header_bits_x256(used, gaps)
}

/// [`cost_of`] a histogram.
fn cost_x256(h: &[u32]) -> u64 {
    cost_of(h.iter().copied())
}

/// Cluster the `n` histograms of `hists` (rows of `alpha`), merging pairs
/// while a merge saves bits and while there are more than `max_out`.
/// Merged rows are summed into the surviving one. Returns the cluster
/// (`0..count`, numbered in order of first appearance) of every row.
fn cluster(hists: &mut [u32], n: usize, alpha: usize, max_out: usize) -> (Vec<u16>, usize) {
    let mut owner: Vec<usize> = (0..n).collect();
    let mut active: Vec<usize> = (0..n)
        .filter(|&i| hists[i * alpha..(i + 1) * alpha].iter().any(|&c| c != 0))
        .collect();
    if active.is_empty() {
        return (vec![0; n], 1);
    }
    // Big inputs are clustered in batches first.
    const BATCH: usize = 64;
    if active.len() > 2 * BATCH {
        let mut survivors = Vec::new();
        for batch in active.chunks(BATCH) {
            survivors.extend(merge_pass(hists, alpha, batch.to_vec(), &mut owner, BATCH));
        }
        active = survivors;
    }
    let active = merge_pass(hists, alpha, active, &mut owner, max_out);
    // Resolve owners (merges chain) and number the clusters.
    let mut id = vec![u16::MAX; n];
    let mut next = 0u16;
    let mut out = vec![0u16; n];
    let first = active[0];
    for (i, o) in out.iter_mut().enumerate() {
        let mut r = i;
        while owner[r] != r {
            r = owner[r];
        }
        // An empty row joins the first cluster.
        let r = if hists[r * alpha..(r + 1) * alpha].iter().all(|&c| c == 0) {
            first
        } else {
            r
        };
        if id[r] == u16::MAX {
            id[r] = next;
            next += 1;
        }
        *o = id[r];
    }
    (out, next as usize)
}

/// Agglomerative merging among `active` (see [`cluster`]); returns the
/// survivors.
fn merge_pass(
    hists: &mut [u32],
    alpha: usize,
    mut active: Vec<usize>,
    owner: &mut [usize],
    max_out: usize,
) -> Vec<usize> {
    let m = active.len();
    if m < 2 {
        return active;
    }
    let row = |i: usize| i * alpha..(i + 1) * alpha;
    let mut own: Vec<i64> = active
        .iter()
        .map(|&i| cost_x256(&hists[row(i)]) as i64)
        .collect();
    let pair = |hists: &[u32], a: usize, b: usize| -> i64 {
        cost_of(
            hists[row(a)]
                .iter()
                .zip(&hists[row(b)])
                .map(|(&x, &y)| x + y),
        ) as i64
    };
    // delta[a][b] (a < b, indices into `active`): cost change of merging.
    let mut delta = vec![0i64; m * m];
    for a in 0..m {
        for b in a + 1..m {
            delta[a * m + b] = pair(hists, active[a], active[b]) - own[a] - own[b];
        }
    }
    let mut alive: Vec<usize> = (0..m).collect();
    while alive.len() > 1 {
        let mut best = (i64::MAX, 0usize, 0usize);
        for (x, &a) in alive.iter().enumerate() {
            for &b in &alive[x + 1..] {
                let d = delta[a * m + b];
                if d < best.0 {
                    best = (d, a, b);
                }
            }
        }
        let (d, a, b) = best;
        if d >= 0 && alive.len() <= max_out {
            break;
        }
        let (ra, rb) = (active[a], active[b]);
        for k in row(rb) {
            let v = hists[k];
            hists[k - rb * alpha + ra * alpha] += v;
        }
        owner[rb] = ra;
        alive.retain(|&x| x != b);
        own[a] = cost_x256(&hists[row(ra)]) as i64;
        for &x in &alive {
            if x != a {
                let (lo, hi) = if x < a { (x, a) } else { (a, x) };
                delta[lo * m + hi] = pair(hists, active[lo], active[hi]) - own[lo] - own[hi];
            }
        }
    }
    active = alive.iter().map(|&x| active[x]).collect();
    active
}

/// Cluster the `n` context histograms (rows of `alpha`; `per_type` of
/// them per block type) into at most 256 trees. Returns the context map,
/// the trees' histograms (rows of `alpha`) and their number.
fn cluster_contexts(
    hists: &[u32],
    n: usize,
    alpha: usize,
    per_type: usize,
) -> (Vec<u8>, Vec<u32>, usize) {
    let mut work = hists.to_vec();
    // Within each block type first (cheap, and most merges are there),
    // then across them.
    let mut owner_map: Vec<u16> = vec![0; n];
    let mut trees: Vec<u32> = Vec::new();
    let mut k = 0usize;
    for t in 0..n / per_type {
        let rows = t * per_type * alpha..(t + 1) * per_type * alpha;
        let (assign, count) = cluster(&mut work[rows], per_type, alpha, 256);
        trees.resize((k + count) * alpha, 0);
        for (c, &a) in assign.iter().enumerate() {
            let dst = (k + a as usize) * alpha;
            let src = (t * per_type + c) * alpha;
            for (o, &v) in trees[dst..dst + alpha]
                .iter_mut()
                .zip(&hists[src..src + alpha])
            {
                *o += v;
            }
            owner_map[t * per_type + c] = (k + a as usize) as u16;
        }
        k += count;
    }
    let (assign, count) = cluster(&mut trees, k, alpha, 256);
    let mut cmap = vec![0u8; n];
    let mut out = vec![0u32; count * alpha];
    for c in 0..n {
        let t = assign[owner_map[c] as usize] as usize;
        cmap[c] = t as u8;
        for (o, &v) in out[t * alpha..(t + 1) * alpha]
            .iter_mut()
            .zip(&hists[c * alpha..(c + 1) * alpha])
        {
            *o += v;
        }
    }
    (cmap, out, count)
}

/// Move-to-front transform of a context map.
fn mtf(map: &[u8]) -> Vec<u8> {
    let mut order: Vec<u8> = (0..=255).collect();
    map.iter()
        .map(|&v| {
            let i = order.iter().position(|&o| o == v).expect("byte") as u8;
            order.copy_within(0..i as usize, 1);
            order[0] = v;
            i
        })
        .collect()
}

/// Write a context map with zero-run coding and, when it pays,
/// move-to-front (RFC 7932 §7.3).
fn write_context_map(bw: &mut BitWriter, out: &mut Vec<u8>, map: &[u8], ntrees: u32) {
    let plain = rle_map(map);
    let moved = mtf(map);
    let moved_rle = rle_map(&moved);
    let cost = |r: &MapRle| -> u64 {
        let alpha = ntrees as usize + r.rlemax as usize;
        let mut h = vec![0u32; alpha];
        let mut extra = 0u64;
        for &(s, nb, _) in &r.syms {
            h[s as usize] += 1;
            extra += nb as u64;
        }
        encoder_ctx::bits_x256(&h) + header_x256(&h) + (extra << 8)
    };
    let (r, imtf) = if cost(&moved_rle) < cost(&plain) {
        (moved_rle, true)
    } else {
        (plain, false)
    };
    if r.rlemax > 0 {
        bw.write(1, 1, out);
        bw.write(r.rlemax - 1, 4, out);
    } else {
        bw.write(0, 1, out);
    }
    let alpha = ntrees + r.rlemax;
    let mut h = vec![0u32; alpha as usize];
    for &(s, _, _) in &r.syms {
        h[s as usize] += 1;
    }
    let codes = emit_prefix_code(bw, out, &pick_huffman_strategy(&h, alpha as usize), alpha);
    for &(s, nb, ex) in &r.syms {
        bw.write_code(codes[s as usize], out);
        if nb > 0 {
            bw.write(ex, nb, out);
        }
    }
    bw.write(imtf as u32, 1, out);
}

/// A context map as `(symbol, extra bits, extra value)`.
struct MapRle {
    rlemax: u32,
    syms: Vec<(u32, u32, u32)>,
}

/// Zero-run code a context map: a run of `2^k ..= 2^(k+1) - 1` zeros is
/// symbol `k` (`1..=RLEMAX`) with `k` extra bits, a value `v > 0` symbol
/// `v + RLEMAX`.
fn rle_map(map: &[u8]) -> MapRle {
    let mut longest = 0usize;
    let mut run = 0usize;
    for &v in map {
        if v == 0 {
            run += 1;
            longest = longest.max(run);
        } else {
            run = 0;
        }
    }
    let rlemax = if longest >= 2 {
        (usize::BITS - 1 - longest.leading_zeros()).min(16)
    } else {
        0
    };
    let mut syms = Vec::with_capacity(map.len());
    let mut i = 0;
    while i < map.len() {
        if map[i] != 0 {
            syms.push((map[i] as u32 + rlemax, 0, 0));
            i += 1;
            continue;
        }
        let mut r = map[i..].iter().take_while(|&&v| v == 0).count();
        i += r;
        while r > 0 {
            let k = (usize::BITS - 1 - r.leading_zeros()).min(rlemax);
            if k == 0 {
                syms.push((0, 0, 0));
                r -= 1;
            } else {
                let len = r.min((2 << k) - 1);
                syms.push((k, k, (len - (1 << k)) as u32));
                r -= len;
            }
        }
    }
    MapRle { rlemax, syms }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_codes_invert_the_decoder() {
        for postfix in 0..=3u32 {
            for msb in [0u32, 1, 5, 15] {
                let p = DistParams {
                    postfix,
                    direct: msb << postfix,
                };
                let mut d = 1u32;
                while d < 60_000_000 {
                    let (s, nb, ex) = p.code(d);
                    assert!((s as usize) < p.alphabet());
                    // The decoder's formula (RFC 7932 §4).
                    let back = if s < 16 + p.direct {
                        s - 15
                    } else {
                        let v = s - p.direct - 16;
                        let ndistbits = 1 + (v >> (postfix + 1));
                        assert_eq!(ndistbits, nb);
                        assert!(ex < 1 << nb);
                        let hcode = v >> postfix;
                        let lcode = v & ((1 << postfix) - 1);
                        let offset = ((2 + (hcode & 1)) << ndistbits) - 4;
                        ((offset + ex) << postfix) + lcode + p.direct + 1
                    };
                    assert_eq!(back, d, "postfix {postfix} direct {} d {d}", p.direct);
                    d += 1 + d / 50;
                }
            }
        }
    }

    #[test]
    fn block_codes() {
        for len in [1u32, 4, 5, 16624, 16625, 16625 + (1 << 24) - 1] {
            let (c, nb, ex) = block_len_code(len);
            assert_eq!(BLOCK_LEN_BASE[c as usize] + ex, len);
            assert!(ex < 1 << nb);
        }
    }

    #[test]
    fn map_rle_roundtrips() {
        let map: Vec<u8> = [0u8, 0, 0, 1, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3]
            .iter()
            .copied()
            .chain(core::iter::repeat_n(0, 100))
            .collect();
        for m in [map.clone(), mtf(&map)] {
            let r = rle_map(&m);
            let mut back = Vec::new();
            for &(s, nb, ex) in &r.syms {
                if s == 0 {
                    back.push(0);
                } else if s <= r.rlemax {
                    assert_eq!(nb, s);
                    back.extend(core::iter::repeat_n(0, (1 << s) + ex as usize));
                } else {
                    back.push((s - r.rlemax) as u8);
                }
            }
            assert_eq!(back, m);
        }
    }
}
