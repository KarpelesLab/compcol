//! LZ4 block-format codec (single-block, in-memory).
//!
//! Reference: <https://github.com/lz4/lz4/blob/dev/doc/lz4_Block_format.md>.
//!
//! These functions operate on a single LZ4 block: they take a complete input
//! buffer and produce a complete output buffer. The streaming wrapper in
//! [`super`] is responsible for chunking arbitrarily large inputs into blocks
//! of bounded size and re-assembling them on decode.
//!
//! Two parses share the same bitstream emitter, so every block — fast or
//! high-compression — decodes with the exact same decoder (ours and the
//! reference `lz4` tool):
//!
//! * The **fast** parse ([`encode_block`]) is a single-hash greedy matcher
//!   with LZ4's skip-step acceleration. It is the speed-crown path used for
//!   low levels.
//! * The **HC** parse ([`encode_block_level`] at higher levels) is an
//!   LZ4-HC-style match finder: a hash-chain (head + prev) walk that finds the
//!   *longest* match within the 64 KiB window, plus one-step lazy matching.
//!   Search depth scales with the level.

use alloc::vec::Vec;

use crate::error::Error;

/// Minimum match length encoded by an LZ4 sequence.
const MIN_MATCH: usize = 4;
/// Maximum back-reference distance (16-bit LE offset).
const MAX_DISTANCE: usize = 65_535;
/// Last 5 bytes of every block must be literals.
const LAST_LITERALS: usize = 5;
/// Last match must start at least 12 bytes before the end of the block.
const MFLIMIT: usize = 12;

/// Size of the fast encoder's hash table (entries are `u32` block offsets).
///
/// 12 bits = 4096 entries × 4 bytes = 16 KiB scratch — small enough to fit
/// comfortably in cache, large enough to find most useful matches in a
/// 64 KiB block.
const HASH_LOG: u32 = 12;
const HASH_TABLE_SIZE: usize = 1 << HASH_LOG;

/// Hash-table size for the HC (hash-chain) match finder. A wider table than
/// the fast path reduces collisions so chains stay short and on-topic, which
/// improves both match quality and the cost of the bounded chain walk.
const HC_HASH_LOG: u32 = 15;
const HC_HASH_TABLE_SIZE: usize = 1 << HC_HASH_LOG;

/// Sentinel for an empty hash slot. `u32::MAX` is safe because block sizes
/// are bounded by the streaming wrapper to fit in a `u32`.
const HASH_EMPTY: u32 = u32::MAX;

/// Lowest level that engages the HC (hash-chain + lazy) parse. Levels below
/// this use the fast greedy parse (preserving LZ4's speed crown).
pub(crate) const HC_LEVEL_THRESHOLD: u8 = 3;

/// Lowest level that engages the price-based optimal parse. Levels in
/// `HC_LEVEL_THRESHOLD..OPT_LEVEL_THRESHOLD` use the lazy HC parse; this level
/// and above run a forward dynamic-programming parse that minimises the
/// encoded byte cost.
const OPT_LEVEL_THRESHOLD: u8 = 10;

/// Count bytes that match at `input[a..]` and `input[b..]`, advancing the `a`
/// cursor up to (but not reaching) `a_limit`. The `b` cursor is always behind
/// `a` (it points at an older match position), so `b + len` stays in bounds
/// whenever `a + len` does.
///
/// Compares 8 bytes per step via a little-endian `u64` load + XOR, using
/// `trailing_zeros` to locate the first mismatching byte — the standard LZ4
/// speedup over a byte-at-a-time loop. The result is identical to the scalar
/// loop, so the emitted match length (and thus the bitstream) is unchanged.
#[inline]
// `chunks_exact` + `zip` compiles to a tighter loop here than `as_chunks`
// (measured: ~30% faster on long matches).
#[allow(clippy::chunks_exact_to_as_chunks)]
fn match_forward(input: &[u8], a: usize, b: usize, a_limit: usize) -> usize {
    if a >= a_limit {
        return 0;
    }
    let cur = &input[a..a_limit];
    let old = &input[b..b + cur.len()];
    let mut len = 0usize;
    for (x, y) in cur.chunks_exact(8).zip(old.chunks_exact(8)) {
        let x = u64::from_le_bytes(x.try_into().unwrap_or([0; 8]));
        let y = u64::from_le_bytes(y.try_into().unwrap_or([0; 8]));
        let d = x ^ y;
        if d != 0 {
            return len + (d.trailing_zeros() as usize >> 3);
        }
        len += 8;
    }
    len + cur[len..]
        .iter()
        .zip(&old[len..])
        .take_while(|(x, y)| x == y)
        .count()
}

/// Hash 4 bytes down to `HC_HASH_LOG` bits (HC parse).
#[inline]
fn hc_hash4(bytes: [u8; 4]) -> usize {
    let v = u32::from_le_bytes(bytes);
    ((v.wrapping_mul(2_654_435_761)) >> (32 - HC_HASH_LOG)) as usize
}

/// Worst-case encoded-length bound for `input_len` bytes of input.
///
/// Matches the canonical `LZ4_compressBound` formula. The encoder uses this
/// to right-size its scratch buffer.
pub fn compress_bound(input_len: usize) -> usize {
    input_len + (input_len / 255) + 16
}

/// Encode `input` as a single LZ4 block into `out` (which is cleared first).
///
/// This is the fast greedy parse (low-level / default speed path). Inputs of
/// any length are accepted; inputs shorter than `MFLIMIT + 1` are emitted as a
/// literal-only sequence, as required by the spec.
pub fn encode_block(input: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let mut table = FastTable::new();
    encode_block_fast_prefix(input, 0, &mut table, out, usize::MAX);
}

/// Hash table of the fast greedy parse: `HASH_TABLE_SIZE` positions into the
/// buffer handed to [`encode_block_fast_prefix`].
///
/// A caller that compresses a stream block after block in one sliding buffer
/// (the LZ4 frame's linked-block mode) keeps one table alive across blocks, so
/// the history before the current block is already indexed for free, and calls
/// [`FastTable::rebase`] whenever it drops bytes off the buffer's front.
#[derive(Clone)]
pub(crate) struct FastTable {
    slots: [u32; HASH_TABLE_SIZE],
}

impl FastTable {
    /// An empty table (every slot unset).
    pub(crate) fn new() -> Self {
        Self {
            slots: [HASH_EMPTY; HASH_TABLE_SIZE],
        }
    }

    /// Forget every recorded position.
    pub(crate) fn clear(&mut self) {
        self.slots.fill(HASH_EMPTY);
    }

    /// The buffer lost its first `dropped` bytes: shift every position down,
    /// unsetting those that pointed into the dropped part.
    pub(crate) fn rebase(&mut self, dropped: usize) {
        let d = u32::try_from(dropped).unwrap_or(u32::MAX);
        for s in &mut self.slots {
            *s = if *s == HASH_EMPTY || *s < d {
                HASH_EMPTY
            } else {
                *s - d
            };
        }
    }
}

/// Hash of the 5 bytes at `buf[at..]` for the fast parse (reads 8 bytes, so
/// `at + 8 <= buf.len()`). Hashing a fifth byte spreads the positions of
/// repetitive text over the table better than 4 bytes do, which finds more
/// matches; a hit is still verified on 4 bytes.
#[inline(always)]
fn fast_hash(buf: &[u8], at: usize) -> usize {
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[at..at + 8]);
    let v = u64::from_le_bytes(b) << 24;
    (v.wrapping_mul(889_523_592_379) >> (64 - HASH_LOG)) as usize
}

/// Little-endian `u32` load from `buf[at..at + 4]`.
#[inline(always)]
fn read_u32(buf: &[u8], at: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&buf[at..at + 4]);
    u32::from_le_bytes(b)
}

/// Fast greedy parse of `buf[start..]` as one LZ4 block, **appended** to
/// `out`.
///
/// `buf[..start]` is history the block may back-reference (the tail of
/// earlier blocks of the same stream); the sequences only ever start inside
/// `buf[start..]`, and the end-of-block rules apply to that block. History is
/// found only through `table`: positions recorded by earlier calls over the
/// same buffer (with [`FastTable::rebase`] applied whenever the buffer slid),
/// so a fresh table means "no history". Every slot must be unset or a
/// position below `start`; positions at or past the probe point are ignored
/// anyway, so a stale table can only cost ratio, never correctness.
///
/// Returns `false` — with `out` holding an unspecified partial block — if
/// the block would take `max_out` bytes or more: the closing literals are
/// only written once they are known to fit, so a caller that sends such a
/// block uncompressed does not pay for copying an incompressible block into
/// `out` first.
pub(crate) fn encode_block_fast_prefix(
    buf: &[u8],
    start: usize,
    table: &mut FastTable,
    out: &mut Vec<u8>,
    max_out: usize,
) -> bool {
    let n = buf.len();
    if start >= n {
        return 0 < max_out;
    }
    let base = out.len();
    // The closing literals, if the block then stays under `max_out`.
    let close = |literals: &[u8], out: &mut Vec<u8>| {
        let l = literals.len();
        let len_bytes = if l >= 15 { (l - 15) / 255 + 1 } else { 0 };
        if out.len() - base + 1 + len_bytes + l >= max_out {
            return false;
        }
        emit_last_literals(literals, out);
        true
    };
    // Tiny blocks cannot contain a match satisfying the end-of-block rules
    // (last match start >= MFLIMIT before block end, last 5 bytes literals).
    if n - start < MFLIMIT + 1 {
        return close(&buf[start..], out);
    }
    let table = &mut table.slots;

    let mut anchor: usize = start; // start of the current pending literal run

    // Position of the last byte we are allowed to start a match at. Anything
    // past `match_limit` must be emitted as trailing literals. (Note this is
    // the *match-start* bound, len - MFLIMIT, which is stricter than the
    // hashable bound len - MIN_MATCH - LAST_LITERALS — the spec forbids a
    // match starting in the final MFLIMIT bytes.)
    let match_limit = n - MFLIMIT;
    // The forward limit is `n - LAST_LITERALS` because the last 5 bytes must
    // be literals.
    let forward_limit = n - LAST_LITERALS;

    let mut next_ip = start;

    while next_ip <= match_limit {
        let mut ip = next_ip;
        let mut step = 1usize;
        let mut search_match_nb = 1u32 << 6; // skip-step accelerator

        // Hash-table probe loop: walk forward until we find a 4-byte match or
        // run out of room. The probe step grows the further we search without
        // a hit — this is LZ4's "acceleration" trick: it makes the matcher
        // skip faster over incompressible data instead of probing every byte.
        let mut match_pos;
        loop {
            // A match may only *start* at or before `match_limit`. Stop
            // there; the rest becomes trailing literals.
            if ip > match_limit {
                return close(&buf[anchor..], out);
            }
            let seq = read_u32(buf, ip);
            let h = fast_hash(buf, ip);
            let candidate = table[h];
            table[h] = ip as u32;

            // Found an older candidate within the 64 KiB window with a real
            // 4-byte match? Take it.
            if candidate != HASH_EMPTY {
                let cand = candidate as usize;
                if cand < ip && ip - cand <= MAX_DISTANCE && read_u32(buf, cand) == seq {
                    match_pos = cand;
                    break;
                }
            }
            ip += step;
            step = (search_match_nb >> 6) as usize;
            search_match_nb += 1;
        }

        // We have ip and match_pos with a guaranteed 4-byte match. Try to
        // walk the match backward as far as the anchor (catch a longer match
        // when the hash hit fell on a misaligned start).
        while ip > anchor && match_pos > 0 && buf[ip - 1] == buf[match_pos - 1] {
            ip -= 1;
            match_pos -= 1;
        }

        let match_len =
            MIN_MATCH + match_forward(buf, ip + MIN_MATCH, match_pos + MIN_MATCH, forward_limit);

        // Emit the sequence: literals from anchor..ip, then offset, then
        // match-length excess.
        let literal_len = ip - anchor;
        let offset = (ip - match_pos) as u16;
        let match_excess = match_len - MIN_MATCH;
        emit_sequence(&buf[anchor..ip], literal_len, offset, match_excess, out);

        ip += match_len;
        anchor = ip;

        // Seed the hash table for the byte two before the match end. This
        // helps the *next* probe find a longer back-reference without
        // pointing at the position we're about to probe ourselves (which
        // would yield a zero-distance match).
        let seed = ip - 2;
        if seed + 8 <= n {
            table[fast_hash(buf, seed)] = seed as u32;
        }
        next_ip = ip;
    }

    // Emit anything past the last match as literals.
    close(&buf[anchor..], out)
}

/// Encode `input` as a single LZ4 block at compression `level`.
///
/// `level` selects the parse strategy and search effort:
///
/// * `level <` `HC_LEVEL_THRESHOLD` — delegate to the fast greedy
///   [`encode_block`] (LZ4's speed path).
/// * `level >=` `HC_LEVEL_THRESHOLD` — the HC parse: a hash-chain match
///   finder that searches up to `nb_attempts` candidates per position for the
///   *longest* match, plus one-step lazy matching. `nb_attempts` grows with
///   the level, so higher levels trade speed for ratio.
///
/// The emitted bitstream is byte-for-byte a valid LZ4 block in every case —
/// only the parse changes, so the reference `lz4` decoder reads it unchanged.
pub fn encode_block_level(input: &[u8], out: &mut Vec<u8>, level: u8) {
    encode_block_level_dict(&[], input, out, level);
}

/// Encode `input` as a single LZ4 block, allowing back-references into a
/// `dict` prefix (the tail of previously emitted output, up to 64 KiB).
///
/// This is the LZ4 frame **linked-block** match finder: matches in the
/// current block may point back into `dict`, giving a sliding window that
/// crosses block boundaries. The emitted bitstream is an ordinary LZ4 block —
/// the offsets simply reach further back than the block's own length, which
/// the reference decoder resolves against the previously decoded output.
///
/// `dict` should be at most `MAX_DISTANCE + 1` bytes (the caller carries a
/// 64 KiB sliding window so this holds); any byte of `dict` further than
/// `MAX_DISTANCE` from a match start is simply never referenced. Passing an
/// empty `dict` reproduces [`encode_block_level`] exactly.
///
/// The end-of-block rules (last 5 bytes literal, last match starts ≥ 12 bytes
/// before the block end) apply to the **current block** boundary only — the
/// dict prefix never affects them.
pub fn encode_block_level_dict(dict: &[u8], input: &[u8], out: &mut Vec<u8>, level: u8) {
    if dict.is_empty() {
        if level < HC_LEVEL_THRESHOLD {
            encode_block(input, out);
        } else if level < OPT_LEVEL_THRESHOLD {
            encode_block_hc_dict(&[], input, out, level);
        } else {
            encode_block_optimal_dict(&[], input, out, level);
        }
        return;
    }
    // With a dictionary we always use a match finder that understands the
    // prefix. The fast greedy path would ignore the dict, so low levels fall
    // through to the HC finder (at its shallowest depth) to still cross block
    // boundaries while staying cheap.
    if level < OPT_LEVEL_THRESHOLD {
        encode_block_hc_dict(dict, input, out, level);
    } else {
        encode_block_optimal_dict(dict, input, out, level);
    }
}

/// Map a compression level to a hash-chain search depth (`nb_attempts`).
///
/// Depth roughly doubles every level, mirroring the spirit of reference
/// LZ4-HC: higher levels search deeper for the longest match. The window is
/// only 64 KiB so even the deepest setting stays bounded.
fn nb_attempts_for_level(level: u8) -> u32 {
    match level {
        0..=3 => 8,
        4 => 16,
        5 => 32,
        6 => 64,
        7 => 128,
        8 => 256,
        9 => 512,
        10 => 1024,
        11 => 2048,
        _ => 4096,
    }
}

/// Insert position `p` into the hash chain. The 4-byte read requires
/// `p + 4 <= input.len()`, guaranteed by the caller (`p <= hash_limit`).
#[inline]
fn hc_insert(input: &[u8], p: usize, head: &mut [u32], chain: &mut [u32]) {
    let h = hc_hash4([input[p], input[p + 1], input[p + 2], input[p + 3]]);
    chain[p] = head[h];
    head[h] = p as u32;
}

/// Find the longest match for the 4 bytes at `pos` by walking the hash chain.
///
/// Returns `(match_pos, match_len)` for the best forward match whose length is
/// at least `MIN_MATCH`, or `None`. Forward extension only — the caller applies
/// backward extension so it can clamp the start at the current anchor.
/// Candidates are strictly older positions on the chain, so self-matches are
/// impossible regardless of whether `pos` has been inserted yet.
fn hc_longest_match(
    input: &[u8],
    pos: usize,
    head: &[u32],
    chain: &[u32],
    nb_attempts: u32,
    forward_limit: usize,
) -> Option<(usize, usize)> {
    let h = hc_hash4([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]]);
    let mut cand = head[h];
    let min_pos = pos.saturating_sub(MAX_DISTANCE);

    let mut best_len = MIN_MATCH - 1;
    let mut best_pos = 0usize;
    let mut attempts = nb_attempts;

    while cand != HASH_EMPTY && attempts > 0 {
        let c = cand as usize;
        if c >= pos {
            // Only older positions are valid back-references. (Can only happen
            // for a stale/self entry; skip defensively without trusting it.)
            cand = chain[c];
            attempts -= 1;
            continue;
        }
        if c < min_pos {
            break; // chain is ordered newest->oldest; we've left the window.
        }
        // Cheap reject: a longer match requires the byte at `best_len` to
        // agree (and the first byte, as a quick filter).
        if pos + best_len < forward_limit
            && input[c + best_len] == input[pos + best_len]
            && input[c] == input[pos]
        {
            let l = match_forward(input, pos, c, forward_limit);
            if l > best_len {
                best_len = l;
                best_pos = c;
                if pos + best_len >= forward_limit {
                    break; // cannot grow further
                }
            }
        }
        cand = chain[c];
        attempts -= 1;
    }

    if best_len < MIN_MATCH {
        None
    } else {
        Some((best_pos, best_len))
    }
}

/// Apply backward extension to a forward match `(match_pos, len)` found at
/// `pos`, sliding the start earlier while bytes agree, clamped so the start
/// never crosses `anchor`. Returns `(start, match_pos, len)`.
#[inline]
fn hc_resolve(
    input: &[u8],
    pos: usize,
    found: (usize, usize),
    anchor: usize,
) -> (usize, usize, usize) {
    let (mut mpos, mut mlen) = found;
    let mut spos = pos;
    while spos > anchor && mpos > 0 && input[spos - 1] == input[mpos - 1] {
        spos -= 1;
        mpos -= 1;
        mlen += 1;
    }
    (spos, mpos, mlen)
}

/// LZ4-HC-style match finder + parse (used for higher levels).
///
/// Maintains a hash-chain over 4-byte sequences (`head[hash]` = most recent
/// position; `chain[pos]` = previous position sharing that hash). For each
/// candidate start it walks the chain up to `nb_attempts` links and keeps the
/// longest match inside the 64 KiB window. A one-step lazy heuristic defers a
/// match when the next position offers a strictly longer one.
///
/// `dict` is an optional prefix of previously emitted output that matches may
/// reference (LZ4 linked-block mode). Internally `dict` and `input` are parsed
/// over one combined buffer; only positions inside `input` may *start* a
/// sequence, but their back-references may reach into the `dict` region.
fn encode_block_hc_dict(dict: &[u8], input: &[u8], out: &mut Vec<u8>, level: u8) {
    out.clear();
    if input.is_empty() {
        return;
    }
    // The current block is too small to host any match under the end-of-block
    // rules; emit it as literals regardless of the dictionary.
    if input.len() < MFLIMIT + 1 {
        emit_last_literals(input, out);
        return;
    }

    let dict_len = dict.len();
    // Combined view: dict bytes occupy [0, dict_len), the current block occupies
    // [dict_len, n). Matches can point anywhere behind a start position (subject
    // to MAX_DISTANCE), so a match starting in the block can reach into dict.
    // One contiguous allocation lets the existing finder address dict and block
    // uniformly with plain offsets.
    let buf: Vec<u8>;
    let input: &[u8] = if dict_len == 0 {
        input
    } else {
        let mut v = Vec::with_capacity(dict_len + input.len());
        v.extend_from_slice(dict);
        v.extend_from_slice(input);
        buf = v;
        &buf
    };

    let n = input.len();
    let nb_attempts = nb_attempts_for_level(level);

    let mut head = alloc::vec![HASH_EMPTY; HC_HASH_TABLE_SIZE];
    let mut chain = alloc::vec![HASH_EMPTY; n];

    // End-of-block limits are measured against the combined length `n`; since
    // the current block sits at the tail, this keeps the last 5 / 12 bytes of
    // the *block* literal exactly as the single-block path does.
    let match_limit = n - MFLIMIT; // last position a match may start at
    let hash_limit = n - MIN_MATCH - LAST_LITERALS; // last hashable position
    let forward_limit = n - LAST_LITERALS; // last 5 bytes stay literal

    // `inserted_through` is the count of positions already recorded in the
    // chain: positions [0, inserted_through) are inserted. We insert lazily so
    // each position is inserted exactly once and the chain stays strictly
    // ordered newest-first.
    let mut inserted_through: usize = 0;
    // Sequences may only start inside the current block.
    let mut anchor: usize = dict_len;
    let mut ip: usize = dict_len;

    // Insert all hashable positions in [inserted_through, up_to).
    macro_rules! insert_up_to {
        ($up_to:expr) => {{
            let up_to = $up_to;
            while inserted_through < up_to && inserted_through <= hash_limit {
                hc_insert(input, inserted_through, &mut head, &mut chain);
                inserted_through += 1;
            }
        }};
    }

    // Seed the chain with every dict position so block matches can find them.
    insert_up_to!(dict_len);

    while ip <= match_limit && ip <= hash_limit {
        // Ensure positions up to and including `ip` are in the chain.
        insert_up_to!(ip + 1);

        let found = hc_longest_match(input, ip, &head, &chain, nb_attempts, forward_limit);
        let (mut cur_start, mut cur_mpos, mut cur_len) = match found {
            None => {
                ip += 1;
                continue;
            }
            Some(f) => hc_resolve(input, ip, f, anchor),
        };

        // One-step lazy matching: while the next position offers a strictly
        // longer match, defer (the current first byte becomes a literal) and
        // chase the better match from there.
        loop {
            let next = cur_start + 1;
            if next > match_limit || next > hash_limit {
                break;
            }
            insert_up_to!(next + 1);
            if let Some(f) =
                hc_longest_match(input, next, &head, &chain, nb_attempts, forward_limit)
            {
                let (ns, nmp, nl) = hc_resolve(input, next, f, anchor);
                if nl > cur_len {
                    cur_start = ns;
                    cur_mpos = nmp;
                    cur_len = nl;
                    continue;
                }
            }
            break;
        }

        // Emit literals [anchor, cur_start) followed by the match.
        let literal_len = cur_start - anchor;
        let offset = (cur_start - cur_mpos) as u16;
        let match_excess = cur_len - MIN_MATCH;
        emit_sequence(
            &input[anchor..cur_start],
            literal_len,
            offset,
            match_excess,
            out,
        );

        let match_end = cur_start + cur_len;
        // Insert every position the match covers so later matches can point
        // inside it. `insert_up_to!` skips any already inserted by the lazy
        // walk, keeping the chain strictly ordered.
        insert_up_to!(match_end);

        anchor = match_end;
        ip = match_end;
    }

    emit_last_literals(&input[anchor..], out);
}

/// Encoded byte cost of `litlen` literals, per the LZ4 token/run-length rules.
///
/// The literal payload is `litlen` bytes; if `litlen >= 15` the run-length
/// nibble overflows and one or more extension bytes are appended:
/// `1 + (litlen - 15) / 255`. The token nibble itself is billed once per
/// sequence (see [`sequence_overhead`]), not here.
#[inline]
fn literals_price(litlen: usize) -> usize {
    let mut price = litlen;
    if litlen >= 15 {
        price += 1 + (litlen - 15) / 255;
    }
    price
}

/// Marginal cost of extending a literal run from length `run` to `run + 1`:
/// always 1 byte for the new literal, plus 1 more whenever the new length
/// crosses a run-length extension boundary (15, then every 255 after).
#[inline]
fn marginal_literal_price(run: usize) -> usize {
    1 + (literals_price(run + 1) - literals_price(run) - 1)
}

/// Fixed per-sequence overhead beyond the coupled literals: 1 token byte +
/// 2 offset bytes, plus the match-length run-extension bytes once the match
/// length nibble overflows (`mlen >= 19`).
#[inline]
fn sequence_overhead(mlen: usize) -> usize {
    let mut price = 1 + 2; // token + 16-bit offset
    if mlen >= ML_MASK_PLUS_MIN {
        price += 1 + (mlen - ML_MASK_PLUS_MIN) / 255;
    }
    price
}

/// `ML_MASK (15) + MINMATCH (4)` — the match length at which the match-length
/// nibble first overflows into extension bytes.
const ML_MASK_PLUS_MIN: usize = 15 + MIN_MATCH;

/// Match length at or beyond which the optimal parse stops enumerating every
/// shorter length and simply takes the whole match. A match this long is
/// effectively always worth taking in full (3 bytes of overhead amortised over
/// 64+ bytes), and the cap keeps the per-position inner loop bounded so highly
/// repetitive inputs stay near-linear instead of O(n²). Mirrors the role of
/// `sufficient_len` in the reference LZ4-HC optimal parser.
const OPT_SUFFICIENT_LEN: usize = 64;

/// One step of the chosen parse path, recovered by backtracking the DP.
#[derive(Clone, Copy)]
struct OptStep {
    /// Length of the literal run preceding this position's incoming edge.
    litlen: usize,
    /// `match_pos` of the incoming match, or `usize::MAX` for a literal step.
    match_pos: usize,
    /// Match length of the incoming edge (0 for a literal step).
    match_len: usize,
}

/// Price-based optimal parse (top levels).
///
/// Runs a forward dynamic program over the block: `price[i]` is the minimal
/// encoded byte cost to reach position `i`. Each position can advance by a
/// single literal (marginal literal price, tracking the run length so the
/// run-length token overflow is charged accurately) or by any match found via
/// the hash-chain finder (sequence overhead + the literal run it terminates).
/// Backtracking recovers the cheapest path, which is then emitted with the
/// shared sequence emitter — so the bitstream stays a valid LZ4 block.
///
/// `dict` is an optional prefix of previously emitted output that matches may
/// reference (LZ4 linked-block mode). The DP only traverses positions inside
/// the current block; matches found may point back into the `dict` region.
fn encode_block_optimal_dict(dict: &[u8], input: &[u8], out: &mut Vec<u8>, level: u8) {
    out.clear();
    if input.is_empty() {
        return;
    }
    if input.len() < MFLIMIT + 1 {
        emit_last_literals(input, out);
        return;
    }

    let dict_len = dict.len();
    // Combined buffer: dict at [0, dict_len), block at [dict_len, n). See
    // `encode_block_hc_dict` for the rationale.
    let buf: Vec<u8>;
    let input: &[u8] = if dict_len == 0 {
        input
    } else {
        let mut v = Vec::with_capacity(dict_len + input.len());
        v.extend_from_slice(dict);
        v.extend_from_slice(input);
        buf = v;
        &buf
    };

    let n = input.len();
    let nb_attempts = nb_attempts_for_level(level);

    let mut head = alloc::vec![HASH_EMPTY; HC_HASH_TABLE_SIZE];
    let mut chain = alloc::vec![HASH_EMPTY; n];

    let match_limit = n - MFLIMIT; // last position a match may start at
    let hash_limit = n - MIN_MATCH - LAST_LITERALS; // last hashable position
    let forward_limit = n - LAST_LITERALS; // last 5 bytes stay literal

    // DP arrays over positions 0..=n.
    // `price[i]` = min cost to encode input[0..i].
    // `run[i]` = literal-run length ending at i on the best path to i.
    // `step[i]` = the incoming edge used to reach i (for backtracking).
    let mut price = alloc::vec![usize::MAX; n + 1];
    let mut run = alloc::vec![0usize; n + 1];
    let mut step = alloc::vec![
        OptStep {
            litlen: 0,
            match_pos: usize::MAX,
            match_len: 0,
        };
        n + 1
    ];
    // The DP origin is the start of the current block, not byte 0: the dict
    // region is never traversed, only referenced.
    price[dict_len] = 0;

    // Insert all positions up to `up_to` (exclusive) that are hashable.
    let mut inserted_through = 0usize;
    macro_rules! insert_up_to {
        ($up_to:expr) => {{
            let up_to = $up_to;
            while inserted_through < up_to && inserted_through <= hash_limit {
                hc_insert(input, inserted_through, &mut head, &mut chain);
                inserted_through += 1;
            }
        }};
    }

    // Seed the chain with every dict position so block matches can find them.
    insert_up_to!(dict_len);

    let mut i = dict_len;
    while i < n {
        if price[i] == usize::MAX {
            i += 1;
            continue; // unreachable position
        }
        let cur_price = price[i];
        let cur_run = run[i];

        // Literal edge: advance one byte, extending the literal run.
        {
            let lit_cost = cur_price + marginal_literal_price(cur_run);
            if lit_cost < price[i + 1] {
                price[i + 1] = lit_cost;
                run[i + 1] = cur_run + 1;
                step[i + 1] = OptStep {
                    litlen: cur_run + 1,
                    match_pos: usize::MAX,
                    match_len: 0,
                };
            }
        }

        // Match edges: only valid starting positions can begin a match, and
        // only where a 4-byte hash is readable.
        if i > match_limit || i > hash_limit {
            i += 1;
            continue;
        }
        insert_up_to!(i + 1);
        let found = hc_longest_match(input, i, &head, &chain, nb_attempts, forward_limit);
        let (best_pos, best_len) = match found {
            Some(f) => f,
            None => {
                i += 1;
                continue;
            }
        };

        // The literal run that *would* precede this match was already paid for
        // in `cur_price`/`cur_run`. Emitting a match terminates that run, so
        // the new sequence's coupled-literal price equals what we already
        // charged for the run — i.e. taking the match adds only the sequence
        // overhead. (The token nibble that also encodes the literal length is
        // the single token byte we add here.)
        //
        // For a sufficiently long match, shorter splits are never preferable:
        // record the full-length edge, insert the positions it covers so later
        // matches can chain inside it, and fast-forward past the interior. This
        // keeps highly-repetitive inputs near-linear (no O(n²) DP sweep), while
        // the global DP still chooses among long matches and literal runs.
        if best_len >= OPT_SUFFICIENT_LEN {
            let end = i + best_len;
            let cost = cur_price + sequence_overhead(best_len);
            if cost < price[end] {
                price[end] = cost;
                run[end] = 0;
                step[end] = OptStep {
                    litlen: cur_run,
                    match_pos: best_pos,
                    match_len: best_len,
                };
            }
            insert_up_to!(end);
            i = end;
            continue;
        }

        // Short match: enumerate every length in [MIN_MATCH, best_len]; a
        // shorter match can line up a cheaper continuation, which is exactly
        // what the DP weighs.
        for mlen in MIN_MATCH..=best_len {
            let end = i + mlen;
            if end > n {
                break;
            }
            let cost = cur_price + sequence_overhead(mlen);
            if cost < price[end] {
                price[end] = cost;
                run[end] = 0;
                step[end] = OptStep {
                    litlen: cur_run,
                    match_pos: best_pos,
                    match_len: mlen,
                };
            }
        }
        i += 1;
    }

    // Backtrack from n to the block origin, collecting the path edges in
    // reverse.
    let mut path: Vec<OptStep> = Vec::new();
    let mut pos = n;
    while pos > dict_len {
        let s = step[pos];
        if s.match_pos == usize::MAX {
            // Literal edge: step back one byte. Collapse a contiguous literal
            // run into the match step that follows; here we just step.
            pos -= 1;
        } else {
            path.push(s);
            pos -= s.match_len;
        }
    }
    path.reverse();

    // Replay forward, emitting literals then each match.
    let mut anchor = dict_len;
    for s in &path {
        let match_start = {
            // The match's start position is the end-of-literal-run point. We
            // reconstruct it from the literal run length recorded on the edge.
            anchor + s.litlen
        };
        let offset = (match_start - s.match_pos) as u16;
        let match_excess = s.match_len - MIN_MATCH;
        emit_sequence(
            &input[anchor..match_start],
            s.litlen,
            offset,
            match_excess,
            out,
        );
        anchor = match_start + s.match_len;
    }
    emit_last_literals(&input[anchor..], out);
}

/// Write a single sequence (literals + offset + match-length excess).
fn emit_sequence(
    literals: &[u8],
    literal_len: usize,
    offset: u16,
    match_excess: usize,
    out: &mut Vec<u8>,
) {
    let lit_high = if literal_len >= 15 {
        15u8
    } else {
        literal_len as u8
    };
    let match_low = if match_excess >= 15 {
        15u8
    } else {
        match_excess as u8
    };
    let token = (lit_high << 4) | match_low;
    out.push(token);

    if literal_len >= 15 {
        let mut rem = literal_len - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(literals);

    out.push((offset & 0xFF) as u8);
    out.push((offset >> 8) as u8);

    if match_excess >= 15 {
        let mut rem = match_excess - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
}

/// Emit the closing literal-only sequence (no offset, no match-length).
fn emit_last_literals(literals: &[u8], out: &mut Vec<u8>) {
    let literal_len = literals.len();
    let lit_high = if literal_len >= 15 {
        15u8
    } else {
        literal_len as u8
    };
    out.push(lit_high << 4);
    if literal_len >= 15 {
        let mut rem = literal_len - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(literals);
}

/// Decode one LZ4 block from `input` into `out`.
///
/// `out` is cleared first; on success it contains the decompressed bytes.
///
/// `raw_max` bounds the decoded output: a single LZ4 block can expand a
/// match-copy by up to ~255×, so without a ceiling a small malicious block
/// could be coaxed into a multi-gigabyte allocation (decompression bomb).
/// Any literal or match append that would push `out.len()` past `raw_max`
/// returns [`Error::Corrupt`].
pub fn decode_block(input: &[u8], out: &mut Vec<u8>, raw_max: usize) -> Result<(), Error> {
    out.clear();
    decode_block_append(input, out, raw_max)
}

/// Decode one LZ4 block from `input`, **appending** the decompressed bytes
/// to `out`.
///
/// Whatever `out` already holds is history the block's matches may reach
/// back into (the previous blocks of an LZ4 frame in linked-block mode; an
/// offset can never exceed 65 535, so only the last 64 KiB matter). A match
/// reaching before the start of `out` is [`Error::InvalidDistance`].
///
/// `raw_max` bounds the bytes this block adds: a single LZ4 block can expand
/// a match-copy by up to ~255×, so without a ceiling a small malicious block
/// could be coaxed into a multi-gigabyte allocation (decompression bomb). Any
/// literal or match append that would grow the block past `raw_max` returns
/// [`Error::Corrupt`]. On error `out` holds an unspecified prefix of the
/// output.
pub(crate) fn decode_block_append(
    input: &[u8],
    out: &mut Vec<u8>,
    raw_max: usize,
) -> Result<(), Error> {
    if input.is_empty() {
        return Ok(());
    }
    // Every append below is checked against this; it can't overflow, being
    // at most the history length plus a block-size limit.
    let limit = out.len().saturating_add(raw_max);
    out.reserve(
        raw_max
            .min(input.len().saturating_mul(255))
            .saturating_add(WILD),
    );
    let mut ip = 0usize;
    let n = input.len();

    loop {
        let Some(&token) = input.get(ip) else {
            return Err(Error::UnexpectedEnd);
        };
        ip += 1;

        // Literal length
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                let Some(&b) = input.get(ip) else {
                    return Err(Error::UnexpectedEnd);
                };
                ip += 1;
                lit_len = lit_len.checked_add(b as usize).ok_or(Error::Corrupt)?;
                if b != 255 {
                    break;
                }
            }
        }

        if lit_len > 0 {
            if lit_len > n - ip {
                return Err(Error::UnexpectedEnd);
            }
            if lit_len > limit - out.len() {
                return Err(Error::Corrupt);
            }
            if lit_len <= WILD && n - ip >= WILD {
                // A fixed 16-byte append cut back to size beats a library
                // call for the usual short run.
                let end = out.len() + lit_len;
                out.extend_from_slice(&load16(&input[ip..]));
                out.truncate(end);
            } else {
                out.extend_from_slice(&input[ip..ip + lit_len]);
            }
            ip += lit_len;
        }

        // End of block: if no offset bytes follow, this was the closing
        // literal-only sequence.
        if ip == n {
            return Ok(());
        }
        if n - ip < 2 {
            return Err(Error::UnexpectedEnd);
        }
        let offset = (input[ip] as usize) | ((input[ip + 1] as usize) << 8);
        ip += 2;
        if offset == 0 || offset > out.len() {
            return Err(Error::InvalidDistance);
        }

        let mut match_excess = (token & 0x0F) as usize;
        if match_excess == 15 {
            loop {
                let Some(&b) = input.get(ip) else {
                    return Err(Error::UnexpectedEnd);
                };
                ip += 1;
                match_excess = match_excess.checked_add(b as usize).ok_or(Error::Corrupt)?;
                if b != 255 {
                    break;
                }
            }
        }
        let match_len = MIN_MATCH + match_excess;
        if match_len > limit - out.len() {
            return Err(Error::Corrupt);
        }
        copy_match(out, offset, match_len);
    }
}

/// Decode one LZ4 block from `input` into the start of `out`, with no
/// history before it (an independent block), and return its length.
///
/// The same block, with the same checks in the same order and the same
/// errors, as [`decode_block_append`] onto an empty `Vec` with the same
/// `raw_max`; the caller guarantees `out.len() >= raw_max`, so a block that
/// stays within `raw_max` always fits. Bytes of `out` past the returned
/// length are scratch (short copies may write a few bytes beyond the end of
/// a run), and on error `out` holds unspecified bytes.
pub(crate) fn decode_block_into(
    input: &[u8],
    out: &mut [u8],
    raw_max: usize,
) -> Result<usize, Error> {
    debug_assert!(out.len() >= raw_max);
    if input.is_empty() {
        return Ok(0);
    }
    let limit = raw_max.min(out.len());
    let mut ip = 0usize;
    let mut op = 0usize;
    let n = input.len();

    loop {
        let Some(&token) = input.get(ip) else {
            return Err(Error::UnexpectedEnd);
        };
        ip += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                let Some(&b) = input.get(ip) else {
                    return Err(Error::UnexpectedEnd);
                };
                ip += 1;
                lit_len = lit_len.checked_add(b as usize).ok_or(Error::Corrupt)?;
                if b != 255 {
                    break;
                }
            }
        }

        if lit_len > 0 {
            if lit_len > n - ip {
                return Err(Error::UnexpectedEnd);
            }
            if lit_len > limit - op {
                return Err(Error::Corrupt);
            }
            if lit_len <= WILD && n - ip >= WILD && out.len() - op >= WILD {
                out[op..op + WILD].copy_from_slice(&input[ip..ip + WILD]);
            } else {
                out[op..op + lit_len].copy_from_slice(&input[ip..ip + lit_len]);
            }
            ip += lit_len;
            op += lit_len;
        }

        if ip == n {
            return Ok(op);
        }
        if n - ip < 2 {
            return Err(Error::UnexpectedEnd);
        }
        let offset = (input[ip] as usize) | ((input[ip + 1] as usize) << 8);
        ip += 2;
        if offset == 0 || offset > op {
            return Err(Error::InvalidDistance);
        }

        let mut match_excess = (token & 0x0F) as usize;
        if match_excess == 15 {
            loop {
                let Some(&b) = input.get(ip) else {
                    return Err(Error::UnexpectedEnd);
                };
                ip += 1;
                match_excess = match_excess.checked_add(b as usize).ok_or(Error::Corrupt)?;
                if b != 255 {
                    break;
                }
            }
        }
        let match_len = MIN_MATCH + match_excess;
        if match_len > limit - op {
            return Err(Error::Corrupt);
        }
        copy_match_within(out, op, offset, match_len);
        op += match_len;
    }
}

/// Copy `len` bytes from `offset` bytes back to `out[dst..]` (LZ77 match
/// copy; the source may overlap the bytes being produced). The caller
/// checked `1 <= offset <= dst` and `dst + len <= out.len()`.
#[inline]
fn copy_match_within(out: &mut [u8], dst: usize, offset: usize, len: usize) {
    let start = dst - offset;
    if offset >= WILD && len <= 4 * WILD && out.len() - dst >= len + WILD {
        // 16 bytes at a time: each chunk reads only bytes already final (at
        // least 16 back); the last may run past the match into scratch.
        let mut i = 0;
        while i < len {
            out.copy_within(start + i..start + i + WILD, dst + i);
            i += WILD;
        }
    } else if offset >= len {
        // Non-overlapping: one memmove.
        out.copy_within(start..start + len, dst);
    } else if offset == 1 {
        // Run of one byte: a fill.
        let b = out[start];
        out[dst..dst + len].fill(b);
    } else if offset < WILD && out.len() - dst >= len + WILD {
        // Short period: lay 16 bytes of the pattern out once, then store
        // it at steps of a whole number of periods (the last store may run
        // past the match into scratch).
        let mut p = [0u8; WILD];
        p[..offset].copy_from_slice(&out[start..dst]);
        for i in offset..WILD {
            p[i] = p[i - offset];
        }
        let step = WILD - WILD % offset;
        let mut i = 0;
        while i < len {
            out[dst + i..dst + i + WILD].copy_from_slice(&p);
            i += step;
        }
    } else {
        // Overlapping: the output from `start` on is periodic with period
        // `offset`, so whatever has been produced since `start` (a whole
        // number of periods) can be copied as-is, doubling every round.
        let end = dst + len;
        let mut pos = dst;
        while pos < end {
            let k = (end - pos).min(pos - start);
            out.copy_within(start..start + k, pos);
            pos += k;
        }
    }
}

/// Fixed-size chunk for short literal runs and match copies: appended
/// whole, then the `Vec` is cut back to the right length.
const WILD: usize = 16;

#[inline(always)]
fn load16(s: &[u8]) -> [u8; WILD] {
    let mut v = [0u8; WILD];
    v.copy_from_slice(&s[..WILD]);
    v
}

/// Append `len` bytes copied from `offset` bytes back in `out` (LZ77 match
/// copy; the source may overlap the bytes being produced). The caller checked
/// `1 <= offset <= out.len()`.
#[inline]
pub(crate) fn copy_match(out: &mut Vec<u8>, offset: usize, len: usize) {
    let start = out.len() - offset;
    let end = out.len() + len;
    if offset >= WILD && len <= 4 * WILD {
        // 16 bytes at a time: each chunk reads only bytes already final
        // (at least 16 back), the last one may overshoot and is cut back.
        let mut src = start;
        while out.len() < end {
            let v = load16(&out[src..]);
            out.extend_from_slice(&v);
            src += WILD;
        }
        out.truncate(end);
    } else if offset >= len {
        // Non-overlapping: one memcpy.
        out.extend_from_within(start..end - offset);
    } else if offset == 1 {
        // Run of one byte: a fill.
        let b = out[start];
        out.resize(end, b);
    } else if offset < WILD {
        // Short period: the output from `start` on repeats every `offset`
        // bytes. Lay 16 bytes of the pattern out once, then append it at
        // steps of a whole number of periods.
        let mut p = [0u8; WILD];
        p[..offset].copy_from_slice(&out[start..]);
        for i in offset..WILD {
            p[i] = p[i - offset];
        }
        let step = WILD - WILD % offset;
        while out.len() < end {
            let next = out.len() + step;
            out.extend_from_slice(&p);
            out.truncate(next);
        }
        out.truncate(end);
    } else {
        // Overlapping: the output from `start` on is periodic with period
        // `offset`, so any prefix of it whose length is a multiple of the
        // period can be appended as-is. Copying everything produced since
        // `start` doubles the copied region each round, so the number of
        // rounds is logarithmic in `len`.
        let mut remaining = len;
        while remaining > 0 {
            let chunk = remaining.min(out.len() - start);
            out.extend_from_within(start..start + chunk);
            remaining -= chunk;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(data: &[u8]) {
        let mut encoded = Vec::new();
        encode_block(data, &mut encoded);
        let mut decoded = Vec::new();
        decode_block(&encoded, &mut decoded, usize::MAX).expect("decode");
        assert_eq!(decoded, data);
    }

    fn round_trip_level(data: &[u8], level: u8) {
        let mut encoded = Vec::new();
        encode_block_level(data, &mut encoded, level);
        let mut decoded = Vec::new();
        decode_block(&encoded, &mut decoded, usize::MAX).expect("decode");
        assert_eq!(decoded, data, "round-trip mismatch at level {level}");
    }

    #[test]
    fn empty() {
        round_trip(&[]);
    }

    #[test]
    fn short() {
        round_trip(b"hello");
    }

    #[test]
    fn run() {
        let v = alloc::vec![b'a'; 1024];
        round_trip(&v);
    }

    #[test]
    fn repeated_text() {
        let mut v = Vec::new();
        for _ in 0..200 {
            v.extend_from_slice(b"the quick brown fox jumps over the lazy dog. ");
        }
        round_trip(&v);
    }

    #[test]
    fn hc_round_trip_all_levels() {
        let mut text = Vec::new();
        for _ in 0..200 {
            text.extend_from_slice(b"the quick brown fox jumps over the lazy dog. ");
        }
        // Pseudo-random data exercises the no-match / chain-miss paths.
        let mut prng = Vec::new();
        let mut s: u32 = 0x1234_5678;
        for _ in 0..8192 {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            prng.push((s >> 16) as u8);
        }
        for level in 0..=12u8 {
            round_trip_level(&text, level);
            round_trip_level(b"hello", level);
            round_trip_level(&[], level);
            round_trip_level(&alloc::vec![b'x'; 5000], level);
            round_trip_level(&prng, level);
        }
    }

    #[test]
    fn hc_not_worse_than_fast() {
        let mut v = Vec::new();
        for i in 0..5000u32 {
            v.extend_from_slice(&i.to_le_bytes());
            v.extend_from_slice(b"common suffix string here ");
        }
        let mut fast = Vec::new();
        encode_block(&v, &mut fast);
        let mut hc = Vec::new();
        encode_block_level(&v, &mut hc, 9);
        assert!(
            hc.len() <= fast.len(),
            "hc {} should be <= fast {}",
            hc.len(),
            fast.len()
        );
    }

    /// Walk an encoded block and assert it obeys the strict end-of-block rules
    /// the reference `lz4` decoder enforces: the last 5 bytes are literals, and
    /// no match starts within the final `MFLIMIT` (12) bytes of the block.
    ///
    /// `raw_len` is the decoded length (so we can compute output positions).
    fn assert_eob_rules(encoded: &[u8], raw_len: usize) {
        if encoded.is_empty() {
            assert_eq!(raw_len, 0);
            return;
        }
        let mut i = 0usize;
        let mut outpos = 0usize;
        let n = encoded.len();
        loop {
            let token = encoded[i];
            i += 1;
            let mut lit = (token >> 4) as usize;
            if lit == 15 {
                loop {
                    let b = encoded[i];
                    i += 1;
                    lit += b as usize;
                    if b != 255 {
                        break;
                    }
                }
            }
            i += lit;
            outpos += lit;
            if i == n {
                // Closing literal-only sequence: the spec requires the final
                // run be at least LAST_LITERALS bytes (unless the whole block
                // is shorter than that).
                if raw_len >= LAST_LITERALS {
                    assert!(
                        lit >= LAST_LITERALS,
                        "final literal run {lit} < {LAST_LITERALS}"
                    );
                }
                break;
            }
            // A match follows. Its start in the decoded stream is `outpos`.
            let match_start = outpos;
            assert!(
                match_start + MFLIMIT <= raw_len,
                "match starts at {match_start}, within MFLIMIT of end {raw_len}"
            );
            i += 2; // offset
            let mut ml = (token & 0x0F) as usize;
            if ml == 15 {
                loop {
                    let b = encoded[i];
                    i += 1;
                    ml += b as usize;
                    if b != 255 {
                        break;
                    }
                }
            }
            ml += MIN_MATCH;
            outpos += ml;
        }
        assert_eq!(outpos, raw_len, "decoded length mismatch");
    }

    #[test]
    fn end_of_block_rules_all_levels() {
        // Construct an input whose best parse lands a match right up against
        // the end of the block — exactly the case that previously produced a
        // block the reference decoder rejected (a match starting inside the
        // final MFLIMIT bytes).
        let mut v = Vec::new();
        for _ in 0..400 {
            v.extend_from_slice(b"alpha beta gamma delta epsilon ");
        }
        // Append a tail that repeats earlier content so a match is tempting at
        // the very end.
        v.extend_from_slice(b"alpha beta gamma delta epsilon");

        for level in 0..=12u8 {
            let mut enc = Vec::new();
            encode_block_level(&v, &mut enc, level);
            assert_eob_rules(&enc, v.len());
            // And it must still round-trip.
            let mut dec = Vec::new();
            decode_block(&enc, &mut dec, usize::MAX).expect("decode");
            assert_eq!(dec, v, "round-trip at level {level}");
        }
    }

    /// Every offset 1..=70 with lengths around the chunk sizes, behind
    /// literal runs of every length 0..=40: the decoder must match a
    /// byte-at-a-time reference.
    #[test]
    fn match_copies_match_bytewise_reference() {
        let push_len = |blk: &mut Vec<u8>, mut v: usize| {
            while v >= 255 {
                blk.push(255);
                v -= 255;
            }
            blk.push(v as u8);
        };
        let mut blk = Vec::new();
        let mut want: Vec<u8> = Vec::new();
        let mut lit = 0usize;
        for offset in 1..=70usize {
            for len in [
                4usize, 5, 7, 8, 15, 16, 17, 19, 31, 32, 33, 47, 64, 65, 100, 300,
            ] {
                let lits: Vec<u8> =
                    (0..(lit % 41).max(if want.len() < offset { offset } else { 0 }))
                        .map(|i| (i * 7 + lit) as u8)
                        .collect();
                lit += 3;
                let lt = lits.len().min(15);
                let mt = (len - MIN_MATCH).min(15);
                blk.push((lt << 4 | mt) as u8);
                if lt == 15 {
                    push_len(&mut blk, lits.len() - 15);
                }
                blk.extend_from_slice(&lits);
                want.extend_from_slice(&lits);
                blk.extend_from_slice(&(offset as u16).to_le_bytes());
                if mt == 15 {
                    push_len(&mut blk, len - MIN_MATCH - 15);
                }
                for _ in 0..len {
                    want.push(want[want.len() - offset]);
                }
            }
        }
        blk.push(0x50);
        blk.extend_from_slice(b"tail!");
        want.extend_from_slice(b"tail!");
        let mut dec = Vec::new();
        decode_block(&blk, &mut dec, usize::MAX).expect("decode");
        assert_eq!(dec, want);
    }
}
