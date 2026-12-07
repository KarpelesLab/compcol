//! Brotli prefix-code emission (RFC 7932 §3.4 and §3.5).
//!
//! Two paths:
//!
//! - [`emit_simple_nsym1`] writes a simple prefix code with NSYM=1
//!   (one symbol, zero bits per decode). Used when an alphabet has a
//!   single nonzero-frequency symbol — e.g., a degenerate distance
//!   tree when the encoder emits no back-references in this meta-
//!   block.
//!
//! - [`emit_complex_prefix_code`] writes a complex prefix code given a
//!   per-symbol code-length array. The lengths are RLE-encoded using
//!   the 18-symbol code-length alphabet (literal lengths 0..=15 + the
//!   repeat-previous-nonzero meta-code 16 + the run-of-zeros meta-code
//!   17), itself encoded with a Huffman code over 6 cl-cl symbols
//!   whose lengths are emitted with the fixed cl-cl code values.
//!
//! Codeword bit order follows the decoder: each codeword's MSB is the
//! first stream bit. Since the underlying byte stream is LSB-first,
//! canonical (MSB-first) code values are pre-reversed before passing
//! to the writer.

use alloc::vec;
use alloc::vec::Vec;

use super::BitWriter;

// ─── inlined helpers (cannot depend on the deflate-gated crate-level
//      `bits` and `huffman` modules since the brotli feature can be
//      enabled in isolation) ────────────────────────────────────────────

/// Reverse the lowest `n` bits of `v`. Used to pre-reverse MSB-first
/// canonical codes before LSB-first emission.
pub(crate) const fn reverse_bits(mut v: u32, n: u32) -> u32 {
    let mut out = 0u32;
    let mut i = 0;
    while i < n {
        out = (out << 1) | (v & 1);
        v >>= 1;
        i += 1;
    }
    out
}

/// Pool element used by `length_limited_huffman`.
#[derive(Clone, Copy)]
enum PoolKind {
    Coin(u16),
    Pair(u32, u32),
}
struct PoolElement {
    cost: u64,
    kind: PoolKind,
}

/// Compute optimal code lengths bounded by `max_length` for the given
/// frequency vector via Larmore–Hirschberg package-merge. Mirrors the
/// implementation in `crate::huffman` exactly.
pub(crate) fn length_limited_huffman(freqs: &[u32], max_length: u8) -> Vec<u8> {
    assert!(
        max_length > 0 && max_length <= 15,
        "max_length must be 1..=15"
    );
    let mut out = vec![0u8; freqs.len()];
    let mut coins: Vec<(u32, u16)> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| if f > 0 { Some((f, i as u16)) } else { None })
        .collect();
    let n = coins.len();
    if n == 0 {
        return out;
    }
    if n == 1 {
        out[coins[0].1 as usize] = 1;
        return out;
    }
    assert!(n <= 1usize << max_length, "alphabet too big for max_length");
    coins.sort_by_key(|&(f, _)| f);

    // Usually the plain Huffman code already fits in `max_length` bits;
    // it is then just as cheap as the package-merge result, and far
    // quicker to build.
    if huffman_lengths_sorted(&coins, &mut out) <= max_length {
        return out;
    }
    out.fill(0);
    package_merge(&coins, max_length, &mut out);
    out
}

/// Larmore–Hirschberg package-merge over `coins` (`(frequency, symbol)`,
/// at least two, sorted by frequency): optimal code lengths of at most
/// `max_length` bits, added into `out[symbol]` (which starts zeroed).
fn package_merge(coins: &[(u32, u16)], max_length: u8, out: &mut [u8]) {
    let n = coins.len();
    let mut pool: Vec<PoolElement> = Vec::with_capacity(n * (max_length as usize) * 2 + 8);
    let mut current: Vec<u32> = Vec::with_capacity(2 * n);
    for &(f, sym) in coins {
        pool.push(PoolElement {
            cost: f as u64,
            kind: PoolKind::Coin(sym),
        });
        current.push((pool.len() - 1) as u32);
    }

    for _ in 1..max_length {
        let mut packages: Vec<u32> = Vec::with_capacity(current.len() / 2);
        let mut i = 0;
        while i + 1 < current.len() {
            let a = current[i];
            let b = current[i + 1];
            let cost = pool[a as usize].cost + pool[b as usize].cost;
            pool.push(PoolElement {
                cost,
                kind: PoolKind::Pair(a, b),
            });
            packages.push((pool.len() - 1) as u32);
            i += 2;
        }

        let coin_start = pool.len();
        for &(f, sym) in coins {
            pool.push(PoolElement {
                cost: f as u64,
                kind: PoolKind::Coin(sym),
            });
        }
        let fresh_coins: Vec<u32> = (coin_start..pool.len()).map(|i| i as u32).collect();

        let mut merged: Vec<u32> = Vec::with_capacity(fresh_coins.len() + packages.len());
        let (mut ci, mut pi) = (0usize, 0usize);
        while ci < fresh_coins.len() && pi < packages.len() {
            if pool[fresh_coins[ci] as usize].cost <= pool[packages[pi] as usize].cost {
                merged.push(fresh_coins[ci]);
                ci += 1;
            } else {
                merged.push(packages[pi]);
                pi += 1;
            }
        }
        merged.extend_from_slice(&fresh_coins[ci..]);
        merged.extend_from_slice(&packages[pi..]);
        current = merged;
    }

    let pick = 2 * n - 2;
    let mut stack: Vec<u32> = Vec::with_capacity(32);
    for &root in &current[..pick] {
        stack.clear();
        stack.push(root);
        while let Some(idx) = stack.pop() {
            match pool[idx as usize].kind {
                PoolKind::Coin(sym) => out[sym as usize] += 1,
                PoolKind::Pair(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
            }
        }
    }
}

/// Unrestricted Huffman code lengths for `coins` (`(frequency, symbol)`,
/// at least two, sorted by frequency), written to `out[symbol]`; returns
/// the longest. Two-queue construction: leaves are consumed in sorted
/// order and internal nodes are created in non-decreasing weight order,
/// so the two lightest nodes are always at the heads of the two queues.
fn huffman_lengths_sorted(coins: &[(u32, u16)], out: &mut [u8]) -> u8 {
    let n = coins.len();
    debug_assert!(n >= 2);
    let nodes = 2 * n - 1;
    let mut weight: Vec<u64> = Vec::with_capacity(nodes);
    weight.extend(coins.iter().map(|&(f, _)| f as u64));
    let mut parent = vec![0u32; nodes];
    let (mut leaf, mut inner) = (0usize, n);
    for k in n..nodes {
        let mut pick = || {
            // Ties go to the leaf, which keeps the code shallower.
            let i = if leaf < n && (inner >= k || weight[leaf] <= weight[inner]) {
                leaf += 1;
                leaf - 1
            } else {
                inner += 1;
                inner - 1
            };
            (i, weight[i])
        };
        let (a, wa) = pick();
        let (b, wb) = pick();
        parent[a] = k as u32;
        parent[b] = k as u32;
        weight.push(wa + wb);
    }
    // Every node's parent has a higher index, so depths can be filled in
    // from the root (the last node) downwards.
    let mut depth = vec![0u8; nodes];
    let mut max = 0u8;
    for k in (0..nodes - 1).rev() {
        depth[k] = depth[parent[k] as usize].saturating_add(1);
        if k < n {
            out[coins[k].1 as usize] = depth[k];
            max = max.max(depth[k]);
        }
    }
    max
}

/// Compute canonical MSB-first codes per RFC 1951 §3.2.2 (also used
/// in brotli §3.2). Slot `i` holds the code for symbol `i`; the value
/// is meaningless when `lengths[i] == 0`.
pub(crate) fn canonical_codes_from_lengths(lengths: &[u8]) -> Vec<u16> {
    let mut count = [0u32; 16];
    for &len in lengths {
        debug_assert!(len <= 15);
        if len > 0 {
            count[len as usize] += 1;
        }
    }
    let mut next_code = [0u32; 16];
    let mut code: u32 = 0;
    for bits in 1..=15 {
        code = (code + count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut out = vec![0u16; lengths.len()];
    for (i, &len) in lengths.iter().enumerate() {
        if len > 0 {
            out[i] = next_code[len as usize] as u16;
            next_code[len as usize] += 1;
        }
    }
    out
}

/// Minimum bits needed to represent any symbol of an alphabet of the
/// given size. Mirrors the decoder's `alphabet_bits`.
pub(crate) fn alphabet_bits(alphabet_size: u32) -> u32 {
    if alphabet_size <= 1 {
        return 0;
    }
    let mut n = 1u32;
    while (1u32 << n) < alphabet_size {
        n += 1;
    }
    n
}

/// Emit a simple prefix code with NSYM=1 (one symbol, zero bits per
/// decoded use). `alphabet_size` controls how many bits the symbol
/// value field takes.
pub(crate) fn emit_simple_nsym1(
    bw: &mut BitWriter,
    out: &mut Vec<u8>,
    symbol: u32,
    alphabet_size: u32,
) {
    // 2 bits prefix-code-type = 1 (simple)
    bw.write(1, 2, out);
    // 2 bits NSYM-1 = 0
    bw.write(0, 2, out);
    let ab = alphabet_bits(alphabet_size);
    bw.write(symbol, ab, out);
}

/// Emit a simple prefix code with NSYM=2 (two symbols, each 1 bit).
/// Returns the 1-bit code values (LSB-first) for the two listed
/// symbols in input order: `(code_for_symbols[0], code_for_symbols[1])`.
///
/// Per §3.4 the two symbols are emitted in ascending value order and
/// assigned codes "0" and "1" canonically. The wire-format symbol
/// fields are listed in this same ascending order too.
pub(crate) fn emit_simple_nsym2(
    bw: &mut BitWriter,
    out: &mut Vec<u8>,
    symbols: [u32; 2],
    alphabet_size: u32,
) -> [u32; 2] {
    debug_assert!(symbols[0] != symbols[1], "NSYM=2 requires distinct symbols");
    // 2 bits prefix-code-type = 1 (simple)
    bw.write(1, 2, out);
    // 2 bits NSYM-1 = 1 (NSYM = 2)
    bw.write(1, 2, out);
    // Sort symbols ascending — spec requires this so the canonical code
    // assignment matches.
    let (lo, hi) = if symbols[0] < symbols[1] {
        (symbols[0], symbols[1])
    } else {
        (symbols[1], symbols[0])
    };
    let ab = alphabet_bits(alphabet_size);
    bw.write(lo, ab, out);
    bw.write(hi, ab, out);
    // Canonical assignment: lo → "0" (code 0, length 1), hi → "1" (code 1).
    // Bit-reversed (length 1): same values. Map back to input order.
    let lo_code = 0u32;
    let hi_code = 1u32;
    if symbols[0] < symbols[1] {
        [lo_code, hi_code]
    } else {
        [hi_code, lo_code]
    }
}

/// Pre-reversed cl-cl code values indexed by length value 0..=5.
///
/// The decoder builds the cl-cl Huffman tree from the canonical
/// lengths `[(0,2), (1,4), (2,3), (3,2), (4,2), (5,4)]`. The canonical
/// (MSB-first) codes are:
///
///   sym 0 → "00"   (length 2)
///   sym 3 → "01"   (length 2)
///   sym 4 → "10"   (length 2)
///   sym 2 → "110"  (length 3)
///   sym 1 → "1110" (length 4)
///   sym 5 → "1111" (length 4)
///
/// Pre-reversed for LSB-first emission so the first bit emitted is the
/// MSB of the canonical code.
///
/// Tuple is `(bit_count, lsb_first_value)`.
const CL_CL_CODES: [(u32, u32); 6] = [
    (2, 0b00),   // sym 0 ("00")   reversed → 0b00
    (4, 0b0111), // sym 1 ("1110") reversed → 0b0111 = 7
    (3, 0b011),  // sym 2 ("110")  reversed → 0b011  = 3
    (2, 0b10),   // sym 3 ("01")   reversed → 0b10   = 2
    (2, 0b01),   // sym 4 ("10")   reversed → 0b01   = 1
    (4, 0b1111), // sym 5 ("1111") reversed → 0b1111 = 15
];

/// Code-length symbol order from §3.5.
const CODE_LENGTH_ORDER: [usize; 18] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

#[derive(Clone, Copy)]
struct RleSymbol {
    sym: u8,
    extra_value: u32,
    extra_bits: u32,
}

/// RLE-encode a code-length sequence per §3.5: code 17 for runs of
/// zeros, code 16 for runs of the previous non-zero length, both chained
/// for long runs (a code repeated right after itself extends the run: by
/// `8 * (run - 2)` zeros plus its own, `4 * (run - 2)` lengths for code
/// 16). Trailing zeros are not sent.
fn rle_encode_lengths(lengths: &[u8]) -> Vec<RleSymbol> {
    let end = lengths.iter().rposition(|&l| l != 0).map_or(0, |i| i + 1);
    let lengths = &lengths[..end];
    let mut out: Vec<RleSymbol> = Vec::new();
    // The decoder's "previous non-zero code length" starts at 8.
    let mut prev = 8u8;
    let mut i = 0usize;
    while i < lengths.len() {
        let cur = lengths[i];
        let run = lengths[i..].iter().take_while(|&&l| l == cur).count();
        if cur == 0 {
            push_run(&mut out, 0, run, 17, 3);
        } else {
            let mut left = run;
            if prev != cur {
                out.push(RleSymbol::literal(cur));
                left -= 1;
            }
            push_run(&mut out, cur, left, 16, 2);
            prev = cur;
        }
        i += run;
    }
    out
}

/// Append `run` more of the length `len` (the previous non-zero one, or
/// zero) as literals or a chain of the repeat code `code`, whose extra
/// field has `bits` bits.
fn push_run(out: &mut Vec<RleSymbol>, len: u8, mut run: usize, code: u8, bits: u32) {
    // A count one past what a single code reaches takes two codes either
    // way; a literal and one code read more simply.
    if run == (1 << bits) + 3 {
        out.push(RleSymbol::literal(len));
        run -= 1;
    }
    if run < 3 {
        out.extend((0..run).map(|_| RleSymbol::literal(len)));
        return;
    }
    // The chain's extra fields are the digits (base `1 << bits`) of
    // `run - 3`, each step taking one off what the next ones count; most
    // significant first.
    let start = out.len();
    let mut rest = run - 3;
    loop {
        out.push(RleSymbol {
            sym: code,
            extra_value: (rest & ((1 << bits) - 1)) as u32,
            extra_bits: bits,
        });
        rest >>= bits;
        if rest == 0 {
            break;
        }
        rest -= 1;
    }
    out[start..].reverse();
}

impl RleSymbol {
    fn literal(len: u8) -> Self {
        RleSymbol {
            sym: len,
            extra_value: 0,
            extra_bits: 0,
        }
    }
}

/// How a complex prefix code goes out: its code lengths run-length
/// coded, the code-length code over those symbols, and how many of the
/// code-length code's lengths are sent.
struct CodePlan {
    rle: Vec<RleSymbol>,
    cl_lengths: [u8; 18],
    emit_up_to: usize,
}

impl CodePlan {
    fn new(lengths: &[u8]) -> Self {
        let rle = rle_encode_lengths(lengths);
        // Frequencies of the code-length symbols, then a length-limited
        // Huffman code over them (at most 5 bits). When the run-length
        // coding uses a single symbol (every length the initial 8, sent
        // as repeats), another one gets a length too so that the
        // code-length code is complete.
        let mut cl_freq = [0u32; 18];
        for s in &rle {
            cl_freq[s.sym as usize] += 1;
        }
        if cl_freq.iter().filter(|&&f| f != 0).count() < 2 {
            let other = if cl_freq[0] == 0 { 0 } else { 1 };
            cl_freq[other] = 1;
        }
        let mut cl_lengths = [0u8; 18];
        for (c, &l) in cl_lengths
            .iter_mut()
            .zip(&length_limited_huffman(&cl_freq, 5))
        {
            *c = l;
        }
        debug_assert!(
            cl_lengths
                .iter()
                .filter(|&&l| l > 0)
                .map(|&l| 32u32 >> l)
                .sum::<u32>()
                == 32
        );
        // The lengths go out in CODE_LENGTH_ORDER, up to the last non-zero
        // one (the decoder stops once the Kraft sum is reached).
        let mut space: i32 = 32;
        let mut last_nonzero = 0;
        for (idx, &sym_pos) in CODE_LENGTH_ORDER.iter().enumerate() {
            let v = cl_lengths[sym_pos];
            if v != 0 {
                space -= 32 >> (v as i32);
                last_nonzero = idx;
                if space <= 0 {
                    break;
                }
            }
        }
        debug_assert_eq!(space, 0, "cl-cl Kraft sum (lengths={cl_lengths:?})");
        Self {
            rle,
            cl_lengths,
            emit_up_to: last_nonzero + 1,
        }
    }

    /// Bits the code takes to send.
    fn bits(&self) -> u64 {
        let head: u32 = CODE_LENGTH_ORDER[..self.emit_up_to]
            .iter()
            .map(|&sym_pos| CL_CL_CODES[self.cl_lengths[sym_pos] as usize].0)
            .sum();
        let body: u32 = self
            .rle
            .iter()
            .map(|s| self.cl_lengths[s.sym as usize] as u32 + s.extra_bits)
            .sum();
        2 + head as u64 + body as u64
    }

    fn emit(&self, bw: &mut BitWriter, out: &mut Vec<u8>) {
        // 2-bit prefix-code-type = HSKIP = 0 (complex code, no skip).
        bw.write(0, 2, out);
        for &sym_pos in &CODE_LENGTH_ORDER[..self.emit_up_to] {
            let (n, code) = CL_CL_CODES[self.cl_lengths[sym_pos] as usize];
            bw.write(code, n, out);
        }
        let cl_codes = canonical_codes_from_lengths(&self.cl_lengths);
        for s in &self.rle {
            let len = self.cl_lengths[s.sym as usize] as u32;
            debug_assert!(len > 0, "RLE symbol {} has no code", s.sym);
            bw.write(reverse_bits(cl_codes[s.sym as usize] as u32, len), len, out);
            if s.extra_bits > 0 {
                bw.write(s.extra_value, s.extra_bits, out);
            }
        }
    }
}

/// Emit a complex prefix code from a per-symbol code-length list and
/// return the canonical (MSB-first, not bit-reversed) codes the caller
/// uses to emit data symbols.
///
/// Panics in debug mode if `lengths` does not form a valid full prefix
/// code (Kraft equality for ≥ 2 nonzero entries) — caller must ensure
/// this; usually by passing the output of `length_limited_huffman`.
pub(crate) fn emit_complex_prefix_code(
    bw: &mut BitWriter,
    out: &mut Vec<u8>,
    lengths: &[u8],
) -> Vec<u16> {
    CodePlan::new(lengths).emit(bw, out);
    canonical_codes_from_lengths(lengths)
}

/// Build a code-length array of size `alphabet_size` from frequencies
/// (limited to 15 bits per code). Returns all-zero when no symbol has
/// nonzero frequency.
///
/// With `even`: the code lengths themselves are sent run-length coded,
/// so a code whose lengths repeat more can cost less in all though it
/// codes the symbols a little worse: the code of the frequencies as they
/// are is weighed against those of the frequencies evened out over
/// stretches of neighbouring symbols that occur about as often
/// ([`even_out`]), and the cheapest, header and symbols together, is
/// taken. That takes a few times as long, which the lower qualities,
/// with their smaller meta-blocks, feel.
pub(crate) fn build_huffman_lengths(freqs: &[u32], alphabet_size: usize, even: bool) -> Vec<u8> {
    debug_assert!(freqs.len() <= alphabet_size);
    let with = |f: &[u32]| {
        let lens = length_limited_huffman(f, 15);
        let mut out = alloc::vec![0u8; alphabet_size];
        out[..lens.len()].copy_from_slice(&lens);
        out
    };
    let mut best = with(freqs);
    let used = freqs.iter().filter(|&&f| f != 0).count();
    if !even || used < 8 {
        return best;
    }
    let cost = |lens: &[u8]| -> u64 {
        let data: u64 = freqs
            .iter()
            .zip(lens)
            .map(|(&f, &l)| f as u64 * l as u64)
            .sum();
        data + CodePlan::new(lens).bits()
    };
    let mut best_cost = cost(&best);
    let mut evened = freqs.to_vec();
    for tolerance in [2u32, 4, 8] {
        evened.copy_from_slice(freqs);
        if !even_out(&mut evened, tolerance) {
            continue;
        }
        let lens = with(&evened);
        let c = cost(&lens);
        if c < best_cost {
            best_cost = c;
            best = lens;
        }
    }
    best
}

/// Even out the non-zero frequencies of `f` over stretches of neighbouring
/// symbols that are within about `1 / tolerance` of the stretch's mean (or
/// a few counts of it, for rare symbols), so that they get the same code
/// length; zero frequencies stay zero (and non-zero ones non-zero).
/// Returns whether anything changed.
fn even_out(f: &mut [u32], tolerance: u32) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i < f.len() {
        if f[i] == 0 {
            i += 1;
            continue;
        }
        // The longest stretch from `i` whose counts stay near its mean.
        let (mut sum, mut j) = (0u64, i);
        while j < f.len() && f[j] != 0 {
            let n = (j - i) as u64;
            let c = f[j] as u64;
            if n > 0 {
                let slack = sum / (n * tolerance as u64) + 2;
                if c * n + slack * n < sum || c * n > sum + slack * n {
                    break;
                }
            }
            sum += c;
            j += 1;
        }
        let n = j - i;
        if n >= 4 {
            let mean = ((sum + n as u64 / 2) / n as u64).max(1) as u32;
            for x in &mut f[i..j] {
                changed |= *x != mean;
                *x = mean;
            }
        }
        i = j.max(i + 1);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alphabet_bits_known_values() {
        assert_eq!(alphabet_bits(1), 0);
        assert_eq!(alphabet_bits(2), 1);
        assert_eq!(alphabet_bits(16), 4);
        assert_eq!(alphabet_bits(64), 6);
        assert_eq!(alphabet_bits(256), 8);
        assert_eq!(alphabet_bits(704), 10);
    }

    #[test]
    fn rle_drops_trailing_zeros() {
        let lens = [3u8, 4, 0, 0, 0, 0, 0];
        let rle = rle_encode_lengths(&lens);
        let last = rle.last().unwrap();
        assert!(last.sym != 0 && last.sym != 17);
    }

    /// The code lengths an RLE sequence stands for, read as RFC 7932
    /// §3.5 says.
    fn rle_decode(rle: &[RleSymbol]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut prev_len = 8u8;
        // (repeat code, its run so far) of the last symbol, if a repeat.
        let mut last: Option<(u8, usize)> = None;
        for s in rle {
            match s.sym {
                16 | 17 => {
                    let (len, mul) = if s.sym == 16 { (prev_len, 4) } else { (0, 8) };
                    let old = match last {
                        Some((c, r)) if c == s.sym => r,
                        _ => 0,
                    };
                    let new =
                        if old > 0 { mul * (old - 2) } else { 0 } + 3 + s.extra_value as usize;
                    out.extend(core::iter::repeat_n(len, new - old));
                    last = Some((s.sym, new));
                }
                l => {
                    out.push(l);
                    if l != 0 {
                        prev_len = l;
                    }
                    last = None;
                }
            }
        }
        out
    }

    #[test]
    fn code_length_code_is_complete_when_all_lengths_repeat() {
        // 256 lengths of 8: all of them repeats of the initial previous
        // length, so the run-length coding uses code 16 alone.
        let plan = CodePlan::new(&[8u8; 256]);
        assert!(plan.rle.iter().all(|s| s.sym == 16));
        let kraft: u32 = plan
            .cl_lengths
            .iter()
            .filter(|&&l| l > 0)
            .map(|&l| 32 >> l)
            .sum();
        assert_eq!(kraft, 32);
        assert!(plan.cl_lengths.iter().filter(|&&l| l > 0).count() >= 2);
    }

    #[test]
    fn rle_round_trips_and_chains_long_runs() {
        let mut cases: Vec<Vec<u8>> = Vec::new();
        for run in 0..300 {
            for v in [0u8, 5, 8] {
                let mut l = vec![3u8, 7];
                l.extend(core::iter::repeat_n(v, run));
                l.push(2);
                cases.push(l.clone());
                // A run of the length before a run of zeros.
                l.extend(core::iter::repeat_n(0, run / 3));
                l.extend(core::iter::repeat_n(2, run));
                l.push(9);
                cases.push(l);
            }
        }
        for lens in &cases {
            let rle = rle_encode_lengths(lens);
            let end = lens.iter().rposition(|&l| l != 0).map_or(0, |i| i + 1);
            assert_eq!(rle_decode(&rle), lens[..end], "{lens:?}");
        }
        // 300 zeros: three chained codes 17, not thirty.
        let mut lens = vec![4u8];
        lens.extend([0u8; 300]);
        lens.push(4);
        assert!(rle_encode_lengths(&lens).len() <= 5);
    }

    fn kraft_sum(lens: &[u8]) -> u64 {
        let mut s = 0u64;
        for &l in lens {
            if l > 0 {
                s += 32768u64 >> (l as u32);
            }
        }
        s
    }

    #[test]
    fn huffman_three_equal_symbols_balances() {
        // 3 symbols, equal frequency → tree should still be Kraft-balanced.
        let freqs = vec![3u32, 3, 3];
        let lens = length_limited_huffman(&freqs, 15);
        assert_eq!(kraft_sum(&lens), 32768, "lens {:?}", lens);
    }

    #[test]
    fn huffman_four_equal_symbols_balances() {
        let freqs = vec![1u32, 1, 1, 1];
        let lens = length_limited_huffman(&freqs, 15);
        assert_eq!(kraft_sum(&lens), 32768, "lens {:?}", lens);
    }

    #[test]
    fn huffman_skewed_balances() {
        let mut freqs = vec![0u32; 256];
        freqs[0] = 1000;
        freqs[1] = 100;
        freqs[200] = 50;
        freqs[201] = 25;
        let lens = length_limited_huffman(&freqs, 15);
        assert_eq!(
            kraft_sum(&lens),
            32768,
            "lens with kraft={}",
            kraft_sum(&lens)
        );
    }

    /// The plain Huffman fast path costs exactly what package-merge does
    /// whenever its code fits the limit.
    #[test]
    fn huffman_fast_path_is_optimal() {
        let mut s: u32 = 0x1357_9BDF;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            s >> 8
        };
        for round in 0..300 {
            let n = [2usize, 3, 19, 64, 256, 704][round % 6];
            let freqs: Vec<u32> = (0..n)
                .map(|_| match next() % 4 {
                    0 => 0,
                    1 => next() % 4,
                    2 => next() % 100,
                    _ => next() % 10_000,
                })
                .collect();
            let mut coins: Vec<(u32, u16)> = freqs
                .iter()
                .enumerate()
                .filter(|&(_, &f)| f > 0)
                .map(|(i, &f)| (f, i as u16))
                .collect();
            if coins.len() < 2 {
                continue;
            }
            coins.sort_by_key(|&(f, _)| f);
            let mut fast = vec![0u8; n];
            let longest = huffman_lengths_sorted(&coins, &mut fast);
            let mut pm = vec![0u8; n];
            package_merge(&coins, 15, &mut pm);
            let cost = |l: &[u8]| -> u64 {
                freqs
                    .iter()
                    .zip(l)
                    .map(|(&f, &l)| f as u64 * l as u64)
                    .sum()
            };
            if longest <= 15 {
                assert_eq!(cost(&fast), cost(&pm), "round {round}");
            }
            // Whichever path it takes, the result is a complete code
            // within the limit.
            let lens = length_limited_huffman(&freqs, 15);
            assert!(lens.iter().all(|&l| l <= 15));
            let kraft: u64 = lens
                .iter()
                .filter(|&&l| l > 0)
                .map(|&l| 1u64 << (15 - l))
                .sum();
            assert_eq!(kraft, 1 << 15, "round {round}");
        }
    }
}
