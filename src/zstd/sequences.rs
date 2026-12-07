//! Sequences_Section decoder + LZ77 reconstruction (RFC 8478 §3.1.1.3.2).
//!
//! After the literals section the remainder of a Compressed_Block holds a
//! sequence of (literal_length, offset, match_length) triples that drive an
//! LZ77-style copy-and-paste into the output. Each component is encoded with
//! its own FSE state plus a base + extra-bits value.
//!
//! Offsets carry the "previous offsets" quirk: values 1, 2, 3 are aliases for
//! the most-recent / second-most / third-most offsets, with special rules
//! when `literal_length == 0`. See [`apply_offset`].
//!
//! The hot path, [`decode_execute`], executes each sequence as soon as it is
//! decoded, straight into the output buffer: no sequence list is built, and
//! literals and matches are copied in fixed-size chunks that may run past
//! their end into the buffer's slack (the bytes there are overwritten by the
//! next copy or lie beyond the block). [`decode_sequences`] still builds the
//! list for the contiguous mode's validate-then-write path.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::hint::select_unpredictable;

use crate::error::Error;
use crate::huff0::bitreader::BackBits;
use crate::zstd::encoder_fse::{
    DEFAULT_LL_ACCURACY_LOG, DEFAULT_LL_COUNTS, DEFAULT_ML_ACCURACY_LOG, DEFAULT_ML_COUNTS,
    DEFAULT_OF_ACCURACY_LOG, DEFAULT_OF_COUNTS,
};
use crate::zstd::fse::read_counts;

/// Largest FSE table a sequence section can carry: accuracy log 9.
const TABLE_CAP: usize = 512;
/// Entries of [`SeqTables`]: the three fields' slots, padded to a power of
/// two so that a state indexes it after a mask instead of a bounds check.
const TABLES_LEN: usize = 4 * TABLE_CAP;
/// Bit masks after the tables in [`SeqTables`]: one per `u8` bit count, so
/// that a count indexes them without a mask.
const MASKS: usize = 256;

/// One state of a sequence decoding table: the FSE transition plus the
/// symbol already turned into its base value and extra-bit count, so the
/// decode loop does a single lookup per field.
#[derive(Clone, Copy, Default)]
struct SeqEntry {
    /// Baseline value of the state's code (for offsets, `1 << code`).
    base: u32,
    /// Extra bits added to `base`.
    extra: u8,
    /// FSE bits read for the next state.
    nb: u8,
    /// FSE baseline of the next state, as an index into [`SeqTables`]
    /// (the field's slot start included).
    next: u16,
}

impl SeqEntry {
    fn new(base: u32, extra: u8, nb: u8, next: u16) -> Self {
        Self {
            base,
            extra,
            nb,
            next,
        }
    }

    #[inline(always)]
    fn base(self) -> u32 {
        self.base
    }

    #[inline(always)]
    fn extra(self) -> u32 {
        u32::from(self.extra)
    }

    #[inline(always)]
    fn nb(self) -> u32 {
        u32::from(self.nb)
    }

    #[inline(always)]
    fn next(self) -> usize {
        usize::from(self.next)
    }
}

/// The decoding tables of the three fields (literal lengths, offsets, match
/// lengths, in that order), one [`TABLE_CAP`]-entry slot each, in one array
/// so the decode loop keeps a single base pointer. A state is an index into
/// the whole array; a table built from a valid distribution only ever
/// produces states inside its own slot, and the mask keeps anything else
/// from leaving the array.
struct SeqTables {
    /// The three slots, then [`MASKS`] entries whose `base` is the mask of
    /// as many low bits as their index, `(1 << n) - 1`, for [`run_batch`]'s
    /// reader: next to the tables, they are read through the same base
    /// register.
    entries: Box<[SeqEntry; TABLES_LEN + MASKS]>,
    /// Accuracy log of each slot's table.
    log: [u8; 3],
    /// Whether the offset table gives repeat codes and new offsets in
    /// mixed proportions (each to an eighth of its states or more), which
    /// makes a branch on the kind of offset a poor bet.
    mixed_repeats: bool,
}

impl SeqTables {
    fn new() -> Self {
        Self {
            entries: Box::new(core::array::from_fn(|i| SeqEntry {
                base: i
                    .checked_sub(TABLES_LEN)
                    .map_or(0, |n| (1u32 << n.min(31) << 1).wrapping_sub(1) >> 1),
                ..SeqEntry::default()
            })),
            log: [0; 3],
            mixed_repeats: false,
        }
    }

    /// Build slot `k` for the field `kind` from the normalized `counts` of
    /// its symbols (`-1` for "less than 1") with accuracy log
    /// `accuracy_log` (RFC 8878 §4.1.1): the symbols are spread over the
    /// states, and each state gets the FSE transition plus its symbol's
    /// base value and extra-bit count.
    fn build(
        &mut self,
        k: usize,
        counts: &[i16],
        accuracy_log: u8,
        kind: TableKind,
    ) -> Result<(), Error> {
        let codes = kind.codes();
        if accuracy_log > 9 || counts.len() > codes.len() {
            return Err(Error::Corrupt);
        }
        let size = 1usize << accuracy_log;
        let mask = size - 1;
        // Per symbol, the "next" counter of the transitions below. A
        // "less-than-1" symbol has one state, which reads `accuracy_log`
        // bits from base 0: what a counter of 1 gives.
        let mut next = [0u16; 256];
        // The symbols in state order. "Less-than-1" symbols take the last
        // states, one each, from the end down.
        let mut symbol_at = [0u8; TABLE_CAP];
        let mut high = size;
        let mut sum = 0usize;
        for (sym, &c) in counts.iter().enumerate() {
            if c == -1 {
                high = high.checked_sub(1).ok_or(Error::Corrupt)?;
                symbol_at[high] = sym as u8;
                next[sym] = 1;
                sum += 1;
            } else {
                let c = u16::try_from(c).map_err(|_| Error::Corrupt)?;
                next[sym] = c;
                sum += usize::from(c);
            }
        }
        // The counts must fill the table exactly, which also keeps the
        // spreading walk finite.
        if sum != size {
            return Err(Error::Corrupt);
        }
        // The other symbols are spread by a fixed step modulo the size,
        // skipping the states at or above `high`.
        let step = (size >> 1) + (size >> 3) + 3;
        let mut pos = 0usize;
        for (sym, &c) in counts.iter().enumerate() {
            for _ in 0..c.max(0) {
                symbol_at[pos] = sym as u8;
                pos = (pos + step) & mask;
                while pos >= high {
                    pos = (pos + step) & mask;
                }
            }
        }
        // Each state of a symbol, in state order, takes the next value of
        // its counter `n` (from `count` to `2 * count - 1`): it reads
        // `accuracy_log - floor(log2(n))` bits on top of `(n << bits) -
        // size`.
        let mut proto = [SeqEntry::default(); 64];
        for (p, &(base, extra)) in proto.iter_mut().zip(codes) {
            *p = SeqEntry::new(base, extra as u8, 0, 0);
        }
        let start = k * TABLE_CAP;
        let slot = &mut self.entries[start..start + size];
        for (e, &sym) in slot.iter_mut().zip(&symbol_at[..size]) {
            let n = u32::from(next[usize::from(sym)]);
            next[usize::from(sym)] = n as u16 + 1;
            // `n >= 1`: the fallback is never taken.
            let nb = u32::from(accuracy_log) - n.checked_ilog2().unwrap_or(0);
            let state = (n << nb) as usize - size + start;
            *e = SeqEntry {
                nb: nb as u8,
                next: state as u16,
                ..proto[usize::from(sym) & 63]
            };
        }
        self.log[k] = accuracy_log;
        if let TableKind::Offset = kind {
            // Codes 0 and 1 are the repeat codes (offset values 1 to 3).
            let repeats = symbol_at[..size].iter().filter(|&&c| c <= 1).count();
            self.mixed_repeats = (size / 8..=size - size / 8).contains(&repeats);
        }
        Ok(())
    }

    /// RLE_Mode: one state that always yields `symbol` and reads no bits.
    fn fill_rle(&mut self, k: usize, symbol: u8, kind: TableKind) -> Result<(), Error> {
        let (base, extra) = kind.base_extra(u16::from(symbol))?;
        let start = k * TABLE_CAP;
        self.entries[start] = SeqEntry::new(base, extra, 0, start as u16);
        self.log[k] = 0;
        if let TableKind::Offset = kind {
            self.mixed_repeats = false;
        }
        Ok(())
    }

    /// Copy slot `k` of `other`.
    fn copy_from(&mut self, k: usize, other: &SeqTables) {
        let start = k * TABLE_CAP;
        let end = start + (1usize << other.log[k]);
        self.entries[start..end].copy_from_slice(&other.entries[start..end]);
        self.log[k] = other.log[k];
        if k == 1 {
            self.mixed_repeats = other.mixed_repeats;
        }
    }

    #[inline(always)]
    fn get(&self, state: usize) -> SeqEntry {
        self.entries[state & (TABLES_LEN - 1)]
    }
}

/// The three predefined distributions, built once per decoder.
fn default_tables() -> Result<Box<SeqTables>, Error> {
    let mut t = Box::new(SeqTables::new());
    t.build(
        0,
        &DEFAULT_LL_COUNTS,
        DEFAULT_LL_ACCURACY_LOG,
        TableKind::LiteralLength,
    )?;
    t.build(
        1,
        &DEFAULT_OF_COUNTS,
        DEFAULT_OF_ACCURACY_LOG,
        TableKind::Offset,
    )?;
    t.build(
        2,
        &DEFAULT_ML_COUNTS,
        DEFAULT_ML_ACCURACY_LOG,
        TableKind::MatchLength,
    )?;
    Ok(t)
}

/// Sequence-section state carried from block to block within a frame.
pub struct SequencesState {
    tables: SeqTables,
    /// Whether each slot of `tables` holds a table a later block may repeat.
    have: [bool; 3],
    defaults: Option<Box<SeqTables>>,
    /// Previous offsets — repeat-code aliases for offsets 1..=3 in the
    /// encoded stream. Default per spec: [1, 4, 8].
    pub prev_offsets: [u32; 3],
}

impl Default for SequencesState {
    fn default() -> Self {
        Self::new()
    }
}

impl SequencesState {
    pub fn new() -> Self {
        Self {
            tables: SeqTables::new(),
            have: [false; 3],
            defaults: None,
            prev_offsets: [1, 4, 8],
        }
    }

    /// Back to the start-of-frame state: no table to repeat, the initial
    /// repeat offsets. Allocations (and the predefined tables) are kept.
    pub fn reset(&mut self) {
        self.have = [false; 3];
        self.prev_offsets = [1, 4, 8];
    }
}

/// One decoded sequence.
#[derive(Clone, Copy, Debug)]
pub struct Sequence {
    pub literal_length: u32,
    pub match_length: u32,
    pub offset: u32,
}

/// Parse the Sequences_Section header at `data[0]`, set up the three tables
/// in `state`, and return the sequence count and the bitstream. A count of
/// zero returns an empty bitstream and leaves the tables alone.
fn read_header<'a>(data: &'a [u8], state: &mut SequencesState) -> Result<(u32, &'a [u8]), Error> {
    if data.is_empty() {
        // Even zero sequences take a byte.
        return Err(Error::Corrupt);
    }
    let (n_seq, hdr_after_count) = parse_sequence_count(data)?;
    if n_seq == 0 {
        // Single 0 byte → no sequences; output is pure literals.
        return Ok((0, &[]));
    }
    let symbol_modes = *data.get(hdr_after_count).ok_or(Error::Corrupt)?;
    if symbol_modes & 0b11 != 0 {
        // Reserved bits.
        return Err(Error::Corrupt);
    }
    let mut cur = hdr_after_count + 1;
    let modes = [
        (symbol_modes >> 6) & 0b11,
        (symbol_modes >> 4) & 0b11,
        (symbol_modes >> 2) & 0b11,
    ];
    let kinds = [
        TableKind::LiteralLength,
        TableKind::Offset,
        TableKind::MatchLength,
    ];
    for (i, (&mode, &kind)) in modes.iter().zip(&kinds).enumerate() {
        // A malicious header can advance `cur` past the end between tables:
        // checked slicing rejects rather than panics.
        let rest = data.get(cur..).ok_or(Error::Corrupt)?;
        let table = &mut state.tables;
        match mode {
            0b00 => {
                // Predefined_Mode.
                if state.defaults.is_none() {
                    state.defaults = Some(default_tables()?);
                }
                let d = state.defaults.as_deref().ok_or(Error::Corrupt)?;
                table.copy_from(i, d);
            }
            0b01 => {
                // RLE_Mode: one byte gives the only symbol.
                let sym = *rest.first().ok_or(Error::Corrupt)?;
                table.fill_rle(i, sym, kind)?;
                cur += 1;
            }
            0b10 => {
                // FSE_Compressed_Mode.
                let (max_al, max_sym) = match kind {
                    TableKind::LiteralLength => (9, 35u16),
                    TableKind::Offset => (8, 31u16),
                    TableKind::MatchLength => (9, 52u16),
                };
                let (n, consumed) = read_counts(rest, max_al, max_sym)?;
                table.build(i, n.counts(), n.accuracy_log, kind)?;
                cur += consumed;
            }
            _ => {
                // Repeat_Mode: the previous block's table, which must exist.
                if !state.have[i] {
                    return Err(Error::Corrupt);
                }
            }
        }
        state.have[i] = true;
    }
    // What's left is the FSE bit stream (reverse). Its last byte holds the
    // start marker.
    let bitstream = data.get(cur..).ok_or(Error::Corrupt)?;
    Ok((n_seq, bitstream))
}

/// Decode every sequence of the section at `data[0]`, handing each to `sink`
/// as `(literal_length, match_length, offset)` with the repeat offsets
/// resolved. Fails if the bitstream is malformed, not used up exactly, or
/// `sink` fails.
#[inline(always)]
fn for_each_sequence<F>(data: &[u8], state: &mut SequencesState, mut sink: F) -> Result<(), Error>
where
    F: FnMut(usize, usize, usize) -> Result<(), Error>,
{
    let (n_seq, bitstream) = read_header(data, state)?;
    if n_seq == 0 {
        return Ok(());
    }
    let t = &state.tables;
    let mut br = BackBits::new(bitstream)?;

    // Initial states in order LL, OF, ML: at most 3 * 9 bits after the
    // marker, inside the first window. A state read with `log` bits is below
    // the table size by construction.
    let mut ll_s = br.read(u32::from(t.log[0])) as usize;
    let mut of_s = TABLE_CAP + br.read(u32::from(t.log[1])) as usize;
    let mut ml_s = 2 * TABLE_CAP + br.read(u32::from(t.log[2])) as usize;

    // The repeat-offset stack lives in a local for the loop (a decode error
    // poisons the decoder, so a half-updated stack is never reused).
    let mut reps = state.prev_offsets;

    let mut left = n_seq;
    loop {
        // After a reload at most 7 bits of the window are used (or the
        // stream is at its start, where reading on yields zeros and the
        // final check fails). Offset extra bits are at most 31; the window
        // is topped up whenever the next group of reads might not fit.
        if !br.reload() {
            return Err(Error::Corrupt);
        }
        let ll_e = t.get(ll_s);
        let ml_e = t.get(ml_s);
        let of_e = t.get(of_s);

        // Per RFC §3.1.1.3.2.1.1 the extra bits are read offset first, then
        // match length, then literal length.
        let offset_value = of_e.base().wrapping_add(br.read(of_e.extra()));
        if br.used > 32 && !br.reload() {
            return Err(Error::Corrupt);
        }
        let ml = ml_e.base() + br.read(ml_e.extra());
        let ll = ll_e.base() + br.read(ll_e.extra());

        // Resolve "previous offsets" aliasing.
        let offset = apply_offset(offset_value, ll, &mut reps)?;
        sink(ll as usize, ml as usize, offset as usize)?;

        left -= 1;
        if left == 0 {
            break;
        }
        // Advance states: LL, ML, OF (RFC ordering); at most 9 + 9 + 8 bits.
        if br.used > 64 - 26 && !br.reload() {
            return Err(Error::Corrupt);
        }
        ll_s = ll_e.next() + br.read(ll_e.nb()) as usize;
        ml_s = ml_e.next() + br.read(ml_e.nb()) as usize;
        of_s = of_e.next() + br.read(of_e.nb()) as usize;
    }

    // The bitstream must be used up exactly: nothing may be left between the
    // last sequence's bits and the start of the stream, and nothing may have
    // been read from before it. The reference decoder makes the same check
    // (`BIT_endOfDStream` after the last sequence) and reports corruption;
    // without it, bytes smuggled into the stream go unnoticed in a frame that
    // carries no content checksum.
    if !br.finished() {
        return Err(Error::Corrupt);
    }
    state.prev_offsets = reps;
    Ok(())
}

/// Decode the Sequences_Section starting at `data[0]` into a list.
pub fn decode_sequences(data: &[u8], state: &mut SequencesState) -> Result<Vec<Sequence>, Error> {
    let mut sequences = Vec::new();
    for_each_sequence(data, state, |ll, ml, offset| {
        sequences.push(Sequence {
            literal_length: ll as u32,
            match_length: ml as u32,
            offset: offset as u32,
        });
        Ok(())
    })?;
    Ok(sequences)
}

/// Slack [`decode_execute`] wants past a sequence's end to copy it with
/// fixed-size chunks; closer to the end of the buffer it copies exactly.
pub const WILDCOPY_SLACK: usize = 32;

/// Where a block is executed and what bounds it.
pub struct ExecTarget<'a> {
    /// Output buffer: everything a match may reach is before `pos`, the
    /// block goes at `pos..`, and anything past the block is scratch.
    pub out: &'a mut [u8],
    /// Where the block starts.
    pub pos: usize,
    /// Start of the frame in `out`: no match reaches before it.
    pub frame_start: usize,
    /// The frame's `Window_Size`: no match reaches further back.
    pub max_offset: usize,
    /// `Block_Maximum_Size`: the most bytes the block may produce.
    pub max_block_output: usize,
}

/// Decode the Sequences_Section at `data[0]` and execute it as it goes:
/// each sequence's literals (from `literals`, of which the first
/// `literals_len` bytes are this block's; the buffer must extend at least
/// [`crate::zstd::literals::LITERALS_PADDING`] bytes past them) and match go
/// straight into `t.out`, then the trailing literals. Returns the position
/// after the block.
///
/// Every sequence is checked before it is copied: literals in range, the
/// block within `Block_Maximum_Size` (and the buffer), the offset within the
/// frame and the window. On error, bytes past `t.pos` are unspecified.
pub fn decode_execute(
    data: &[u8],
    state: &mut SequencesState,
    literals: &[u8],
    literals_len: usize,
    t: ExecTarget<'_>,
) -> Result<usize, Error> {
    let out = t.out;
    let start = t.pos;
    if start > out.len()
        || t.frame_start > start
        || literals.len() < literals_len.saturating_add(WILDCOPY_SLACK)
    {
        return Err(Error::Corrupt);
    }
    // The block must end by here.
    let limit = start.saturating_add(t.max_block_output).min(out.len());
    let mut x = Exec {
        // A sequence ending by here is in bounds and may be copied in chunks
        // that run up to 32 bytes past its end.
        wide_limit: limit.min(out.len().saturating_sub(WILDCOPY_SLACK)),
        limit,
        frame_start: t.frame_start,
        max_offset: t.max_offset,
        literals_len,
        pos: start,
        lit_pos: 0,
    };

    let (n_seq, bitstream) = read_header(data, state)?;
    if n_seq != 0 {
        let tb = &state.tables;
        let mut br = BackBits::new(bitstream)?;
        // Initial states in order LL, OF, ML: at most 3 * 9 bits after the
        // marker, inside the first window. A state read with `log` bits is
        // below the table size by construction.
        let mut ll_s = br.read(u32::from(tb.log[0])) as usize;
        let mut of_s = TABLE_CAP + br.read(u32::from(tb.log[1])) as usize;
        let mut ml_s = 2 * TABLE_CAP + br.read(u32::from(tb.log[2])) as usize;

        // The repeat-offset stack lives in a local for the loop (a decode
        // error poisons the decoder, so a half-updated stack is never
        // reused).
        let mut reps = state.prev_offsets;
        let mut left = n_seq as usize;

        // Batches of sequences that cannot run into the start of the
        // bitstream: a sequence slides the window down by at most
        // `FAST_SEQ_BYTES`, so `br.pos / FAST_SEQ_BYTES` of them leave it in
        // the stream, and every bit they read is one of the stream's. The
        // last sequence, which reads no state update, is left to the tail.
        if x.view(out.len(), literals.len(), bitstream.len()).is_some() {
            loop {
                let batch = (left - 1).min(br.pos / FAST_SEQ_BYTES);
                if batch == 0 {
                    break;
                }
                left -= batch;
                let mut es = [ll_s, of_s, ml_s];
                if tb.mixed_repeats {
                    run_batch::<true>(
                        &mut br, tb, &mut es, &mut reps, &mut x, out, literals, batch,
                    )?;
                } else {
                    run_batch::<false>(
                        &mut br, tb, &mut es, &mut reps, &mut x, out, literals, batch,
                    )?;
                }
                [ll_s, of_s, ml_s] = es;
            }
        }

        // The rest one at a time, near the start of the bitstream.
        loop {
            // After a reload at most 7 bits of the window are used (or the
            // stream is at its start, where reading on yields zeros and the
            // final check fails). Offset extra bits are at most 31; the
            // window is topped up whenever the next group of reads might not
            // fit.
            if !br.reload() {
                return Err(Error::Corrupt);
            }
            let (ll_e, ml_e, of_e) = (tb.get(ll_s), tb.get(ml_s), tb.get(of_s));
            let offset_value = of_e.base().wrapping_add(br.read(of_e.extra()));
            if br.used > 32 && !br.reload() {
                return Err(Error::Corrupt);
            }
            let ml = ml_e.base() + br.read(ml_e.extra());
            let ll = ll_e.base() + br.read(ll_e.extra());
            let offset = apply_offset(offset_value, ll, &mut reps)?;
            x.sequence(out, literals, ll as usize, ml as usize, offset as usize)?;

            left -= 1;
            if left == 0 {
                break;
            }
            // Advance states: LL, ML, OF; at most 9 + 9 + 8 bits.
            if br.used > 64 - 26 && !br.reload() {
                return Err(Error::Corrupt);
            }
            ll_s = ll_e.next() + br.read(ll_e.nb()) as usize;
            ml_s = ml_e.next() + br.read(ml_e.nb()) as usize;
            of_s = of_e.next() + br.read(of_e.nb()) as usize;
        }

        // The bitstream must be used up exactly (see `for_each_sequence`).
        if !br.finished() {
            return Err(Error::Corrupt);
        }
        state.prev_offsets = reps;
    }

    // Trailing literals: leftover bytes copied verbatim. They also count
    // toward the per-block output bound.
    let (pos, lit_pos) = (x.pos, x.lit_pos);
    let trailing = literals_len - lit_pos;
    if trailing > limit - pos {
        return Err(Error::Corrupt);
    }
    out[pos..pos + trailing].copy_from_slice(&literals[lit_pos..literals_len]);
    Ok(pos + trailing)
}

/// Decode and execute `batch` sequences, none of them the block's last,
/// with the window `FAST_SEQ_BYTES * batch` bytes or more from the start of
/// the bitstream. `es` holds the LL, OF and ML states.
///
/// The batch works in a view of `out` from the lowest byte a match may reach
/// to the end of what the block may write (see [`Exec::view`]), with the
/// positions in it, in the literals and in the bitstream held as `u32`: index
/// arithmetic on them cannot overflow, which saves a check per access.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_batch<const MIXED_REPEATS: bool>(
    br_out: &mut BackBits<'_>,
    tb: &SeqTables,
    es: &mut [usize; 3],
    reps: &mut [u32; 3],
    x: &mut Exec,
    out: &mut [u8],
    literals: &[u8],
    batch: usize,
) -> Result<(), Error> {
    let Some((lo, hi)) = x.view(out.len(), literals.len(), br_out.data.len()) else {
        return Err(Error::Corrupt);
    };
    let view = &mut out[lo..hi];
    let t = &*tb.entries;
    // Bounds, relative to the view. The caller keeps `lo <= pos <= limit`,
    // `wide_limit <= limit` and `wide_limit + WILDCOPY_SLACK <= out.len()`.
    // The view ends `WILDCOPY_SLACK` bytes past `wide_limit` (see
    // `Exec::view`), or where `out` does.
    let wide = view.len().saturating_sub(WILDCOPY_SLACK);
    let lim = (x.limit - lo) as u32 as usize;
    let max_offset = x.max_offset;
    let lit_end = x.literals_len as u32 as usize;
    // The block's literals and the slack after them, which chunked copies
    // may read (the caller guarantees it is there).
    let Some(literals) = literals.get(..lit_end + WILDCOPY_SLACK) else {
        return Err(Error::Corrupt);
    };
    // Locals for everything the loop updates, so that it stays in registers
    // rather than going back to memory at every step. The states are
    // indices into `t`, whose fields are read where they are used.
    // The states are kept masked to the tables' size, which the compiler
    // then knows indexes them in bounds.
    let [mut ll_s, mut of_s, mut ml_s] = es.map(|s| s & (TABLES_LEN - 1));
    let data = br_out.data;
    let mut bpos = br_out.pos as u32;
    let mut used = br_out.used;
    let mut window = br_out.window;
    // The repeat offsets: the first apart, the other two packed in one
    // word (second in the low half), which frees a register.
    let mut r0 = reps[0];
    let mut r12 = u64::from(reps[1]) | u64::from(reps[2]) << 32;
    let mut pos = (x.pos - lo) as u32;
    let mut lit_pos = x.lit_pos as u32;
    let mut res = Ok(());
    let mut left = batch;
    // The common sequences — short literals, a short match at least 16
    // bytes back, room for chunked copies — are done in an inner loop that
    // calls nothing: everything else leaves it for the outer one. With no
    // call in it, which would clobber the caller-saved registers, the
    // inner loop keeps its state in registers.
    'outer: while left > 0 {
        let mut slow = None;
        while left > 0 {
            left -= 1;
            // After a slide at most 7 bits of the window are used. The three
            // state updates take at most 9 + 9 + 8 bits, so extra bits up to
            // 64 - 7 - 26 = 31 in all fit the window with them; more (at most
            // 31 + 16 + 16) take a second slide after the offset (31) and match
            // length (16), which end by bit 54. A slide moves the window by at
            // most 8 bytes, then 6.
            slide(data, &mut bpos, &mut used, &mut window);
            let of = &t[of_s];
            let mle = &t[ml_s];
            let lle = &t[ll_s];
            // Per RFC §3.1.1.3.2.1.1 the extra bits are read offset first, then
            // match length, then literal length.
            let offset_value = of
                .base
                .wrapping_add(rot_bits(window, &mut used, of.extra, t));
            let ml = mle.base + rot_bits(window, &mut used, mle.extra, t);
            if u32::from(of.extra) + u32::from(mle.extra) + u32::from(lle.extra) > 31 {
                slide(data, &mut bpos, &mut used, &mut window);
            }
            let ll = lle.base + rot_bits(window, &mut used, lle.extra, t);
            // Advance states: LL, ML, OF (RFC ordering). The bit counts are
            // summed apart from the reads, which keeps the next slide's wait
            // for them short.
            let (nl, nm, no) = (u32::from(lle.nb), u32::from(mle.nb), u32::from(of.nb));
            let rot = |r: u32, n: u8| window.rotate_left(r) as u32 & mask(t, n);
            let state =
                |next: u16, bits: u32| (usize::from(next) + bits as usize) & (TABLES_LEN - 1);
            ll_s = state(lle.next, rot(used + nl, lle.nb));
            ml_s = state(mle.next, rot(used + (nl + nm), mle.nb));
            of_s = state(of.next, rot(used + (nl + nm + no), of.nb));
            used += nl + nm + no;

            // Repeat offsets (see `apply_offset`). Repeat codes select from
            // `[r0, r1, r2, r0 - 1]`, one slot further along with no literals
            // (a literal length is 0 just when its baseline is); the chosen
            // offset moves to the front. (An offset value is at least 1: its
            // baseline is `1 << code`.)
            let offset = if MIXED_REPEATS {
                // Where repeats and new offsets mix, which one comes next is
                // as good as random: selects rather than branches. (A literal
                // length is 0 just when its baseline is.)
                (r0, r12) = select_offset(offset_value, lle.base == 0, r0, r12);
                r0
            } else if offset_value > 3 {
                r12 = r12 << 32 | u64::from(r0);
                r0 = offset_value - 3;
                r0
            } else {
                let idx = offset_value
                    .wrapping_sub(1)
                    .wrapping_add(u32::from(ll == 0));
                if idx != 0 {
                    let o = match idx {
                        1 => r12 as u32,
                        2 => (r12 >> 32) as u32,
                        _ => r0.wrapping_sub(1),
                    };
                    r12 = if idx == 1 {
                        r12 & !0xFFFF_FFFF | u64::from(r0)
                    } else {
                        r12 << 32 | u64::from(r0)
                    };
                    r0 = o;
                }
                r0
            };

            // Checks, as in `Exec::sequence`; positions are relative to the
            // view, which starts at or before the lowest byte a valid offset
            // reaches, so `offset <= mstart` is the frame-start check.
            let (ll, ml, offset) = (ll as usize, ml as usize, offset as usize);
            let p = pos as usize;
            let lp = lit_pos as usize;
            let lit_next = lp + ll;
            let mstart = p + ll;
            let end = mstart + ml;
            // `offset - 1 < min(max_offset, mstart)`: in the window, after the
            // view's start, and not 0.
            if lit_next > lit_end || offset.wrapping_sub(1) >= max_offset.min(mstart) {
                res = Err(Error::Corrupt);
                break 'outer;
            }
            lit_pos = lit_next as u32;
            pos = end as u32;
            if end > wide || ll > 32 || offset < 16 || ml > 32 {
                slow = Some((p, lp, ll, ml, offset));
                break;
            }
            // Literals and match, 32 bytes each whatever their length, rather
            // than 16 or 32 on a branch that a mix of lengths keeps
            // mispredicting. With `wide + 32 <= view.len()`, `p <= end <= wide`
            // and `lp <= lit_next <= lit_end`, the compiler drops most of the
            // views' bounds checks.
            view[p..p + 32].copy_from_slice(&literals[lp..lp + 32]);
            // One view from the match's source to 32 bytes past its start. The
            // first chunk never overlaps the bytes it reads; the second may read
            // what the first wrote, which is what a match closer than 32 bytes
            // repeats.
            let src = mstart - offset;
            let w = &mut view[src..src + offset + 32];
            chunk::<16>(w, 0, offset);
            chunk::<16>(w, 16, offset + 16);
        }
        let Some((p, lp, ll, ml, offset)) = slow else {
            break;
        };
        let end = p + ll + ml;
        if end <= wide {
            copy_wide(view, p, literals, lp, ll, offset, ml);
        } else {
            if end > lim {
                res = Err(Error::Corrupt);
                break;
            }
            copy_exact(view, p, &literals[lp..lp + ll], offset, ml);
        }
    }
    *es = [ll_s, of_s, ml_s];
    *reps = [r0, r12 as u32, (r12 >> 32) as u32];
    x.pos = lo + pos as usize;
    x.lit_pos = lit_pos as usize;
    br_out.pos = bpos as usize;
    br_out.used = used;
    // The window is the word at `bpos`, reloaded rather than kept live
    // through the loop.
    br_out.window = load_window(data, bpos as usize);
    res
}

/// [`apply_offset`] without branches, for [`run_batch`]: the offset that
/// `offset_value` stands for after a literal length that is or is not 0
/// (`ll0`), given the repeat offsets `r0` and `r12` (the second in the low
/// half, the third in the high half), with the repeat offsets after it.
/// The offset is the new `r0`; a repeat code that resolves to 0 yields 0,
/// which the caller rejects.
#[inline(always)]
fn select_offset(offset_value: u32, ll0: bool, r0: u32, r12: u64) -> (u32, u64) {
    let new = offset_value > 3;
    // Repeat codes select from `[r0, r1, r2, r0 - 1]`, one slot further
    // along with no literals. (An offset value is at least 1: its baseline
    // is `1 << code`.)
    let idx = offset_value.wrapping_sub(1).wrapping_add(u32::from(ll0));
    let (r1, r2) = (r12 as u32, (r12 >> 32) as u32);
    let odd = idx & 1 != 0;
    let repeat = select_unpredictable(
        idx & 2 != 0,
        select_unpredictable(odd, r0.wrapping_sub(1), r2),
        select_unpredictable(odd, r1, r0),
    );
    // The chosen offset moves to the front: a new offset, the third slot or
    // `r0 - 1` pushes, the second slot swaps with the first, and the first
    // stays put.
    let push = r12 << 32 | u64::from(r0);
    let swap = r12 & !0xFFFF_FFFF | u64::from(r0);
    let kept = select_unpredictable(idx == 0, r12, swap);
    let r12 = select_unpredictable(new || idx >= 2, push, kept);
    let offset = select_unpredictable(new, offset_value.wrapping_sub(3), repeat);
    (offset, r12)
}

/// Slide [`run_batch`]'s window at `data[*pos..]` down by the whole bytes
/// read (`*used <= 64`), leaving at most 7 bits of the new one read. The
/// caller keeps `*pos` at least 8 bytes from the start of `data`.
#[inline(always)]
fn slide(data: &[u8], pos: &mut u32, used: &mut u32, window: &mut u64) {
    *pos -= *used >> 3;
    *used &= 7;
    *window = load_window(data, *pos as usize);
}

/// Read the `n` bits (`n < 32`) of `window` after the `used`
/// first, MSB-first, and advance `used` past them: rotating the window
/// left by `used + n` brings them to the bottom. Each read depends on the
/// window and the running count only, not on the read before it. The
/// caller keeps `*used + n <= 64`.
#[inline(always)]
fn rot_bits(window: u64, used: &mut u32, n: u8, t: &[SeqEntry; TABLES_LEN + MASKS]) -> u32 {
    *used += u32::from(n);
    window.rotate_left(*used) as u32 & mask(t, n)
}

/// `(1 << n) - 1` for `n < 32`, from the masks after the tables.
#[inline(always)]
fn mask(t: &[SeqEntry; TABLES_LEN + MASKS], n: u8) -> u32 {
    t[TABLES_LEN + usize::from(n)].base
}

/// A sequence of [`run_batch`]'s other than the common ones, ending where
/// it may be copied in chunks: its `ll` literals from `lits[lp..]` to
/// `out[p..]`, then its match.
#[inline(never)]
fn copy_wide(
    out: &mut [u8],
    p: usize,
    lits: &[u8],
    lp: usize,
    ll: usize,
    offset: usize,
    ml: usize,
) {
    copy_literals_wide(out, p, lits, lp, ll);
    copy_match_wide(out, p + ll, offset, ml);
}

/// The 8 bytes of `data` at `pos` as a little-endian word.
#[inline(always)]
fn load_window(data: &[u8], pos: usize) -> u64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&data[pos..pos + 8]);
    u64::from_le_bytes(w)
}

/// Bitstream bytes one sequence of [`decode_execute`]'s batches may slide
/// the window down by: 8 with up to 64 bits read before the first slide, 6
/// more with up to 54 before the second.
const FAST_SEQ_BYTES: usize = 14;

/// Where [`decode_execute`] stands in the block, and what bounds it.
#[derive(Clone, Copy)]
struct Exec {
    /// A sequence ending by here may be copied in chunks.
    wide_limit: usize,
    /// The block must end by here.
    limit: usize,
    frame_start: usize,
    max_offset: usize,
    literals_len: usize,
    /// Output position.
    pos: usize,
    /// Literals used so far.
    lit_pos: usize,
}

impl Exec {
    /// The part of an `out_len`-byte output buffer a batch of sequences
    /// works in, `lo..hi`: from the lowest byte a match from the current
    /// position on may reach to the end of what the block may write. `None`
    /// if positions in it, or in the literals (`lits_len` bytes) or the
    /// bitstream (`bits_len`), may not fit a `u32`.
    fn view(&self, out_len: usize, lits_len: usize, bits_len: usize) -> Option<(usize, usize)> {
        let lo = self
            .frame_start
            .max(self.pos.saturating_sub(self.max_offset));
        let hi = out_len.min(self.limit.max(self.wide_limit + WILDCOPY_SLACK));
        let fits = |n: usize| u32::try_from(n).is_ok();
        (fits(hi - lo) && fits(lits_len) && fits(bits_len)).then_some((lo, hi))
    }

    /// Check one sequence and execute it.
    #[inline(always)]
    fn sequence(
        &mut self,
        out: &mut [u8],
        literals: &[u8],
        ll: usize,
        ml: usize,
        offset: usize,
    ) -> Result<(), Error> {
        // `lit_pos <= literals_len` and `pos <= limit` hold throughout; `ll`
        // and `ml` are below 2^18, so nothing here overflows.
        let pos = self.pos;
        let lit_pos = self.lit_pos;
        let mstart = pos + ll;
        let end = mstart + ml;
        if ll > self.literals_len - lit_pos {
            return Err(Error::Corrupt);
        }
        // The match may reach back to the frame's start, and at most the
        // window.
        if offset > self.max_offset || offset > mstart - self.frame_start {
            return Err(Error::Corrupt);
        }
        if end <= self.wide_limit {
            copy_literals_wide(out, pos, literals, lit_pos, ll);
            copy_match_wide(out, mstart, offset, ml);
        } else {
            if end > self.limit {
                return Err(Error::Corrupt);
            }
            copy_exact(out, pos, &literals[lit_pos..lit_pos + ll], offset, ml);
        }
        self.lit_pos = lit_pos + ll;
        self.pos = end;
        Ok(())
    }
}

/// A sequence near the end of the buffer: its literals, then its match,
/// copied exactly.
#[cold]
#[inline(never)]
fn copy_exact(out: &mut [u8], pos: usize, lits: &[u8], offset: usize, ml: usize) {
    let mstart = pos + lits.len();
    out[pos..mstart].copy_from_slice(lits);
    copy_match_exact(out, mstart, offset, ml);
}

/// Copy `out[src..src + N]` to `out[dst..dst + N]` through a register, so
/// that the bytes copied are those before the copy even if the two ranges
/// overlap.
#[inline(always)]
fn chunk<const N: usize>(out: &mut [u8], src: usize, dst: usize) {
    let mut c = [0u8; N];
    c.copy_from_slice(&out[src..src + N]);
    out[dst..dst + N].copy_from_slice(&c);
}

/// Copy `n` literals from `lits[src..]` to `out[dst..]` in 16-byte chunks.
/// The caller guarantees 32 bytes of slack past both ends.
#[inline(always)]
fn copy_literals_wide(out: &mut [u8], dst: usize, lits: &[u8], src: usize, n: usize) {
    let mut c = [0u8; 16];
    c.copy_from_slice(&lits[src..src + 16]);
    out[dst..dst + 16].copy_from_slice(&c);
    if n > 16 {
        if n <= 32 {
            c.copy_from_slice(&lits[src + 16..src + 32]);
            out[dst + 16..dst + 32].copy_from_slice(&c);
        } else {
            // Long runs: one exact copy beats a chunk loop.
            out[dst + 16..dst + n].copy_from_slice(&lits[src + 16..src + n]);
        }
    }
}

/// Matches longer than this are copied with [`copy_match_exact`]: a few
/// large copies beat a long chunk loop.
const LONG_MATCH: usize = 64;

/// Period-extension offsets for matches closer than 8 bytes: once the first
/// 8 bytes of such a match are in place, copying from `8 - SPREAD[offset]`
/// bytes back (a whole number of periods, at least 8) continues the pattern
/// with non-overlapping 8-byte chunks.
const SPREAD: [usize; 8] = [0, 8, 8, 9, 8, 10, 12, 14];

/// Copy an `n`-byte match from `offset` bytes back to `out[dst..]` in
/// chunks. The caller guarantees `1 <= offset <= dst` and 32 bytes of slack
/// past `dst + n`.
#[inline(always)]
fn copy_match_wide(out: &mut [u8], dst: usize, offset: usize, n: usize) {
    copy_match_wide_from(out, dst - offset, dst, offset, n);
}

/// [`copy_match_wide`] given the match's source, `src = dst - offset`.
#[inline(always)]
fn copy_match_wide_from(out: &mut [u8], src: usize, dst: usize, offset: usize, n: usize) {
    if offset >= 16 {
        // Chunks never overlap the bytes they read.
        chunk::<16>(out, src, dst);
        if n > 16 {
            chunk::<16>(out, src + 16, dst + 16);
            if n > 32 {
                if n > LONG_MATCH {
                    copy_match_exact(out, dst, offset, n);
                } else {
                    let mut i = 32;
                    while i < n {
                        chunk::<16>(out, src + i, dst + i);
                        i += 16;
                    }
                }
            }
        }
    } else if n > LONG_MATCH {
        copy_match_exact(out, dst, offset, n);
    } else if offset >= 8 {
        let mut i = 0;
        while i < n {
            chunk::<8>(out, src + i, dst + i);
            i += 8;
        }
    } else {
        // Byte by byte for the first 8: each reads a byte already written.
        for i in 0..8 {
            out[dst + i] = out[src + i];
        }
        if n > 8 {
            let back = SPREAD[offset];
            let mut i = 8;
            while i < n {
                let s = dst + i - back;
                chunk::<8>(out, s, dst + i);
                i += 8;
            }
        }
    }
}

/// Copy an `n`-byte match from `offset` bytes back to exactly
/// `out[dst..dst + n]`. The caller guarantees `1 <= offset <= dst` and
/// `dst + n <= out.len()`.
fn copy_match_exact(out: &mut [u8], dst: usize, offset: usize, n: usize) {
    let start = dst - offset;
    if offset >= n {
        // Non-overlapping: collapses to memcpy.
        out.copy_within(start..start + n, dst);
    } else if offset == 1 {
        // Byte-splat.
        let b = out[start];
        out[dst..dst + n].fill(b);
    } else {
        // Self-overlapping (period `offset`): the region `start..pos` is a
        // whole number of periods and grows with every chunk copied, so the
        // copy takes O(log(n / offset)) memcpys.
        let end = dst + n;
        let mut pos = dst;
        while pos < end {
            let k = (end - pos).min(pos - start);
            out.copy_within(start..start + k, pos);
            pos += k;
        }
    }
}

fn parse_sequence_count(data: &[u8]) -> Result<(u32, usize), Error> {
    let b0 = data[0];
    if b0 == 0 {
        return Ok((0, 1));
    }
    if b0 < 128 {
        return Ok((b0 as u32, 1));
    }
    if b0 < 255 {
        // 2-byte form: ((b0-128) << 8) + b1
        if data.len() < 2 {
            return Err(Error::Corrupt);
        }
        let v = (((b0 as u32) - 128) << 8) | (data[1] as u32);
        return Ok((v, 2));
    }
    // 3-byte form: 0xFF, b1, b2 → 0x7F00 + b1 + (b2 << 8)
    if data.len() < 3 {
        return Err(Error::Corrupt);
    }
    let v = (data[1] as u32) | ((data[2] as u32) << 8);
    Ok((v + 0x7F00, 3))
}

#[derive(Clone, Copy)]
enum TableKind {
    LiteralLength,
    Offset,
    MatchLength,
}

impl TableKind {
    /// `(base, extra_bits)` of every code of this field.
    fn codes(self) -> &'static [(u32, u32)] {
        match self {
            TableKind::LiteralLength => &LL_BASE_EXTRA,
            TableKind::MatchLength => &ML_BASE_EXTRA,
            TableKind::Offset => &OF_BASE_EXTRA,
        }
    }

    /// `(base, extra_bits)` of `code` for this field.
    fn base_extra(self, code: u16) -> Result<(u32, u8), Error> {
        let (base, extra) = match self {
            TableKind::LiteralLength => ll_base_extra(code)?,
            TableKind::MatchLength => ml_base_extra(code)?,
            TableKind::Offset => {
                // The spec caps offset codes at 31: anything past that would
                // overflow the `1 << code` below.
                if code > 31 {
                    return Err(Error::Corrupt);
                }
                (1u32 << code, u32::from(code))
            }
        };
        Ok((base, extra as u8))
    }
}

// ─── code → (base, extra_bits) lookups (RFC §3.1.1.3.2.1) ────────────────

/// Literal-length code → (base, extra_bits). Spec tables A.4.1 / A.4.2.
/// Module-level `const` so the inner sequence loop indexes a single rodata
/// table instead of materialising two stack arrays per call.
const LL_BASE_EXTRA: [(u32, u32); 36] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 0),
    (12, 0),
    (13, 0),
    (14, 0),
    (15, 0),
    (16, 1),
    (18, 1),
    (20, 1),
    (22, 1),
    (24, 2),
    (28, 2),
    (32, 3),
    (40, 3),
    (48, 4),
    (64, 6),
    (128, 7),
    (256, 8),
    (512, 9),
    (1024, 10),
    (2048, 11),
    (4096, 12),
    (8192, 13),
    (16384, 14),
    (32768, 15),
    (65536, 16),
];

/// Offset code → (base, extra_bits): `(1 << code, code)`. The spec caps
/// offset codes at 31.
const OF_BASE_EXTRA: [(u32, u32); 32] = {
    let mut t = [(0, 0); 32];
    let mut i = 0;
    while i < 32 {
        t[i] = (1 << i, i as u32);
        i += 1;
    }
    t
};

/// Match-length code → (base, extra_bits). From the zstd reference tables.
const ML_BASE_EXTRA: [(u32, u32); 53] = [
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 0),
    (12, 0),
    (13, 0),
    (14, 0),
    (15, 0),
    (16, 0),
    (17, 0),
    (18, 0),
    (19, 0),
    (20, 0),
    (21, 0),
    (22, 0),
    (23, 0),
    (24, 0),
    (25, 0),
    (26, 0),
    (27, 0),
    (28, 0),
    (29, 0),
    (30, 0),
    (31, 0),
    (32, 0),
    (33, 0),
    (34, 0),
    (35, 1),
    (37, 1),
    (39, 1),
    (41, 1),
    (43, 2),
    (47, 2),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 5),
    (131, 7),
    (259, 8),
    (515, 9),
    (1027, 10),
    (2051, 11),
    (4099, 12),
    (8195, 13),
    (16387, 14),
    (32771, 15),
    (65539, 16),
];

#[inline]
fn ll_base_extra(code: u16) -> Result<(u32, u32), Error> {
    LL_BASE_EXTRA
        .get(code as usize)
        .copied()
        .ok_or(Error::Corrupt)
}

#[inline]
fn ml_base_extra(code: u16) -> Result<(u32, u32), Error> {
    ML_BASE_EXTRA
        .get(code as usize)
        .copied()
        .ok_or(Error::Corrupt)
}

/// Translate the `offset_value` produced by the offset FSE+extra-bits sum
/// into the actual back-reference distance, updating `prev_offsets`.
///
/// RFC 8478 §3.1.1.5: the encoded `offset_value` is one of:
///
/// - `1`: "repeat offset 1" (or "repeat offset 2" when literal_length=0).
/// - `2`: "repeat offset 2" (or "repeat offset 3" when LL=0).
/// - `3`: "repeat offset 3" (or "repeat offset 1 - 1" when LL=0).
/// - `>= 4`: normal offset, actual distance = offset_value - 3, then the
///   previous-offsets stack is updated.
#[inline(always)]
fn apply_offset(offset_value: u32, literal_length: u32, prev: &mut [u32; 3]) -> Result<u32, Error> {
    let [r0, r1, r2] = *prev;
    if offset_value > 3 {
        // A new offset (never 0) pushes onto the stack.
        let actual = offset_value - 3;
        *prev = [actual, r0, r1];
        return Ok(actual);
    }
    if offset_value == 0 {
        return Err(Error::Corrupt);
    }
    // Repeat codes 1..=3 select from `[r0, r1, r2, r0 - 1]`; with a literal
    // length of 0 they select one slot further along.
    let idx = offset_value as usize - 1 + usize::from(literal_length == 0);
    let actual = match idx {
        0 => r0,
        1 => r1,
        2 => r2,
        _ => r0.wrapping_sub(1),
    };
    if actual == 0 {
        return Err(Error::Corrupt);
    }
    // The chosen offset moves to the front; slot 0 itself stays put.
    *prev = match idx {
        0 => [r0, r1, r2],
        1 => [r1, r0, r2],
        _ => [actual, r0, r1],
    };
    Ok(actual)
}

/// Validate a decoded sequence stream without executing it, and return the
/// number of bytes the block regenerates.
///
/// This is the contiguous-output counterpart of the checks
/// [`execute_sequences_into`] makes while it copies: the same conditions, in the
/// same order, are `Error::Corrupt`. It exists so that the block's size is
/// known — and the block known to be valid — before a single byte is written
/// to the caller's buffer, which may not have room for it yet.
///
/// `frame_pos` is the number of bytes the current frame has produced before
/// this block. [`execute_sequences_into`] bounds an offset by `history.len()` and
/// by the window; the history holds everything the frame produced, trimmed to
/// no less than the window, so the two together are exactly
/// `offset <= min(frame bytes so far, Window_Size)`, which is what is checked
/// here without any history at hand.
pub fn measure_sequences(
    sequences: &[Sequence],
    literals_len: usize,
    frame_pos: u64,
    max_block_output: usize,
    max_offset: u64,
) -> Result<usize, Error> {
    let mut block_output = 0usize;
    let mut lit_pos = 0usize;
    for seq in sequences {
        let ll = seq.literal_length as usize;
        if lit_pos + ll > literals_len {
            return Err(Error::Corrupt);
        }
        let ml = seq.match_length as usize;
        block_output = block_output
            .checked_add(ll)
            .and_then(|n| n.checked_add(ml))
            .ok_or(Error::Corrupt)?;
        if block_output > max_block_output {
            return Err(Error::Corrupt);
        }
        lit_pos += ll;
        let offset = seq.offset as u64;
        // Bytes of this frame in front of the match: earlier blocks, plus
        // this block up to and including the sequence's literals.
        let available = frame_pos.saturating_add((block_output - ml) as u64);
        if offset == 0 || offset > available || offset > max_offset {
            return Err(Error::Corrupt);
        }
    }
    let trailing = literals_len - lit_pos;
    let total = block_output.checked_add(trailing).ok_or(Error::Corrupt)?;
    if total > max_block_output {
        return Err(Error::Corrupt);
    }
    Ok(total)
}

/// Execute a sequence stream that [`measure_sequences`] accepted, writing at
/// `out[pos..]` and copying matches from `out[..pos]`. Returns the position
/// after the block, `pos` plus the size `measure_sequences` reported.
///
/// `out[..pos]` must hold at least the `frame_pos` bytes given to
/// `measure_sequences` and `out[pos..]` at least the size it returned; with
/// that, nothing here can go out of bounds.
pub fn execute_sequences_into(
    sequences: &[Sequence],
    literals: &[u8],
    out: &mut [u8],
    mut pos: usize,
) -> usize {
    let mut lit_pos = 0usize;
    for seq in sequences {
        let ll = seq.literal_length as usize;
        out[pos..pos + ll].copy_from_slice(&literals[lit_pos..lit_pos + ll]);
        lit_pos += ll;
        pos += ll;
        let ml = seq.match_length as usize;
        let offset = seq.offset as usize;
        let start = pos - offset;
        if offset >= ml {
            // Non-overlapping: collapses to memcpy.
            out.copy_within(start..start + ml, pos);
            pos += ml;
        } else if offset == 1 {
            // Byte-splat.
            let b = out[start];
            out[pos..pos + ml].fill(b);
            pos += ml;
        } else {
            // Self-overlapping (period `offset`): the region `start..pos`
            // is a whole number of periods and grows with every chunk
            // copied, so the copy takes O(log(ml / offset)) memcpys.
            let end = pos + ml;
            while pos < end {
                let n = (end - pos).min(pos - start);
                out.copy_within(start..start + n, pos);
                pos += n;
            }
        }
    }
    let trailing = literals.len() - lit_pos;
    out[pos..pos + trailing].copy_from_slice(&literals[lit_pos..]);
    pos + trailing
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zstd::fse::FseTable;
    use alloc::vec::Vec;

    /// The branch-free repeat-offset update against `apply_offset`.
    #[test]
    fn select_offset_matches_apply_offset() {
        let stacks = [
            [1u32, 4, 8],
            [5, 9, 2],
            [1, 1, 1],
            [7, 3, 3],
            [1000, 1, 70000],
        ];
        for reps in stacks {
            for ov in 1..=6u32 {
                for ll in [0u32, 1, 17] {
                    let mut expect = reps;
                    let r12 = u64::from(reps[1]) | u64::from(reps[2]) << 32;
                    let (o, r12) = select_offset(ov, ll == 0, reps[0], r12);
                    match apply_offset(ov, ll, &mut expect) {
                        Ok(e) => {
                            assert_eq!(o, e, "{reps:?} {ov} {ll}");
                            assert_eq!([o, r12 as u32, (r12 >> 32) as u32], expect);
                        }
                        // Only `r0 - 1` with `r0 == 1` resolves to 0.
                        Err(_) => assert_eq!(o, 0, "{reps:?} {ov} {ll}"),
                    }
                }
            }
        }
    }

    /// `SeqTables::build` against the generic FSE table construction, over
    /// random distributions with and without "less-than-1" symbols.
    #[test]
    fn build_matches_generic_fse_tables() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let kinds = [
            (TableKind::LiteralLength, 36usize, 9u8),
            (TableKind::Offset, 32, 8),
            (TableKind::MatchLength, 53, 9),
        ];
        let mut compared = 0;
        for round in 0..3000 {
            let (kind, n_codes, max_al) = kinds[round % 3];
            let al = 5 + (next() % u64::from(max_al - 4)) as u8;
            let n = 1 + (next() % n_codes as u64) as usize;
            // Hand out `1 << al` points: some symbols at -1 (one point),
            // some at zero, the rest random.
            let mut counts: Vec<i16> = alloc::vec![0; n];
            let mut left = 1i32 << al;
            for c in counts.iter_mut() {
                if left == 0 {
                    break;
                }
                *c = match next() % 4 {
                    0 => -1,
                    1 => 0,
                    _ => (next() % (left as u64).min(40)) as i16,
                };
                left -= i32::from(c.abs());
            }
            let last = counts.iter().rposition(|&c| c > 0).unwrap_or(0);
            counts[last] = (i32::from(counts[last].max(0)) + left) as i16;
            if counts[last] == 0 {
                continue;
            }
            let mut t = SeqTables::new();
            let built = t.build(1, &counts, al, kind);
            let Ok(fse) = FseTable::from_normalized(&counts, al) else {
                assert!(built.is_err(), "round {round}");
                continue;
            };
            built.unwrap();
            compared += 1;
            assert_eq!(t.log[1], al);
            for (i, fe) in fse.entries.iter().enumerate() {
                let (base, extra) = kind.base_extra(fe.symbol).unwrap();
                let e = t.entries[TABLE_CAP + i];
                assert_eq!(
                    (e.base, e.extra, e.nb, usize::from(e.next)),
                    (
                        base,
                        extra,
                        fe.num_bits,
                        TABLE_CAP + usize::from(fe.base_state)
                    ),
                    "round {round} state {i}"
                );
            }
        }
        assert!(compared > 2000, "{compared}");
    }
}
