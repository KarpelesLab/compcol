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

use crate::error::Error;
use crate::huff0::bitreader::BackBits;
use crate::zstd::fse::{
    FseTable, decode_fse_table, default_ll_table, default_ml_table, default_of_table,
};

/// Largest FSE table a sequence section can carry: accuracy log 9.
const TABLE_CAP: usize = 512;
/// Entries of [`SeqTables`]: the three fields' slots, padded to a power of
/// two so that a state indexes it after a mask instead of a bounds check.
const TABLES_LEN: usize = 4 * TABLE_CAP;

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

/// The decoding tables of the three fields (literal lengths, offsets, match
/// lengths, in that order), one [`TABLE_CAP`]-entry slot each, in one array
/// so the decode loop keeps a single base pointer. A state is an index into
/// the whole array; a table built from a valid distribution only ever
/// produces states inside its own slot, and the mask keeps anything else
/// from leaving the array.
struct SeqTables {
    entries: Box<[SeqEntry; TABLES_LEN]>,
    /// Accuracy log of each slot's table.
    log: [u8; 3],
}

impl SeqTables {
    fn new() -> Self {
        Self {
            entries: Box::new([SeqEntry::default(); TABLES_LEN]),
            log: [0; 3],
        }
    }

    /// Build slot `k` from a decoded FSE table for the field `kind`.
    fn fill(&mut self, k: usize, t: &FseTable, kind: TableKind) -> Result<(), Error> {
        if t.entries.len() > TABLE_CAP {
            return Err(Error::Corrupt);
        }
        let start = k * TABLE_CAP;
        let slot = &mut self.entries[start..start + TABLE_CAP];
        for (e, fe) in slot.iter_mut().zip(&t.entries) {
            let (base, extra) = kind.base_extra(fe.symbol)?;
            *e = SeqEntry {
                base,
                extra,
                nb: fe.num_bits,
                next: fe.base_state + start as u16,
            };
        }
        self.log[k] = t.accuracy_log;
        Ok(())
    }

    /// RLE_Mode: one state that always yields `symbol` and reads no bits.
    fn fill_rle(&mut self, k: usize, symbol: u8, kind: TableKind) -> Result<(), Error> {
        let (base, extra) = kind.base_extra(u16::from(symbol))?;
        let start = k * TABLE_CAP;
        self.entries[start] = SeqEntry {
            base,
            extra,
            nb: 0,
            next: start as u16,
        };
        self.log[k] = 0;
        Ok(())
    }

    /// Copy slot `k` of `other`.
    fn copy_from(&mut self, k: usize, other: &SeqTables) {
        let start = k * TABLE_CAP;
        let end = start + (1usize << other.log[k]);
        self.entries[start..end].copy_from_slice(&other.entries[start..end]);
        self.log[k] = other.log[k];
    }

    #[inline(always)]
    fn get(&self, state: usize) -> SeqEntry {
        self.entries[state & (TABLES_LEN - 1)]
    }
}

/// The three predefined distributions, built once per decoder.
fn default_tables() -> Result<Box<SeqTables>, Error> {
    let mut t = Box::new(SeqTables::new());
    t.fill(0, &default_ll_table(), TableKind::LiteralLength)?;
    t.fill(1, &default_of_table(), TableKind::Offset)?;
    t.fill(2, &default_ml_table(), TableKind::MatchLength)?;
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
                let (t, consumed) = decode_fse_table(rest, max_al, max_sym)?;
                table.fill(i, &t, kind)?;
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
        let offset_value = of_e.base.wrapping_add(br.read(u32::from(of_e.extra)));
        if br.used > 32 && !br.reload() {
            return Err(Error::Corrupt);
        }
        let ml = ml_e.base + br.read(u32::from(ml_e.extra));
        let ll = ll_e.base + br.read(u32::from(ll_e.extra));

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
        ll_s = usize::from(ll_e.next) + br.read(u32::from(ll_e.nb)) as usize;
        ml_s = usize::from(ml_e.next) + br.read(u32::from(ml_e.nb)) as usize;
        of_s = usize::from(of_e.next) + br.read(u32::from(of_e.nb)) as usize;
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
    // A sequence ending by here is in bounds and may be copied in chunks
    // that run up to 16 bytes past its end.
    let wide_limit = limit.min(out.len().saturating_sub(WILDCOPY_SLACK));
    let frame_start = t.frame_start;
    let max_offset = t.max_offset;
    let mut pos = start;
    let mut lit_pos = 0usize;

    for_each_sequence(data, state, |ll, ml, offset| {
        // `lit_pos <= literals_len` and `pos <= limit` hold throughout; `ll`
        // and `ml` are below 2^18, so nothing here overflows.
        let mstart = pos + ll;
        let end = mstart + ml;
        if ll > literals_len - lit_pos {
            return Err(Error::Corrupt);
        }
        // The match may reach back to the frame's start, and at most the
        // window.
        if offset > max_offset.min(mstart - frame_start) {
            return Err(Error::Corrupt);
        }
        if end <= wide_limit {
            copy_literals_wide(out, pos, literals, lit_pos, ll);
            copy_match_wide(out, mstart, offset, ml);
        } else {
            if end > limit {
                return Err(Error::Corrupt);
            }
            out[pos..mstart].copy_from_slice(&literals[lit_pos..lit_pos + ll]);
            copy_match_exact(out, mstart, offset, ml);
        }
        lit_pos += ll;
        pos = end;
        Ok(())
    })?;

    // Trailing literals: leftover bytes copied verbatim. They also count
    // toward the per-block output bound.
    let trailing = literals_len - lit_pos;
    if trailing > limit - pos {
        return Err(Error::Corrupt);
    }
    out[pos..pos + trailing].copy_from_slice(&literals[lit_pos..literals_len]);
    Ok(pos + trailing)
}

/// Copy `n` literals from `lits[src..]` to `out[dst..]` in 16-byte chunks.
/// The caller guarantees 16 bytes of slack past both ends.
#[inline(always)]
fn copy_literals_wide(out: &mut [u8], dst: usize, lits: &[u8], src: usize, n: usize) {
    if n <= 16 {
        out[dst..dst + 16].copy_from_slice(&lits[src..src + 16]);
    } else {
        // Long runs: one exact copy beats a chunk loop.
        out[dst..dst + n].copy_from_slice(&lits[src..src + n]);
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
/// chunks. The caller guarantees `1 <= offset <= dst` and 16 bytes of slack
/// past `dst + n`.
#[inline(always)]
fn copy_match_wide(out: &mut [u8], dst: usize, offset: usize, n: usize) {
    let src = dst - offset;
    if n > LONG_MATCH {
        copy_match_exact(out, dst, offset, n);
    } else if offset >= 16 {
        // Chunks never overlap the bytes they read.
        out.copy_within(src..src + 16, dst);
        let mut i = 16;
        while i < n {
            out.copy_within(src + i..src + i + 16, dst + i);
            i += 16;
        }
    } else if offset >= 8 {
        let mut i = 0;
        while i < n {
            out.copy_within(src + i..src + i + 8, dst + i);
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
                out.copy_within(s..s + 8, dst + i);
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
/// [`execute_sequences`] makes while it copies: the same conditions, in the
/// same order, are `Error::Corrupt`. It exists so that the block's size is
/// known — and the block known to be valid — before a single byte is written
/// to the caller's buffer, which may not have room for it yet.
///
/// `frame_pos` is the number of bytes the current frame has produced before
/// this block. [`execute_sequences`] bounds an offset by `history.len()` and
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
