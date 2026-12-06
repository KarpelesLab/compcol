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

use alloc::vec::Vec;

use crate::error::Error;
use crate::zstd::fse::{
    FseEntry, FseState, FseTable, decode_fse_table, default_ll_table, default_ml_table,
    default_of_table,
};

/// Tables that may be reused (`Repeat_Mode`) by the next block.
#[derive(Default)]
pub struct SequencesState {
    pub ll_table: Option<FseTable>,
    pub ml_table: Option<FseTable>,
    pub of_table: Option<FseTable>,
    /// Previous offsets — repeat-code aliases for offsets 1..=3 in the
    /// encoded stream. Default per spec: [1, 4, 8].
    pub prev_offsets: [u32; 3],
}

impl SequencesState {
    pub fn new() -> Self {
        Self {
            ll_table: None,
            ml_table: None,
            of_table: None,
            prev_offsets: [1, 4, 8],
        }
    }
}

/// One decoded sequence.
#[derive(Clone, Copy, Debug)]
pub struct Sequence {
    pub literal_length: u32,
    pub match_length: u32,
    pub offset: u32,
}

/// Decode the Sequences_Section starting at `data[0]`.
///
/// Returns the decoded sequences plus the number of literals expected by the
/// reconstruction step (every byte of the literals buffer must be consumed).
pub fn decode_sequences(data: &[u8], state: &mut SequencesState) -> Result<Vec<Sequence>, Error> {
    if data.is_empty() {
        // Per spec: a Sequences_Section with zero sequences may be encoded as
        // a single 0 byte.
        return Err(Error::Corrupt);
    }

    let (n_seq, hdr_after_count) = parse_sequence_count(data)?;
    if n_seq == 0 {
        // Single 0 byte → no sequences; output is pure literals.
        return Ok(Vec::new());
    }

    if data.len() < hdr_after_count + 1 {
        return Err(Error::Corrupt);
    }
    let symbol_modes = data[hdr_after_count];
    let ll_mode = (symbol_modes >> 6) & 0b11;
    let of_mode = (symbol_modes >> 4) & 0b11;
    let ml_mode = (symbol_modes >> 2) & 0b11;
    let reserved = symbol_modes & 0b11;
    if reserved != 0 {
        return Err(Error::Corrupt);
    }

    let mut cur = hdr_after_count + 1;

    // Each `resolve_table` advances `cur` based on the table mode and
    // any embedded length prefixes inside `data`. A maliciously-crafted
    // header can advance `cur` past `data.len()` between calls; use
    // checked slicing to reject rather than panic.
    fn slice_at(data: &[u8], cur: usize) -> Result<&[u8], Error> {
        data.get(cur..).ok_or(Error::Corrupt)
    }

    // Resolve each table.
    let ll_table = resolve_table(
        ll_mode,
        slice_at(data, cur)?,
        &mut cur,
        &mut state.ll_table,
        TableKind::LiteralLength,
    )?;
    let of_table = resolve_table(
        of_mode,
        slice_at(data, cur)?,
        &mut cur,
        &mut state.of_table,
        TableKind::Offset,
    )?;
    let ml_table = resolve_table(
        ml_mode,
        slice_at(data, cur)?,
        &mut cur,
        &mut state.ml_table,
        TableKind::MatchLength,
    )?;

    // What's left is the FSE bit stream (reverse). Its last byte holds the
    // start marker. Bounds-check the slice for the same reason as above.
    let bitstream = data.get(cur..).ok_or(Error::Corrupt)?;
    let mut br = SeqBits::new(bitstream)?;

    // Initialise states in order: LL, OF, ML (at most 8 + 3 * 9 bits, well
    // inside the first 64-bit window).
    let mut ll_state = br.init_state(&ll_table)?;
    let mut of_state = br.init_state(&of_table)?;
    let mut ml_state = br.init_state(&ml_table)?;

    // Cap only the capacity HINT so a tiny header advertising a huge sequence
    // count can't force a large reservation before the corresponding sequence
    // data is parsed; the loop below still pushes exactly `n_seq` entries.
    let mut sequences: Vec<Sequence> = Vec::with_capacity((n_seq as usize).min(128 * 1024));

    // The repeat-offset stack lives in a local for the loop (a decode error
    // poisons the decoder, so a half-updated stack is never reused).
    let mut reps = state.prev_offsets;

    for i in 0..n_seq {
        // Every read below stays inside the 64-bit window: after a reload at
        // most 7 bits of it are used, then at most 31 offset bits; after the
        // second reload at most 16 + 16 length bits; after the third the
        // three state updates (at most 9 bits each).
        br.reload()?;
        // Fetch each state's table entry once: it yields both the symbol
        // (used now) and the (num_bits, base_state) recipe for the update.
        let ll_entry = ll_state.entry(&ll_table);
        let ml_entry = ml_state.entry(&ml_table);
        let of_entry = of_state.entry(&of_table);
        let ll_sym = ll_entry.symbol as u8;
        let ml_sym = ml_entry.symbol as u8;
        let of_sym = of_entry.symbol as u8;

        let (ll_base, ll_extra) = ll_base_extra(ll_sym)?;
        let (ml_base, ml_extra) = ml_base_extra(ml_sym)?;

        // Per RFC §3.1.1.3.2.1.1 the extra bits are read offset first, then
        // match length, then literal length.
        //
        // `of_sym` comes from an FSE-decoded table whose contents are
        // taken from the input — malformed input can yield a symbol
        // ≥ 32, which would overflow the `1u32 << of_sym` shift below.
        // The zstd spec caps offset codes at 31; reject anything past
        // that as corrupt.
        if of_sym >= 32 {
            return Err(Error::Corrupt);
        }
        let offset_value = if of_sym > 0 {
            (1u32 << of_sym) + br.read(of_sym as u32)
        } else {
            1u32 // of_sym==0 means offset_value=1 (no extra bits)
        };
        br.reload()?;
        let ml_value = ml_base + br.read(ml_extra);
        let ll_value = ll_base + br.read(ll_extra);

        // Resolve "previous offsets" aliasing.
        let offset = apply_offset(offset_value, ll_value, &mut reps)?;

        sequences.push(Sequence {
            literal_length: ll_value,
            match_length: ml_value,
            offset,
        });

        if i + 1 == n_seq {
            break;
        }

        // Advance states: LL, ML, OF (RFC ordering), reusing the entries we
        // already fetched for this state above.
        br.reload()?;
        ll_state.state = br.next_state(ll_entry, ll_table.size())?;
        ml_state.state = br.next_state(ml_entry, ml_table.size())?;
        of_state.state = br.next_state(of_entry, of_table.size())?;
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
    // Stash tables for potential Repeat_Mode reuse next block.
    state.ll_table = Some(ll_table);
    state.ml_table = Some(ml_table);
    state.of_table = Some(of_table);

    Ok(sequences)
}

/// Backward bit reader specialised for the sequence bitstream.
///
/// The stream is read from its last byte (below the start marker) towards
/// byte 0, MSB-first. `window` holds the 8 bytes at `data[pos..pos + 8]` as a
/// little-endian word, so its top bit is the highest unread position of that
/// stretch; `used` counts the bits of it already consumed from the top.
/// [`Self::reload`] slides the window down by the whole bytes consumed, so
/// between reloads every read is a shift and a mask, with no per-read bounds
/// check. The caller reloads often enough that a valid stream never needs
/// more than the 64 bits of one window between reloads.
///
/// Once the window reaches the start of the stream it cannot slide further;
/// reading past the start then shows as `used > limit`, which
/// [`Self::reload`] and [`Self::finished`] report as corruption. Bits read
/// beyond the window in the meantime come back as zeros (never a panic), and
/// the sequence they produce is discarded with the error.
struct SeqBits<'a> {
    data: &'a [u8],
    pos: usize,
    window: u64,
    used: u32,
    /// Bits of the window that belong to the stream once `pos == 0`: 64, or
    /// less for a stream shorter than 8 bytes (zero-padded at the bottom).
    limit: u32,
}

impl<'a> SeqBits<'a> {
    fn new(data: &'a [u8]) -> Result<Self, Error> {
        let n = data.len();
        let last = *data.last().ok_or(Error::Corrupt)?;
        if last == 0 {
            // No start marker.
            return Err(Error::Corrupt);
        }
        let mut word = [0u8; 8];
        let (pos, limit) = if n >= 8 {
            word.copy_from_slice(&data[n - 8..]);
            (n - 8, 64)
        } else {
            word[8 - n..].copy_from_slice(data);
            (0, 8 * n as u32)
        };
        Ok(Self {
            data,
            pos,
            window: u64::from_le_bytes(word),
            // The marker bit and the zero bits above it.
            used: last.leading_zeros() + 1,
            limit,
        })
    }

    /// Read `n` bits (`n <= 32`; the caller keeps `used + n <= 64`).
    #[inline(always)]
    fn read(&mut self, n: u32) -> u32 {
        // `>> 1 >> (63 - n)` is `>> (64 - n)` that also yields 0 for n == 0.
        // (Wrapping shifts: an out-of-contract `n` gives garbage, not a
        // panic.)
        let top = self.window.checked_shl(self.used).unwrap_or(0);
        self.used = self.used.saturating_add(n);
        (top >> 1).wrapping_shr(63u32.wrapping_sub(n)) as u32
    }

    /// Slide the window down over the whole bytes consumed so far. Fails once
    /// more bits were read than the stream holds.
    #[inline(always)]
    fn reload(&mut self) -> Result<(), Error> {
        if self.pos > 0 {
            let back = ((self.used >> 3) as usize).min(self.pos);
            self.pos -= back;
            self.used -= 8 * back as u32;
            let mut word = [0u8; 8];
            word.copy_from_slice(&self.data[self.pos..self.pos + 8]);
            self.window = u64::from_le_bytes(word);
        } else if self.used > self.limit {
            return Err(Error::Corrupt);
        }
        Ok(())
    }

    /// Every bit of the stream was read, and none from before its start.
    fn finished(&mut self) -> bool {
        // A valid stream has `pos` at 0 after this; with bits left over it
        // stays above 0 or `used` stays below the limit.
        let _ = self.reload();
        self.pos == 0 && self.used == self.limit
    }

    /// Initial FSE state: `accuracy_log` bits, which must index the table.
    fn init_state(&mut self, table: &FseTable) -> Result<FseState, Error> {
        let s = self.read(u32::from(table.accuracy_log));
        if s as usize >= table.size() {
            return Err(Error::Corrupt);
        }
        Ok(FseState { state: s as u16 })
    }

    /// Next FSE state from the current state's table entry.
    #[inline(always)]
    fn next_state(&mut self, e: FseEntry, table_size: usize) -> Result<u16, Error> {
        let next = e
            .base_state
            .wrapping_add(self.read(u32::from(e.num_bits)) as u16);
        if next as usize >= table_size {
            return Err(Error::Corrupt);
        }
        Ok(next)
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

enum TableKind {
    LiteralLength,
    Offset,
    MatchLength,
}

fn resolve_table(
    mode: u8,
    rest: &[u8],
    cur: &mut usize,
    repeat_slot: &mut Option<FseTable>,
    kind: TableKind,
) -> Result<FseTable, Error> {
    match mode {
        0b00 => {
            // Predefined_Mode
            Ok(match kind {
                TableKind::LiteralLength => default_ll_table(),
                TableKind::Offset => default_of_table(),
                TableKind::MatchLength => default_ml_table(),
            })
        }
        0b01 => {
            // RLE_Mode: one byte gives the only symbol; accuracy_log = 0
            // can't happen in our FseTable (we require al >= 1). For an RLE
            // table the value is a single state. We synthesise a degenerate
            // 1-entry table with accuracy_log = 1 (size 2) where both entries
            // map to the same symbol with num_bits=0 — that emits the same
            // symbol forever and never consumes extra state bits.
            if rest.is_empty() {
                return Err(Error::Corrupt);
            }
            let sym = rest[0] as u16;
            *cur += 1;
            // Synthesise a "pinned" FSE table: 1 state, always sym, num_bits 0.
            use crate::zstd::fse::FseEntry;
            use alloc::vec;
            // accuracy_log = 0 isn't really used by our consumers; the FseState
            // init reads 0 bits, leaving state=0; advance reads 0 bits, state
            // stays 0; symbol(state=0) = sym. Implement with a table of size 1.
            let t = FseTable {
                accuracy_log: 0,
                entries: vec![FseEntry {
                    symbol: sym,
                    num_bits: 0,
                    base_state: 0,
                }],
            };
            Ok(t)
        }
        0b10 => {
            // FSE_Compressed_Mode: parse header from `rest`.
            let (max_al, max_sym) = match kind {
                TableKind::LiteralLength => (9, 35u16),
                TableKind::Offset => (8, 31u16),
                TableKind::MatchLength => (9, 52u16),
            };
            let (t, consumed) = decode_fse_table(rest, max_al, max_sym)?;
            *cur += consumed;
            Ok(t)
        }
        0b11 => {
            // Repeat_Mode
            match repeat_slot.take() {
                Some(t) => Ok(t),
                None => Err(Error::Corrupt),
            }
        }
        _ => unreachable!(),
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
fn ll_base_extra(code: u8) -> Result<(u32, u32), Error> {
    LL_BASE_EXTRA
        .get(code as usize)
        .copied()
        .ok_or(Error::Corrupt)
}

#[inline]
fn ml_base_extra(code: u8) -> Result<(u32, u32), Error> {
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

/// Apply a decoded sequence stream to a literals buffer + an output history.
///
/// `history` is the previously-decoded output (so back-references can read
/// from it); decoded bytes are appended to `history`.
///
/// `max_block_output` is the per-block decoded-output bound. Per RFC 8478
/// §3.1.1.2 a single Compressed_Block may decode to at most
/// `Block_Maximum_Size = min(Window_Size, 128 KiB)` bytes. Without this cap a
/// malicious block using RLE_Mode FSE tables (e.g. match-length RLE symbol 52,
/// `ml_base = 65539`, consuming no state bits) emits ~65 KiB per cheap
/// sequence, letting a ~128 KiB input block expand `history` to multiple GiB
/// before any output is drained — a decompression-bomb OOM that bypasses the
/// drained-bytes metering in [`crate::limit::LimitedDecoder`]. We track the
/// bytes this block appends (literals **and** match copies, plus the trailing
/// literals) and abort as soon as the running total would exceed the bound.
///
/// `max_offset` is the frame's `Window_Size`: RFC 8878 §3.1.1.4 forbids
/// back-references reaching further than that.
pub fn execute_sequences(
    sequences: &[Sequence],
    literals: &[u8],
    history: &mut Vec<u8>,
    max_block_output: usize,
    max_offset: usize,
) -> Result<(), Error> {
    // Bytes appended to `history` by *this* block so far. `history` itself
    // carries earlier blocks' output, so we meter against this running counter
    // rather than `history.len()`.
    let mut block_output = 0usize;
    let mut lit_pos = 0usize;
    for seq in sequences {
        let ll = seq.literal_length as usize;
        if lit_pos + ll > literals.len() {
            return Err(Error::Corrupt);
        }
        let ml = seq.match_length as usize;
        // Reject before allocating: a literal-run + match-length that would
        // push this block past Block_Maximum_Size is a decompression bomb.
        block_output = block_output
            .checked_add(ll)
            .and_then(|n| n.checked_add(ml))
            .ok_or(Error::Corrupt)?;
        if block_output > max_block_output {
            return Err(Error::Corrupt);
        }
        history.extend_from_slice(&literals[lit_pos..lit_pos + ll]);
        lit_pos += ll;
        let offset = seq.offset as usize;
        if offset == 0 || offset > history.len() || offset > max_offset {
            return Err(Error::Corrupt);
        }
        let start = history.len() - offset;
        if offset >= ml {
            // Non-overlapping: collapses to memcpy.
            history.extend_from_within(start..start + ml);
        } else if offset == 1 {
            // Byte-splat.
            let b = history[start];
            history.resize(history.len() + ml, b);
        } else {
            // Self-overlapping (period `offset`): copy in growing chunks.
            // Each pass appends the already-materialized prefix via memcpy;
            // the copyable source region grows by `n` every iteration (at
            // least doubling until it catches up), so this runs in
            // O(log(ml/offset)) memcpys instead of `ml` bounds-checked pushes.
            // Byte-identical to the scalar loop: each chunk `history[src..src+n]`
            // is fully produced (src + n <= history.len()) before it is copied,
            // reproducing the exact cyclic sequence.
            let mut remaining = ml;
            let mut src = start;
            while remaining > 0 {
                let avail = history.len() - src;
                let n = remaining.min(avail);
                history.extend_from_within(src..src + n);
                src += n;
                remaining -= n;
            }
        }
    }
    // Trailing literals: leftover bytes copied verbatim. They also count
    // toward the per-block output bound.
    if lit_pos < literals.len() {
        let trailing = literals.len() - lit_pos;
        let total = block_output.checked_add(trailing).ok_or(Error::Corrupt)?;
        if total > max_block_output {
            return Err(Error::Corrupt);
        }
        history.extend_from_slice(&literals[lit_pos..]);
    }
    Ok(())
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
