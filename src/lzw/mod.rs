//! Lempel–Ziv–Welch — the Unix `compress(1)` (`.Z`) flavour.
//!
//! Wire format (compatible with `compress` / `uncompress` / `gzip -d`):
//!
//! ```text
//! +------+------+------+================+
//! | 0x1F | 0x9D | 0xMM | LZW codestream |
//! +------+------+------+================+
//! ```
//!
//! `0xMM` is `block_mode_bit (0x80) | maxbits (5 bits)`. This implementation
//! emits `0x90` (block mode on, maxbits = 16). Codes are packed LSB-first.
//! The classic compress(1) quirk applies: when `n_bits` is bumped, or when a
//! `CLEAR` (code 256) is emitted in block mode, the stream is padded out to
//! the next `n_bits`-byte boundary so encoder and decoder stay in lockstep.
//!
//! Encoder behaviour:
//!  - `n_bits` starts at 9 and grows up to 16 as the dictionary fills.
//!  - Once the dictionary reaches the maximum size (65536 entries), the
//!    encoder samples the cumulative compression ratio every `CHECK_GAP`
//!    input bytes. While the ratio keeps improving the dictionary stays;
//!    as soon as it drops below the high-water mark seen in the current
//!    epoch the encoder emits a `CLEAR` code and resets back to 9 bits /
//!    257 free codes. This matches the `compress(1)` reference behaviour
//!    and prevents output bloat on incompressible data, where a saturated
//!    dictionary would otherwise keep emitting 16-bit codes for unmatched
//!    bytes.
//!
//! Decoder behaviour:
//!  - Reads the 3-byte header, supports `maxbits` 9..=16 and both block-mode
//!    on and off.
//!
//! Reference: <https://en.wikipedia.org/wiki/Lempel%E2%80%93Ziv%E2%80%93Welch>.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Algorithm, RawDecoder, RawEncoder, RawProgress};

/// Zero-sized marker type implementing [`Algorithm`] for LZW (compress(1) flavour).
#[derive(Debug, Clone, Copy, Default)]
pub struct Lzw;

impl Algorithm for Lzw {
    const NAME: &'static str = "lzw";
    type Encoder = Encoder;
    type Decoder = Decoder;
    type EncoderConfig = ();
    type DecoderConfig = ();
    fn encoder_with(_: ()) -> Encoder {
        Encoder::new()
    }
    fn decoder_with(_: ()) -> Decoder {
        Decoder::new()
    }
}

// ─── shared constants ────────────────────────────────────────────────────

const MAGIC_1: u8 = 0x1F;
const MAGIC_2: u8 = 0x9D;

const INIT_BITS: u8 = 9;
const MAX_BITS: u8 = 16;
const HEADER_BYTE: u8 = 0x80 | MAX_BITS; // 0x90: block mode + 16 maxbits

/// Reserved CLEAR code.
const CLEAR: u32 = 256;
/// First assignable code in block mode.
const FIRST: u32 = 257;
/// Hash table size (power of two, > 2 × `1 << MAX_BITS`).
const HASH_SIZE: usize = 1 << 17;
const HASH_MASK: u32 = (HASH_SIZE as u32) - 1;
/// Stride (in input bytes) between ratio-degradation checks. Matches the
/// `compress(1)` `CHECK_GAP` constant. After the dictionary is full, we
/// re-evaluate the cumulative compression ratio every `CHECK_GAP` input
/// bytes and emit a `CLEAR` if it falls below the high-water mark seen so
/// far in the current dictionary epoch.
const CHECK_GAP: u64 = 10_000;

/// No known copy of a string in the output (see `Decoder::pos`).
const NO_POS: u64 = u64::MAX;
/// Strings shorter than this are walked down their prefix chain rather
/// than copied from an earlier occurrence (`Decoder::pos` is not kept for
/// them): a short walk beats the table lookup and the copy call.
const POS_MIN_LEN: usize = 16;

#[inline]
fn hash(prefix: u32, byte: u8) -> u32 {
    // The prefix XOR a scrambled byte: consecutive prefixes extended by the
    // same byte (the run a string of repeats walks) land in consecutive
    // slots, which keeps the probes in cache; different bytes spread out.
    (prefix ^ (byte as u32).wrapping_mul(0x9E37_79B1) >> 15) & HASH_MASK
}

// ─── ring buffer for pending output bytes ────────────────────────────────
//
// The encoder must be able to emit padding bytes mid-stream, and the
// caller's output slice may run out at any point. We accumulate bytes here
// and drain them lazily on each `encode` / `finish` call.

#[derive(Debug, Default)]
struct ByteQueue {
    buf: Vec<u8>,
    head: usize,
}

impl ByteQueue {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            head: 0,
        }
    }

    fn push(&mut self, b: u8) {
        self.buf.push(b);
    }

    fn len(&self) -> usize {
        self.buf.len() - self.head
    }

    fn is_empty(&self) -> bool {
        self.head == self.buf.len()
    }

    /// Drain into `out` (which is the *remaining* slice the caller still
    /// has space in). Returns the number of bytes written.
    fn drain_into(&mut self, out: &mut [u8]) -> usize {
        let n = self.len().min(out.len());
        out[..n].copy_from_slice(&self.buf[self.head..self.head + n]);
        self.head += n;
        if self.head == self.buf.len() {
            // Reclaim once everything has been consumed.
            self.buf.clear();
            self.head = 0;
        }
        n
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.head = 0;
    }
}

// ─── encoder ─────────────────────────────────────────────────────────────

/// Streaming LZW encoder (compress(1) format).
#[derive(Debug)]
pub struct Encoder {
    /// Hash table: each slot holds `key << 32 | code` (one load per
    /// probe). `0` means empty (codes start at 257).
    ht: Vec<u64>,
    next_code: u32,
    nbits: u8,
    bit_acc: u64,
    bit_count: u8,
    /// Current prefix code; `u32::MAX` means "no prefix yet".
    w_code: u32,
    /// Codes emitted at the current width since the last alignment (0..7).
    codes_in_group: u8,
    /// Bytes of header still to emit (3 → 0).
    header_remaining: u8,
    pending: ByteQueue,
    /// Set once `finish` has finished draining.
    completed: bool,
    /// Total input bytes consumed since the last dictionary reset (or stream
    /// start). Used by the ratio-degradation check.
    bytes_in: u64,
    /// Total bits of code output since the last dictionary reset. We use bits
    /// (not bytes) so the ratio is accurate even mid-byte.
    bits_out: u64,
    /// Next value of `bytes_in` at which to re-evaluate the ratio. Set to
    /// `u64::MAX` until the dictionary fills, then advanced in `CHECK_GAP`
    /// strides.
    next_check: u64,
    /// High-water cumulative ratio (`bytes_in * 256 / bits_out`) seen since
    /// the current dictionary was last reset. When the current cumulative
    /// ratio falls below this value, we emit a CLEAR — matching the
    /// `compress(1)` reference algorithm.
    best_ratio: u64,
}

impl Encoder {
    /// Construct a fresh encoder.
    pub fn new() -> Self {
        Self {
            ht: vec![0u64; HASH_SIZE],
            next_code: FIRST,
            nbits: INIT_BITS,
            bit_acc: 0,
            bit_count: 0,
            w_code: u32::MAX,
            codes_in_group: 0,
            header_remaining: 3,
            pending: ByteQueue::new(),
            completed: false,
            bytes_in: 0,
            bits_out: 0,
            next_check: u64::MAX,
            best_ratio: 0,
        }
    }

    fn reset_dict(&mut self) {
        self.ht.fill(0);
        self.next_code = FIRST;
        self.nbits = INIT_BITS;
        // Reset the ratio-tracking state too. The next check is disarmed
        // until the dictionary fills again.
        self.bytes_in = 0;
        self.bits_out = 0;
        self.next_check = u64::MAX;
        self.best_ratio = 0;
    }

    /// Push `code` (width = `self.nbits`) onto the bit stream and drain
    /// whole bytes into `self.pending`.
    fn emit_code(&mut self, code: u32) {
        let n = self.nbits as u32;
        self.bit_acc |= (code as u64) << self.bit_count;
        self.bit_count += n as u8;
        while self.bit_count >= 8 {
            self.pending.push(self.bit_acc as u8);
            self.bit_acc >>= 8;
            self.bit_count -= 8;
        }
        self.codes_in_group = (self.codes_in_group + 1) & 7;
        self.bits_out = self.bits_out.saturating_add(n as u64);
    }

    /// Pad with zero codes at the current width until the current 8-code
    /// group is complete. After this call the bit accumulator is empty and
    /// `codes_in_group` is zero.
    fn pad_to_group_boundary(&mut self) {
        while self.codes_in_group != 0 {
            self.emit_code(0);
        }
        debug_assert_eq!(self.bit_count, 0);
        debug_assert_eq!(self.bit_acc, 0);
    }

    /// Try to look up the (prefix, byte) extension. Returns the assigned
    /// code if present, or the empty slot to fill if absent.
    #[inline(always)]
    fn lookup(&self, prefix: u32, byte: u8) -> Result<u32, usize> {
        let key = ((prefix << 8) | byte as u32) as u64;
        let mut idx = hash(prefix, byte) as usize;
        loop {
            let e = self.ht[idx];
            if e == 0 {
                return Err(idx);
            }
            if e >> 32 == key {
                return Ok(e as u32);
            }
            // Double hashing: an odd stride from the whole key, so the
            // slots near a crowded one are not where its overflow goes.
            idx = (idx + ((key as u32).wrapping_mul(0x85EB_CA6B) >> 15 | 1) as usize)
                & (HASH_SIZE - 1);
        }
    }

    fn insert(&mut self, slot: usize, prefix: u32, byte: u8, code: u32) {
        self.ht[slot] = (((prefix << 8) | byte as u32) as u64) << 32 | code as u64;
    }

    /// Emit the 3-byte header into `pending` if not yet written.
    fn ensure_header(&mut self) {
        while self.header_remaining > 0 {
            let b = match self.header_remaining {
                3 => MAGIC_1,
                2 => MAGIC_2,
                1 => HEADER_BYTE,
                _ => unreachable!(),
            };
            self.pending.push(b);
            self.header_remaining -= 1;
        }
    }

    /// After bumping `next_code`, check whether we need to widen `nbits`.
    /// Performs alignment when widening.
    fn maybe_widen(&mut self) {
        if self.nbits < MAX_BITS {
            // Bump when next_code can no longer be encoded at the current
            // width. compress(1) uses extcode = (1<<nbits) + 1 while
            // nbits < maxbits.
            let threshold = (1u32 << self.nbits) + 1;
            if self.next_code >= threshold {
                self.pad_to_group_boundary();
                self.nbits += 1;
            }
        } else if self.next_code >= (1u32 << MAX_BITS) && self.next_check == u64::MAX {
            // Dictionary just filled at max width: arm the ratio-degradation
            // check. We don't clear immediately — compressible data may keep
            // matching against the saturated dictionary. We only clear when
            // the cumulative ratio falls below the best seen so far.
            self.next_check = self.bytes_in.saturating_add(CHECK_GAP);
        }
    }

    /// Evaluate the cumulative compression ratio since the last dictionary
    /// reset. If it is worse than the best seen so far, emit a `CLEAR` code,
    /// pad to the group boundary, and reset. Otherwise update the
    /// high-water mark and schedule the next check.
    ///
    /// Called only when the dictionary is full (`next_check` armed) and
    /// `bytes_in >= next_check`. Mirrors `compress(1)`'s `cl_block` logic.
    fn check_ratio(&mut self) {
        // ratio = bytes_in * 256 / bits_out, fixed-point. We use bits in
        // the denominator (not bytes) so the comparison stays precise even
        // when the bit accumulator straddles a byte. `checked_div` returns
        // `None` only if `bits_out == 0`, which would mean no codes have
        // been emitted at all — treat that pathological case as "infinitely
        // compressible" so we don't spuriously CLEAR.
        let ratio = (self.bytes_in << 8)
            .checked_div(self.bits_out)
            .unwrap_or(u64::MAX);

        if ratio >= self.best_ratio {
            // Cumulative ratio is still at its high-water mark or better:
            // keep the dictionary and arm the next check.
            self.best_ratio = ratio;
            self.next_check = self.bytes_in.saturating_add(CHECK_GAP);
        } else {
            // Cumulative ratio dropped below the high-water mark: the
            // dictionary is no longer paying for itself. Emit CLEAR + align,
            // reset the dictionary. `reset_dict` re-arms `next_check` to
            // `u64::MAX` so we wait until the new dictionary fills again
            // before re-checking.
            self.emit_code(CLEAR);
            self.pad_to_group_boundary();
            self.reset_dict();
        }
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        self.ensure_header();

        let mut consumed = 0usize;
        let mut written = 0usize;

        // Drain any already-queued output before doing more work, otherwise
        // the queue grows unboundedly when the caller keeps the output slice
        // small.
        if !self.pending.is_empty() {
            written += self.pending.drain_into(&mut output[written..]);
        }

        while consumed < input.len() {
            // Bound how much we let `pending` grow per call so the caller
            // can keep memory pressure low when streaming with tiny output
            // slices. Once pending is bigger than the caller's remaining
            // output space, stop and let them drain.
            if self.pending.len() >= output.len().saturating_sub(written) + 64 {
                break;
            }

            let b = input[consumed];

            if self.w_code == u32::MAX {
                // First byte of the stream: prefix is just the literal.
                self.w_code = b as u32;
                consumed += 1;
                self.bytes_in = self.bytes_in.saturating_add(1);
                continue;
            }

            match self.lookup(self.w_code, b) {
                Ok(existing) => {
                    // Extend prefix.
                    self.w_code = existing;
                    consumed += 1;
                    self.bytes_in = self.bytes_in.saturating_add(1);
                }
                Err(slot) => {
                    // Emit prefix, add new entry, reset prefix to b.
                    let prefix = self.w_code;
                    self.emit_code(prefix);
                    if self.next_code < (1u32 << MAX_BITS) {
                        self.insert(slot, prefix, b, self.next_code);
                        self.next_code += 1;
                    }
                    self.maybe_widen();
                    self.w_code = b as u32;
                    consumed += 1;
                    self.bytes_in = self.bytes_in.saturating_add(1);

                    // Ratio-degradation check: this only fires once the
                    // dictionary is full (`next_check` is armed by
                    // `maybe_widen`). We do it here, in the miss branch,
                    // because at this point we just emitted the previous
                    // prefix and `w_code` holds a single literal byte —
                    // safe to discard along with the old dictionary if
                    // `check_ratio` decides to issue a CLEAR.
                    if self.bytes_in >= self.next_check {
                        self.check_ratio();
                    }
                }
            }

            // Spill pending bytes into the caller's output now and then
            // (and at the end of the call): every byte would cost more
            // than the coding.
            if self.pending.len() >= 1024 && written < output.len() {
                written += self.pending.drain_into(&mut output[written..]);
            }
        }

        // Final drain attempt.
        if !self.pending.is_empty() && written < output.len() {
            written += self.pending.drain_into(&mut output[written..]);
        }

        Ok(RawProgress {
            consumed,
            written,
            done: false,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.completed {
            return Ok(RawProgress {
                consumed: 0,
                written: 0,
                done: true,
            });
        }

        self.ensure_header();

        // First: if we still hold a prefix code, emit it as the final code.
        if self.w_code != u32::MAX {
            let c = self.w_code;
            self.emit_code(c);
            self.w_code = u32::MAX;
        }

        // Flush any leftover bits in the accumulator. compress(1) just
        // packs zero bits into the final byte — no group-level padding at
        // EOF.
        if self.bit_count > 0 {
            self.pending.push(self.bit_acc as u8);
            self.bit_acc = 0;
            self.bit_count = 0;
            self.codes_in_group = 0;
        }

        let mut written = 0usize;
        if !self.pending.is_empty() {
            written += self.pending.drain_into(&mut output[written..]);
        }
        let done = self.pending.is_empty();
        if done {
            self.completed = true;
        }
        Ok(RawProgress {
            consumed: 0,
            written,
            done,
        })
    }

    fn raw_reset(&mut self) {
        self.ht.fill(0);
        self.next_code = FIRST;
        self.nbits = INIT_BITS;
        self.bit_acc = 0;
        self.bit_count = 0;
        self.w_code = u32::MAX;
        self.codes_in_group = 0;
        self.header_remaining = 3;
        self.pending.clear();
        self.completed = false;
        self.bytes_in = 0;
        self.bits_out = 0;
        self.next_check = u64::MAX;
        self.best_ratio = 0;
    }
}

// ─── decoder ─────────────────────────────────────────────────────────────

/// Streaming LZW decoder (compress(1) format).
#[derive(Debug)]
pub struct Decoder {
    /// Header bytes parsed so far (0..3).
    header_pos: u8,
    block_mode: bool,
    maxbits: u8,
    /// Dictionary: `prefix[c]` = parent code, `suffix[c]` = last byte.
    /// Literals (0..=255) are implicit: prefix is unused, suffix is `c`.
    prefix: Vec<u16>,
    suffix: Vec<u8>,
    /// `len[c]`: length of the string of code `c` (1 for literals). At
    /// most 65281 (each code adds one byte to an earlier one).
    len: Vec<u16>,
    /// `pos[c]`: absolute output position of a copy of the string of `c`
    /// (its latest emission), or [`NO_POS`]. Only copies within the
    /// current call's output are used: strings are then copied rather than
    /// walked down their prefix chains.
    pos: Vec<u64>,
    /// Position of the previous code's string, if it went straight to the
    /// output (else [`NO_POS`]).
    last_pos: u64,
    /// Bytes handed to the caller before the current call, i.e. the
    /// absolute position of the current call's `output[0]`.
    delivered: u64,
    next_code: u32,
    nbits: u8,
    bit_acc: u64,
    bit_count: u8,
    /// Previous code; `u32::MAX` = no previous (first code after start/CLEAR).
    prev_code: u32,
    /// First character of the previously-emitted string.
    finchar: u8,
    /// Codes read at the current width since the last alignment (0..7).
    codes_in_group: u8,
    /// A CLEAR code has been read, but the padding after it has not been
    /// fully skipped and the dictionary not yet reset.
    clear_pending: bool,
    /// Decoded characters waiting to be flushed into the caller's output,
    /// in forward order. `emit_head` is the read cursor.
    emit_buf: Vec<u8>,
    emit_head: usize,
    /// Once `finish` has nothing more to flush.
    completed: bool,
}

impl Decoder {
    pub fn new() -> Self {
        let max_size = 1usize << MAX_BITS;
        Self {
            header_pos: 0,
            block_mode: true,
            maxbits: MAX_BITS,
            prefix: vec![0u16; max_size],
            suffix: vec![0u8; max_size],
            len: {
                let mut l = vec![0u16; max_size];
                l[..256].fill(1);
                l
            },
            pos: vec![NO_POS; max_size],
            last_pos: NO_POS,
            delivered: 0,
            next_code: FIRST,
            nbits: INIT_BITS,
            bit_acc: 0,
            bit_count: 0,
            prev_code: u32::MAX,
            finchar: 0,
            codes_in_group: 0,
            clear_pending: false,
            emit_buf: Vec::new(),
            emit_head: 0,
            completed: false,
        }
    }

    fn reset_dict(&mut self) {
        self.next_code = if self.block_mode { FIRST } else { 256 };
        self.nbits = INIT_BITS;
        self.prev_code = u32::MAX;
        self.codes_in_group = 0;
    }

    /// Try to read one code at the current width. Returns `None` if
    /// insufficient bits are available.
    fn try_read_code(&mut self, input: &[u8], in_cursor: &mut usize) -> Option<u32> {
        let need = self.nbits as u32;
        while self.bit_count < need as u8 {
            if *in_cursor >= input.len() {
                return None;
            }
            self.bit_acc |= (input[*in_cursor] as u64) << self.bit_count;
            self.bit_count += 8;
            *in_cursor += 1;
        }
        let mask = if need == 64 {
            u64::MAX
        } else {
            (1u64 << need) - 1
        };
        let code = (self.bit_acc & mask) as u32;
        self.bit_acc >>= need;
        self.bit_count -= need as u8;
        self.codes_in_group = (self.codes_in_group + 1) & 7;
        Some(code)
    }

    /// Skip enough input bits / bytes to align to the next 8-code group at
    /// the current width. Returns `Ok(true)` if alignment fully completed,
    /// `Ok(false)` if more input is needed.
    fn skip_to_group_boundary(&mut self, input: &[u8], in_cursor: &mut usize) -> bool {
        while self.codes_in_group != 0 {
            if self.try_read_code(input, in_cursor).is_none() {
                return false;
            }
        }
        true
    }

    /// Parse one more header byte from `input`. Returns whether the header
    /// is now complete.
    fn ensure_header(&mut self, input: &[u8], in_cursor: &mut usize) -> Result<bool, Error> {
        while self.header_pos < 3 && *in_cursor < input.len() {
            let b = input[*in_cursor];
            *in_cursor += 1;
            match self.header_pos {
                0 => {
                    if b != MAGIC_1 {
                        return Err(Error::BadHeader);
                    }
                }
                1 => {
                    if b != MAGIC_2 {
                        return Err(Error::BadHeader);
                    }
                }
                2 => {
                    let mb = b & 0x1F;
                    self.block_mode = (b & 0x80) != 0;
                    // compress(1) silently treats reserved high bits as
                    // junk, but unset bits 0x60 are well-defined: they're
                    // 0 in well-formed files. Allow anything in those bits.
                    if !(INIT_BITS..=MAX_BITS).contains(&mb) {
                        return Err(Error::Unsupported);
                    }
                    self.maxbits = mb;
                    self.next_code = if self.block_mode { FIRST } else { 256 };
                }
                _ => unreachable!(),
            }
            self.header_pos += 1;
        }
        Ok(self.header_pos >= 3)
    }

    /// Decode the string represented by `code`, pushing characters forward
    /// into `self.emit_buf`. Updates `self.finchar` to the first character.
    fn decode_string_to_emit_buf(&mut self, mut code: u32) {
        // Walk the prefix chain straight into `emit_buf`. Suffixes come out
        // deepest-last (reverse order), so we append them followed by the
        // first character, then reverse just the region we wrote. This avoids
        // the separate scratch stack and its second copy pass — a single walk
        // plus one in-place reverse (tight, cache-friendly).
        let start = self.emit_buf.len();
        while code >= 256 {
            self.emit_buf.push(self.suffix[code as usize]);
            code = self.prefix[code as usize] as u32;
        }
        let first = code as u8;
        self.finchar = first;
        self.emit_buf.push(first);
        self.emit_buf[start..].reverse();
    }

    /// Write the string of `code` into `dst`, which is exactly as long as
    /// that string, walking the prefix chain from the end. Returns the first
    /// character. (The lengths are kept in step with the chains, so the
    /// walk fills `dst` exactly; were they not, it would stop at either end
    /// rather than run past it.)
    fn write_string(&self, mut code: u32, dst: &mut [u8]) -> u8 {
        let mut i = dst.len();
        while code >= 256 && i > 1 {
            i -= 1;
            dst[i] = self.suffix[code as usize];
            code = self.prefix[code as usize] as u32;
        }
        let first = code as u8;
        if let Some(d) = dst.first_mut() {
            *d = first;
        }
        first
    }

    /// Emit the string of `code` (with `kwkwk`, that of `prev_code` plus its
    /// own first character) straight into `out[*written..]` if it fits and
    /// nothing is queued before it, else through `emit_buf`. Sets
    /// `finchar`.
    ///
    /// Returns the string's absolute output position when it went straight
    /// to the output, else [`NO_POS`].
    fn emit_code_string(
        &mut self,
        code: u32,
        kwkwk: bool,
        out: &mut [u8],
        written: &mut usize,
    ) -> u64 {
        let base = if kwkwk { self.prev_code } else { code };
        let n = self.len[base as usize] as usize;
        let total = n + kwkwk as usize;
        if self.emit_head == self.emit_buf.len() && out.len() - *written >= total && n > 0 {
            let w = *written;
            // A copy of the string earlier in this call's output? (Only
            // kept for strings long enough that copying beats walking.)
            let src = if n >= POS_MIN_LEN {
                self.pos[base as usize]
            } else {
                NO_POS
            };
            let first = match src.checked_sub(self.delivered) {
                Some(s) if s as usize <= w && w - (s as usize) >= n => {
                    let s = s as usize;
                    out.copy_within(s..s + n, w);
                    out[w]
                }
                _ => self.write_string(base, &mut out[w..w + n]),
            };
            if kwkwk {
                out[w + n] = first;
            }
            self.finchar = first;
            *written += total;
            self.delivered + w as u64
        } else {
            self.decode_string_to_emit_buf(base);
            if kwkwk {
                self.emit_buf.push(self.finchar);
            }
            NO_POS
        }
    }

    /// Drain `self.emit_buf` (from `self.emit_head`) into `out`, returning
    /// the number of bytes written.
    fn drain_emit(&mut self, out: &mut [u8]) -> usize {
        let available = self.emit_buf.len() - self.emit_head;
        let n = available.min(out.len());
        out[..n].copy_from_slice(&self.emit_buf[self.emit_head..self.emit_head + n]);
        self.emit_head += n;
        if self.emit_head == self.emit_buf.len() {
            self.emit_buf.clear();
            self.emit_head = 0;
        }
        n
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    fn decode_inner(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut in_cursor = 0usize;
        let mut written = 0usize;

        // Parse header bytes if any are still pending.
        if self.header_pos < 3 {
            self.ensure_header(input, &mut in_cursor)?;
        }

        loop {
            // Drain anything we've already decoded into the caller's output.
            if self.emit_head < self.emit_buf.len() {
                written += self.drain_emit(&mut output[written..]);
                if self.emit_head < self.emit_buf.len() {
                    // Caller's output is full but we still owe bytes.
                    return Ok(RawProgress {
                        consumed: in_cursor,
                        written,
                        done: false,
                    });
                }
            }

            if self.header_pos < 3 {
                // Need more input to finish reading the header.
                return Ok(RawProgress {
                    consumed: in_cursor,
                    written,
                    done: false,
                });
            }

            // A CLEAR has been read but its padding (the rest of the
            // 8-code group) not yet fully skipped. `codes_in_group` tracks
            // how many padding codes are left; `clear_pending` records that
            // they are padding and that the reset is still owed. Without
            // it, a call that ran out of input mid-padding would resume by
            // decoding the remaining padding codes as data.
            if self.clear_pending {
                if !self.skip_to_group_boundary(input, &mut in_cursor) {
                    return Ok(RawProgress {
                        consumed: in_cursor,
                        written,
                        done: false,
                    });
                }
                self.reset_dict();
                self.clear_pending = false;
            }

            // Width-bump / alignment check.
            let bump_threshold = if self.nbits < self.maxbits {
                (1u32 << self.nbits) - 1
            } else {
                u32::MAX
            };
            if self.next_code > bump_threshold && self.nbits < self.maxbits {
                if !self.skip_to_group_boundary(input, &mut in_cursor) {
                    return Ok(RawProgress {
                        consumed: in_cursor,
                        written,
                        done: false,
                    });
                }
                self.nbits += 1;
            }

            let code = match self.try_read_code(input, &mut in_cursor) {
                Some(c) => c,
                None => {
                    return Ok(RawProgress {
                        consumed: in_cursor,
                        written,
                        done: false,
                    });
                }
            };

            // Handle CLEAR: align to the group boundary at the *current*
            // width, then reset. The skip can run out of input, so it is
            // done at the top of the loop under `clear_pending`, which
            // survives across calls.
            if self.block_mode && code == CLEAR {
                self.clear_pending = true;
                continue;
            }

            if self.prev_code == u32::MAX {
                // First code after start or CLEAR: must be a literal.
                if code >= 256 {
                    return Err(Error::Corrupt);
                }
                // A literal: too short to look up by position.
                let here = self.emit_code_string(code, false, output, &mut written);
                self.last_pos = here;
                self.prev_code = code;
                continue;
            }

            // Decode the string for this code. KwKwK special case: code ==
            // next_code is valid, and represents prev_string + first(prev_string).
            if code > self.next_code {
                return Err(Error::Corrupt);
            }
            // KwKwK: decode prev_code, then append the first char of *that*.
            let here = self.emit_code_string(code, code == self.next_code, output, &mut written);

            // Add new dictionary entry: (prev_code, finchar) -> next_code.
            if self.next_code < (1u32 << self.maxbits) {
                let nc = self.next_code as usize;
                self.prefix[nc] = self.prev_code as u16;
                self.suffix[nc] = self.finchar;
                self.len[nc] = self.len[self.prev_code as usize].saturating_add(1);
                // Its string is the previous one plus the first byte of
                // this one: there in the output if both went there.
                if self.len[nc] as usize >= POS_MIN_LEN {
                    self.pos[nc] = if here == NO_POS {
                        NO_POS
                    } else {
                        self.last_pos
                    };
                }
                self.next_code += 1;
            }
            if here != NO_POS && self.len[code as usize] as usize >= POS_MIN_LEN {
                self.pos[code as usize] = here;
            }
            self.last_pos = here;
            self.prev_code = code;
        }
    }
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        let r = self.decode_inner(input, output);
        if let Ok(p) = &r {
            self.delivered += p.written as u64;
        }
        // A copy recorded in this call's output is out of reach from the
        // next; `delivered` moving on makes the old positions fail the
        // range check, but the previous string's must not be taken as the
        // start of a new entry either.
        self.last_pos = NO_POS;
        r
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.completed {
            return Ok(RawProgress {
                consumed: 0,
                written: 0,
                done: true,
            });
        }

        let mut written = 0usize;
        if self.emit_head < self.emit_buf.len() {
            written += self.drain_emit(&mut output[written..]);
            self.delivered += written as u64;
            self.last_pos = NO_POS;
            if self.emit_head < self.emit_buf.len() {
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: false,
                });
            }
        }

        // Header must be complete; otherwise truncated.
        if self.header_pos < 3 && self.header_pos != 0 {
            return Err(Error::UnexpectedEnd);
        }

        // Trailing bits less than `nbits` are EOF padding; not an error.
        self.completed = true;
        Ok(RawProgress {
            consumed: 0,
            written,
            done: true,
        })
    }

    fn raw_reset(&mut self) {
        self.header_pos = 0;
        self.block_mode = true;
        self.maxbits = MAX_BITS;
        // Dictionary contents will be overwritten as codes are added; no
        // need to zero them.
        self.next_code = FIRST;
        self.nbits = INIT_BITS;
        self.bit_acc = 0;
        self.bit_count = 0;
        self.prev_code = u32::MAX;
        self.finchar = 0;
        self.codes_in_group = 0;
        self.clear_pending = false;
        self.emit_buf.clear();
        self.emit_head = 0;
        self.completed = false;
        // `delivered` keeps counting across the reset, so no position
        // recorded before it can pass for one in the new stream's output.
        self.last_pos = NO_POS;
    }
}
