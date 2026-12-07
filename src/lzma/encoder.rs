//! LZMA encoder: legacy `.lzma` (alone) and ZIP method-14 framing.
//!
//! Companion to the decoder in `super`. The range coder, probability model,
//! match finders and parsers live in [`super::engine`] (shared with the LZMA2
//! encoder); this module adds the framing and the streaming driver, which
//! range-codes one continuous stream comprising
//!
//! - 13-byte header (`properties`, `dict_size_le`, `uncompressed_size_le`)
//! - range-coded packet stream
//! - end-of-stream marker (match dist=0xFFFFFFFF, len=2)
//! - 5 bytes of range-coder flush.
//!
//! [`Encoder::zip`] swaps the header for the 9-byte ZIP method-14 one
//! (SDK version, properties size, properties) and can leave out the marker.
//!
//! Header choices: `lc=3, lp=0, pb=2` (the standard preset, packed to 0x5d);
//! dictionary size derived from [`EncoderConfig::level`] (at least 4 KiB, and
//! independent of the input length: the header is written before the input
//! is seen, so even a short input advertises the level's full window — pick
//! a lower level for small payloads); uncompressed size left as
//! `u64::MAX` so the EOS marker terminates the stream — matches what
//! Python's `lzma.compress(..., format=lzma.FORMAT_ALONE)` produces.
//!
//! Quality: levels 0–2 use a greedy parse over a hash chain; levels 3–9 a
//! cost-based optimal parse over a binary-tree match finder, with a
//! look-ahead window, chain depth and nice-match cutoff growing with level.

use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{Flush, RawEncoder, RawProgress};

use super::engine::{
    BinTree, EncoderParams, HashChain, LzmaEncCore, MAX_MATCH_LEN, PROPS_BYTE, encode_greedy,
    encode_optimal,
};

// ─── encoder parameters ──────────────────────────────────────────────────

/// Properties byte = `(pb*5 + lp)*9 + lc` per the LZMA spec; (3, 0, 2) packs
/// to 0x5d — the canonical default that Python's `lzma.FORMAT_ALONE` emits.
const ENC_PROPS_BYTE: u8 = PROPS_BYTE;

/// LZMA SDK version written at the start of a ZIP method-14 entry
/// (informational only; readers ignore it).
const ZIP_SDK_VERSION: [u8; 2] = [9, 20];

/// Which header the stream starts with, and whether it ends with the
/// end-of-stream marker.
#[derive(Debug, Clone, Copy)]
enum Framing {
    /// `.lzma`: 13-byte header, unknown size, always the marker.
    Alone,
    /// ZIP method 14: 9-byte header, marker only when `eos` is set.
    Zip { eos: bool },
}

impl Framing {
    fn eos(self) -> bool {
        match self {
            Framing::Alone => true,
            Framing::Zip { eos } => eos,
        }
    }

    fn header(self, dict_size: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(13);
        if let Framing::Zip { .. } = self {
            out.extend_from_slice(&ZIP_SDK_VERSION);
            out.extend_from_slice(&5u16.to_le_bytes());
        }
        out.push(ENC_PROPS_BYTE);
        out.extend_from_slice(&dict_size.to_le_bytes());
        if let Framing::Alone = self {
            out.extend_from_slice(&u64::MAX.to_le_bytes());
        }
        out
    }
}

/// Minimum advertised dictionary size. LZMA's decoder clamps below 4 KiB so
/// the header must carry at least that much.
const MIN_DICT_SIZE: u32 = 1 << 12; // 4 KiB

// ─── compression level ──────────────────────────────────────────────────

/// Tunables for the LZMA encoder.
///
/// `level` controls the speed/ratio trade-off. `0` is fastest and produces
/// the largest output; `9` is slowest and produces the smallest. The default
/// of `6` mirrors xz's default. Values outside `0..=9` are clamped at
/// encoder construction time rather than rejected.
///
/// Internally `level` maps to the advertised dictionary size and the
/// match-finder's chain budget / nice-match cutoff — the same quality knobs
/// the xz reference encoder exposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderConfig {
    /// Compression level in `0..=9`.
    pub level: u8,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self { level: 6 }
    }
}

/// Per-level match-finder knobs. The table mirrors xz's preset table for the
/// quality dimensions our encoder can vary: dictionary size (advertised in
/// the header and used as `max_dist` in the match finder), how deep the hash
/// chain walks, and when to stop probing.
#[derive(Debug, Clone, Copy)]
struct LevelParams {
    /// Dictionary size advertised in the header (and the cap on `max_dist`
    /// inside the match finder). Capped to 64 MiB so the decoder's
    /// `DIC_SIZE_MAX` clamp doesn't kick in.
    dict_size: u32,
    /// Match-finder effort: hash-chain links walked per probe (greedy
    /// levels), or a multiple of the binary-tree depth (optimal levels).
    max_chain: usize,
    /// Length at which the match finder stops looking for a longer candidate.
    nice_match: u32,
    /// Length at which the optimal parser early-commits the current window
    /// (a match this long is almost certainly taken, so there's no value in
    /// extending the DP past it with increasingly stale prices). Keeping this
    /// modest keeps committed segments short and prices fresh.
    nice_len: u32,
    /// Optimal-parser look-ahead window (number of optimum-buffer slots). When
    /// `0` the parser falls back to a fast greedy/lazy parse.
    opt_window: u32,
}

impl LevelParams {
    /// The match-finder and parser knobs, in the shared engine's terms.
    fn engine(self) -> EncoderParams {
        EncoderParams {
            max_chain: self.max_chain,
            nice_match: self.nice_match,
            nice_len: self.nice_len,
            opt_window: self.opt_window,
        }
    }

    /// The optimal levels' binary tree for these knobs (a stub for the
    /// greedy levels).
    fn bin_tree(self, dict_size: u32, cap_hint: usize) -> BinTree {
        let e = self.engine();
        if self.opt_window == 0 {
            BinTree::new(0, 1, 1, 0)
        } else {
            BinTree::new(dict_size, cap_hint, e.bt_depth(), e.bt_nice())
                .thin_skips(e.bt_skip_keep())
        }
    }

    fn from_level(level: u8) -> Self {
        let level = level.min(9);
        // Mirrors xz's preset table for dictionary size, then a graduated
        // chain budget / nice-match cutoff and optimal-parse window that grow
        // with level. The numbers don't have to match xz precisely — what
        // matters is that a higher level walks deeper chains, accepts longer
        // matches, and looks further ahead in the cost-based parse.
        match level {
            0 => Self {
                dict_size: 1 << 16, // 64 KiB
                max_chain: 8,
                nice_match: 8,
                nice_len: 8,
                opt_window: 0,
            },
            1 => Self {
                dict_size: 1 << 20, // 1 MiB
                max_chain: 16,
                nice_match: 16,
                nice_len: 16,
                opt_window: 0,
            },
            2 => Self {
                dict_size: 1 << 21, // 2 MiB
                max_chain: 24,
                nice_match: 32,
                nice_len: 32,
                opt_window: 0,
            },
            3 => Self {
                dict_size: 1 << 22, // 4 MiB
                max_chain: 32,
                nice_match: 64,
                nice_len: 16,
                opt_window: 512,
            },
            4 => Self {
                dict_size: 1 << 22, // 4 MiB
                max_chain: 64,
                nice_match: 128,
                nice_len: 24,
                opt_window: 1024,
            },
            5 => Self {
                dict_size: 1 << 23, // 8 MiB
                max_chain: 128,
                nice_match: 192,
                nice_len: 32,
                opt_window: 2048,
            },
            6 => Self {
                dict_size: 1 << 23, // 8 MiB
                max_chain: 256,
                nice_match: 273,
                nice_len: 48,
                opt_window: 4096,
            },
            7 => Self {
                dict_size: 1 << 24, // 16 MiB
                max_chain: 512,
                nice_match: 273,
                nice_len: 64,
                opt_window: 4096,
            },
            8 => Self {
                dict_size: 1 << 25, // 32 MiB
                max_chain: 1024,
                nice_match: 273,
                nice_len: 96,
                opt_window: 4096,
            },
            _ => Self {
                dict_size: 1 << 26, // 64 MiB (level 9)
                max_chain: 2048,
                nice_match: MAX_MATCH_LEN,
                nice_len: 128,
                opt_window: 4096,
            },
        }
    }
}

// ─── full encode pass ────────────────────────────────────────────────────

/// Extra window history retained behind the current parse position, on top of
/// `dict_size`, so an insertion never overwrites a still-reachable older ring
/// slot and the longest match / literal look-back can always be read.
const WINDOW_SLOP: usize = MAX_MATCH_LEN as usize + 16;

/// How many bytes of forward lookahead must be buffered past the parse position
/// before a streaming `push` will encode them, so the optimal parser always has
/// its full look-ahead window plus a longest-match's worth of context. On
/// `finish` the remaining tail is encoded without this margin.
fn lookahead_margin(params: LevelParams) -> usize {
    params.opt_window as usize + MAX_MATCH_LEN as usize + 1
}

/// Streaming `.lzma` body encoder with **bounded memory**.
///
/// The `.lzma` range coder is a single continuous stream (no per-chunk reset);
/// this struct drives the parse incrementally over a sliding `~dict_size`
/// window and forwards range-coded output bytes as they are produced. Peak
/// memory is `O(dict_size)`:
///
/// - the match finder's tables are `O(dict_size)` (see [`HashChain`],
///   [`BinTree`]);
/// - only `dict_size + WINDOW_SLOP` history plus one lookahead margin of bytes
///   is retained in `win` — older bytes are dropped once the parse position has
///   moved past them.
///
/// The 13-byte header (props + dict size + `u64::MAX` length) is emitted before
/// the first body bytes; the EOS marker + range-coder flush are appended by
/// [`finish`](Self::finish).
struct LzmaStreamEncoder {
    core: LzmaEncCore,
    /// Match finder of the greedy levels, made at their first encode;
    /// `None` before.
    hc: Option<HashChain>,
    /// The `cap_hint` the greedy match finder is made with.
    hc_cap_hint: usize,
    /// The greedy levels put off encoding until [`DEFER_LIMIT`] bytes are
    /// buffered (or `flush` / `finish`), so that the match finder of a small
    /// input can be sized to it: the ends of the ranges each `push` would
    /// have encoded, encoded in turn once the finder is made, so that the
    /// output stays the same.
    deferred: Vec<u64>,
    /// Match finder of the optimal-parse levels.
    bt: BinTree,
    params: LevelParams,
    framing: Framing,
    dict_size: u32,
    /// Retained window bytes; `win[0]` is absolute offset `win_base`.
    win: Vec<u8>,
    win_base: u64,
    /// Absolute offset of the next byte to encode.
    pos: u64,
    /// Absolute count of bytes appended so far.
    appended: u64,
    /// Set once the header has been emitted (prepended to the first push).
    header_done: bool,
    /// Set once the EOS marker + flush have been emitted.
    finished: bool,
    /// `true` until we commit to true incremental streaming. While `false` and
    /// the total stays `<= GUARD_LIMIT`, input is only buffered (no output) so
    /// `finish` can run the greedy-vs-optimal guard pass over the whole small
    /// input and keep the smaller body — matching the old one-shot behaviour and
    /// preventing the optimal parser's cold start from ever losing to greedy on
    /// small inputs. Once the total exceeds `GUARD_LIMIT` we commit and stream.
    committed: bool,
}

/// Inputs at or below this size run the greedy-vs-optimal guard pass at
/// `finish` (and are therefore buffered whole — bounded, since this is far
/// below `dict_size`). Larger inputs stream incrementally with the optimal
/// parse only. Mirrors the old `encode_all` GUARD_LIMIT.
const GUARD_LIMIT: usize = 64 * 1024;

/// Input the greedy levels buffer before they start encoding (see
/// `LzmaStreamEncoder::deferred`).
const DEFER_LIMIT: usize = 1 << 20;

impl LzmaStreamEncoder {
    fn new(params: LevelParams, framing: Framing) -> Self {
        // Advertise (and cap matches at) the level's dictionary size, clamped to
        // the decoder's 4 KiB minimum. Independent of input length so the header
        // can be emitted up front without buffering the whole stream.
        let dict_size = params.dict_size.max(MIN_DICT_SIZE);
        let cap_hint = (dict_size as usize)
            .saturating_add(MAX_MATCH_LEN as usize)
            .saturating_add(WINDOW_SLOP + lookahead_margin(params));
        Self {
            core: LzmaEncCore::new(),
            hc: None,
            hc_cap_hint: cap_hint,
            deferred: Vec::new(),
            bt: params.bin_tree(dict_size, cap_hint),
            params,
            framing,
            dict_size,
            win: Vec::new(),
            win_base: 0,
            pos: 0,
            appended: 0,
            header_done: false,
            finished: false,
            // Greedy-only levels (`opt_window == 0`) have no cold-start
            // regression, so they commit to streaming immediately and skip the
            // guard buffering.
            committed: params.opt_window == 0,
        }
    }

    /// Append `data`, encode any bytes now safely buffered (keeping a forward
    /// lookahead margin), and return all output produced so far (header on the
    /// first commit, then range-coded body bytes).
    fn push(&mut self, data: &[u8]) -> Vec<u8> {
        self.win.extend_from_slice(data);
        self.appended += data.len() as u64;
        // While still small and uncommitted, only buffer — `finish` will run the
        // greedy-vs-optimal guard. Commit (and start streaming) once the total
        // crosses GUARD_LIMIT.
        if !self.committed {
            if self.appended <= GUARD_LIMIT as u64 {
                return Vec::new();
            }
            self.committed = true;
        }
        let margin = lookahead_margin(self.params);
        // Only encode up to `appended - margin` so the parser keeps full
        // forward context; the tail is encoded at `finish`.
        let encode_to = self.appended.saturating_sub(margin as u64);
        if self.params.opt_window == 0 && self.hc.is_none() && self.appended < DEFER_LIMIT as u64 {
            if encode_to > self.deferred.last().copied().unwrap_or(self.pos) {
                self.deferred.push(encode_to);
            }
            return self.take_output();
        }
        if encode_to > self.pos {
            self.encode_range(encode_to);
            self.trim_window();
        }
        self.take_output()
    }

    /// Encode every buffered byte now (no lookahead margin, no small-input
    /// guard buffering) and return all output the range coder has settled,
    /// without ending the stream. The range coder still holds its last few
    /// undetermined bytes (`cache` + `low`); `.lzma` has no way to release
    /// them short of the EOS marker, so see [`Encoder`]'s flush notes.
    fn flush(&mut self) -> Vec<u8> {
        if self.finished || self.appended == 0 {
            return Vec::new();
        }
        self.committed = true;
        if self.pos < self.appended {
            self.encode_range(self.appended);
            self.trim_window();
        }
        self.take_output()
    }

    /// Encode the remaining tail, emit the EOS marker + flush, and return all
    /// remaining output bytes.
    fn finish(&mut self) -> Vec<u8> {
        if !self.finished {
            if !self.committed {
                // Small input: run the greedy-vs-optimal guard over the whole
                // buffered window and keep the smaller body, exactly as the old
                // one-shot encoder did. `win` holds the entire input (≤ GUARD).
                return self.finish_small();
            }
            if self.pos < self.appended {
                self.encode_range(self.appended);
            }
            if self.framing.eos() {
                self.core.emit_eos_marker();
            }
            self.core.rc.flush();
            self.finished = true;
        }
        self.take_output()
    }

    /// Guard path for small inputs: encode the whole buffered `win` twice
    /// (greedy + optimal) from a fresh core and keep the smaller body, then
    /// emit header + body. Memory is bounded (input ≤ GUARD_LIMIT).
    fn finish_small(&mut self) -> Vec<u8> {
        let input = &self.win;
        let dict_size = self.dict_size;
        let params = self.params;
        let eos = self.framing.eos();

        let opt_body = {
            let mut core = LzmaEncCore::new();
            let mut bt = params.bin_tree(dict_size, input.len().max(1));
            encode_optimal(
                &mut core,
                &mut bt,
                input,
                0,
                0,
                input.len() as u64,
                params.engine(),
                usize::MAX,
            );
            if eos {
                core.emit_eos_marker();
            }
            core.rc.flush();
            core.rc.out
        };
        let greedy_body = {
            let mut core = LzmaEncCore::new();
            let mut hc = HashChain::new(dict_size, input.len().max(1));
            encode_greedy(
                &mut core,
                &mut hc,
                input,
                0,
                0,
                input.len() as u64,
                dict_size,
                params.engine(),
                usize::MAX,
            );
            if eos {
                core.emit_eos_marker();
            }
            core.rc.flush();
            core.rc.out
        };
        let body = if greedy_body.len() < opt_body.len() {
            greedy_body
        } else {
            opt_body
        };

        self.finished = true;
        let mut out = self.framing.header(self.dict_size);
        out.extend_from_slice(&body);
        self.header_done = true;
        out
    }

    /// Encode absolute positions `[self.pos, end)` into the continuous range
    /// coder, advancing `self.pos`; the greedy levels first make their match
    /// finder and encode the ranges put off (see `deferred`).
    fn encode_range(&mut self, end: u64) {
        if self.params.opt_window == 0 && self.hc.is_none() {
            // Before `DEFER_LIMIT` bytes, this is `flush` or `finish`: the
            // stream (so far) is all there is, and the head table is sized
            // to it, which leaves the matches unchanged.
            self.hc = Some(if self.appended < DEFER_LIMIT as u64 {
                HashChain::new_sized(self.dict_size, self.hc_cap_hint, self.appended as usize)
            } else {
                HashChain::new(self.dict_size, self.hc_cap_hint)
            });
            for e in core::mem::take(&mut self.deferred) {
                self.encode_range_now(e);
                self.trim_window();
            }
        }
        self.encode_range_now(end);
    }

    /// [`Self::encode_range`] once the match finder is there.
    fn encode_range_now(&mut self, end: u64) {
        let base = self.win_base;
        let start = self.pos;
        if self.params.opt_window == 0 {
            let Some(hc) = self.hc.as_mut() else {
                return;
            };
            encode_greedy(
                &mut self.core,
                hc,
                &self.win,
                base,
                start,
                end,
                self.dict_size,
                self.params.engine(),
                usize::MAX,
            );
        } else {
            encode_optimal(
                &mut self.core,
                &mut self.bt,
                &self.win,
                base,
                start,
                end,
                self.params.engine(),
                usize::MAX,
            );
        }
        self.pos = end;
    }

    /// Drop window history older than `dict_size + WINDOW_SLOP` before `pos`.
    /// Only shifts once the droppable prefix exceeds a whole `dict_size +
    /// WINDOW_SLOP`, amortising the `drain` memmove to `O(1)` per input byte.
    fn trim_window(&mut self) {
        let history = self.dict_size as usize + WINDOW_SLOP;
        let keep_from = self.pos.saturating_sub(history as u64);
        // Always a window offset (`keep_from <= pos`), so it fits `usize`.
        let droppable = keep_from.saturating_sub(self.win_base) as usize;
        if droppable >= history {
            self.win.drain(..droppable);
            self.win_base = keep_from;
        }
    }

    /// Pull any newly-produced output: the 13-byte header on first call, then
    /// the range coder's freshly-flushed bytes. The range coder's buffer is
    /// emptied, so it never accumulates the whole compressed stream.
    fn take_output(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        if !self.header_done {
            out = self.framing.header(self.dict_size);
            self.header_done = true;
        }
        out.append(&mut self.core.rc.out);
        out
    }
}

// ─── public streaming Encoder ────────────────────────────────────────────

/// Streaming LZMA encoder with **bounded memory**: `.lzma` (alone) by
/// default, ZIP method-14 entry data with [`Encoder::zip`].
///
/// Drives an `LzmaStreamEncoder` whose match finder, sliding window, and LZ
/// history are all `O(dict_size)` — so peak memory is independent of the input
/// length. `encode` feeds input incrementally and emits range-coded output as
/// it is produced (the header up front, then body bytes); `finish` emits the
/// EOS marker + flush. Output the codec produces faster than the caller drains
/// it is held in a small `pending` buffer (bounded by one push's worth).
///
/// # Flush
///
/// `.lzma` has no in-band sync point, so [`flush`](crate::Encoder::flush)
/// **cannot** fully meet the trait's guarantee. It encodes every byte given
/// so far (skipping the usual lookahead margin and small-input buffering) and
/// emits every byte the range coder has settled, but the coder's last few
/// bytes stay undetermined until [`finish`](crate::Encoder::finish) writes the
/// EOS marker, which ends the stream. A decoder fed the flushed bytes outputs
/// everything except the data those final bytes encode: a few bytes on
/// incompressible input, but potentially several KiB on highly repetitive input,
/// where a handful of range-coder bytes can stand for long matches (and more
/// for decoders that keep extra input lookahead). [`Flush::Full`] behaves like
/// [`Flush::Sync`]: the format has no dictionary reset. For a stream that
/// supports real sync points, use `xz` or raw `lzma2`.
pub struct Encoder {
    stream: Option<LzmaStreamEncoder>,
    /// Produced output bytes not yet handed to the caller.
    pending: Vec<u8>,
    pending_idx: usize,
    /// Set once `stream.finish()` has run.
    stream_finished: bool,
    /// Match-finder tuning derived from [`EncoderConfig::level`]. Persisted
    /// across `reset` since configuration is meant to survive resets.
    params: LevelParams,
    /// `.lzma` or ZIP framing; also kept across `reset`.
    framing: Framing,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    /// Build an encoder at the default compression level (6).
    pub fn new() -> Self {
        Self::with_config(EncoderConfig::default())
    }

    /// Build an encoder with explicit configuration. `config.level` is
    /// clamped to `0..=9` internally — out-of-range values are snapped to
    /// the nearest valid level rather than rejected.
    pub fn with_config(config: EncoderConfig) -> Self {
        Self {
            stream: None,
            pending: Vec::new(),
            pending_idx: 0,
            stream_finished: false,
            params: LevelParams::from_level(config.level),
            framing: Framing::Alone,
        }
    }

    /// Build an encoder for the data of a ZIP entry stored with method 14
    /// (LZMA): a 4-byte header (SDK version, properties size), the 5 LZMA
    /// properties bytes, then the range-coded stream. ZIP headers are not
    /// written here.
    ///
    /// With `eos_marker` the stream ends with an end-of-stream marker and
    /// the ZIP writer must set general-purpose flag bit 1. Without it the
    /// stream is 5 bytes shorter and readers stop at the uncompressed size
    /// from the ZIP header. `config` works as in [`Encoder::with_config`].
    pub fn zip(config: EncoderConfig, eos_marker: bool) -> Self {
        let mut e = Self::with_config(config);
        e.framing = Framing::Zip { eos: eos_marker };
        e
    }

    /// Whether the stream ends with an end-of-stream marker: always for
    /// `.lzma`, and as chosen in [`Encoder::zip`]. For a ZIP entry this is
    /// general-purpose flag bit 1 (`0x0002`).
    pub fn eos_marker(&self) -> bool {
        self.framing.eos()
    }

    fn stream(&mut self) -> &mut LzmaStreamEncoder {
        let params = self.params;
        let framing = self.framing;
        self.stream
            .get_or_insert_with(|| LzmaStreamEncoder::new(params, framing))
    }

    /// Push staged output bytes from `pending[pending_idx..]` into `output`.
    /// Returns true once the buffer is fully drained.
    fn drain_pending(&mut self, output: &mut [u8], written: &mut usize) -> bool {
        while self.pending_idx < self.pending.len() && *written < output.len() {
            output[*written] = self.pending[self.pending_idx];
            *written += 1;
            self.pending_idx += 1;
        }
        if self.pending_idx >= self.pending.len() {
            self.pending.clear();
            self.pending_idx = 0;
            true
        } else {
            false
        }
    }
}

/// Bytes of input pulled into the stream encoder per `raw_encode` step, so
/// `pending` (produced output) stays bounded between drains.
const ENC_PUSH_MAX: usize = 1 << 16;

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.stream_finished {
            return Err(Error::Corrupt);
        }
        let mut consumed = 0usize;
        let mut written = 0usize;
        loop {
            // Drain any output we already produced first.
            if self.pending_idx < self.pending.len() {
                if !self.drain_pending(output, &mut written) {
                    return Ok(RawProgress {
                        consumed,
                        written,
                        done: false,
                    });
                }
                continue;
            }
            if consumed < input.len() {
                let take = (input.len() - consumed).min(ENC_PUSH_MAX);
                let slice = &input[consumed..consumed + take];
                let produced = self.stream().push(slice);
                consumed += take;
                if !produced.is_empty() {
                    self.pending = produced;
                    self.pending_idx = 0;
                }
            } else {
                return Ok(RawProgress {
                    consumed,
                    written,
                    done: false,
                });
            }
        }
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut written = 0usize;
        loop {
            if self.pending_idx < self.pending.len() {
                if !self.drain_pending(output, &mut written) {
                    return Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: false,
                    });
                }
                continue;
            }
            if !self.stream_finished {
                // Finish the stream (emit EOS + flush) and stage its remaining
                // output. An encoder that never saw input still emits a valid
                // empty stream (header + EOS).
                let produced = self.stream().finish();
                self.stream_finished = true;
                if !produced.is_empty() {
                    self.pending = produced;
                    self.pending_idx = 0;
                }
            } else {
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: true,
                });
            }
        }
    }

    fn raw_flush(&mut self, output: &mut [u8], _mode: Flush) -> Result<RawProgress, Error> {
        let mut written = 0usize;
        loop {
            if self.pending_idx < self.pending.len() {
                if !self.drain_pending(output, &mut written) {
                    return Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: false,
                    });
                }
                continue;
            }
            // Encode what is buffered and stage the settled output. Once that
            // has been drained, a second pass produces nothing and ends the
            // loop. After `finish` the stream is already complete.
            let produced = match self.stream.as_mut() {
                Some(stream) if !self.stream_finished => stream.flush(),
                _ => Vec::new(),
            };
            if produced.is_empty() {
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: true,
                });
            }
            self.pending = produced;
            self.pending_idx = 0;
        }
    }

    fn raw_reset(&mut self) {
        self.stream = None;
        self.pending.clear();
        self.pending_idx = 0;
        self.stream_finished = false;
        // Note: params is preserved per the trait contract.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// The streaming encoder must hand its range-coder output over instead
    /// of retaining it: `rc.out` used to keep every compressed byte ever
    /// produced, so memory grew with the stream (≈ input size on
    /// incompressible data) despite the bounded-window design.
    #[test]
    fn stream_encoder_does_not_retain_output() {
        let mut enc = LzmaStreamEncoder::new(LevelParams::from_level(0), Framing::Alone);
        let mut s = 0x1234_5678u64;
        let mut chunk = vec![0u8; 1 << 16];
        let mut produced = 0usize;
        for _ in 0..64 {
            for b in chunk.iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *b = s as u8;
            }
            produced += enc.push(&chunk).len();
            assert!(
                enc.core.rc.out.len() <= 64,
                "rc.out retained {}",
                enc.core.rc.out.len()
            );
        }
        produced += enc.finish().len();
        assert!(produced > 64 << 16, "random data should not compress");
    }

    /// Text with long-range repeats, broken up by runs of noise.
    fn mixed_data(n: usize) -> Vec<u8> {
        let mut s = 0x9E37_79B9u32;
        let mut d = Vec::with_capacity(n);
        while d.len() < n {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if (s >> 28) < 3 {
                for _ in 0..200 {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    d.push((s >> 24) as u8);
                }
            } else {
                let line = alloc::format!("record {:05} value={} ok\n", (s >> 12) % 3000, s >> 27);
                d.extend_from_slice(line.as_bytes());
            }
        }
        d.truncate(n);
        d
    }

    /// Encode `data` with the absolute input counters starting at `start`,
    /// as if that many bytes had already gone through (the window starts
    /// empty there, so nothing earlier is referenced), and decode it back.
    fn round_trip_from(start: u64, level: u8, data: &[u8]) {
        use crate::traits::{Decoder as _, Status};

        let mut enc = LzmaStreamEncoder::new(LevelParams::from_level(level), Framing::Alone);
        enc.win_base = start;
        enc.pos = start;
        enc.appended = start;
        let mut stream = Vec::new();
        for piece in data.chunks(50_000) {
            stream.extend(enc.push(piece));
        }
        stream.extend(enc.finish());
        assert_eq!(enc.appended, start + data.len() as u64);
        assert_eq!(enc.pos, start + data.len() as u64);

        let mut dec = super::super::Decoder::new();
        let mut out = vec![0u8; data.len() + 16];
        let (p1, _) = dec.decode(&stream, &mut out).unwrap();
        assert_eq!(p1.consumed, stream.len());
        let (p2, status) = dec.finish(&mut out[p1.written..]).unwrap();
        assert_eq!(status, Status::StreamEnd);
        assert_eq!(p1.written + p2.written, data.len(), "decoded length");
        assert!(out[..data.len()] == *data, "decoded bytes differ");
    }

    /// The absolute stream offsets must not wrap at 4 GiB on 32-bit targets:
    /// they were `usize`, so past 2^32 bytes of input the `.lzma` encoder
    /// lost track of what it had buffered and silently dropped data.
    #[test]
    fn stream_encoder_crosses_4gib() {
        let data = mixed_data(300_000);
        let start = (1u64 << 32) - 100_000;
        // Level 0: greedy parse, 64 KiB dictionary, so the window is trimmed
        // several times on both sides of the boundary.
        round_trip_from(start, 0, &data);
        // Level 3: optimal parse.
        round_trip_from(start, 3, &data);
        // And well clear of the boundary on both sides.
        round_trip_from(0, 0, &data);
        round_trip_from(5 << 32, 0, &data);
    }
}
