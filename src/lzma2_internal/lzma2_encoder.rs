//! LZMA2 chunking on top of the shared LZMA engine (`crate::lzma::engine`).
//!
//! [`Lzma2StreamEncoder`] keeps one continuous dictionary, match finder and
//! adaptive model across chunks and cuts the stream into LZMA2 chunks: each
//! compressed chunk is an independently range-coded body (no `.lzma` header,
//! no end-of-stream marker — LZMA2 frames the uncompressed length in each
//! chunk header), falling back to an uncompressed chunk when the data does
//! not compress. The caller frames the chunks.

use alloc::vec::Vec;

pub(crate) use crate::lzma::engine::EncoderParams;
use crate::lzma::engine::{
    BinTree, HashChain, LzmaEncCore, MAX_MATCH_LEN, encode_greedy, encode_optimal,
};

/// Packed LZMA properties byte: lc=3, lp=0, pb=2 → 0x5d.
pub(crate) const LZMA2_PROPS_BYTE: u8 = crate::lzma::engine::PROPS_BYTE;

// ─── encoder dictionary size ─────────────────────────────────────────────

/// Smallest dictionary the LZMA2 encoders use (and the smallest the LZMA2
/// dictionary-size property can express): 4 KiB.
pub(crate) const MIN_ENCODER_DICT_SIZE: u32 = 4096;

/// Largest dictionary the LZMA2 encoders (`lzma2::Encoder`,
/// `xz::Encoder`) use; a larger request is treated as this.
///
/// 1.5 GiB on 64-bit targets — the limit of xz-utils' and 7-Zip's
/// encoders, so every stream they can decode with a window this size is
/// one we may produce. On targets with a smaller address space it is
/// 128 MiB: the binary-tree match finder keeps two 4-byte links per
/// position of a power-of-two ring covering the dictionary (`8 ×` the
/// dictionary rounded up to a power of two), which past that would not
/// be a valid allocation there at all.
pub const MAX_ENCODER_DICT_SIZE: u32 = if usize::BITS >= 64 {
    3 << 29
} else {
    128 << 20
};

/// `bytes` brought into `MIN_ENCODER_DICT_SIZE..=MAX_ENCODER_DICT_SIZE`:
/// the dictionary size the encoders actually use.
pub(crate) const fn encoder_dict_size(bytes: u32) -> u32 {
    if bytes < MIN_ENCODER_DICT_SIZE {
        MIN_ENCODER_DICT_SIZE
    } else if bytes > MAX_ENCODER_DICT_SIZE {
        MAX_ENCODER_DICT_SIZE
    } else {
        bytes
    }
}

/// The LZMA2 dictionary-size property byte (the xz LZMA2 filter property,
/// and the 7z LZMA2 coder property) declaring a dictionary of at least
/// `dict_size` bytes: the smallest `p` in `0..=39` whose size
/// `(2 | (p & 1)) << (p / 2 + 11)` — i.e. 2^n or 3 × 2^n, from 4 KiB to
/// 3 GiB — is `≥ dict_size`, or `40` (4 GiB − 1) above 3 GiB.
pub(crate) const fn dict_prop_byte(dict_size: u32) -> u8 {
    let mut p = 0u8;
    while p < 40 {
        let size = (2u64 | (p as u64 & 1)) << (p / 2 + 11);
        if size >= dict_size as u64 {
            return p;
        }
        p += 1;
    }
    40
}

// ─── public chunk encoder ────────────────────────────────────────────────

/// Encode `input` as a single LZMA2 compressed chunk payload (the
/// range-coded body that follows the chunk header).
///
/// The returned byte vector contains the LZMA range-coded packet stream
/// plus the 5-byte range coder flush. There is no `.lzma` header and no
/// LZMA EOS marker — both would be wrong inside an LZMA2 chunk.
///
/// `dict_size` is the LZMA dictionary size to advertise. Match distances
/// are bounded by this value. For LZMA2 the dict size is shared across
/// all chunks of a block; pass a single value consistently.
///
/// `params` is the level-derived match-finder + parser tuning; see
/// [`EncoderParams::from_level`].
///
/// Single-chunk helper retained for the LZMA2 unit tests (which exercise the
/// chunk codec directly); the production encoders use [`Lzma2StreamEncoder`],
/// which keeps one continuous, bounded-memory match-finder across chunks.
#[cfg_attr(not(all(test, feature = "lzma2")), allow(dead_code))]
pub(crate) fn encode_lzma_chunk(input: &[u8], dict_size: u32, params: EncoderParams) -> Vec<u8> {
    if params.opt_window == 0 {
        return encode_chunk_body(input, dict_size, params, false);
    }
    // Run both parses and keep the smaller body. The optimal parse is almost
    // always smaller, but on tiny, highly-repetitive inputs its cold-start
    // price model can momentarily lose to greedy; this guard guarantees a
    // level never regresses below the greedy baseline.
    let opt = encode_chunk_body(input, dict_size, params, true);
    let greedy = encode_chunk_body(input, dict_size, params, false);
    if greedy.len() < opt.len() {
        greedy
    } else {
        opt
    }
}

/// Extra window history retained behind the current parse position, on top of
/// `dict_size`, so an insertion at `pos` never overwrites a still-reachable
/// older ring slot and a match at the very back of the dictionary can still be
/// fully read from the window. `MAX_MATCH_LEN` covers the longest readable
/// match; a small constant covers the `prev_byte`/`match_byte` look-back.
const WINDOW_SLOP: usize = MAX_MATCH_LEN as usize + 16;

/// One framed LZMA2 chunk produced by [`Lzma2StreamEncoder`].
///
/// The caller (xz Block payload or raw LZMA2 stream framing) turns this into
/// the on-wire chunk header + body. `uncomp_len` is the number of input bytes
/// the chunk covers; for a compressed chunk `body` is the range-coded payload,
/// for an uncompressed chunk `body` is empty and the caller copies the
/// `uncomp_len` raw input bytes verbatim.
pub(crate) struct Lzma2Chunk {
    /// Number of uncompressed input bytes this chunk represents.
    pub uncomp_len: usize,
    /// `true` when this chunk must reset the dictionary (`0xE0` compressed /
    /// `0x01` uncompressed): the first chunk of the stream, and the first
    /// chunk after [`Lzma2StreamEncoder::reset_dict`]. `false` for every other
    /// chunk, which continues the dictionary.
    pub reset_dict: bool,
    /// For a compressed chunk (`body.is_some()`): `true` when the LZMA state +
    /// probability model are reset for this chunk (control `0xE0` on the first
    /// chunk, `0xC0` otherwise — both carry a props byte); `false` when the
    /// model is *continued* from the previous chunk (control `0x80`, no props
    /// byte), which is the common case on compressible data and what lets the
    /// adaptive model warm across chunk boundaries. Ignored for uncompressed
    /// chunks (their control is `0x01`/`0x02`, chosen from `reset_dict`).
    pub reset_state: bool,
    /// `Some(range-coded body)` for a compressed chunk; `None` for an
    /// uncompressed-fallback chunk (the caller copies the raw input slice).
    pub body: Option<Vec<u8>>,
}

/// Largest uncompressed payload a single compressed chunk may carry. The
/// compressed-chunk uncompressed-size field is 21 bits (+1 ⇒ 2 MiB); we cap at
/// 1 MiB to bound the streaming buffer while still packing a large span into
/// one chunk when the data compresses well. Packing more uncompressed bytes per
/// chunk amortises the per-chunk framing header + 5-byte range-coder flush
/// (~10 bytes/chunk), which is what closes most of the compressible-ratio gap
/// vs native `xz`; on incompressible data the compressed body hits
/// [`CHUNK_COMP_CAP`] long before this and the chunk is cut short. The
/// dictionary still spans the whole input regardless of this slice size.
const CHUNK_UNCOMP_MAX: usize = 1 << 20;

/// Cut a chunk (at a committed packet/window boundary) once its compressed
/// body reaches this many bytes, so the body always fits the 16-bit (+1)
/// `comp_size` field (≤ 65 536). The margin below 65 536 covers the final
/// committed window (≤ `opt_window` ≈ 4 KiB of output) plus the 5-byte flush.
const CHUNK_COMP_CAP: usize = 58_000;

/// Streaming continuous-dictionary LZMA2 chunk encoder with **bounded memory**.
///
/// Keeps a single LZ match-finder and a continuous `output_pos` across all
/// chunks — the first chunk resets the dictionary, every later chunk continues
/// it, so a match in a later chunk references data from any earlier chunk up to
/// `dict_size`. Memory is bounded to `O(dict_size)` regardless of input length:
///
/// - The match finder's tables are sized `O(dict_size)` (see [`HashChain`],
///   [`BinTree`]).
/// - Only a sliding window of roughly `dict_size + WINDOW_SLOP` history plus one
///   pending chunk of lookahead (up to `CHUNK_UNCOMP_MAX`) is retained in `win`;
///   older bytes are dropped once the parse position has moved
///   `> dict_size + WINDOW_SLOP` past them.
///
/// The pending-chunk lookahead is `CHUNK_UNCOMP_MAX` (1 MiB) rather than a
/// single 64 KiB chunk: packing more uncompressed bytes into each compressed
/// chunk amortises the per-chunk framing + range-coder-flush overhead, which is
/// what brings compressible output close to native `xz`. Peak `win` memory is
/// therefore `O(dict_size + 1 MiB)` — still bounded, independent of input
/// length, just with a slightly higher constant floor for tiny dictionaries.
///
/// Feed input with [`push`](Self::push) (which returns any chunks that became
/// fully buffered) and finish with [`finish`](Self::finish). The caller frames
/// each [`Lzma2Chunk`] and is responsible for the `0x00` end marker and any
/// container framing.
pub(crate) struct Lzma2StreamEncoder {
    core: LzmaEncCore,
    /// Match finder of the greedy levels (`opt_window == 0`), made at the
    /// first chunk (see [`Self::greedy_finder`]); `None` before.
    hc: Option<HashChain>,
    /// The `cap_hint` the greedy match finder is made with.
    hc_cap_hint: usize,
    /// Match finder of the optimal-parse levels.
    bt: BinTree,
    dict_size: u32,
    params: EncoderParams,
    /// Retained window bytes; `win[0]` is absolute offset `win_base`.
    win: Vec<u8>,
    /// Absolute offset of `win[0]`.
    win_base: u64,
    /// Absolute offset of the next byte to encode (== bytes already framed).
    pos: u64,
    /// Absolute count of bytes appended via `push` (encodable extent).
    appended: u64,
    /// `true` when the next chunk must reset the dictionary: before the first
    /// chunk, and after [`reset_dict`](Self::reset_dict).
    first: bool,
    /// `true` when the next compressed chunk must reset the LZMA state +
    /// probability model rather than continue it. Set on the first chunk and
    /// after any uncompressed-fallback chunk: an uncompressed chunk is not run
    /// through the model on decode, and the discarded compressed attempt has
    /// already mutated our model, so the two would desync unless the next
    /// compressed chunk resets both sides back to a known state.
    need_state_reset: bool,
}

impl Lzma2StreamEncoder {
    pub fn new(dict_size: u32, params: EncoderParams) -> Self {
        // The ring need never exceed what a 32-bit input could address; the
        // dict cap already keeps this `O(dict_size)`.
        let cap_hint = (dict_size as usize)
            .saturating_add(MAX_MATCH_LEN as usize)
            .saturating_add(WINDOW_SLOP + CHUNK_UNCOMP_MAX);
        let greedy = params.opt_window == 0;
        Self {
            core: LzmaEncCore::new(),
            hc: None,
            hc_cap_hint: cap_hint,
            bt: if greedy {
                BinTree::new(0, 1, 1, 0)
            } else {
                BinTree::new(dict_size, cap_hint, params.bt_depth(), params.bt_nice())
                    .thin_skips(params.bt_skip_keep())
            },
            dict_size,
            params,
            win: Vec::new(),
            win_base: 0,
            pos: 0,
            appended: 0,
            first: true,
            need_state_reset: true,
        }
    }

    /// Append `data` and emit every chunk that is now fully buffered. A chunk is
    /// encoded once a whole `CHUNK_UNCOMP_MAX` slice (or the rest of the stream,
    /// at `finish`) is available, so the parser always sees its full forward
    /// lookahead within the chunk. The chunk may end earlier than the requested
    /// span when its compressed body reaches `CHUNK_COMP_CAP`.
    pub fn push(&mut self, data: &[u8]) -> Vec<Lzma2Chunk> {
        self.win.extend_from_slice(data);
        self.appended += data.len() as u64;
        let mut out = Vec::new();
        // Encode while a full chunk's worth of bytes is buffered ahead of `pos`.
        while self.appended - self.pos >= CHUNK_UNCOMP_MAX as u64 {
            out.push(self.encode_one_chunk(self.pos + CHUNK_UNCOMP_MAX as u64));
            self.trim_window();
        }
        out
    }

    /// Flush any remaining buffered bytes as a final chunk (or chunks).
    pub fn finish(&mut self) -> Vec<Lzma2Chunk> {
        self.flush()
    }

    /// Encode every buffered byte now, as complete chunks, without ending the
    /// stream: once the caller frames them, a decoder holding all chunks so far
    /// can decode everything pushed. Encoding continues afterwards with the
    /// same dictionary and model (later chunks are `0x80`/`0xC0`
    /// continuations); the only cost is a shorter chunk with its own framing
    /// and range-coder flush.
    pub fn flush(&mut self) -> Vec<Lzma2Chunk> {
        let mut out = Vec::new();
        while self.pos < self.appended {
            let end = (self.pos + CHUNK_UNCOMP_MAX as u64).min(self.appended);
            out.push(self.encode_one_chunk(end));
            self.trim_window();
        }
        out
    }

    /// Start a fresh dictionary at the current position. Call right after
    /// [`flush`](Self::flush), with nothing buffered.
    ///
    /// The next chunk resets the dictionary, state and properties (`0xE0`, or
    /// `0x01` for an uncompressed chunk), so the decoder empties its window
    /// and restarts its position at zero. The encoder mirrors that: the window
    /// is emptied so its base is the reset point, which no match or rep
    /// distance may cross (every distance is bounds-checked against `base`),
    /// and `output_pos` restarts at zero to keep `pos_state` in step. Stale
    /// match-finder entries stay but always lie before `base`, so the search
    /// stops at them; this avoids clearing the `O(dict_size)` tables.
    pub fn reset_dict(&mut self) {
        debug_assert_eq!(self.pos, self.appended, "reset_dict with input pending");
        self.win.clear();
        self.win_base = self.pos;
        self.first = true;
        self.need_state_reset = true;
        self.core.output_pos = 0;
    }

    /// Encode a chunk starting at `self.pos`, covering at most up to
    /// `target_end`, and advance `self.pos` to wherever the parse actually
    /// stopped (it cuts short if the compressed body reaches `CHUNK_COMP_CAP`).
    fn encode_one_chunk(&mut self, target_end: u64) -> Lzma2Chunk {
        // Reset the model on the first chunk and after any uncompressed chunk;
        // otherwise continue it (control `0x80`) so the adaptive model warms
        // across chunk boundaries.
        let reset_state = self.first || self.need_state_reset;
        let (body, actual_end) = self.encode_chunk_body(target_end, reset_state);
        // A chunk spans at most `CHUNK_UNCOMP_MAX` bytes.
        let uncomp_len = (actual_end - self.pos) as usize;
        let use_compressed = !body.is_empty() && body.len() <= 65_536 && body.len() < uncomp_len;
        // Invariants the framing relies on: a compressed body fits the 16-bit
        // comp field, and an uncompressed fallback fits the 16-bit uncomp field
        // (a fallback implies body ≥ uncomp_len and body ≤ ~CHUNK_COMP_CAP).
        debug_assert!(body.len() <= 65_536);
        debug_assert!(use_compressed || uncomp_len <= 65_536);
        let chunk = Lzma2Chunk {
            uncomp_len,
            reset_dict: self.first,
            reset_state,
            body: if use_compressed { Some(body) } else { None },
        };
        self.pos = actual_end;
        self.first = false;
        // A compressed chunk leaves the model in a state the decoder will
        // reproduce, so the next chunk may continue it. An uncompressed
        // fallback does not: the decoder never runs the model over it, and this
        // chunk's discarded compressed attempt already mutated our copy — force
        // the next compressed chunk to reset both sides back into sync.
        self.need_state_reset = !use_compressed;
        chunk
    }

    /// Range-code from `self.pos` up to at most `target_end` through the shared
    /// core and match finder, returning `(body, actual_end)` where `actual_end` is
    /// where the parse stopped (`≤ target_end`; earlier if the compressed body
    /// reached `CHUNK_COMP_CAP`).
    ///
    /// When `reset_state` is set, re-initialise the LZMA state + probability
    /// model first (control `0xC0`/`0xE0` semantics); otherwise keep the model
    /// running and reset only the per-chunk range coder (control `0x80`). Either
    /// way `output_pos` and the LZ history are preserved.
    fn encode_chunk_body(&mut self, target_end: u64, reset_state: bool) -> (Vec<u8>, u64) {
        if reset_state {
            self.core.reset_state_keep_pos();
        } else {
            self.core.reset_range_coder();
        }
        let base = self.win_base;
        let start = self.pos;
        let actual_end = if self.params.opt_window == 0 {
            let hc = self.hc.get_or_insert_with(|| {
                Self::greedy_finder(self.dict_size, self.hc_cap_hint, self.appended)
            });
            encode_greedy(
                &mut self.core,
                hc,
                &self.win,
                base,
                start,
                target_end,
                self.dict_size,
                self.params,
                CHUNK_COMP_CAP,
            )
        } else {
            encode_optimal(
                &mut self.core,
                &mut self.bt,
                &self.win,
                base,
                start,
                target_end,
                self.params,
                CHUNK_COMP_CAP,
            )
        };
        self.core.rc.flush();
        (self.core.rc.out.clone(), actual_end)
    }

    /// The greedy levels' match finder, made for the first chunk, when the
    /// stream has `appended` bytes so far. A stream shorter than a chunk (a
    /// first chunk is only encoded early by `flush` or `finish`) has its
    /// head table sized to it, which leaves the matches unchanged; see
    /// [`HashChain`].
    fn greedy_finder(dict_size: u32, cap_hint: usize, appended: u64) -> HashChain {
        if appended < CHUNK_UNCOMP_MAX as u64 {
            HashChain::new_sized(dict_size, cap_hint, appended as usize)
        } else {
            HashChain::new(dict_size, cap_hint)
        }
    }

    /// Drop window history older than `dict_size + WINDOW_SLOP` before `pos`, so
    /// peak `win` memory stays `O(dict_size)`. Never drops bytes a future match
    /// could read (distance ≤ `dict_size`) or the parse look-back needs.
    ///
    /// The front-shift is only performed once the droppable prefix grows past a
    /// whole `dict_size + WINDOW_SLOP` of waste, so the `drain` memmove cost is
    /// amortised `O(1)` per input byte (rather than memmoving `~dict_size` bytes
    /// every chunk, which would be quadratic over a large stream).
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
}

/// Encode one chunk body (range-coded packets + 5-byte flush, no EOS marker)
/// using the greedy or optimal parse. Only reachable from the test-only
/// [`encode_lzma_chunk`].
#[cfg_attr(not(all(test, feature = "lzma2")), allow(dead_code))]
fn encode_chunk_body(
    input: &[u8],
    dict_size: u32,
    params: EncoderParams,
    optimal: bool,
) -> Vec<u8> {
    let mut core = LzmaEncCore::new();
    let mut hc = HashChain::new(dict_size, input.len().max(1));
    let mut bt = BinTree::new(
        dict_size,
        input.len().max(1),
        params.bt_depth(),
        params.bt_nice(),
    )
    .thin_skips(params.bt_skip_keep());

    // One-shot: no compressed-size cap (encode the whole input in a single
    // range-coded blob); the test caller frames the length externally.
    if optimal {
        encode_optimal(
            &mut core,
            &mut bt,
            input,
            0,
            0,
            input.len() as u64,
            params,
            usize::MAX,
        );
    } else {
        encode_greedy(
            &mut core,
            &mut hc,
            input,
            0,
            0,
            input.len() as u64,
            dict_size,
            params,
            usize::MAX,
        );
    }

    // Flush the range coder. NO EOS marker — LZMA2 frames the uncompressed
    // length externally and decoders read exactly that many bytes.
    core.rc.flush();
    core.rc.out
}

#[cfg(test)]
mod tests {
    use super::*;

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
    /// empty there, so nothing earlier is referenced), then decode the
    /// chunks back. `flush_every` forces short chunks.
    fn round_trip_from(start: u64, level: u8, data: &[u8], flush_every: Option<usize>) {
        use crate::lzma2_internal::lzma2_decoder::{Lzma2Props, LzmaCore};

        const DICT: u32 = 1 << 16;
        let mut enc = Lzma2StreamEncoder::new(DICT, EncoderParams::from_level(level));
        enc.win_base = start;
        enc.pos = start;
        enc.appended = start;
        let mut chunks = Vec::new();
        for piece in data.chunks(flush_every.unwrap_or(50_000)) {
            chunks.extend(enc.push(piece));
            if flush_every.is_some() {
                chunks.extend(enc.flush());
            }
        }
        chunks.extend(enc.finish());
        assert_eq!(enc.appended, start + data.len() as u64);
        assert_eq!(enc.pos, start + data.len() as u64);

        let props = Lzma2Props::parse(LZMA2_PROPS_BYTE).unwrap();
        let mut core = LzmaCore::new(props, DICT as usize);
        let mut off = 0usize;
        let mut compressed_chunks = 0;
        for c in &chunks {
            assert!(off + c.uncomp_len <= data.len(), "chunks cover too much");
            let plain = &data[off..off + c.uncomp_len];
            if c.reset_dict {
                core.reset_full(props);
            }
            match &c.body {
                Some(body) => {
                    if c.reset_state {
                        core.reset_state();
                    }
                    core.init_range(body).unwrap();
                    core.decode_chunk(body, c.uncomp_len).unwrap();
                    let mut out = Vec::new();
                    while core.ahead() > 0 {
                        let piece = core.peek_ahead(usize::MAX);
                        out.extend_from_slice(piece);
                        let n = piece.len();
                        core.take_ahead(n);
                    }
                    assert!(out == plain, "chunk at {off} decodes differently");
                    compressed_chunks += 1;
                }
                None => core.append_literals(plain),
            }
            off += c.uncomp_len;
        }
        assert_eq!(off, data.len(), "chunks do not cover the input");
        assert!(compressed_chunks > 0);
    }

    /// The property byte is the smallest whose dictionary covers the size,
    /// and decodes (per the decoder's own table) to at least that size.
    #[test]
    fn dict_prop_byte_is_smallest_covering_code() {
        use crate::lzma2_internal::lzma2_decoder::lzma2_dict_size;

        for (size, prop) in [
            (0, 0),
            (1, 0),
            (4096, 0),
            (4097, 1),
            (6144, 1),
            (6145, 2),
            (1 << 20, 16),
            ((1 << 20) + 1, 17),
            (4 << 20, 20),
            (16 << 20, 24),
            (64 << 20, 28),
            (3 << 29, 37),
            (3 << 30, 39),
            ((3 << 30) + 1, 40),
            (u32::MAX, 40),
        ] {
            assert_eq!(dict_prop_byte(size), prop, "size {size}");
        }
        let mut s = 1u32;
        while s < u32::MAX / 3 {
            for size in [s - 1, s, s + 1, s * 3 / 2, s * 3] {
                let p = dict_prop_byte(size);
                let declared = lzma2_dict_size(p).unwrap() as u64;
                assert!(declared >= size as u64, "size {size}");
                if p > 0 {
                    let below = lzma2_dict_size(p - 1).unwrap() as u64;
                    assert!(below < size as u64, "size {size} not smallest");
                }
            }
            s <<= 1;
        }
    }

    #[test]
    fn encoder_dict_size_is_clamped() {
        assert_eq!(encoder_dict_size(0), 4096);
        assert_eq!(encoder_dict_size(4095), 4096);
        assert_eq!(encoder_dict_size(5000), 5000);
        assert_eq!(encoder_dict_size(u32::MAX), MAX_ENCODER_DICT_SIZE);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(dict_prop_byte(MAX_ENCODER_DICT_SIZE), 37);
    }

    /// The absolute stream offsets must not wrap at 4 GiB on 32-bit targets:
    /// they were `usize`, so past 2^32 bytes of input `appended - pos`
    /// underflowed and the xz / lzma2 encoders buffered without bound.
    #[test]
    fn stream_encoder_crosses_4gib() {
        // Greedy parse, whole 1 MiB chunks straddling the boundary, window
        // trimmed on both sides of it.
        let data = mixed_data(2_200_000);
        round_trip_from((1u64 << 32) - 1_100_000, 0, &data, None);
        // Optimal parse, short flushed chunks across the boundary.
        let data = mixed_data(200_000);
        round_trip_from((1u64 << 32) - 90_000, 6, &data, Some(30_000));
        round_trip_from(7 << 32, 6, &data, Some(30_000));
    }
}
