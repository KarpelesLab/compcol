//! xz container around LZMA2.
//!
//! Reference: <https://tukaani.org/xz/xz-file-format.txt>.
//!
//! Wire format (decoder view):
//!
//! ```text
//!  Stream Header (12 B)
//!  Block Header (variable, multiple of 4, 8..=1024 B)
//!  LZMA2 payload
//!    (chunk: 01 hi lo <up-to-65536 bytes>)+
//!    00 end marker
//!  Block Padding (0..3 zero bytes, total Block size to 4 B alignment)
//!  Check (of the uncompressed Block data: none, CRC32, CRC64 or SHA-256)
//!  Index (Index Indicator 00 | NumRecords varint | (UnpaddedSize varint,
//!         UncompressedSize varint)+ | 0..3 zero pad | CRC32 of all the above)
//!  Stream Footer (12 B)
//!  Stream Padding (zero bytes, a multiple of 4), then optionally further
//!  Streams, each followed by optional padding
//! ```
//!
//! The encoder writes a single filter (LZMA2, filter ID 0x21). The decoder
//! also accepts the filter chains the spec defines: up to three non-last
//! filters before LZMA2 — Delta (`0x03`) and the BCJ branch converters x86
//! (`0x04`), PowerPC (`0x05`), IA-64 (`0x06`), ARM (`0x07`), ARM-Thumb
//! (`0x08`), SPARC (`0x09`), ARM64 (`0x0A`) and RISC-V (`0x0B`), with
//! their start-offset properties — undone in the private `filters`
//! submodule with this crate's `delta` and `bcj` transforms (the `xz`
//! feature pulls both in). Other filter IDs fail with
//! [`Error::Unsupported`].
//!
//! Decoding handles every LZMA2 chunk type: `0x00` (end marker), `0x01`
//! (uncompressed + dictionary reset), `0x02` (uncompressed, no reset),
//! and `0x80..=0xFF` (LZMA-compressed, with the spec's full matrix of
//! state/properties/dictionary reset flags). The compressed-chunk
//! decoder is in the private `lzma2_decoder` submodule and is adapted
//! from this crate's `lzma` module.
//!
//! The encoder emits LZMA-compressed LZMA2 chunks (control byte
//! `0xE0` — compressed, with dictionary + properties + state reset on
//! every chunk so each chunk is independently decodable). When
//! compression would expand a chunk relative to its uncompressed
//! input — which happens on already-random or already-compressed
//! data — we fall back to an uncompressed chunk (control byte `0x01`).
//! Real LZMA-compressed output is produced by the private
//! `lzma2_encoder` submodule, which is a port of the `.lzma` encoder in
//! `src/lzma/` adapted to emit a raw range-coded body (no header, no
//! EOS marker).
//!
//! ## Flush
//!
//! [`Encoder::flush`](crate::Encoder::flush) encodes every byte given so far
//! into complete LZMA2 chunks and emits them. The xz Block stays open (its
//! end marker, Check, Index and Stream Footer are written only by `finish`),
//! so the bytes emitted up to a flush are a truncated `.xz` file: a streaming
//! decoder fed them outputs all the data given before the flush and then
//! waits for more input (this crate's decoder returns `InputEmpty`;
//! `xz -dc` writes the data and then reports "Unexpected end of input").
//! What the truncated stream cannot provide yet is *verification*: the Block
//! Check (CRC32) and the Index only arrive with `finish`, so flushed data is
//! decoded but not yet integrity-checked.
//!
//! [`Flush::Sync`] keeps the dictionary and the adaptive
//! model; the next chunk continues them. [`Flush::Full`]
//! makes the next chunk a dictionary reset (control `0xE0`, or `0x01` if it
//! is stored uncompressed), so nothing after the flush references data
//! before it. Both stay within the single xz Block.
//!
//! ## Concatenated Streams
//!
//! Like `xz -d`, the decoder accepts several Streams back to back, each
//! optionally followed by Stream Padding (zero bytes, a multiple of four in
//! total, else [`Error::Corrupt`]), and decodes them as one output. Bytes
//! after the last Stream that are neither padding nor another Stream Header
//! end the data: `decode` reports the end and leaves the bytes that arrived
//! in that call unconsumed, so the caller can see where the xz data stops.
//! Because another Stream may still arrive, `decode` reports the end only
//! once it sees such bytes; when the input ends right after a Stream (or its
//! padding), `finish` settles it.
//!
//! ## Contiguous output
//!
//! [`Decoder`] implements [`ContiguousDecoder`]: when everything decoded
//! goes into one buffer, that buffer is the LZMA2 dictionary. For a Block
//! whose filter chain is LZMA2 alone — what `xz` writes unless told
//! otherwise — matches are copied within the caller's buffer, uncompressed
//! chunks are copied into it, and **no window is allocated**, whatever
//! dictionary size the Block Header declares; what remains is the LZMA
//! model (probability tables) and one LZMA2 chunk's compressed bytes (at
//! most 64 KiB).
//!
//! A Block with Delta or BCJ filters before LZMA2 is the exception. What
//! LZMA2 produces there is not what the caller gets, so it cannot serve as
//! history in the caller's buffer: such a Block is decoded as in the
//! streaming mode, through an internal window (grown with the Block's data,
//! up to its dictionary size) and the filter chain, whose output is
//! written to the caller's buffer. A file may mix both kinds of Block; the
//! window is released when a plain LZMA2 Block follows.
//!
//! Everything else is the same code as in the streaming mode and behaves
//! the same: each Block (and each dictionary reset inside one) starts a
//! fresh history that no match may reach before, distances are bounded by
//! the Block's dictionary size, the Block Check is computed over the bytes
//! written to the buffer, and sizes, Index, concatenated Streams and Stream
//! Padding are verified alike — the two modes accept the same input and
//! fail the rest with the same error. (An input with more than one defect
//! may be failed for either of them. In the streaming mode which one is
//! met first depends on how the input is cut; here it also depends on the
//! room in the buffer, since nothing is decoded ahead of it: a Block that
//! both outgrows the Uncompressed Size its header declares and carries
//! damaged LZMA data further on can fail with [`Error::Corrupt`] for the
//! size where the streaming mode reports the damage.)
//!
//! [`DecoderConfig::max_dict_size`] is a memory budget for the window, so
//! it is not applied to the Blocks decoded without one: a plain LZMA2 Block
//! decodes in this mode whatever dictionary it declares, up to the format's
//! 4 GiB − 1, with distances bounded by that declared size. The limit still
//! holds for the filtered Blocks, which do allocate a window.
//!
//! Using both conventions on one input, or passing a `filled` that is not
//! the number of bytes the decoder has written, fails with
//! [`Error::Unsupported`] without disturbing the decoder.
//!
//! ## Memory
//!
//! The streaming decoder's one large allocation is the LZMA2 window, whose
//! size each Block Header declares (up to 4 GiB − 1). [`DecoderConfig`]
//! bounds it: a Block declaring more than
//! [`max_dict_size`](DecoderConfig::max_dict_size) (128 MiB by default;
//! `xz -9` writes 64 MiB) is [`Error::Unsupported`], reported when its
//! header is read — rather than decoded with a smaller window, which would
//! call the first match reaching further back corrupt. The window is grown
//! as output is produced, so a Block costs at most the smaller of its
//! declared dictionary and its decoded length.
//!
//! ## Integrity checks
//!
//! The encoder writes a CRC32 Block Check. The decoder verifies every check
//! type the format defines — CRC32 (`0x01`), CRC64 (`0x04`, the `xz` CLI
//! default) and SHA-256 (`0x0A`) — and fails with
//! [`Error::ChecksumMismatch`] on a mismatch. A reserved check ID still
//! fixes the Check field's size, so, like liblzma by default, such a Stream
//! decodes with its Check skipped unverified.
//!
//! No dependency on the sibling `lzma` module: the small amount of LZMA2
//! framing we need (control byte, big-endian 16-bit size), the CRC-32 used
//! for the Stream Header, Block Header and Index CRCs, and the CRC-64 and
//! SHA-256 Block Checks are all defined inline below.

// The state machines in this file are written as a series of `match` arms
// each containing an `if`/`else` that either makes progress or returns; the
// shape is intentional and the alternative (a flat outer match) costs us
// duplicate "return Ok(Progress { ... })" tails. Allow the lint here.
#![allow(clippy::collapsible_match, clippy::collapsible_if)]

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::error::Error;
use crate::traits::{
    Algorithm, ContiguousDecoder, Flush, Progress, RawDecoder, RawEncoder, RawProgress, Status,
};

// The LZMA2 chunk codec lives in a crate-internal shared module
// (`crate::lzma2_internal`) so it can also back the public raw LZMA2
// decoder exposed under the `lzma2` feature without pulling in this xz
// container. See `lib.rs`.
pub use crate::lzma2_internal::lzma2_decoder::{DEFAULT_MAX_DICT_SIZE, MAX_DICT_SIZE};
use crate::lzma2_internal::lzma2_decoder::{
    IN_REQUIRED, Lzma2Props, LzmaCore, OutputMode, effective_max_dict_size, lzma2_dict_size,
};
pub use crate::lzma2_internal::lzma2_encoder::MAX_ENCODER_DICT_SIZE;
use crate::lzma2_internal::lzma2_encoder::{
    EncoderParams, LZMA2_PROPS_BYTE, Lzma2Chunk, Lzma2StreamEncoder, dict_prop_byte,
    encoder_dict_size,
};

mod crc;
mod filters;
use crc::{Crc32, Crc64, crc32};
use filters::FilterChain;

// ─── constants ─────────────────────────────────────────────────────────────

const STREAM_MAGIC: [u8; 6] = [0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00];
const FOOTER_MAGIC: [u8; 2] = [0x59, 0x5A];

/// Stream Flags second byte: 0x01 = CRC32 check.
const STREAM_FLAGS_CHECK_CRC32: u8 = 0x01;
const STREAM_FLAGS: [u8; 2] = [0x00, STREAM_FLAGS_CHECK_CRC32];

/// Filter ID 0x21 = LZMA2.
const FILTER_ID_LZMA2: u8 = 0x21;

/// Default dictionary-size flag byte. Per the LZMA2 spec
/// (xz-file-format.txt §5.3.1), values `0..=39` map to dictionary sizes via
/// `(2 | (b & 1)) << (b/2 + 11)`, and `40` is the special "max" value
/// (0xFFFFFFFF). `0x14` = 20 → `(2 | 0) << (10 + 11)` = `2 << 21` =
/// 4 MiB, a standard mid-range choice that matches xz-utils' default
/// for small files and bounds the decoder's window allocation
/// predictably. The encoder writes the flag of its dictionary size
/// (`dict_prop_byte`), which is this one by default.
#[cfg(test)]
const LZMA2_DICT_FLAG: u8 = 0x14;

/// Default encoder dictionary size: 4 MiB (flag `0x14`).
const LZMA2_DICT_SIZE: u32 = 4 * 1024 * 1024;

/// Maximum uncompressed payload bytes per LZMA2 chunk we emit. The
/// uncompressed-chunk size field is 16-bit + 1, capping at 65_536. The
/// compressed-chunk uncompressed-size field can carry up to 2_097_152
/// (21-bit + 1), but capping at the same 65_536 keeps the chunk header
/// shape uniform and bounds peak memory: with 96 MiB inputs we still
/// allocate just one chunk's worth of working buffers.
const LZMA2_CHUNK_MAX: usize = 65_536;

/// Bytes handed out of the LZMA2 window at a time in streaming mode: the
/// Block Check reads each piece right after it is copied, from L1.
const DRAIN_PIECE: usize = 16 * 1024;

/// Streaming mode: while the caller has room, the bytes of a chunk are
/// decoded this many at a time and handed out after each step, while they
/// are still in the cache.
const DECODE_STEP: usize = 64 * 1024;

// ─── inline SHA-256 ────────────────────────────────────────────────────────
//
// FIPS 180-4 SHA-256: the Block Check of a Stream whose check ID is 0x0A
// (`xz --check=sha256`). Only the decoder needs it, to verify; a plain
// one-block-at-a-time compression function is plenty.

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
struct Sha256 {
    h: [u32; 8],
    /// Partial 64-byte message block awaiting compression.
    buf: [u8; 64],
    buf_len: usize,
    /// Message length so far, in bytes.
    total: u64,
}

impl Sha256 {
    const fn new() -> Self {
        Self {
            h: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(v);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < 64 {
                return;
            }
            Self::compress(&mut self.h, &self.buf);
            self.buf_len = 0;
        }
        let (blocks, rest) = data.as_chunks::<64>();
        for block in blocks {
            Self::compress(&mut self.h, block);
        }
        self.buf[..rest.len()].copy_from_slice(rest);
        self.buf_len = rest.len();
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total.wrapping_mul(8);
        // 0x80 terminator, zero fill, then the 64-bit big-endian bit length
        // ending a block (spilling into a second block if it does not fit).
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        let zeros = (55usize.wrapping_sub(self.buf_len)) % 64;
        pad[1 + zeros..9 + zeros].copy_from_slice(&bit_len.to_be_bytes());
        self.update(&pad[..9 + zeros]);
        debug_assert_eq!(self.buf_len, 0);
        let mut out = [0u8; 32];
        for (o, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.h) {
            o.copy_from_slice(&v.to_be_bytes());
        }
        out
    }
}

/// Running Block Check, selected by the Stream Flags' check ID.
#[derive(Clone)]
enum BlockCheck {
    /// Check ID 0x00 (no check), or a reserved ID this build does not
    /// implement: the Check field is skipped unverified, as liblzma does.
    Unverified,
    Crc32(Crc32),
    Crc64(Crc64),
    Sha256(Box<Sha256>),
}

impl BlockCheck {
    fn new(check_id: u8) -> Self {
        match check_id {
            0x01 => Self::Crc32(Crc32::new()),
            0x04 => Self::Crc64(Crc64::new()),
            0x0A => Self::Sha256(Box::new(Sha256::new())),
            _ => Self::Unverified,
        }
    }

    fn update(&mut self, data: &[u8]) {
        match self {
            Self::Unverified => {}
            Self::Crc32(c) => c.update(data),
            Self::Crc64(c) => c.update(data),
            Self::Sha256(s) => s.update(data),
        }
    }

    /// Compare against the stored Check field (whose length the caller
    /// sized from the check ID).
    fn matches(&self, stored: &[u8]) -> bool {
        match self {
            Self::Unverified => true,
            Self::Crc32(c) => stored == c.finalize().to_le_bytes(),
            Self::Crc64(c) => stored == c.finalize().to_le_bytes(),
            Self::Sha256(s) => stored == s.as_ref().clone().finalize(),
        }
    }
}

/// Size of the Check field for a check ID (xz-file-format.txt §3.4: IDs
/// come in groups of three sharing a size, reserved ones included).
const fn check_size_for(check_id: u8) -> usize {
    match check_id {
        0x00 => 0,
        0x01..=0x03 => 4,
        0x04..=0x06 => 8,
        0x07..=0x09 => 16,
        0x0A..=0x0C => 32,
        _ => 64,
    }
}

// ─── varint (multibyte integer) ────────────────────────────────────────────
//
// LSB-first 7-bit groups; continuation bytes have the high bit set. We only
// encode/decode values that fit in `u64`; the spec caps at 63 bits / 9 bytes.

fn varint_encode(mut value: u64, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(((value & 0x7F) as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// Decode a varint from `buf` starting at `*pos`. On success advances `*pos`
/// past the varint and returns the value. Returns `None` if there aren't
/// enough bytes; returns `Err(Corrupt)` for an overlong (>9-byte) encoding
/// or a final byte whose top bit is set.
fn varint_decode(buf: &[u8], pos: &mut usize) -> Result<Option<u64>, Error> {
    let start = *pos;
    let mut value: u64 = 0;
    let mut shift: u32 = 0;
    let mut i = start;
    loop {
        if i >= buf.len() {
            return Ok(None);
        }
        let b = buf[i];
        i += 1;
        if shift >= 63 && (b as u64) >> (63 - shift.min(63)) != 0 {
            // Encoded value doesn't fit in u63.
            return Err(Error::Corrupt);
        }
        value |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            // Spec: the last byte cannot be 0x00 unless the whole varint is
            // a single zero byte (otherwise it's an overlong encoding).
            if b == 0 && i - start > 1 {
                return Err(Error::Corrupt);
            }
            *pos = i;
            return Ok(Some(value));
        }
        shift += 7;
        if shift > 63 {
            return Err(Error::Corrupt);
        }
    }
}

// ─── Xz algorithm marker ───────────────────────────────────────────────────

/// Tunables for the xz encoder.
///
/// `level` controls the speed/ratio trade-off of the inner LZMA2 chunk
/// encoder: `0` is fastest and produces the largest output, `9` is slowest
/// and produces the smallest. The default of `6` mirrors `xz-utils`' default
/// preset.
///
/// Values outside `0..=9` are clamped at encoder construction time — the
/// public surface is intentionally infallible.
///
/// Note: the level is fully threaded into our LZMA2 chunk encoder's
/// match-finder tuning (chain budget + nice-match cutoff). It does not
/// affect the dictionary size advertised in the Block Header (4 MiB unless
/// set with [`Encoder::with_dict_size`]), nor the LZMA literal-context
/// (`lc/lp/pb`) properties (we always emit the canonical `lc=3, lp=0,
/// pb=2` triple).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderConfig {
    /// Compression level in `0..=9`.
    pub level: u8,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self { level: 6 }
    }
}

/// Decoder tunables.
///
/// The one setting is a memory budget: the largest LZMA2 dictionary a
/// Block may declare for the decoder to keep a window of that size. It is
/// not applied where no window is kept — plain LZMA2 Blocks decoded through
/// [`ContiguousDecoder`] (see the [module docs](self#contiguous-output)).
///
/// The struct is `#[non_exhaustive]`: build it with [`DecoderConfig::new`]
/// (or `default()`) or [`DecoderConfig::with_max_dict_size`].
///
/// ```
/// use compcol::xz::{Decoder, DecoderConfig};
///
/// // Accept the 1 GiB dictionaries of `xz --lzma2=dict=1GiB`.
/// let dec = Decoder::with_config(DecoderConfig::with_max_dict_size(1 << 30));
/// assert_eq!(dec.max_dict_size(), 1 << 30);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecoderConfig {
    /// Largest dictionary size (in bytes) a Block Header may declare.
    /// Defaults to [`DEFAULT_MAX_DICT_SIZE`] (128 MiB). Values below 4 KiB
    /// are treated as 4 KiB and values above [`MAX_DICT_SIZE`] as
    /// [`MAX_DICT_SIZE`].
    pub max_dict_size: u64,
}

impl DecoderConfig {
    /// The default configuration: a [`DEFAULT_MAX_DICT_SIZE`] limit.
    pub const fn new() -> Self {
        Self {
            max_dict_size: DEFAULT_MAX_DICT_SIZE,
        }
    }

    /// Configuration accepting dictionaries of up to `bytes` bytes.
    pub const fn with_max_dict_size(bytes: u64) -> Self {
        Self {
            max_dict_size: bytes,
        }
    }
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Zero-sized marker type implementing [`Algorithm`] for xz.
#[derive(Debug, Clone, Copy, Default)]
pub struct Xz;

impl Algorithm for Xz {
    const NAME: &'static str = "xz";
    type Encoder = Encoder;
    type Decoder = Decoder;
    type EncoderConfig = EncoderConfig;
    type DecoderConfig = DecoderConfig;
    fn encoder_with(c: Self::EncoderConfig) -> Encoder {
        Encoder::with_config(c)
    }
    fn decoder_with(c: Self::DecoderConfig) -> Decoder {
        Decoder::with_config(c)
    }
}

// ─── shared helpers ────────────────────────────────────────────────────────

/// Build the Stream Header (12 bytes): magic | flags | CRC32(flags).
fn build_stream_header() -> [u8; 12] {
    let crc = crc32(&STREAM_FLAGS).to_le_bytes();
    [
        STREAM_MAGIC[0],
        STREAM_MAGIC[1],
        STREAM_MAGIC[2],
        STREAM_MAGIC[3],
        STREAM_MAGIC[4],
        STREAM_MAGIC[5],
        STREAM_FLAGS[0],
        STREAM_FLAGS[1],
        crc[0],
        crc[1],
        crc[2],
        crc[3],
    ]
}

/// Build the Block Header for our single-LZMA2-filter block.
///
/// We set neither the "Compressed Size" nor the "Uncompressed Size" flag —
/// the decoder discovers the block's end via the LZMA2 `0x00` end marker,
/// and our own decoder relies on that too. This keeps the encoder fully
/// streaming.
///
/// Layout: `[size_byte | flags | filter_id | size_of_props | dict_flag
///          | header_padding... | crc32]`. We then pad with zero bytes so
/// the total block-header size is a multiple of 4, and append the 4-byte
/// little-endian CRC32 of everything before the CRC.
fn build_block_header(dict_flag: u8) -> Vec<u8> {
    // First compute the minimum size before padding+CRC: 1 (size byte) + 1
    // (flags) + 1 (filter id) + 1 (size of props) + 1 (dict flag) + 4 (CRC)
    // = 9. Round up to next multiple of 4 => 12.
    //
    // For longer filter chains the same alignment rule applies; we hard-code
    // the layout here since we know exactly which filter we emit.
    let body_then_pad = {
        // size byte + flags + filter_id + size_of_props + dict_flag = 5
        // need total (incl. 4-byte CRC) to be multiple of 4
        // 5 + pad + 4 = next multiple of 4 >= 9
        // 9 -> 12, pad = 3.
        // Total bytes: 12 = stored size byte 0x02 (since (0x02 + 1) * 4 = 12).
        let total = 12usize;
        let mut h = Vec::with_capacity(total);
        h.push(0x02); // (0x02 + 1) * 4 = 12
        h.push(0x00); // Block Flags: 1 filter (n-1=0), no sizes stored.
        // No Compressed Size / Uncompressed Size fields (bits not set).
        // Filter Flags entry: filter id varint | size_of_props varint | props
        h.push(FILTER_ID_LZMA2);
        h.push(0x01); // size of filter properties = 1 byte
        h.push(dict_flag);
        // Header padding (zeros) to bring total - 4 (CRC) up to 8.
        while h.len() < total - 4 {
            h.push(0x00);
        }
        h
    };
    let mut out = body_then_pad;
    let crc = crc32(&out).to_le_bytes();
    out.extend_from_slice(&crc);
    debug_assert_eq!(out.len() % 4, 0);
    out
}

/// Build the Stream Footer (12 bytes).
///
/// `backward_size` is the byte length of the Index field, which must be a
/// positive multiple of 4. The stored 4-byte little-endian value is
/// `(index_size / 4) - 1`.
fn build_stream_footer(index_size: u32) -> [u8; 12] {
    debug_assert!(index_size >= 4 && index_size.is_multiple_of(4));
    let stored_back = (index_size / 4) - 1;
    let back_le = stored_back.to_le_bytes();
    let mut body = [0u8; 6];
    body[..4].copy_from_slice(&back_le);
    body[4] = STREAM_FLAGS[0];
    body[5] = STREAM_FLAGS[1];
    let crc = crc32(&body).to_le_bytes();
    [
        crc[0],
        crc[1],
        crc[2],
        crc[3],
        body[0],
        body[1],
        body[2],
        body[3],
        body[4],
        body[5],
        FOOTER_MAGIC[0],
        FOOTER_MAGIC[1],
    ]
}

/// Build the Index field.
///
/// Layout: `00 | NumRecords varint | (UnpaddedSize, UncompressedSize)+
///          | 0..3 zero pad | CRC32`.
///
/// Returns the full index bytes; total length is always a multiple of 4 and
/// at least 8 (e.g. for zero blocks: `00 00 0..3 00 padding | CRC32`).
fn build_index(records: &[(u64, u64)]) -> Vec<u8> {
    let mut body = Vec::new();
    body.push(0x00); // Index Indicator
    varint_encode(records.len() as u64, &mut body);
    for &(unpadded, uncompressed) in records {
        varint_encode(unpadded, &mut body);
        varint_encode(uncompressed, &mut body);
    }
    // Pad to make (body.len() + 4) a multiple of 4 => body.len() % 4 == 0.
    while body.len() % 4 != 0 {
        body.push(0x00);
    }
    let crc = crc32(&body).to_le_bytes();
    body.extend_from_slice(&crc);
    debug_assert_eq!(body.len() % 4, 0);
    body
}

// ─── encoder ───────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum EncPhase {
    StreamHeader,
    BlockHeader,
    /// Buffering input and flushing LZMA2 uncompressed chunks.
    Body,
    /// Draining a fully-formed chunk (control + size + data) from `pending`.
    DrainPending,
    /// Emitting the 0x00 end marker, padding, and 4-byte CRC32 check.
    BlockTrailer,
    /// Draining Index + Stream Footer from `pending`.
    Tail,
    Done,
}

pub struct Encoder {
    phase: EncPhase,
    // Drained-piecewise byte buffer for whatever we currently want to push to
    // the caller's `output`. We push from `pending[pending_idx..]`.
    pending: Vec<u8>,
    pending_idx: usize,
    // Bounded-memory continuous-dictionary LZMA2 chunk encoder. Fed input
    // incrementally; emits framed chunks as they become fully buffered, so the
    // whole input is never accumulated. `None` until the Body phase starts.
    stream: Option<Lzma2StreamEncoder>,
    // Raw input bytes pushed into `stream` but not yet consumed by an emitted
    // chunk. Bounded by one chunk's worth (`stream` emits as soon as a full
    // chunk is buffered), so this stays `O(LZMA2_CHUNK_MAX)`. Used to frame
    // uncompressed-fallback chunks (raw bytes copied verbatim) and to feed the
    // Block Check CRC32 in encode order.
    staged_input: Vec<u8>,
    // Set once `stream.finish()` has been called, so a multi-call `raw_finish`
    // (draining across several small output buffers) doesn't re-finish.
    stream_finished: bool,
    // CRC32 of all uncompressed input bytes — becomes the Block Check.
    check: Crc32,
    // Bookkeeping for the Index Record.
    uncompressed_total: u64,
    /// Bytes emitted into the block's LZMA2 payload (chunks + 0x00 marker).
    compressed_payload_bytes: u64,
    /// Block Header byte length (known at construction).
    block_header_len: u64,
    /// Match-finder tuning, derived from [`EncoderConfig::level`]. Preserved
    /// across `reset` per the trait contract that configuration survives
    /// resets.
    enc_params: EncoderParams,
    /// Dictionary size (match-distance bound, declared in the Block
    /// Header), already clamped. Preserved across `reset`.
    dict_size: u32,
}

impl Encoder {
    /// Build an encoder at the default compression level (6).
    pub fn new() -> Self {
        Self::with_config(EncoderConfig::default())
    }

    /// Build an encoder with explicit configuration. `config.level` is
    /// clamped to `0..=9` internally — out-of-range values snap to 9.
    pub fn with_config(config: EncoderConfig) -> Self {
        let header = build_stream_header();
        let mut pending = Vec::with_capacity(12);
        pending.extend_from_slice(&header);
        Self {
            phase: EncPhase::StreamHeader,
            pending,
            pending_idx: 0,
            stream: None,
            staged_input: Vec::new(),
            stream_finished: false,
            check: Crc32::new(),
            uncompressed_total: 0,
            compressed_payload_bytes: 0,
            block_header_len: build_block_header(dict_prop_byte(LZMA2_DICT_SIZE)).len() as u64,
            enc_params: EncoderParams::from_level(config.level),
            dict_size: LZMA2_DICT_SIZE,
        }
    }

    /// Use a dictionary of `bytes` bytes instead of the default 4 MiB,
    /// brought into `4 KiB..=`[`MAX_ENCODER_DICT_SIZE`]: matches reach that
    /// far back, and the Block Header declares the smallest LZMA2
    /// dictionary size (2^n or 3 × 2^n bytes) covering it, which is what a
    /// decoder allocates for its window. xz-utils' presets use 256 KiB
    /// (`-0`) to 64 MiB (`-9`); `xz -6` uses 8 MiB. Note that decoders
    /// limit the window they accept: ours to 128 MiB by default (see
    /// [`DecoderConfig::max_dict_size`]).
    ///
    /// The encoder's memory grows with the dictionary (allocated when the
    /// first byte comes in, touched as the input reaches it): with `d` the
    /// dictionary size rounded up to a power of two, `8 × d` bytes of match
    /// finder at levels 3–9 (`4 ×` the dictionary plus 275 bytes, rounded
    /// up to a power of two, at levels 0–2), up to twice the dictionary
    /// plus 1 MiB of window, and a hash table of up to 64 MiB — about
    /// 700 MiB for 64 MiB at level 9.
    ///
    /// Configure a new encoder with it: this starts the stream afresh,
    /// discarding anything already given to the encoder (as
    /// [`reset`](crate::Encoder::reset) does).
    ///
    /// ```
    /// use compcol::xz::{Encoder, EncoderConfig};
    ///
    /// // `xz -9`: level 9 with a 64 MiB dictionary.
    /// let enc = Encoder::with_config(EncoderConfig { level: 9 }).with_dict_size(64 << 20);
    /// assert_eq!(enc.dict_size(), 64 << 20);
    /// ```
    #[must_use]
    pub fn with_dict_size(mut self, bytes: u32) -> Self {
        self.dict_size = encoder_dict_size(bytes);
        self.raw_reset();
        self
    }

    /// The dictionary size (in bytes) the encoder uses: no match reaches
    /// further back. The Block Header declares the smallest LZMA2
    /// dictionary size at least this large.
    pub const fn dict_size(&self) -> u32 {
        self.dict_size
    }

    /// The Block Header of this encoder's Blocks.
    fn block_header(&self) -> Vec<u8> {
        build_block_header(dict_prop_byte(self.dict_size))
    }

    /// Push bytes from `pending[pending_idx..]` into `output`. Returns true
    /// once the buffer is fully drained.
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

    /// Frame each produced LZMA2 chunk into `pending`, consuming the matching
    /// raw bytes from `staged_input` (for CRC + the uncompressed fallback).
    ///
    /// The chunks come from a single continuous, **bounded-memory** match-finder
    /// ([`Lzma2StreamEncoder`]): the first chunk resets the dictionary (`0xE0`
    /// compressed / `0x01` uncompressed) and every later chunk *continues* it
    /// (`0xC0` compressed / `0x02` uncompressed), so a match in a later chunk
    /// can reference data from any earlier chunk up to the dictionary size. The
    /// range coder still resets per chunk, but the dictionary/history is
    /// continuous — this is what brings the ratio in line with the single-stream
    /// `.lzma` path, while peak memory stays `O(dict_size)`.
    /// Lazily create the bounded-memory LZMA2 stream encoder on first use.
    fn stream(&mut self) -> &mut Lzma2StreamEncoder {
        self.stream
            .get_or_insert_with(|| Lzma2StreamEncoder::new(self.dict_size, self.enc_params))
    }

    fn stage_chunks(&mut self, chunks: Vec<Lzma2Chunk>) {
        for chunk in chunks {
            let n = chunk.uncomp_len;
            debug_assert!(self.staged_input.len() >= n);
            // The bytes belonging to this chunk are the front `n` of the staged
            // buffer (chunks are produced in encode order).
            let data: Vec<u8> = self.staged_input.drain(..n).collect();
            self.check.update(&data);
            self.uncompressed_total += n as u64;
            match chunk.body {
                Some(ref body) => {
                    self.stage_compressed_chunk(&data, body, chunk.reset_dict, chunk.reset_state)
                }
                None => self.stage_uncompressed_chunk(&data, chunk.reset_dict),
            }
        }
    }

    /// Stage one compressed LZMA2 chunk. The control byte selects the reset
    /// mode: `0xE0` (first chunk — reset dict + props + state), `0xC0`
    /// (`reset_state`, dict continues — reset props + state), or `0x80`
    /// (continuation — no reset, the model carries over from the previous
    /// chunk). `0xE0`/`0xC0` set bit 6 and are followed by a 1-byte props
    /// field; `0x80` has no props byte. The low 5 bits of the control carry the
    /// top 5 bits of `uncomp_size-1`; then two big-endian `uncomp_size-1`
    /// continuation bytes, two big-endian `comp_size-1` bytes, the optional
    /// props byte, then the range-coded payload.
    ///
    /// Continuation (`0x80`) is what keeps the adaptive LZMA model warm across
    /// 64 KiB chunk boundaries, matching native `xz`; a mid-stream props/state
    /// reset every chunk would otherwise re-warm the model from scratch and
    /// bloat highly compressible output.
    fn stage_compressed_chunk(
        &mut self,
        data: &[u8],
        compressed: &[u8],
        reset_dict: bool,
        reset_state: bool,
    ) {
        // A compressed chunk's uncompressed span uses the 21-bit size field
        // (≤ 2 MiB); the compressed body must fit the 16-bit comp field.
        debug_assert!(!data.is_empty() && data.len() <= 1 << 21);
        debug_assert!(!compressed.is_empty() && compressed.len() <= 65_536);

        let uncomp_size_minus_1 = (data.len() - 1) as u32; // 0..=2^21-1
        let uncomp_top = ((uncomp_size_minus_1 >> 16) & 0x1F) as u8;
        let base: u8 = if reset_dict {
            0xE0
        } else if reset_state {
            0xC0
        } else {
            0x80
        };
        let control: u8 = base | uncomp_top;
        // Bit 6 (0x40) set ⇒ a props byte follows (0xE0/0xC0).
        let has_props = control & 0x40 != 0;

        let uncomp_mid = ((uncomp_size_minus_1 >> 8) & 0xFF) as u8;
        let uncomp_lo = (uncomp_size_minus_1 & 0xFF) as u8;
        let comp_size_minus_1 = (compressed.len() - 1) as u16;
        let comp_hi = (comp_size_minus_1 >> 8) as u8;
        let comp_lo = (comp_size_minus_1 & 0xFF) as u8;

        // Header: control + 2 uncomp + 2 comp + optional props, then payload.
        let header_len = 5 + has_props as usize;
        self.pending.reserve(header_len + compressed.len());
        self.pending.push(control);
        self.pending.push(uncomp_mid);
        self.pending.push(uncomp_lo);
        self.pending.push(comp_hi);
        self.pending.push(comp_lo);
        if has_props {
            self.pending.push(LZMA2_PROPS_BYTE);
        }
        self.pending.extend_from_slice(compressed);
        self.pending_idx = 0;
        self.compressed_payload_bytes += (header_len + compressed.len()) as u64;
    }

    /// Stage an LZMA2 uncompressed chunk: control `0x01` (dict reset) for the
    /// first chunk, `0x02` (no reset, dictionary continues) otherwise. Used as
    /// the fallback when compression would expand a chunk.
    fn stage_uncompressed_chunk(&mut self, data: &[u8], reset_dict: bool) {
        debug_assert!(!data.is_empty() && data.len() <= LZMA2_CHUNK_MAX);
        let control: u8 = if reset_dict { 0x01 } else { 0x02 };
        let size_minus_1 = (data.len() - 1) as u16;
        self.pending.reserve(3 + data.len());
        self.pending.push(control);
        self.pending.push((size_minus_1 >> 8) as u8);
        self.pending.push((size_minus_1 & 0xFF) as u8);
        self.pending.extend_from_slice(data);
        self.pending_idx = 0;
        self.compressed_payload_bytes += 3 + data.len() as u64;
    }

    /// Stage the block trailer: 0x00 end marker, 0..=3 padding zeros, and the
    /// 4-byte CRC32 of the uncompressed block data.
    fn stage_block_trailer(&mut self) {
        // End marker for LZMA2 stream.
        self.pending.push(0x00);
        self.compressed_payload_bytes += 1;

        // Unpadded Size = Block Header Size + Compressed Size + Check Size.
        // Block Padding pads the whole Block to a multiple of 4 bytes.
        let unpadded_no_pad = self.block_header_len + self.compressed_payload_bytes + 4;
        let pad = (4 - (unpadded_no_pad % 4) as usize) % 4;
        for _ in 0..pad {
            self.pending.push(0x00);
        }

        let check = self.check.finalize().to_le_bytes();
        self.pending.extend_from_slice(&check);

        self.pending_idx = 0;
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        let mut consumed = 0usize;
        let mut written = 0usize;

        loop {
            let init_c = consumed;
            let init_w = written;
            let init_phase = self.phase;

            match self.phase {
                EncPhase::StreamHeader => {
                    if self.drain_pending(output, &mut written) {
                        // Now stage the block header.
                        let bh = self.block_header();
                        self.pending.extend_from_slice(&bh);
                        self.pending_idx = 0;
                        self.phase = EncPhase::BlockHeader;
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                EncPhase::BlockHeader => {
                    if self.drain_pending(output, &mut written) {
                        self.phase = EncPhase::Body;
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                EncPhase::Body => {
                    // Feed input into the bounded-memory streaming LZMA2 encoder
                    // and frame any chunks it emits, draining them to the caller
                    // as we go. The whole input is never accumulated — the
                    // dictionary is a sliding `~dict_size` window inside the
                    // stream encoder. If a previous pass staged chunk bytes,
                    // drain those first.
                    if self.pending_idx < self.pending.len() {
                        self.phase = EncPhase::DrainPending;
                    } else if consumed < input.len() {
                        // Push a bounded slice so `staged_input` stays small.
                        let take = (input.len() - consumed).min(LZMA2_CHUNK_MAX);
                        let slice = &input[consumed..consumed + take];
                        self.staged_input.extend_from_slice(slice);
                        let chunks = self.stream().push(slice);
                        consumed += take;
                        if !chunks.is_empty() {
                            self.stage_chunks(chunks);
                        }
                        // Drain whatever was staged before consuming more input.
                        if self.pending_idx < self.pending.len() {
                            self.phase = EncPhase::DrainPending;
                        }
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                EncPhase::DrainPending => {
                    if self.drain_pending(output, &mut written) {
                        self.phase = EncPhase::Body;
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                _ => {
                    // The remaining phases (BlockTrailer, Index, StreamFooter,
                    // Done) only run from `finish`. If we got here from
                    // `encode` it means the caller is misusing the API.
                    return Ok(RawProgress {
                        consumed,
                        written,
                        done: false,
                    });
                }
            }

            if consumed == init_c && written == init_w && self.phase == init_phase {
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
            let init_w = written;
            let init_phase = self.phase;

            match self.phase {
                EncPhase::StreamHeader => {
                    if self.drain_pending(output, &mut written) {
                        let bh = self.block_header();
                        self.pending.extend_from_slice(&bh);
                        self.pending_idx = 0;
                        self.phase = EncPhase::BlockHeader;
                    } else {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                }
                EncPhase::BlockHeader => {
                    if self.drain_pending(output, &mut written) {
                        self.phase = EncPhase::Body;
                    } else {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                }
                EncPhase::Body => {
                    if self.pending_idx < self.pending.len() {
                        // Drain bytes staged in a prior pass first.
                        self.phase = EncPhase::DrainPending;
                    } else {
                        // Flush the remaining buffered bytes as the final
                        // chunk(s) from the bounded-memory stream encoder (once),
                        // then frame them. Memory stays `O(dict_size)`.
                        if self.stream.is_some() && !self.stream_finished {
                            let chunks = self.stream().finish();
                            self.stream_finished = true;
                            self.stage_chunks(chunks);
                        }
                        if self.pending_idx < self.pending.len() {
                            self.phase = EncPhase::DrainPending;
                        } else {
                            // No more chunk bytes. Move to the block trailer in
                            // this same iteration so the loop makes progress
                            // even when `finish` produced nothing.
                            self.stage_block_trailer();
                            self.phase = EncPhase::BlockTrailer;
                        }
                    }
                }
                EncPhase::DrainPending => {
                    if self.drain_pending(output, &mut written) {
                        // After draining a flushed chunk, see whether the
                        // body has more buffered or we're really done.
                        self.phase = EncPhase::Body;
                    } else {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                }
                EncPhase::BlockTrailer => {
                    if self.drain_pending(output, &mut written) {
                        // Now build the Index. We have exactly one block.
                        let unpadded_size =
                            self.block_header_len + self.compressed_payload_bytes + 4;
                        let idx = build_index(&[(unpadded_size, self.uncompressed_total)]);
                        let footer = build_stream_footer(idx.len() as u32);
                        self.pending.extend_from_slice(&idx);
                        // Stash the footer in pending after the index; we
                        // drain in two stages so the test can see the
                        // boundary if desired, but it doesn't really matter.
                        self.pending.extend_from_slice(&footer);
                        self.pending_idx = 0;
                        self.phase = EncPhase::Tail;
                    } else {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                }
                EncPhase::Tail => {
                    if self.drain_pending(output, &mut written) {
                        self.phase = EncPhase::Done;
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: true,
                        });
                    }
                    return Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: false,
                    });
                }
                EncPhase::Done => {
                    return Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: true,
                    });
                }
            }

            if written == init_w && self.phase == init_phase {
                // No progress and no phase change — bail out.
                if matches!(self.phase, EncPhase::Done) {
                    return Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: true,
                    });
                }
                return Ok(RawProgress {
                    consumed: 0,
                    written,
                    done: false,
                });
            }
        }
    }

    /// Emit every byte given so far as complete LZMA2 chunks inside the
    /// still-open Block, so a decoder fed the bytes produced so far outputs
    /// all of it (it only waits for the Block trailer, Index and Footer to
    /// *verify* the data, and decoders, ours and liblzma's, stream chunk
    /// contents out as they decode them).
    ///
    /// [`Flush::Full`] additionally starts a new LZMA2 dictionary: the next
    /// chunk is a dictionary-reset chunk, so nothing after the flush
    /// references data before it. Everything stays within one xz Block.
    fn raw_flush(&mut self, output: &mut [u8], mode: Flush) -> Result<RawProgress, Error> {
        let mut written = 0usize;
        loop {
            match self.phase {
                EncPhase::StreamHeader | EncPhase::BlockHeader => {
                    if self.stream.is_none() {
                        // No input yet: nothing to make decodable.
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: true,
                        });
                    }
                    // Unreachable in practice (input implies the headers were
                    // drained by `encode`), but drain them the same way.
                    if !self.drain_pending(output, &mut written) {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                    if self.phase == EncPhase::StreamHeader {
                        let bh = self.block_header();
                        self.pending.extend_from_slice(&bh);
                        self.pending_idx = 0;
                        self.phase = EncPhase::BlockHeader;
                    } else {
                        self.phase = EncPhase::Body;
                    }
                }
                EncPhase::Body => {
                    if self.pending_idx < self.pending.len() {
                        self.phase = EncPhase::DrainPending;
                        continue;
                    }
                    // Encode whatever the stream encoder still buffers. Once it
                    // has been drained this is a no-op, which ends the loop.
                    if let Some(stream) = self.stream.as_mut() {
                        let chunks = stream.flush();
                        if mode == Flush::Full {
                            stream.reset_dict();
                        }
                        self.stage_chunks(chunks);
                    }
                    if self.pending_idx < self.pending.len() {
                        self.phase = EncPhase::DrainPending;
                    } else {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: true,
                        });
                    }
                }
                EncPhase::DrainPending => {
                    if !self.drain_pending(output, &mut written) {
                        return Ok(RawProgress {
                            consumed: 0,
                            written,
                            done: false,
                        });
                    }
                    self.phase = EncPhase::Body;
                }
                EncPhase::BlockTrailer | EncPhase::Tail | EncPhase::Done => {
                    // `finish` has started: the stream is being closed and
                    // everything is already on its way out.
                    return Ok(RawProgress {
                        consumed: 0,
                        written,
                        done: true,
                    });
                }
            }
        }
    }

    fn raw_reset(&mut self) {
        // Preserve the configured match-finder tuning across reset, per the
        // trait contract — only the streaming bookkeeping is wiped.
        let params = self.enc_params;
        let dict_size = self.dict_size;
        let header = build_stream_header();
        let mut pending = Vec::with_capacity(12);
        pending.extend_from_slice(&header);
        *self = Self {
            phase: EncPhase::StreamHeader,
            pending,
            pending_idx: 0,
            stream: None,
            staged_input: Vec::new(),
            stream_finished: false,
            check: Crc32::new(),
            uncompressed_total: 0,
            compressed_payload_bytes: 0,
            block_header_len: build_block_header(dict_prop_byte(dict_size)).len() as u64,
            enc_params: params,
            dict_size,
        };
    }
}

// ─── decoder ───────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DecPhase {
    /// Reading the 12-byte Stream Header.
    StreamHeader,
    /// Probing the first byte of the next block-or-index: 0x00 means Index,
    /// non-zero is the Block Header Size byte.
    BlockOrIndex,
    /// Buffering the rest of the Block Header. We know its total length up
    /// front (`block_header_size`).
    BlockHeader,
    /// Reading LZMA2 chunk control + size bytes; once parsed we transition
    /// to either `Lzma2Data` or `Done` (end marker) or `Lzma2BlockEnd`.
    Lzma2Control,
    Lzma2Data,
    /// Buffering the remaining bytes of a compressed-LZMA2 chunk header
    /// (4 or 5 more bytes after the control byte).
    Lzma2CompHeader,
    /// Buffering the compressed payload for the current chunk and
    /// decoding as much of it as is safe (see `LzmaCore::decode_ahead`).
    Lzma2CompBuffer,
    /// Streaming the chunk bytes decoded so far out to the caller, straight
    /// from the LZMA2 window.
    Lzma2CompDrain,
    /// After the LZMA2 end marker: skip 0..=3 padding zeros and read the
    /// 4-byte Check.
    BlockPadding,
    BlockCheck,
    /// Index: index indicator already consumed in BlockOrIndex. We now
    /// accumulate the rest of the index in a buffer (it's typically tiny).
    Index,
    /// Reading the Stream Footer (12 bytes).
    StreamFooter,
    /// A Stream ended. Like `xz -d`, Stream Padding (zero bytes, a multiple
    /// of four in all) and further concatenated Streams may follow; the
    /// next non-zero bytes decide between another Stream Header and `Done`
    /// (anything else is not xz data and is left to the caller).
    StreamPadding,
    Done,
}

pub struct Decoder {
    phase: DecPhase,
    /// Generic scratch buffer for partial structural reads.
    scratch: Vec<u8>,
    /// How many bytes of the current structural item we still need.
    scratch_want: usize,

    /// Once we have parsed the Stream Header.
    check_id: u8,

    /// Total bytes of the Block Header.
    block_header_size: usize,

    /// Remaining payload bytes to read+emit in the current chunk.
    chunk_remaining: usize,

    /// Track block sizes for cross-checking against the Index.
    block_header_size_seen: u64,
    block_compressed_seen: u64,
    block_uncompressed_seen: u64,
    /// The Compressed Size and Uncompressed Size fields of the current
    /// Block's header, when present: the Block's compressed data (the LZMA2
    /// chunks and end marker) and its output must come to exactly these.
    block_compressed_declared: Option<u64>,
    block_uncompressed_declared: Option<u64>,

    /// Running Block Check over the uncompressed bytes of the block, of
    /// the kind the Stream Header's check ID selects.
    check: BlockCheck,

    /// Collected blocks for index cross-check: (unpadded_size, uncompressed).
    blocks: Vec<(u64, u64)>,

    /// Once Index starts, we accumulate it for CRC32 validation. It holds
    /// only bytes of the Index itself, whose length the number of Blocks
    /// decoded bounds (see `DecPhase::Index`).
    index_buf: Vec<u8>,
    /// Bytes of the index we still need to read after the indicator+records:
    /// 0..=3 padding bytes + 4 CRC32 bytes.
    index_records_remaining: u64,
    index_records_total: u64,
    /// Current parse cursor within `index_buf`. Persists across decode calls
    /// so we resume varint parsing where we left off.
    index_pos: usize,

    // ── compressed-LZMA2 chunk state ──────────────────────────────────
    /// LZMA2 dictionary size derived from the Block Header's filter
    /// properties byte. Set when a Block Header is parsed.
    lzma2_dict_size: u32,
    /// Lazily-instantiated LZMA core, persists across chunks subject to
    /// reset bits in each chunk's control byte. Allocated on the first
    /// chunk and kept across Blocks (each Block's first chunk resets its
    /// dictionary), so neither a dictionary-reset chunk nor a new Block
    /// costs an allocation; dropped when the Streams are over.
    lzma_core: Option<Box<LzmaCore>>,
    /// True until the first chunk of a block is parsed. The LZMA2 spec
    /// requires the first chunk of any block to be a "full reset" chunk
    /// (control byte `0xE0..=0xFF` for compressed, or `0x01` for
    /// uncompressed); reject any other first chunk.
    expecting_block_first_chunk: bool,
    /// The next compressed chunk must carry a properties byte (control
    /// `0xC0..=0xFF`): set at the start of a Block and by every dictionary
    /// reset, cleared by a chunk that brings properties. This is liblzma's
    /// `need_properties`; a `0x80..=0xBF` chunk while it is set has no
    /// properties to decode with and is corrupt.
    lzma2_need_props: bool,
    /// Control byte of the in-flight compressed chunk.
    comp_ctrl: u8,
    /// Uncompressed size of the in-flight chunk (1..=65_536 for
    /// uncompressed chunks, 1..=2_097_152 for compressed).
    comp_uncomp_size: u32,
    /// Compressed size of the in-flight chunk (1..=65_536).
    comp_size: u32,
    /// Buffer for the compressed payload of the current chunk.
    comp_buf: Vec<u8>,
    /// How much of the current chunk is decoded so far. In streaming mode
    /// the bytes not handed out yet wait in the LZMA2 window
    /// (`LzmaCore::ahead`).
    comp_produced: usize,
    /// The range coder has been initialised from the chunk's first 5 bytes.
    comp_range_ready: bool,
    /// `finish` found the chunk cut short and decoded what it could; the
    /// core is mid-packet now, so nothing more may be decoded.
    comp_truncated: bool,
    /// Properties byte from the most recent reset chunk; only valid when
    /// `lzma_core` is `Some`. Used to detect whether `replace_props` is
    /// required on subsequent reset chunks.
    last_props: u8,

    /// The current Block's Delta/BCJ filters, undone on the LZMA2 output
    /// before it reaches the caller; `None` for a plain LZMA2 Block. When
    /// set, all of the Block's output goes through its buffer.
    filters: Option<FilterChain>,

    /// Stream Padding bytes seen since the last Stream Footer, modulo 4.
    stream_padding: u8,
    /// Set by `finish`: no more input will arrive, so whatever follows the
    /// last Stream (nothing, or a lone partial magic) settles the end.
    finishing: bool,

    /// Largest dictionary a Block may declare for a window to be kept for
    /// it (already brought into `4 KiB..=MAX_DICT_SIZE`). Configuration:
    /// `reset` keeps it.
    max_dict_size: u64,

    /// Streaming or contiguous output, whichever the input was started
    /// with.
    mode: OutputMode,
    /// The last [`Self::run`] stopped for want of output room (rather than
    /// of input).
    out_blocked: bool,

    poisoned: bool,
}

impl Decoder {
    /// A decoder with the default [`DecoderConfig`].
    pub fn new() -> Self {
        Self::with_config(DecoderConfig::new())
    }

    /// The dictionary size limit in effect, in bytes: the configured
    /// [`DecoderConfig::max_dict_size`] brought into
    /// `4 KiB..=`[`MAX_DICT_SIZE`].
    pub const fn max_dict_size(&self) -> u64 {
        self.max_dict_size
    }

    /// A decoder with the given configuration.
    pub fn with_config(config: DecoderConfig) -> Self {
        Self {
            max_dict_size: effective_max_dict_size(config.max_dict_size),
            phase: DecPhase::StreamHeader,
            scratch: Vec::new(),
            scratch_want: 12,
            check_id: 0,
            block_header_size: 0,
            chunk_remaining: 0,
            block_header_size_seen: 0,
            block_compressed_seen: 0,
            block_uncompressed_seen: 0,
            block_compressed_declared: None,
            block_uncompressed_declared: None,
            check: BlockCheck::Unverified,
            blocks: Vec::new(),
            index_buf: Vec::new(),
            index_records_remaining: 0,
            index_records_total: 0,
            index_pos: 0,
            lzma2_dict_size: 0,
            lzma_core: None,
            expecting_block_first_chunk: false,
            lzma2_need_props: true,
            comp_ctrl: 0,
            comp_uncomp_size: 0,
            comp_size: 0,
            comp_buf: Vec::new(),
            comp_produced: 0,
            comp_range_ready: false,
            comp_truncated: false,
            last_props: 0,
            filters: None,
            stream_padding: 0,
            finishing: false,
            mode: OutputMode::default(),
            out_blocked: false,
            poisoned: false,
        }
    }

    /// Whether the current Block is decoded straight into the caller's
    /// contiguous buffer, which then is the LZMA2 dictionary: contiguous
    /// mode and a plain LZMA2 Block. A Block with Delta/BCJ filters goes
    /// through the window and the filter chain in either mode, since what
    /// LZMA2 produces is not what the caller gets.
    fn direct(&self) -> bool {
        self.mode.is_contiguous() && self.filters.is_none()
    }

    /// The current Block's LZMA2 dictionary size: what its header declares
    /// (at least 4 KiB, the format's minimum), never less — it is the bound
    /// on match distances. Memory is bounded where the header is parsed: a
    /// Block that needs a window larger than `max_dict_size` is refused
    /// there. The window itself grows only with the bytes actually decoded.
    fn block_dict_size(&self) -> usize {
        // (`u32::MAX` fits `usize` on every supported target.)
        (self.lzma2_dict_size as usize).max(4096)
    }

    /// Apply the dictionary reset of an uncompressed `0x01` chunk. The core
    /// (probability tables and dictionary allocation) is reused whenever it
    /// was built for this Block's dictionary size: a 4-byte `0x01` chunk
    /// must not cost an allocation, let alone one of the whole dictionary.
    /// With no usable core yet, one is created with the canonical default
    /// props, which are irrelevant for plain dictionary population.
    fn reset_dict_for_uncompressed(&mut self) {
        let dict_size = self.block_dict_size();
        let direct = self.direct();
        match self.lzma_core.as_mut() {
            Some(core) if core.dict_capacity() == dict_size => {
                core.reset_dict();
                if direct {
                    // A window an earlier, filtered Block left behind.
                    core.release_window();
                }
            }
            _ => {
                // `parse` cannot fail for this byte.
                let props = Lzma2Props::parse(LZMA2_PROPS_BYTE).unwrap_or(Lzma2Props {
                    lc: 3,
                    lp: 0,
                    pb: 2,
                });
                self.lzma_core = Some(Box::new(LzmaCore::new(props, dict_size)));
                self.last_props = LZMA2_PROPS_BYTE;
            }
        }
    }

    /// Feed raw uncompressed-chunk bytes into the LZMA2 dictionary so a later
    /// dictionary-continuing compressed chunk can reference them. The core
    /// exists by then: a Block's first chunk resets the dictionary, which
    /// creates it.
    ///
    /// When the Block is decoded [directly](Self::direct) the bytes are
    /// history where the caller has them, in the output buffer; the core is
    /// only told how many there are.
    fn feed_uncompressed_dict(&mut self, src: &[u8]) {
        let direct = self.direct();
        if let Some(core) = self.lzma_core.as_mut() {
            if direct {
                core.append_contiguous(src.len());
            } else {
                core.append_literals(src);
            }
        }
    }

    /// Hand the filter chain's final bytes to `output`, updating the Block
    /// Check and size. Returns `false` while some are left (output full).
    fn drain_filtered(&mut self, output: &mut [u8], written: &mut usize) -> bool {
        let Some(chain) = self.filters.as_mut() else {
            return true;
        };
        let ready = chain.ready();
        let take = ready.len().min(output.len() - *written);
        output[*written..*written + take].copy_from_slice(&ready[..take]);
        self.check.update(&ready[..take]);
        chain.consume(take);
        self.block_uncompressed_seen += take as u64;
        *written += take;
        chain.ready().is_empty()
    }

    fn poison(&mut self, e: Error) -> Error {
        self.poisoned = true;
        e
    }

    /// Hand the LZMA2 bytes waiting in the window (streaming mode, plain
    /// Block) to `output`, straight from the window, the Block Check
    /// running over each piece as it is handed out (from L1).
    fn drain_window(&mut self, output: &mut [u8], written: &mut usize) {
        let Some(core) = self.lzma_core.as_mut() else {
            return;
        };
        while core.ahead() > 0 && *written < output.len() {
            let src = core.peek_ahead((output.len() - *written).min(DRAIN_PIECE));
            let take = src.len();
            let dst = &mut output[*written..*written + take];
            dst.copy_from_slice(src);
            core.take_ahead(take);
            self.check.update(dst);
            self.block_uncompressed_seen += take as u64;
            *written += take;
        }
    }

    /// Whether the current Block is still within the sizes its header
    /// declared (trivially so when it declared none).
    fn block_within_declared_sizes(&self) -> bool {
        self.block_compressed_declared
            .is_none_or(|n| self.block_compressed_seen <= n)
            && self
                .block_uncompressed_declared
                .is_none_or(|n| self.block_uncompressed_seen <= n)
    }

    /// Move up to `n` bytes of `input[*consumed..]` into `index_buf`.
    /// Returns `false` when there were none to take.
    fn index_take(&mut self, input: &[u8], consumed: &mut usize, n: usize) -> bool {
        let take = n.min(input.len() - *consumed);
        self.index_buf
            .extend_from_slice(&input[*consumed..*consumed + take]);
        *consumed += take;
        take > 0
    }

    /// Append bytes from `input[consumed..]` into `self.scratch` up to
    /// `self.scratch_want` total scratch bytes. Returns true once scratch
    /// has reached `scratch_want` bytes.
    fn fill_scratch(&mut self, input: &[u8], consumed: &mut usize) -> bool {
        let need = self.scratch_want.saturating_sub(self.scratch.len());
        let take = need.min(input.len() - *consumed);
        if take > 0 {
            self.scratch
                .extend_from_slice(&input[*consumed..*consumed + take]);
            *consumed += take;
        }
        self.scratch.len() >= self.scratch_want
    }

    fn parse_stream_header(&mut self) -> Result<(), Error> {
        if self.scratch[..6] != STREAM_MAGIC {
            return Err(self.poison(Error::BadHeader));
        }
        if self.scratch[6] != 0 {
            return Err(self.poison(Error::Unsupported));
        }
        let check_id = self.scratch[7];
        if check_id & 0xF0 != 0 {
            return Err(self.poison(Error::Unsupported));
        }
        // CRC32 (0x01), CRC64 (0x04) and SHA-256 (0x0A) are verified. The
        // reserved IDs still define the Check field's size (spec §2.1.1.2),
        // so, like liblzma by default, accept them and skip the field
        // unverified.
        self.check_id = check_id;

        let stored_crc = u32::from_le_bytes([
            self.scratch[8],
            self.scratch[9],
            self.scratch[10],
            self.scratch[11],
        ]);
        if stored_crc != crc32(&self.scratch[6..8]) {
            return Err(self.poison(Error::ChecksumMismatch));
        }
        Ok(())
    }

    fn check_size(&self) -> usize {
        check_size_for(self.check_id)
    }

    fn parse_block_header(&mut self) -> Result<(), Error> {
        // self.scratch holds the full block header including the leading
        // size byte and the trailing 4-byte CRC32.
        let total = self.scratch.len();
        debug_assert_eq!(total, self.block_header_size);
        // Validate CRC32 over everything except the last 4 bytes.
        let stored = u32::from_le_bytes([
            self.scratch[total - 4],
            self.scratch[total - 3],
            self.scratch[total - 2],
            self.scratch[total - 1],
        ]);
        if stored != crc32(&self.scratch[..total - 4]) {
            return Err(self.poison(Error::ChecksumMismatch));
        }
        // Parse flags.
        let flags = self.scratch[1];
        let num_filters = ((flags & 0x03) + 1) as usize;
        if flags & 0x3C != 0 {
            return Err(self.poison(Error::Unsupported));
        }
        let has_compressed_size = flags & 0x40 != 0;
        let has_uncompressed_size = flags & 0x80 != 0;

        // Cursor starting after the size byte + flags byte.
        let mut cur = 2usize;
        let body_end = total - 4; // before CRC

        // The Block is still delimited by the LZMA2 end marker; the sizes
        // are kept to be verified against it (like liblzma, which fails
        // such a Block with LZMA_DATA_ERROR).
        self.block_compressed_declared = None;
        self.block_uncompressed_declared = None;
        if has_compressed_size {
            let Ok(Some(size)) = varint_decode(&self.scratch[..body_end], &mut cur) else {
                return Err(self.poison(Error::Corrupt));
            };
            // Zero is not a valid Compressed Size (the end marker alone is
            // a byte), nor is one that takes the Block's Unpadded Size
            // (header + data + Check) past what a multibyte integer holds.
            let max = (i64::MAX as u64) - (total + self.check_size() + 3) as u64;
            if size == 0 || size > max {
                return Err(self.poison(Error::Corrupt));
            }
            self.block_compressed_declared = Some(size);
        }
        if has_uncompressed_size {
            let Ok(Some(size)) = varint_decode(&self.scratch[..body_end], &mut cur) else {
                return Err(self.poison(Error::Corrupt));
            };
            self.block_uncompressed_declared = Some(size);
        }
        // Filter Flags: `(id varint, props size varint, props)` per filter,
        // in encode order. Only LZMA2 may (and must) be last; the others
        // are the Delta/BCJ filters `filters` undoes after it.
        let mut chain: [(u64, &[u8]); 3] = [(0, &[]); 3];
        let mut chain_len = 0;
        let mut lzma2_props: &[u8] = &[];
        for i in 0..num_filters {
            let Some(id) = varint_decode(&self.scratch[..body_end], &mut cur)? else {
                return Err(self.poison(Error::Corrupt));
            };
            let Some(size) = varint_decode(&self.scratch[..body_end], &mut cur)? else {
                return Err(self.poison(Error::Corrupt));
            };
            if size > (body_end - cur) as u64 {
                return Err(self.poison(Error::Corrupt));
            }
            let props = &self.scratch[cur..cur + size as usize];
            cur += size as usize;
            if i + 1 < num_filters {
                if id == FILTER_ID_LZMA2 as u64 {
                    return Err(self.poison(Error::Unsupported));
                }
                chain[chain_len] = (id, props);
                chain_len += 1;
            } else if id == FILTER_ID_LZMA2 as u64 {
                lzma2_props = props;
            } else {
                return Err(self.poison(Error::Unsupported));
            }
        }
        let filters = if chain_len > 0 {
            Some(FilterChain::new(&chain[..chain_len]))
        } else {
            None
        };
        let [dict_flag] = *lzma2_props else {
            return Err(self.poison(Error::Unsupported));
        };
        self.filters = match filters.transpose() {
            Ok(f) => f,
            Err(e) => return Err(self.poison(e)),
        };
        if dict_flag & 0xC0 != 0 {
            return Err(self.poison(Error::Unsupported));
        }
        // Compute and store the LZMA2 dictionary size for the compressed
        // chunk decoder. `lzma2_dict_size` already validates the flag's
        // range (only 0..=40 are legal).
        match lzma2_dict_size(dict_flag) {
            Ok(v) => self.lzma2_dict_size = v,
            Err(e) => return Err(self.poison(e)),
        }
        // The window is this decoder's memory budget: refuse a Block that
        // asks for more than the caller allowed, rather than decode it with
        // a smaller window and fail on the first match that reaches further
        // back. A Block decoded straight into the caller's contiguous
        // buffer has no window, so nothing to refuse.
        if !self.direct() && self.block_dict_size() as u64 > self.max_dict_size {
            return Err(self.poison(Error::Unsupported));
        }
        // Any remaining bytes before the CRC must be zero padding.
        while cur < body_end {
            if self.scratch[cur] != 0 {
                return Err(self.poison(Error::Corrupt));
            }
            cur += 1;
        }
        Ok(())
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// The container state machine, shared by both output conventions.
    /// Decoded bytes are written from `output[start..]`; the returned
    /// `written` is the *absolute* position reached in `output`.
    ///
    /// In streaming mode `start` is 0 and `output` is whatever buffer the
    /// caller passed to this call. In contiguous mode `output` is all that
    /// has been decoded so far and `start` the caller's `filled`; plain
    /// LZMA2 Blocks are then decoded straight into it and read their
    /// history from it (see [`Self::direct`]). Everything else — headers,
    /// sizes, Checks, Index, Streams — is the same code either way. Sets
    /// `out_blocked` when it returns for want of room.
    fn run(&mut self, input: &[u8], output: &mut [u8], start: usize) -> Result<RawProgress, Error> {
        self.out_blocked = false;
        let mut consumed = 0usize;
        let mut written = start;

        loop {
            let init_c = consumed;
            let init_w = written;
            let init_phase = self.phase;

            // Filtered Block output goes out before anything else, so every
            // phase below runs with the chain's final bytes all handed over
            // (in particular the Block Check covers all of them).
            if !self.drain_filtered(output, &mut written) {
                // (Also reached when the filtered output overruns the
                // Block's declared size: the check below runs once the
                // caller has made room.)
                if !self.block_within_declared_sizes() {
                    return Err(self.poison(Error::Corrupt));
                }
                self.out_blocked = true;
                return Ok(RawProgress {
                    consumed,
                    written,
                    done: false,
                });
            }

            // A Block that outgrows a size declared in its header is
            // corrupt; fail as soon as it does rather than at its end.
            if !self.block_within_declared_sizes() {
                return Err(self.poison(Error::Corrupt));
            }

            match self.phase {
                DecPhase::StreamHeader => {
                    let filled = self.fill_scratch(input, &mut consumed);
                    // As soon as we have the 6-byte magic, validate it so
                    // bad magic is rejected without needing the whole 12-byte
                    // header.
                    if self.scratch.len() >= 6 && self.scratch[..6] != STREAM_MAGIC {
                        return Err(self.poison(Error::BadHeader));
                    }
                    if filled {
                        self.parse_stream_header()?;
                        self.scratch.clear();
                        self.scratch_want = 1; // peek first byte after header
                        self.phase = DecPhase::BlockOrIndex;
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                DecPhase::BlockOrIndex => {
                    if self.fill_scratch(input, &mut consumed) {
                        let first = self.scratch[0];
                        if first == 0x00 {
                            // Index begins. The indicator (0x00) is part of
                            // the index for CRC purposes.
                            self.index_buf.clear();
                            self.index_buf.push(0x00);
                            self.scratch.clear();
                            self.scratch_want = 1;
                            self.index_records_total = 0;
                            self.index_records_remaining = u64::MAX; // not yet known
                            self.index_pos = 1; // ready to parse NumRecords
                            self.phase = DecPhase::Index;
                        } else {
                            // Block Header. The byte is (header_size/4 - 1).
                            self.block_header_size = ((first as usize) + 1) * 4;
                            self.scratch_want = self.block_header_size;
                            self.block_header_size_seen = self.block_header_size as u64;
                            self.block_compressed_seen = 0;
                            self.block_uncompressed_seen = 0;
                            self.check = BlockCheck::new(self.check_id);
                            self.expecting_block_first_chunk = true;
                            self.lzma2_need_props = true;
                            self.phase = DecPhase::BlockHeader;
                        }
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                DecPhase::BlockHeader => {
                    if self.fill_scratch(input, &mut consumed) {
                        self.parse_block_header()?;
                        self.scratch.clear();
                        self.scratch_want = 1;
                        self.phase = DecPhase::Lzma2Control;
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                DecPhase::Lzma2Control => {
                    // We need either 1 byte (end marker), 3 bytes
                    // (uncompressed chunk header), or 5/6 bytes (compressed
                    // chunk header, with optional 1-byte properties).
                    if self.scratch.is_empty() {
                        self.scratch_want = 1;
                        if !self.fill_scratch(input, &mut consumed) {
                            return Ok(RawProgress {
                                consumed,
                                written,
                                done: false,
                            });
                        }
                    }
                    let control = self.scratch[0];
                    if control == 0x00 {
                        // End marker. Account for this byte.
                        self.block_compressed_seen += 1;
                        self.scratch.clear();
                        // The compressed data is complete: it must be as
                        // long as the Block Header said.
                        if self
                            .block_compressed_declared
                            .is_some_and(|n| n != self.block_compressed_seen)
                        {
                            return Err(self.poison(Error::Corrupt));
                        }
                        // Block Padding (0..=3 zero bytes) then Block Check.
                        let unpadded_no_pad = self.block_header_size_seen
                            + self.block_compressed_seen
                            + self.check_size() as u64;
                        let pad = (4 - (unpadded_no_pad % 4) as usize) % 4;
                        self.scratch_want = pad;
                        // The Block's data is complete: finalise the filters'
                        // tails (drained before the Check is read).
                        if let Some(chain) = self.filters.as_mut()
                            && let Err(e) = chain.finish()
                        {
                            return Err(self.poison(e));
                        }
                        // Free the compressed-chunk working buffer now that
                        // the block has ended. The LZMA core stays for the
                        // next Block.
                        self.comp_buf = Vec::new();
                        self.phase = DecPhase::BlockPadding;
                    } else if control == 0x01 || control == 0x02 {
                        // Uncompressed chunk. First chunk in a block must
                        // be a dictionary-reset chunk; for uncompressed
                        // that means 0x01 specifically.
                        if self.expecting_block_first_chunk && control != 0x01 {
                            return Err(self.poison(Error::Corrupt));
                        }
                        // 0x01 also resets the LZ dictionary in any
                        // straddling compressed state. (Re-running this
                        // while the chunk header is still incomplete is
                        // harmless: nothing is written in between.)
                        if control == 0x01 {
                            self.reset_dict_for_uncompressed();
                            // Whatever properties were in force do not
                            // survive a dictionary reset.
                            self.lzma2_need_props = true;
                        }
                        self.expecting_block_first_chunk = false;
                        self.scratch_want = 3;
                        if !self.fill_scratch(input, &mut consumed) {
                            return Ok(RawProgress {
                                consumed,
                                written,
                                done: false,
                            });
                        }
                        self.block_compressed_seen += 3;
                        let len =
                            (((self.scratch[1] as usize) << 8) | self.scratch[2] as usize) + 1;
                        let _ = control; // chunk type is informational only
                        self.chunk_remaining = len;
                        self.scratch.clear();
                        self.scratch_want = 0;
                        self.phase = DecPhase::Lzma2Data;
                    } else if control >= 0x80 {
                        // Compressed LZMA-coded chunk. Continue parsing
                        // the remaining header bytes in the next phase.
                        // First chunk in a block must perform a full dict
                        // reset, i.e. control byte in `0xE0..=0xFF`.
                        if self.expecting_block_first_chunk && control < 0xE0 {
                            return Err(self.poison(Error::Corrupt));
                        }
                        // After a dictionary reset (and so also at the
                        // start of a Block) the chunk must bring new
                        // properties: 0xC0..=0xFF.
                        if control >= 0xC0 {
                            self.lzma2_need_props = false;
                        } else if self.lzma2_need_props {
                            return Err(self.poison(Error::Corrupt));
                        }
                        self.comp_ctrl = control;
                        // Need 5 more bytes (uncomp-mid, uncomp-lo, comp-hi,
                        // comp-lo) plus 1 properties byte when bit 6 of the
                        // control byte requires it.
                        let needs_props = (control & 0x40) != 0; // bit 6 set
                        self.scratch_want = if needs_props { 6 } else { 5 };
                        self.phase = DecPhase::Lzma2CompHeader;
                    } else {
                        return Err(self.poison(Error::Corrupt));
                    }
                }
                DecPhase::Lzma2CompHeader => {
                    if !self.fill_scratch(input, &mut consumed) {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    // Layout of self.scratch:
                    //   [0]   = control byte (top 5 bits of uncomp_size-1 in
                    //           bits 0-4)
                    //   [1-2] = remaining 16 bits of uncomp_size-1 (big-endian)
                    //   [3-4] = comp_size-1 (big-endian, 16 bits)
                    //   [5]?  = properties (if bit 6 of control set)
                    let control = self.scratch[0];
                    let needs_props = (control & 0x40) != 0;
                    let header_len = self.scratch.len();
                    let uncomp_top = (control & 0x1F) as u32;
                    let uncomp_mid = self.scratch[1] as u32;
                    let uncomp_lo = self.scratch[2] as u32;
                    let uncomp_size = ((uncomp_top << 16) | (uncomp_mid << 8) | uncomp_lo) + 1;
                    let comp_hi = self.scratch[3] as u32;
                    let comp_lo = self.scratch[4] as u32;
                    let comp_size = ((comp_hi << 8) | comp_lo) + 1;
                    self.comp_uncomp_size = uncomp_size;
                    self.comp_size = comp_size;
                    self.block_compressed_seen += header_len as u64;
                    // The chunk's payload is counted once it is complete;
                    // do not buffer one the declared size has no room for.
                    if self
                        .block_compressed_declared
                        .is_some_and(|n| n - n.min(self.block_compressed_seen) < comp_size as u64)
                    {
                        return Err(self.poison(Error::Corrupt));
                    }

                    // Apply reset semantics. Bits 5-6 of control:
                    //   11 → dict reset + props reset + state reset (needs
                    //         properties byte and full re-init).
                    //   10 → props reset + state reset (needs properties
                    //         byte; dict carries over).
                    //   01 → state reset (no new properties; dict carries).
                    //   00 → continuation (no resets).
                    let reset_bits = (control >> 5) & 0x03;
                    if reset_bits == 0b11 {
                        // Full reset: equivalent to a fresh `LzmaCore`.
                        // Reuse the existing instance — including its
                        // (up to 4 MiB) dictionary allocation — when the
                        // requested dictionary size matches, which is the
                        // common case for streams produced by this crate
                        // (every chunk is a full-reset chunk against a
                        // fixed block dictionary).
                        let props_byte = self.scratch[5];
                        let props = match Lzma2Props::parse(props_byte) {
                            Ok(p) => p,
                            Err(e) => return Err(self.poison(e)),
                        };
                        let dict_size = self.block_dict_size();
                        let direct = self.direct();
                        match self.lzma_core.as_mut() {
                            Some(core) if core.dict_capacity() == dict_size => {
                                core.reset_full(props);
                                if direct {
                                    // A window an earlier, filtered Block
                                    // left behind.
                                    core.release_window();
                                }
                            }
                            _ => {
                                self.lzma_core = Some(Box::new(LzmaCore::new(props, dict_size)));
                            }
                        }
                        self.last_props = props_byte;
                    } else if reset_bits == 0b10 {
                        // Props reset + state reset, dict carries over.
                        let props_byte = self.scratch[5];
                        let props = match Lzma2Props::parse(props_byte) {
                            Ok(p) => p,
                            Err(e) => return Err(self.poison(e)),
                        };
                        if self.lzma_core.is_none() {
                            // Must have had a prior full-reset chunk to
                            // carry a dict — but the first chunk in a block
                            // is required to be full-reset (we enforced
                            // that above), so this can only happen for
                            // a malformed stream that escaped that check.
                            return Err(self.poison(Error::Corrupt));
                        }
                        let core_ref = self.lzma_core.as_mut().unwrap();
                        core_ref.replace_props(props);
                        core_ref.reset_state();
                        self.last_props = props_byte;
                    } else if reset_bits == 0b01 {
                        // State reset only; properties and dict carry over.
                        // Sanity: bit 6 (`needs_props`) must be clear here.
                        let _ = needs_props;
                        if self.lzma_core.is_none() {
                            return Err(self.poison(Error::Corrupt));
                        }
                        self.lzma_core.as_mut().unwrap().reset_state();
                    } else {
                        // 00: continuation. The core must already exist.
                        if self.lzma_core.is_none() {
                            return Err(self.poison(Error::Corrupt));
                        }
                    }

                    self.expecting_block_first_chunk = false;
                    self.scratch.clear();
                    self.comp_buf.clear();
                    self.comp_produced = 0;
                    self.comp_range_ready = false;
                    self.scratch_want = 0;
                    self.phase = DecPhase::Lzma2CompBuffer;
                }
                DecPhase::Lzma2CompBuffer => {
                    // Pull up to comp_size compressed bytes into comp_buf.
                    let need = self.comp_size as usize - self.comp_buf.len();
                    let take = need.min(input.len() - consumed);
                    if take > 0 {
                        self.comp_buf
                            .extend_from_slice(&input[consumed..consumed + take]);
                        consumed += take;
                    }
                    let complete = self.comp_buf.len() == self.comp_size as usize;
                    // Decode as the bytes arrive, like liblzma, rather than
                    // waiting for the whole chunk: only packets that cannot
                    // run out of input partway, until the chunk is complete.
                    // At `finish` with the chunk cut short, decode what the
                    // bytes hold, so a truncated stream still yields every
                    // byte before the cut (as `xz -d` does).
                    let cut_short = !complete && self.finishing && consumed == input.len();
                    let margin = if complete || cut_short {
                        0
                    } else {
                        IN_REQUIRED
                    };
                    if self.direct() {
                        // Contiguous mode, plain LZMA2: the same, decoding
                        // into the caller's buffer instead of the window.
                        // What does not fit — possibly the rest of a match
                        // — is decoded by a later call, with a longer
                        // buffer.
                        let uncomp = self.comp_uncomp_size as usize;
                        let before = written;
                        let mut no_room = false;
                        if !self.comp_truncated {
                            let Some(core) = self.lzma_core.as_mut() else {
                                return Err(self.poison(Error::Corrupt));
                            };
                            if !self.comp_range_ready && (complete || self.comp_buf.len() >= 5) {
                                if let Err(e) = core.init_range(&self.comp_buf) {
                                    return Err(self.poison(e));
                                }
                                self.comp_range_ready = true;
                            }
                            if self.comp_range_ready {
                                let r = core.decode_contiguous(
                                    &self.comp_buf,
                                    output,
                                    &mut written,
                                    uncomp - self.comp_produced,
                                    margin,
                                );
                                let n = written - before;
                                self.comp_produced += n;
                                self.check.update(&output[before..written]);
                                self.block_uncompressed_seen += n as u64;
                                match r {
                                    Ok(()) => {
                                        no_room = self.comp_produced < uncomp
                                            && written == output.len()
                                            && core.can_continue(&self.comp_buf, margin);
                                    }
                                    Err(Error::UnexpectedEnd) if cut_short => {}
                                    Err(e) => return Err(self.poison(e)),
                                }
                            }
                            // (With no room the cut has not been reached.)
                            if cut_short && !no_room {
                                self.comp_truncated = true;
                            }
                        }
                        if complete && self.comp_produced == uncomp {
                            if let Some(core) = self.lzma_core.as_mut()
                                && let Err(e) = core.finish_chunk(&self.comp_buf)
                            {
                                return Err(self.poison(e));
                            }
                            self.block_compressed_seen += self.comp_size as u64;
                            self.scratch.clear();
                            self.scratch_want = 1;
                            self.phase = DecPhase::Lzma2Control;
                        } else if written == before {
                            // Wait for room, or for more input.
                            self.out_blocked = no_room;
                            return Ok(RawProgress {
                                consumed,
                                written,
                                done: false,
                            });
                        }
                        continue;
                    }
                    let before = self.comp_produced;
                    let uncomp = self.comp_uncomp_size as usize;
                    if !self.comp_truncated {
                        let Some(core) = self.lzma_core.as_mut() else {
                            return Err(self.poison(Error::Corrupt));
                        };
                        if !self.comp_range_ready && (complete || self.comp_buf.len() >= 5) {
                            if let Err(e) = core.init_range(&self.comp_buf) {
                                return Err(self.poison(e));
                            }
                            self.comp_range_ready = true;
                        }
                        if self.comp_range_ready {
                            // Into the window, where the bytes wait to be
                            // handed out (all of the chunk fits there).
                            // While the caller has room, in steps handed
                            // out right away, from the cache; then the
                            // rest of what the input holds, so that a
                            // corrupt packet in it fails this call as it
                            // would without the steps.
                            let unfiltered = self.filters.is_none();
                            loop {
                                let room = output.len() - written;
                                let step = if unfiltered && room > 0 {
                                    room.min(DECODE_STEP)
                                } else {
                                    usize::MAX
                                };
                                let left = uncomp - self.comp_produced;
                                let got = self.comp_produced;
                                let Some(core) = self.lzma_core.as_mut() else {
                                    return Err(self.poison(Error::Corrupt));
                                };
                                match core.decode_ahead(
                                    &self.comp_buf,
                                    left,
                                    margin,
                                    step,
                                    &mut self.comp_produced,
                                ) {
                                    Ok(()) => {}
                                    Err(Error::UnexpectedEnd) if cut_short => {}
                                    Err(e) => return Err(self.poison(e)),
                                }
                                if unfiltered {
                                    self.drain_window(output, &mut written);
                                }
                                if step >= left || self.comp_produced - got < step {
                                    break;
                                }
                            }
                        }
                        if cut_short {
                            self.comp_truncated = true;
                        }
                    }
                    if complete && self.comp_produced == uncomp {
                        // The chunk is decoded: its payload must end right
                        // where the range coder did, with nothing left over.
                        if let Some(core) = self.lzma_core.as_mut()
                            && let Err(e) = core.finish_chunk(&self.comp_buf)
                        {
                            return Err(self.poison(e));
                        }
                        self.block_compressed_seen += self.comp_size as u64;
                    } else if self.comp_produced == before {
                        // Nothing new to hand out: wait for more input.
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    self.phase = DecPhase::Lzma2CompDrain;
                }
                DecPhase::Lzma2CompDrain => {
                    let Some(core) = self.lzma_core.as_mut() else {
                        return Err(self.poison(Error::Corrupt));
                    };
                    if let Some(chain) = self.filters.as_mut() {
                        // Through the filters; the top of the loop drains.
                        while core.ahead() > 0 {
                            let src = core.peek_ahead(usize::MAX);
                            let n = src.len();
                            if let Err(e) = chain.push(src) {
                                return Err(self.poison(e));
                            }
                            core.take_ahead(n);
                        }
                    }
                    self.drain_window(output, &mut written);
                    let Some(core) = self.lzma_core.as_ref() else {
                        return Err(self.poison(Error::Corrupt));
                    };
                    if core.ahead() > 0 {
                        self.out_blocked = true;
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                    if self.comp_produced == self.comp_uncomp_size as usize
                        && self.comp_buf.len() == self.comp_size as usize
                    {
                        // Chunk done; back to control byte parsing.
                        self.scratch.clear();
                        self.scratch_want = 1;
                        self.phase = DecPhase::Lzma2Control;
                    } else {
                        // Decoded so far is out; more of the chunk to come.
                        self.phase = DecPhase::Lzma2CompBuffer;
                    }
                }
                DecPhase::Lzma2Data => {
                    if self.filters.is_some() && self.chunk_remaining > 0 && consumed < input.len()
                    {
                        // Through the filters; the top of the loop drains.
                        // A chunk is at most 64 KiB, so this stays bounded.
                        let take = self.chunk_remaining.min(input.len() - consumed);
                        let src = &input[consumed..consumed + take];
                        self.feed_uncompressed_dict(src);
                        if let Some(chain) = self.filters.as_mut()
                            && let Err(e) = chain.push(src)
                        {
                            return Err(self.poison(e));
                        }
                        self.block_compressed_seen += take as u64;
                        self.chunk_remaining -= take;
                        consumed += take;
                    }
                    while self.chunk_remaining > 0
                        && consumed < input.len()
                        && written < output.len()
                    {
                        let take = self
                            .chunk_remaining
                            .min(input.len() - consumed)
                            .min(output.len() - written);
                        let src = &input[consumed..consumed + take];
                        output[written..written + take].copy_from_slice(src);
                        self.check.update(src);
                        // Feed the raw bytes into the LZ dictionary so a later
                        // dictionary-continuing compressed chunk (`0xC0`) can
                        // back-reference them.
                        self.feed_uncompressed_dict(src);
                        self.block_compressed_seen += take as u64;
                        self.block_uncompressed_seen += take as u64;
                        self.chunk_remaining -= take;
                        consumed += take;
                        written += take;
                    }
                    if self.chunk_remaining == 0 {
                        self.scratch.clear();
                        self.scratch_want = 1;
                        self.phase = DecPhase::Lzma2Control;
                    } else {
                        self.out_blocked = consumed < input.len();
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                DecPhase::BlockPadding => {
                    // All of the Block's output has been handed over (the
                    // filters' tail included: it is drained at the top of
                    // the loop), so its size is final.
                    if self
                        .block_uncompressed_declared
                        .is_some_and(|n| n != self.block_uncompressed_seen)
                    {
                        return Err(self.poison(Error::Corrupt));
                    }
                    if self.scratch_want == 0 {
                        // No padding to skip; proceed to check.
                        self.scratch.clear();
                        self.scratch_want = self.check_size();
                        self.phase = DecPhase::BlockCheck;
                    } else if self.fill_scratch(input, &mut consumed) {
                        if self.scratch.iter().any(|&b| b != 0) {
                            return Err(self.poison(Error::Corrupt));
                        }
                        self.scratch.clear();
                        self.scratch_want = self.check_size();
                        self.phase = DecPhase::BlockCheck;
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                DecPhase::BlockCheck => {
                    if self.scratch_want == 0 {
                        // No check; just record and proceed.
                        let unpadded_size = self.block_header_size_seen
                            + self.block_compressed_seen
                            + self.check_size() as u64;
                        self.blocks
                            .push((unpadded_size, self.block_uncompressed_seen));
                        self.filters = None;
                        self.scratch.clear();
                        self.scratch_want = 1;
                        self.phase = DecPhase::BlockOrIndex;
                    } else if self.fill_scratch(input, &mut consumed) {
                        if !self.check.matches(&self.scratch) {
                            return Err(self.poison(Error::ChecksumMismatch));
                        }
                        let unpadded_size = self.block_header_size_seen
                            + self.block_compressed_seen
                            + self.check_size() as u64;
                        self.blocks
                            .push((unpadded_size, self.block_uncompressed_seen));
                        self.filters = None;
                        self.scratch.clear();
                        self.scratch_want = 1;
                        self.phase = DecPhase::BlockOrIndex;
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                DecPhase::Index => {
                    // After the index indicator (already in `index_buf`):
                    // the NumRecords varint, two varints per record, padding
                    // to a multiple of four, then a CRC32 over all of it.
                    //
                    // `index_buf` takes only the bytes the element being
                    // parsed can still use — one at a time inside a varint,
                    // whose length is not known up front — so it never
                    // holds more than the Index itself, and the Index can
                    // be no longer than the Blocks decoded allow: NumRecords
                    // must equal their number (checked as soon as it is
                    // read) and a record is at most 18 bytes. Input that
                    // merely claims to be an Index is rejected instead of
                    // buffered.

                    // Drive the state machine until either we run out of
                    // bytes or we transition to StreamFooter.
                    loop {
                        if self.index_records_remaining == u64::MAX {
                            // NumRecords still to parse, starting at offset 1.
                            let mut p = self.index_pos;
                            match varint_decode(&self.index_buf, &mut p) {
                                Ok(Some(n)) => {
                                    // One Record per Block decoded. Checking
                                    // here, not after the Records, is what
                                    // bounds the Index: nothing more is read
                                    // on the word of an attacker-controlled
                                    // count (up to 2^63).
                                    if n != self.blocks.len() as u64 {
                                        return Err(self.poison(Error::Corrupt));
                                    }
                                    self.index_records_total = n;
                                    self.index_records_remaining = n.saturating_mul(2);
                                    self.index_pos = p;
                                }
                                Ok(None) => {
                                    if !self.index_take(input, &mut consumed, 1) {
                                        break; // need more bytes
                                    }
                                }
                                Err(e) => return Err(self.poison(e)),
                            }
                        } else if self.index_records_remaining > 0 {
                            let mut p = self.index_pos;
                            match varint_decode(&self.index_buf, &mut p) {
                                Ok(Some(_v)) => {
                                    self.index_pos = p;
                                    self.index_records_remaining -= 1;
                                }
                                Ok(None) => {
                                    if !self.index_take(input, &mut consumed, 1) {
                                        break;
                                    }
                                }
                                Err(e) => return Err(self.poison(e)),
                            }
                        } else {
                            // Records done. Need padding + CRC.
                            let body_len_so_far = self.index_pos;
                            let pad = (4 - (body_len_so_far % 4)) % 4;
                            let need_total = body_len_so_far + pad + 4;
                            if self.index_buf.len() < need_total {
                                let want = need_total - self.index_buf.len();
                                if !self.index_take(input, &mut consumed, want) {
                                    break;
                                }
                                continue;
                            }
                            for &b in &self.index_buf[body_len_so_far..body_len_so_far + pad] {
                                if b != 0 {
                                    return Err(self.poison(Error::Corrupt));
                                }
                            }
                            let crc_off = body_len_so_far + pad;
                            let stored = u32::from_le_bytes([
                                self.index_buf[crc_off],
                                self.index_buf[crc_off + 1],
                                self.index_buf[crc_off + 2],
                                self.index_buf[crc_off + 3],
                            ]);
                            if stored != crc32(&self.index_buf[..crc_off]) {
                                return Err(self.poison(Error::ChecksumMismatch));
                            }
                            if self.blocks.len() as u64 != self.index_records_total {
                                return Err(self.poison(Error::Corrupt));
                            }
                            let blocks_snapshot: Vec<(u64, u64)> = self.blocks.clone();
                            let mut p = 1usize;
                            let _n = match varint_decode(&self.index_buf, &mut p)? {
                                Some(n) => n,
                                None => return Err(self.poison(Error::Corrupt)),
                            };
                            for &(blk_unpadded, blk_uncompressed) in &blocks_snapshot {
                                let unpadded = match varint_decode(&self.index_buf, &mut p)? {
                                    Some(v) => v,
                                    None => return Err(self.poison(Error::Corrupt)),
                                };
                                let uncompressed = match varint_decode(&self.index_buf, &mut p)? {
                                    Some(v) => v,
                                    None => return Err(self.poison(Error::Corrupt)),
                                };
                                if unpadded != blk_unpadded || uncompressed != blk_uncompressed {
                                    return Err(self.poison(Error::TrailerMismatch));
                                }
                            }
                            // Index size for the Stream Footer's Backward
                            // Size cross-check.
                            let index_size = need_total as u32;
                            // Stash; we re-use `block_header_size` after
                            // blocks have been processed.
                            self.block_header_size = index_size as usize;
                            // Nothing past the Index was taken: the Stream
                            // Footer and whatever follows are still in
                            // `input`.
                            debug_assert_eq!(self.index_buf.len(), need_total);
                            self.index_buf = Vec::new();
                            self.scratch.clear();
                            self.scratch_want = 12;
                            self.phase = DecPhase::StreamFooter;
                            break;
                        }
                    }
                }
                DecPhase::StreamFooter => {
                    if self.fill_scratch(input, &mut consumed) {
                        let s = &self.scratch[..];
                        let crc_stored = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                        if crc_stored != crc32(&s[4..10]) {
                            return Err(self.poison(Error::ChecksumMismatch));
                        }
                        let back = u32::from_le_bytes([s[4], s[5], s[6], s[7]]);
                        let want_back = (self.block_header_size as u32 / 4) - 1;
                        if back != want_back {
                            return Err(self.poison(Error::TrailerMismatch));
                        }
                        if s[8] != STREAM_FLAGS[0] || s[9] != self.check_id {
                            return Err(self.poison(Error::Corrupt));
                        }
                        if s[10] != FOOTER_MAGIC[0] || s[11] != FOOTER_MAGIC[1] {
                            return Err(self.poison(Error::BadHeader));
                        }
                        self.scratch.clear();
                        self.stream_padding = 0;
                        self.phase = DecPhase::StreamPadding;
                    } else {
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    }
                }
                DecPhase::StreamPadding => {
                    // `scratch` holds the start of a following Stream Header's
                    // magic when an earlier call ended inside it; padding can
                    // only come before that.
                    if self.scratch.is_empty() {
                        while consumed < input.len() && input[consumed] == 0x00 {
                            self.stream_padding = (self.stream_padding + 1) % 4;
                            consumed += 1;
                        }
                    }
                    if consumed >= input.len() {
                        if !self.finishing {
                            // Another Stream or more padding may still come;
                            // `finish` settles it.
                            return Ok(RawProgress {
                                consumed,
                                written,
                                done: false,
                            });
                        }
                        if self.stream_padding != 0 {
                            return Err(self.poison(Error::Corrupt));
                        }
                        // Nothing (or a partial magic, which is not a
                        // Stream) follows: the Streams are over.
                        self.scratch.clear();
                        self.lzma_core = None;
                        self.phase = DecPhase::Done;
                        continue;
                    }
                    // A non-zero byte ends the padding, which the spec
                    // requires to be a multiple of four bytes.
                    if self.stream_padding != 0 {
                        return Err(self.poison(Error::Corrupt));
                    }
                    let mut i = consumed;
                    while self.scratch.len() < STREAM_MAGIC.len() && i < input.len() {
                        if input[i] != STREAM_MAGIC[self.scratch.len()] {
                            break;
                        }
                        self.scratch.push(input[i]);
                        i += 1;
                    }
                    if self.scratch.len() == STREAM_MAGIC.len() {
                        // Another Stream: parse its header; the per-Stream
                        // state (blocks for the Index cross-check, check ID)
                        // starts afresh.
                        consumed = i;
                        self.blocks.clear();
                        self.scratch_want = 12;
                        self.phase = DecPhase::StreamHeader;
                    } else if i == input.len() {
                        // So far a magic prefix; wait for the rest.
                        consumed = i;
                        return Ok(RawProgress {
                            consumed,
                            written,
                            done: false,
                        });
                    } else {
                        // Not xz data: the Streams are over. Hand back the
                        // bytes this call matched against the magic (an
                        // earlier call's had already been buffered), so the
                        // caller sees where the xz data stops.
                        self.scratch.clear();
                        self.lzma_core = None;
                        self.phase = DecPhase::Done;
                        continue;
                    }
                }
                DecPhase::Done => {
                    // Terminal: the Streams are over and the bytes after them
                    // (if any) are not ours. Report completion so the bridge
                    // yields StreamEnd, leaving those bytes unconsumed.
                    // Reporting `false` left a caller that hands over trailing
                    // bytes getting `OutputFull` with nothing consumed and
                    // nothing written, spinning on unchanged state.
                    return Ok(RawProgress {
                        consumed,
                        written,
                        done: true,
                    });
                }
            }

            if consumed == init_c && written == init_w && self.phase == init_phase {
                return Ok(RawProgress {
                    consumed,
                    written,
                    done: false,
                });
            }
        }
    }
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        self.mode.enter_streaming()?;
        self.run(input, output, 0)
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        self.mode.enter_streaming()?;
        self.finishing = true;
        let empty: [u8; 0] = [];
        let p = self.run(&empty, output, 0)?;
        if matches!(self.phase, DecPhase::Done) {
            Ok(RawProgress {
                consumed: 0,
                written: p.written,
                done: true,
            })
        } else if output.is_empty() || p.written > 0 {
            // Decoded bytes may still be waiting (a whole LZMA2 chunk can
            // be up to 2 MiB): `finish` must stay drainable, so report "not
            // done" and let the caller drain and call again. Failing here
            // threw away bytes already written to `output` this call; the
            // truncation is reported by the first call with nothing left
            // to hand over.
            Ok(RawProgress {
                consumed: 0,
                written: p.written,
                done: false,
            })
        } else {
            // Not done, nothing left to hand over, and no input to advance
            // with: the stream is truncated.
            Err(self.poison(Error::UnexpectedEnd))
        }
    }

    fn raw_reset(&mut self) {
        *self = Self::with_config(DecoderConfig::with_max_dict_size(self.max_dict_size));
    }
}

/// See the [module docs](self#contiguous-output).
///
/// [`DecoderConfig::max_dict_size`] is not applied to the Blocks decoded
/// straight into `output` (plain LZMA2): no window is allocated for them.
impl ContiguousDecoder for Decoder {
    fn decode_contiguous(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        filled: usize,
    ) -> Result<(Progress, Status), Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        self.mode.enter_contiguous(output.len(), filled)?;
        // Any error is final here: the caller cannot know how much of
        // `output` the failed call wrote, so nothing can follow it.
        let p = match self.run(input, output, filled) {
            Ok(p) => p,
            Err(e) => return Err(self.poison(e)),
        };
        let written = p.written - filled;
        self.mode.advance(written);
        let status = if p.done {
            Status::StreamEnd
        } else if self.out_blocked || p.consumed < input.len() {
            Status::OutputFull
        } else {
            Status::InputEmpty
        };
        Ok((
            Progress {
                consumed: p.consumed,
                written,
            },
            status,
        ))
    }

    fn finish_contiguous(
        &mut self,
        output: &mut [u8],
        filled: usize,
    ) -> Result<(Progress, Status), Error> {
        if self.poisoned {
            return Err(Error::Corrupt);
        }
        self.mode.enter_contiguous(output.len(), filled)?;
        self.finishing = true;
        let p = match self.run(&[], output, filled) {
            Ok(p) => p,
            Err(e) => return Err(self.poison(e)),
        };
        let written = p.written - filled;
        self.mode.advance(written);
        let status = if matches!(self.phase, DecPhase::Done) {
            Status::StreamEnd
        } else if self.out_blocked || written > 0 {
            // More is waiting for room in `output`; or this call still
            // wrote something, which an error would throw away: like
            // `finish`, leave reporting the truncation to the next call,
            // the first with nothing to hand over.
            Status::OutputFull
        } else {
            // Not done, nothing left to hand over, and no input to advance
            // with: the stream is truncated.
            return Err(self.poison(Error::UnexpectedEnd));
        };
        Ok((
            Progress {
                consumed: 0,
                written,
            },
            status,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lzma2_internal::lzma2_decoder::test_stats;
    use crate::traits::Decoder as _;
    use alloc::vec;

    /// Stream Header (no Check) + a Block Header declaring LZMA2 with the
    /// given dictionary-size flag, ready for LZMA2 chunks to be appended.
    fn stream_prefix(dict_flag: u8) -> Vec<u8> {
        let mut s = vec![0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00, 0x00, 0x00];
        let c = crc32(&s[6..8]);
        s.extend_from_slice(&c.to_le_bytes());
        let mut bh = vec![0x02, 0x00, 0x21, 0x01, dict_flag, 0, 0, 0];
        let c = crc32(&bh);
        bh.extend_from_slice(&c.to_le_bytes());
        s.extend_from_slice(&bh);
        s
    }

    /// Feed all of `s`, returning the number of bytes decoded.
    fn decode_counting(s: &[u8]) -> usize {
        let mut dec = Decoder::new();
        let mut out = vec![0u8; 1 << 12];
        let (mut pos, mut total) = (0, 0);
        while pos < s.len() {
            let (p, _) = dec.decode(&s[pos..], &mut out).unwrap();
            pos += p.consumed;
            total += p.written;
            assert!(p.consumed != 0 || p.written != 0, "no progress");
        }
        total
    }

    /// Every `0x01` chunk used to drop the LZMA core and build a new one,
    /// allocating and zeroing the Block's whole declared dictionary (24 MiB
    /// here) for each 4 bytes of input.
    #[test]
    fn dict_reset_chunks_do_not_reallocate_the_dictionary() {
        let mut s = stream_prefix(25);
        for i in 0..2500u32 {
            s.extend_from_slice(&[0x01, 0x00, 0x00, i as u8]);
        }
        test_stats::reset();
        assert_eq!(decode_counting(&s), 2500);
        assert!(
            test_stats::cores_built() <= 1,
            "{}",
            test_stats::cores_built()
        );
        // 2500 bytes of output need nowhere near the declared 24 MiB.
        assert!(
            test_stats::dict_bytes() <= 1 << 16,
            "{}",
            test_stats::dict_bytes()
        );
    }

    /// The core (and its dictionary) used to be dropped at the end of every
    /// Block and rebuilt for the next one.
    #[test]
    fn core_is_kept_across_blocks() {
        let mut s = stream_prefix(25);
        s.truncate(12);
        for i in 0..200u32 {
            // Block Header, one 1-byte chunk, end marker, 3 bytes of Block
            // Padding (12 + 5 = 17), no Check.
            s.extend_from_slice(&stream_prefix(25)[12..]);
            s.extend_from_slice(&[0x01, 0x00, 0x00, i as u8, 0x00, 0, 0, 0]);
        }
        test_stats::reset();
        assert_eq!(decode_counting(&s), 200);
        assert!(
            test_stats::cores_built() <= 1,
            "{}",
            test_stats::cores_built()
        );
        assert!(
            test_stats::dict_bytes() <= 1 << 16,
            "{}",
            test_stats::dict_bytes()
        );
    }

    /// `data` as the encoder writes it, with the Block Header changed to
    /// declare the given LZMA2 dictionary-size flag.
    fn encode_declaring(data: &[u8], dict_flag: u8) -> Vec<u8> {
        use crate::traits::Encoder as _;
        let mut enc = Encoder::new();
        let mut s = vec![0u8; data.len() + 4096];
        let (p, _) = enc.encode(data, &mut s).unwrap();
        let (q, status) = enc.finish(&mut s[p.written..]).unwrap();
        assert_eq!((p.consumed, status), (data.len(), Status::StreamEnd));
        s.truncate(p.written + q.written);
        // Block Header: size, flags, LZMA2 ID, properties size, dict flag.
        assert_eq!(s[12..17], [0x02, 0x00, 0x21, 0x01, LZMA2_DICT_FLAG]);
        s[16] = dict_flag;
        let c = crc32(&s[12..20]);
        s[20..24].copy_from_slice(&c.to_le_bytes());
        s
    }

    /// Compressible data with matches near and far, and a stretch the
    /// encoder stores uncompressed.
    fn sample(len: usize) -> Vec<u8> {
        let mut x = 0x9E37_79B9u32;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    (x >> 24) as u8
                })
                .collect()
        };
        let mut v = Vec::with_capacity(len);
        let seed = noise(3000);
        let mut round = 0;
        while v.len() < len {
            v.extend_from_slice(&seed[round * 37 % 700..]);
            v.extend_from_slice(b"contiguous contiguous contiguous ");
            if round == 3 {
                v.extend_from_slice(&noise(70_000));
            }
            round += 1;
        }
        v.truncate(len);
        v
    }

    /// In contiguous mode the caller's buffer is the dictionary of a plain
    /// LZMA2 Block: none is allocated, however large the one declared and
    /// however much is decoded.
    #[test]
    fn contiguous_mode_allocates_no_dictionary() {
        let data = sample(300_000);
        // 30: a 128 MiB dictionary.
        let s = encode_declaring(&data, 30);

        // The streaming mode keeps a window as large as what it decoded.
        test_stats::reset();
        let mut dec = Decoder::new();
        let mut out = vec![0u8; data.len() + 1];
        let (p, _) = dec.decode(&s, &mut out).unwrap();
        assert!(out[..p.written] == data);
        assert!(test_stats::dict_bytes() >= data.len() as u64);

        test_stats::reset();
        let mut dec = Decoder::new();
        let mut out = vec![0u8; data.len()];
        let (p, status) = dec.decode_contiguous(&s, &mut out, 0).unwrap();
        assert_eq!((p.consumed, status), (s.len(), Status::InputEmpty));
        assert!(out[..p.written] == data);
        let end = dec.finish_contiguous(&mut out, p.written);
        assert_eq!(end, Ok((Progress::default(), Status::StreamEnd)));
        assert_eq!(test_stats::dict_bytes(), 0);
        assert_eq!(test_stats::cores_built(), 1);
    }

    /// A Block with a filter before LZMA2 is the one case where the
    /// contiguous mode needs a window — for that Block only: a plain Block
    /// after it gives the window back and allocates none.
    #[test]
    fn contiguous_mode_keeps_a_window_only_for_filtered_blocks() {
        // `printf 'abcdabcdabcd' | xz --delta=dist=4 --lzma2 --check=crc32`
        const DELTA4_XZ: [u8; 76] = [
            0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00, 0x00, 0x01, 0x69, 0x22, 0xde, 0x36, 0x04, 0xc1,
            0x12, 0x0c, 0x03, 0x01, 0x03, 0x21, 0x01, 0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x7f, 0x9f, 0x62, 0x18, 0xe0, 0x00, 0x0b, 0x00, 0x0a, 0x5d, 0x00, 0x30, 0x98, 0x88,
            0x98, 0x39, 0xa0, 0xa0, 0x60, 0x80, 0x00, 0x00, 0x00, 0x00, 0xb7, 0xe5, 0xb9, 0xd5,
            0x00, 0x01, 0x2a, 0x0c, 0x28, 0x35, 0x5b, 0x46, 0x90, 0x42, 0x99, 0x0d, 0x01, 0x00,
            0x00, 0x00, 0x00, 0x01, 0x59, 0x5a,
        ];
        let data = sample(100_000);
        // Both Streams declare an 8 MiB dictionary (0x16), so that the
        // second reuses the first one's core.
        let plain = encode_declaring(&data, 0x16);
        let s = [&DELTA4_XZ[..], &plain[..]].concat();
        let want = [&b"abcdabcdabcd"[..], &data[..]].concat();

        test_stats::reset();
        let mut dec = Decoder::new();
        let mut out = vec![0u8; want.len()];
        let (p, status) = dec.decode_contiguous(&s, &mut out, 0).unwrap();
        assert_eq!((p.consumed, status), (s.len(), Status::InputEmpty));
        assert!(out[..p.written] == want);
        // The filtered Block's 12 bytes took one small step of window; the
        // 100 kB after it took nothing.
        assert_eq!(test_stats::cores_built(), 1);
        assert!(
            test_stats::dict_bytes() > 0 && test_stats::dict_bytes() <= 4096,
            "{}",
            test_stats::dict_bytes()
        );
        let core = dec.lzma_core.as_ref().unwrap();
        assert_eq!(core.window_allocated(), 0);
    }

    /// A Block declaring a dictionary above 128 MiB used to be decoded with
    /// a 128 MiB window — and distance bound, so that a valid match
    /// reaching further back was "corrupt". Now the declared size is the
    /// bound, and the window is a budget: over `max_dict_size` the Block is
    /// `Unsupported` as soon as its header is read; with the limit raised
    /// it decodes (the window growing with the output, not the
    /// declaration); and the contiguous mode, which has no window, decodes
    /// it under any limit.
    #[test]
    fn dictionary_size_is_a_budget_not_a_distance_clamp() {
        let data = sample(100_000);
        // 31: 192 MiB; 36: 1 GiB; 40: 4 GiB − 1.
        for (flag, size) in [(31u8, 192u64 << 20), (36, 1 << 30), (40, u32::MAX as u64)] {
            let s = encode_declaring(&data, flag);
            let mut out = vec![0u8; data.len() + 1];

            // Stream Header + Block Header are enough to refuse it.
            let mut dec = Decoder::new();
            assert_eq!(dec.decode(&s[..24], &mut out), Err(Error::Unsupported));
            let just_under = DecoderConfig::with_max_dict_size(size - 1);
            let mut dec = Decoder::with_config(just_under);
            assert_eq!(dec.decode(&s, &mut out), Err(Error::Unsupported));

            if size <= MAX_DICT_SIZE {
                test_stats::reset();
                let mut dec = Decoder::with_config(DecoderConfig::with_max_dict_size(size));
                assert_eq!(dec.max_dict_size(), size);
                let (p, _) = dec.decode(&s, &mut out).unwrap();
                assert!(out[..p.written] == data, "flag {flag}");
                // The window grew with the 100 kB decoded, no further.
                let grown = test_stats::dict_bytes();
                assert!(grown >= data.len() as u64 && grown <= 1 << 20, "{grown}");
                // The distance bound is the declared size.
                let core = dec.lzma_core.as_ref().unwrap();
                assert_eq!(core.dict_capacity() as u64, size);
                // `reset` keeps the limit.
                dec.reset();
                assert_eq!(dec.max_dict_size(), size);
                let (p, _) = dec.decode(&s, &mut out).unwrap();
                assert!(out[..p.written] == data);
            }

            // Contiguous: no window, so no limit — and the true bound.
            test_stats::reset();
            let mut dec = Decoder::new();
            let (p, status) = dec.decode_contiguous(&s, &mut out, 0).unwrap();
            assert_eq!((p.consumed, status), (s.len(), Status::InputEmpty));
            assert!(out[..p.written] == data, "flag {flag}");
            assert_eq!(test_stats::dict_bytes(), 0);
            let core = dec.lzma_core.as_ref().unwrap();
            assert_eq!(core.dict_capacity() as u64, size);
        }

        // Exactly the default limit is still accepted.
        let s = encode_declaring(&data, 30);
        let mut out = vec![0u8; data.len() + 1];
        let (p, _) = Decoder::new().decode(&s, &mut out).unwrap();
        assert!(out[..p.written] == data);
        assert_eq!(Decoder::new().max_dict_size(), DEFAULT_MAX_DICT_SIZE);
        // Limits out of range are brought into it.
        let tiny = Decoder::with_config(DecoderConfig::with_max_dict_size(0));
        assert_eq!(tiny.max_dict_size(), 4096);
        let huge = Decoder::with_config(DecoderConfig::with_max_dict_size(u64::MAX));
        assert_eq!(huge.max_dict_size(), MAX_DICT_SIZE);
    }

    /// In contiguous mode a Block with a filter before LZMA2 does keep a
    /// window, so the limit holds for it there too.
    #[test]
    fn contiguous_mode_applies_the_limit_to_filtered_blocks() {
        // `printf 'abcdabcdabcd' | xz --delta=dist=4 --lzma2 --check=crc32`
        let mut s = [
            0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00, 0x00, 0x01, 0x69, 0x22, 0xde, 0x36, 0x04, 0xc1,
            0x12, 0x0c, 0x03, 0x01, 0x03, 0x21, 0x01, 0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x7f, 0x9f, 0x62, 0x18, 0xe0, 0x00, 0x0b, 0x00, 0x0a, 0x5d, 0x00, 0x30, 0x98, 0x88,
            0x98, 0x39, 0xa0, 0xa0, 0x60, 0x80, 0x00, 0x00, 0x00, 0x00, 0xb7, 0xe5, 0xb9, 0xd5,
            0x00, 0x01, 0x2a, 0x0c, 0x28, 0x35, 0x5b, 0x46, 0x90, 0x42, 0x99, 0x0d, 0x01, 0x00,
            0x00, 0x00, 0x00, 0x01, 0x59, 0x5a,
        ];
        // Declare a 1 GiB dictionary (36) instead of 8 MiB (0x16).
        assert_eq!(s[19..22], [0x21, 0x01, 0x16]);
        s[21] = 36;
        let c = crc32(&s[12..28]);
        s[28..32].copy_from_slice(&c.to_le_bytes());

        let mut out = [0u8; 12];
        let mut dec = Decoder::new();
        assert_eq!(
            dec.decode_contiguous(&s, &mut out, 0),
            Err(Error::Unsupported)
        );
        test_stats::reset();
        let mut dec = Decoder::with_config(DecoderConfig::with_max_dict_size(1 << 30));
        let (p, _) = dec.decode_contiguous(&s, &mut out, 0).unwrap();
        assert_eq!(&out[..p.written], b"abcdabcdabcd");
        assert!(test_stats::dict_bytes() <= 4096);
    }
}
