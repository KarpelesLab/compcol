//! RFC 1952 gzip container around RFC 1951 deflate.
//!
//! Wire format:
//! ```text
//! +---+---+---+---+---+---+---+---+---+---+---== ... ==---+---+---+---+---+---+---+---+---+
//! |1F |8B |CM |FLG|    MTIME      |XFL|OS |  optional |    deflate    |    CRC-32     |   ISIZE   |
//! +---+---+---+---+---+---+---+---+---+---+---== ... ==---+---+---+---+---+---+---+---+---+
//! ```
//! Fixed 10-byte header followed by optional fields gated by FLG bits:
//!   FEXTRA (bit 2)   — 2-byte XLEN + XLEN bytes
//!   FNAME  (bit 3)   — NUL-terminated filename
//!   FCOMMENT (bit 4) — NUL-terminated comment
//!   FHCRC  (bit 1)   — 2-byte header CRC16 (low 16 bits of CRC-32)
//! Then deflate, then 8-byte trailer (little-endian CRC-32 of original data +
//! ISIZE = uncompressed length mod 2^32).
//!
//! v1 limitations:
//! - Decoder ignores MTIME/XFL/OS and any optional metadata; it parses but
//!   doesn't expose the filename or comment.
//! - Encoder always emits a minimal 10-byte header (FLG = 0); the XFL byte
//!   is filled in from the level (and strategy) per RFC 1952 §2.3.1.
//! - Multi-member streams (RFC 1952 §2.2, produced by `cat a.gz b.gz`,
//!   `logrotate`, etc.) are decoded as one: the decoder restarts at the
//!   header phase whenever another member follows a trailer. Any other
//!   byte after a trailer ends the stream (`StreamEnd`), leaving the
//!   trailing bytes unconsumed. Since only the next byte tells, `decode`
//!   cannot report `StreamEnd` right at the end of the input; `finish`
//!   does.
//!   `Decoder::new().with_multi_member(false)` stops after the first
//!   member instead and reports `StreamEnd` right after its trailer.
//! - The decoder checks the optional header CRC (FHCRC) and fails with
//!   `ChecksumMismatch` when it is wrong.
//! - The decoder never counts bytes after the last trailer as consumed, and
//!   `Decoder::decode_block` stops at deflate block boundaries like zlib's
//!   `inflate(Z_BLOCK)`.
//!
//! With the `embed` feature, `Encoder` and `Decoder` are the allocation-free
//! variants instead, alongside one-shot `decompress`, `decompressed_len` and
//! `compress` functions; see `compcol::embed` for what differs (no sync
//! flush, a fixed ratio).

#[cfg(not(feature = "embed"))]
mod full;
#[cfg(not(feature = "embed"))]
pub use full::{Decoder, Encoder};

#[cfg(feature = "embed")]
mod embed;
#[cfg(feature = "embed")]
pub use embed::{
    BlockEncoder, Decoder, Encoder, WindowedDecoder, compress, decompress, decompressed_len,
};

pub use crate::checksum::Crc32;
use crate::traits::Algorithm;

/// Tunables for the gzip encoder.
///
/// `level` is forwarded to the inner deflate encoder, and also surfaces in
/// the emitted gzip header's XFL (extra-flags) byte: per RFC 1952 §2.3.1,
/// XFL=2 advertises "maximum compression / slowest algorithm" (level 9),
/// XFL=4 advertises "fastest algorithm" (levels 0 and 1), and any other
/// level uses XFL=0.
///
/// The default of `6` matches gzip(1) and zlib's default. Level `0` stores
/// the data uncompressed; values above `9` act as `9`. For strategy, window
/// bits and memory level use `Encoder::with_deflate_config` in the standard
/// build.
///
/// The allocation-free `embed` encoder accepts the level for compatibility
/// but always uses fixed Huffman codes and XFL=0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderConfig {
    /// Compression level in `0..=9` (`0` = stored blocks only). Higher =
    /// smaller output, slower encode.
    pub level: u8,
}

impl EncoderConfig {
    /// Select a compression level. The standard encoder treats levels above
    /// 9 as 9 and uses stored blocks for level 0.
    pub const fn new(level: u8) -> Self {
        Self { level }
    }
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self::new(6)
    }
}

/// Zero-sized marker type implementing [`Algorithm`] for gzip.
#[derive(Debug, Clone, Copy, Default)]
pub struct Gzip;

impl Algorithm for Gzip {
    const NAME: &'static str = "gzip";
    type Encoder = Encoder;
    type Decoder = Decoder;
    type EncoderConfig = EncoderConfig;
    type DecoderConfig = ();

    fn encoder_with(c: Self::EncoderConfig) -> Encoder {
        Encoder::with_config(c)
    }
    fn decoder_with(_: ()) -> Decoder {
        Decoder::new()
    }
}
