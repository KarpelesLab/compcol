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
//! The encoder writes a ten-byte header by default. Set the original
//! filename (FNAME) before writing the first byte of the stream.
//!
//! ```
//! use compcol::gzip::{Encoder, EncoderConfig};
//!
//! let mut encoder = Encoder::with_config(EncoderConfig::new(9));
//! encoder.set_filename("report.csv")?;
//! # Ok::<(), compcol::Error>(())
//! ```
//!
//! ## Decoder behavior in the standard build
//!
//! - Decoder ignores MTIME/XFL/OS and any optional metadata; it parses but
//!   doesn't expose the filename or comment.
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

const MAGIC_ID1: u8 = 0x1F;
const MAGIC_ID2: u8 = 0x8B;
const CM_DEFLATE: u8 = 0x08;

const FNAME: u8 = 1 << 3;

// MTIME = 0, XFL = 0, OS = unknown. The standard encoder sets XFL from
// the compression parameters. Both encoders add FNAME on demand.
pub(crate) const HEADER: [u8; 10] = [MAGIC_ID1, MAGIC_ID2, CM_DEFLATE, 0, 0, 0, 0, 0, 0, 0xff];

/// Read one byte of the fixed header or the optional NUL-terminated name.
/// The cursor can resume anywhere, including just before the terminator.
pub(crate) fn header_byte(fixed: &[u8], name: &[u8], index: usize) -> Option<u8> {
    if index == 3 && !name.is_empty() {
        return Some(FNAME);
    }
    if index < fixed.len() || name.is_empty() {
        return fixed.get(index).copied();
    }
    let i = index - fixed.len();
    if i == name.len() {
        Some(0)
    } else {
        name.get(i).copied()
    }
}

pub(crate) fn check_filename(name: &[u8], header_idx: usize) -> Result<(), crate::Error> {
    if header_idx != 0 {
        return Err(crate::Error::Unsupported);
    }
    if name.contains(&0) {
        return Err(crate::Error::BadHeader);
    }
    Ok(())
}

/// Tunables for the gzip encoder.
///
/// `level` is forwarded to the inner deflate encoder, and also surfaces in
/// the emitted gzip header's XFL (extra-flags) byte: per RFC 1952 §2.3.1,
/// XFL=2 advertises "maximum compression / slowest algorithm" (level 9),
/// XFL=4 advertises "fastest algorithm" (levels 0 and 1), and any other
/// level uses XFL=0.
///
/// The default of `6` matches gzip(1) and zlib's default. Level `0` stores
/// the data uncompressed. Values above `9` act as `9`. For strategy, window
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
