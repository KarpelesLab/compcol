//! RAR 3.x (2002-2013) — LZ77 + Huffman path — **decoder only**.
//!
//! ## Encoder is permanently unsupported
//!
//! RARLAB's unRAR license explicitly forbids using its source code to
//! reconstruct the RAR compression algorithm. Even clean-room
//! implementations of RAR decoders (libarchive, The Unarchiver, unarr)
//! ship decoder-only for that reason. The encoder in this module returns
//! [`Error::Unsupported`] from every method, permanently.
//!
//! ## What the decoder does
//!
//! RAR3 streams use one of two compression methods at the block level:
//!
//! 1. **LZ77 + Huffman** — five canonical Huffman codes drive a sliding-window
//!    LZ77 with a 4-deep repeat-offset buffer. This is the vast majority of
//!    real-world RAR3 archives.
//! 2. **PPMd-II** — an Order-N context-mixed arithmetic coder. Used by some
//!    text-heavy archives and `-m5` (best compression) runs.
//!
//! This build implements the **LZ77 + Huffman path** in full, including the
//! in-band standard filters WinRAR declares via main symbol 257 or PPMd
//! escape code 3 (Delta and x86 E8/E8E9, recognized by bytecode fingerprint
//! and run natively — no RarVM interpreter; unknown programs are refused),
//! **PPMd-II variant H** blocks (the full PPMII model in [`crate::ppmd`],
//! driven by the RAR range decoder with the RAR literal/match/end-of-data
//! escape layer), mid-stream switches between the two, and **solid
//! multi-member groups** (shared LZ window, code tables, filter programs
//! and PPMd model across members — see [`Decoder::with_solid`] /
//! [`Decoder::begin_solid_member`]). The standalone E8/E9 (x86 near-call)
//! post-pass filter can also be enabled via [`Decoder::with_e8_filter`].
//!
//! ## Calling convention
//!
//! We deliberately do **not** parse the surrounding RAR archive container —
//! that's a separate (much larger) project. The decoder takes the raw
//! compressed-data block (the bytes that immediately follow the RAR file
//! header in a `.rar` file) plus the declared unpacked size:
//!
//! ```ignore
//! use compcol::rar3::Decoder;
//! use compcol::{Decoder as _, Status};
//!
//! let mut dec = Decoder::with_unpack_size(file_header.unpacked_size);
//! let mut buf = [0u8; 64 * 1024];
//! // Feed the member as it is read; the decoder takes what it needs.
//! while let Some(chunk) = next_chunk_of_packed_data() {
//!     let mut off = 0;
//!     while off < chunk.len() {
//!         let (p, status) = dec.decode(&chunk[off..], &mut buf)?;
//!         off += p.consumed;
//!         sink(&buf[..p.written]);
//!         if status == Status::StreamEnd { break }
//!     }
//! }
//! // The input is complete: decode the rest.
//! loop {
//!     let (p, status) = dec.finish(&mut buf)?;
//!     sink(&buf[..p.written]);
//!     if status == Status::StreamEnd { break }
//! }
//! ```
//!
//! ## Streaming and memory
//!
//! `decode` decodes the member as its compressed bytes arrive and drops
//! them once decoded: it takes input only when the next symbol needs it,
//! 128 KiB at a time at most (so `consumed` can be less than the input
//! offered), and holds a few hundred KiB of compressed data at most —
//! whatever the packed size. The last few bytes of a member (up to about
//! 16 KiB in a PPMd block, whose range coder reads ahead) are decoded once
//! `finish` has declared the input complete.
//!
//! A `decode` call with an *empty* output buffer only queues its input.
//! Feeding the whole member that way and draining it with `finish` still
//! works, at the cost of holding the whole member in memory.
//!
//! Output is released one dictionary (4 MiB) behind the decoding position
//! and never past the start of an in-band filter window that is still
//! incomplete, so the decoder holds about 4.3 MiB of output at most,
//! whatever the unpacked size and whether the blocks are LZ or PPMd — plus
//! the 4 MiB dictionary and, for PPMd blocks, the model the block header
//! sizes: 1 to 256 MiB, chosen by one byte of the stream and allocated as
//! soon as that byte is read. Cap it with
//! [`Decoder::with_max_ppmd_memory`] when the input is untrusted.
//!
//! When the input is untrusted, set an output limit —
//! [`set_output_limit`](crate::Decoder::set_output_limit), or wrap the
//! decoder in a [`LimitedDecoder`](crate::limit::LimitedDecoder), which
//! sets it for you: the decoder then fails with
//! [`Error::OutputLimitExceeded`] at the symbol that would cross the limit
//! instead of decoding past it, in LZ and PPMd blocks alike.
//!
//! For a **solid group**, construct the decoder with
//! [`Decoder::with_solid`], decode the first member as above, then call
//! [`Decoder::begin_solid_member`] with the next member's unpacked size
//! before feeding its payload — each member's payload is its own
//! byte-aligned stream, but the compression history carries over.
//!
//! ## References
//!
//! - libarchive `archive_read_support_format_rar.c` (BSD): structure and
//!   tables cross-checked, no code copied.
//! - The Unarchiver `XADRARHandle.m` (LGPL): algorithmic structure only,
//!   no code copied.
//! - unarr's `uncompress-rar.c` (LGPL): the cleanest non-RARLAB reference
//!   for the LZ77 + Huffman path.

use crate::error::Error;
use crate::traits::{Algorithm, RawEncoder, RawProgress};

mod bits;
mod decoder;
mod filters;
mod huffman;
mod tables;

pub use decoder::Decoder;
pub use filters::apply_e8_filter;

/// Zero-sized marker type implementing [`Algorithm`] for Rar3.
#[derive(Debug, Clone, Copy, Default)]
pub struct Rar3;

impl Algorithm for Rar3 {
    const NAME: &'static str = "rar3";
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

/// Permanently-unsupported encoder. See module docs for the licence reason.
#[derive(Debug, Default)]
pub struct Encoder;
impl Encoder {
    pub const fn new() -> Self {
        Self
    }
}
impl RawEncoder for Encoder {
    fn raw_encode(&mut self, _input: &[u8], _output: &mut [u8]) -> Result<RawProgress, Error> {
        Err(Error::Unsupported)
    }
    fn raw_finish(&mut self, _output: &mut [u8]) -> Result<RawProgress, Error> {
        Err(Error::Unsupported)
    }
    fn raw_reset(&mut self) {}
}
