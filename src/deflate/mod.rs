//! RFC 1951 deflate.
//!
//! Streaming encoder + decoder behind a shared [`crate::Algorithm`]
//! implementation. The encoder uses LZ77 (hash-chain match finder, lazy
//! matching) followed by optimal dynamic Huffman coding (Moffat–Katajainen,
//! or Larmore–Hirschberg package-merge when the 15-bit limit binds). The
//! decoder handles all
//! three block types (stored, fixed-Huffman, dynamic-Huffman) defined by
//! RFC 1951.
//!
//! Both directions are fully streaming: the caller owns the input/output
//! buffers and the codec preserves its state across `encode`/`decode` calls.
//! The decoder keeps the 32 KiB sliding window on the heap.
//!
//! The decoder reads ahead within a call but never past the end of the
//! stream: once it reports `StreamEnd`, `consumed` stops at the byte holding
//! the final block's last bit. `Decoder::decode_block` returns after each
//! block, like zlib's `inflate(Z_BLOCK)`.
//!
//! With the `embed` feature, `Encoder`, `Decoder` and their configs are the
//! allocation-free variants instead, alongside one-shot `decompress`,
//! `decompressed_len` and `compress` functions; see `compcol::embed`
//! for what differs.

#[cfg(not(feature = "embed"))]
mod tables;

#[cfg(not(feature = "embed"))]
pub mod decoder;
#[cfg(not(feature = "embed"))]
pub mod encoder;
#[cfg(not(feature = "embed"))]
mod inftable;
#[cfg(not(feature = "embed"))]
// The encoder's match finder: public by accident; to become private at the
// next breaking release.
pub mod lz77;

#[cfg(not(feature = "embed"))]
pub use decoder::{Decoder, DecoderConfig};
#[cfg(not(feature = "embed"))]
pub use encoder::{Encoder, EncoderConfig, Strategy};

// The `embed` build: the same names, small. See `crate::embed`.
#[cfg(feature = "embed")]
mod embed;
#[cfg(feature = "embed")]
pub use embed::{
    BlockEncoder, Decoder, DecoderConfig, Encoder, EncoderConfig, WindowedDecoder, compress,
    decompress, decompressed_len,
};

use crate::traits::Algorithm;

/// Zero-sized marker type implementing [`Algorithm`] for raw deflate.
#[derive(Debug, Clone, Copy, Default)]
pub struct Deflate;

impl Algorithm for Deflate {
    const NAME: &'static str = "deflate";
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
