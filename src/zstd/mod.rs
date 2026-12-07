//! Zstandard (RFC 8478) — partial implementation.
//!
//! Reference: <https://datatracker.ietf.org/doc/html/rfc8478>.
//!
//! # What works
//!
//! - **Decoder**: streams Zstd frames whose data blocks are `Raw_Block`
//!   (Block_Type=0), `RLE_Block` (Block_Type=1), or `Compressed_Block`
//!   (Block_Type=2). The Compressed_Block path implements:
//!     - All four literals encodings: Raw, RLE, Compressed (fresh Huffman
//!       tree), and Treeless (reuse previous tree). Both 1-stream and
//!       4-stream Huffman bitstream layouts.
//!     - Huffman tree decoding for both direct (nibble-packed) and
//!       FSE-compressed weight encodings.
//!     - FSE table decoding for the literal-length / offset / match-length
//!       sequences. Predefined_Mode, RLE_Mode, FSE_Compressed_Mode, and
//!       Repeat_Mode are all supported.
//!     - LZ77 reconstruction including the "previous offsets" repeat-code
//!       quirk (offset values 1..=3 alias the three most recent offsets,
//!       with special handling when `literal_length == 0`).
//!
//!   The frame header parser handles the full set of Frame_Header_Descriptor
//!   permutations (Single_Segment_Flag, optional Window_Descriptor, optional
//!   Dictionary_ID field of 0/1/2/4 bytes, optional Frame_Content_Size of
//!   0/1/2/4/8 bytes with the 2-byte FCS+256 quirk).
//!
//! - **Encoder**: emits a valid Zstd frame. Per-block, the encoder picks
//!   between:
//!     - `RLE_Block` (Block_Type=1) when every byte in the block is identical
//!       (single payload byte; biggest win on long zero/one-byte runs).
//!     - `Compressed_Block` (Block_Type=2) otherwise, with:
//!         - **LZ77** match finding: a single-table matcher (one 6-byte
//!           position table, one probe per position) at level 1 and below,
//!           a double-fast matcher (8- and 5-byte position tables, one probe
//!           each) at levels 2 and 3, a 4-byte hash-chain matcher above.
//!         - **Repeat offsets** (offset_value ∈ 1..=3) tracked in a ring
//!           buffer carried across blocks per RFC 8478 §3.1.1.5.
//!         - **Huffman literals** (RFC §4.2) — direct nibble-packed weight
//!           encoding, 1-stream for blocks ≤ 1023 literals and 4-stream
//!           otherwise. Emits `Compressed_Literals_Block` (fresh tree) when
//!           the previous block's tree is missing or worse;
//!           `Treeless_Literals_Block` when reusing the previous tree saves
//!           tree-description bytes.
//!         - **FSE_Compressed_Mode** for sequence tables when a custom
//!           distribution measurably beats the predefined LL/OF/ML tables;
//!           Predefined_Mode otherwise. The encoder does NOT currently emit
//!           Repeat_Mode (per-table) or RLE_Mode for sequences.
//!     - `Raw_Block` (Block_Type=0) as a fallback when neither RLE nor
//!       Compressed beats the raw size.
//!
//!   What we still don't do: FSE-compressed Huffman weight tables (we cap
//!   the alphabet at 128 weights for direct nibble encoding), Repeat_Mode /
//!   RLE_Mode for sequence FSE tables, multi-frame output, content checksum,
//!   or dictionaries.
//!
//! # Compression levels
//!
//! [`EncoderConfig::level`] is an `i32` taking libzstd's full range,
//! [`MIN_LEVEL`]`..=`[`MAX_LEVEL`] (`-131072..=22`); out-of-range values are
//! clamped. `0` selects [`DEFAULT_LEVEL`] (3). Negative levels are the "fast"
//! levels (`zstd --fast=N` is level `-N`): level 1's match finder with an
//! acceleration of `-level` that makes the parser stride over unmatched input,
//! so each more negative level is faster with a lower ratio. Output at every
//! level is an ordinary frame any decoder accepts; it is not byte-identical
//! to libzstd's at the same level.
//!
//! # Window size and memory
//!
//! The decoder retains only `Window_Size` bytes of history (plus a small
//! amortisation slack), rejects back-references reaching beyond the window,
//! and refuses frames whose declared window exceeds
//! [`DecoderConfig::max_window_size`] (default [`DEFAULT_MAX_WINDOW_SIZE`],
//! 128 MiB) with [`crate::Error::Unsupported`]. Use
//! [`Decoder::with_config`] to pick a tighter limit such as the RFC 8878
//! recommended [`RECOMMENDED_WINDOW_SIZE`] (8 MiB).
//!
//! The encoder's frames declare libzstd's windows for the fast levels —
//! 512 KiB at level 1 and below, 1 MiB at level 2, 2 MiB at level 3 — and
//! 16 MiB above, so a decoder of a low-level stream of unknown size needs
//! little history. (Inputs of at most 128 KiB, finished before their first
//! block, get a single-segment frame whose window is the content size.)
//!
//! # Decoding into one buffer
//!
//! When the whole output goes into one contiguous buffer, the decoder's
//! [`ContiguousDecoder`](crate::ContiguousDecoder) implementation uses that
//! buffer as the window and keeps no history at all: blocks are decoded
//! straight into it and matches are copied from within it. Memory use is
//! then one block's worth of scratch (the compressed block, its literals and
//! its sequence list, each bounded by the 128 KiB block size) whatever
//! `Window_Size` the frame declares, which is why
//! [`DecoderConfig::max_window_size`] is **not applied** in that mode — a
//! `zstd --long=31` frame decodes without a 2 GiB allocation. Everything
//! else is identical to the streaming path: the same frames are accepted
//! and rejected with the same errors (a match still may not reach before
//! its own frame's first byte or beyond its `Window_Size`). A
//! Compressed_Block is written whole or not at all, so
//! [`Status::OutputFull`](crate::Status::OutputFull) can come back while a
//! little room (less than the block) is left. See the trait impl on
//! [`Decoder`] for the details.
//!
//! # Content checksum
//!
//! Frames with `Content_Checksum_Flag` set (the `zstd` CLI writes one by
//! default) are decoded and the 4-byte trailer — the low 32 bits of XXH64 over
//! the decompressed data — is validated; a mismatch is reported as
//! [`crate::Error::ChecksumMismatch`]. Our encoder does not yet emit a content
//! checksum.
//!
//! # Concatenated and skippable frames
//!
//! A Zstandard stream is any number of frames back to back (`cat a.zst
//! b.zst`, `pzstd` output), and the decoder decodes them as one, like
//! `zstd -d`: the output continues seamlessly, while each frame has its own
//! window, content size and checksum. **Skippable_Frames** (magic
//! `0x184D2A50..=0x184D2A5F`, then a 4-byte length) are skipped wherever a
//! frame may start; their payload is discarded as it arrives.
//!
//! After a frame, the next byte tells: the first byte of a frame magic
//! (`0x28`, or `0x50..=0x5F` for a skippable one) starts another frame,
//! which must then be valid — a wrong magic is `BadHeader`, an input that
//! stops inside it is `UnexpectedEnd`. Any other byte ends the stream
//! (`StreamEnd`), leaving the trailing bytes unconsumed, as the gzip decoder
//! does (`zstd -d` rejects such input instead). Since only the next byte
//! tells, `decode` cannot report `StreamEnd` right at the end of the input;
//! `finish` does.
//!
//! [`DecoderConfig::with_multi_frame(false)`](DecoderConfig::with_multi_frame)
//! stops after the first frame instead — for a container that embeds one
//! frame followed by other data: `decode` reports `StreamEnd` right after
//! the frame's last byte and consumes nothing past it.
//!
//! # Not supported
//!
//! - **Dictionary_ID != 0** frames are unsupported (no dictionary registry).
//!
//! Both halves are pure streaming: caller owns the input/output buffers and
//! the codec preserves state across `encode`/`decode` calls.

// The entropy decoders are shared with `lz5`.
#[cfg(test)]
use crate::huff0::bitreader;
use crate::huff0::{fse, huffman};

mod decoder;
mod dfast;
mod encoder;
mod encoder_bitwriter;
mod encoder_fse;
mod encoder_huffman;
mod encoder_seq;
mod fast;
mod literals;
mod matcher;
mod sequences;
mod xxhash;

pub use decoder::{DEFAULT_MAX_WINDOW_SIZE, Decoder, DecoderConfig, RECOMMENDED_WINDOW_SIZE};
pub use encoder::{DEFAULT_LEVEL, Encoder, EncoderConfig, MAX_LEVEL, MIN_LEVEL};

/// Internal helpers exposed for integration tests only. Not part of the
/// public API; subject to change without notice.
#[doc(hidden)]
pub mod _internal_test_api {
    use crate::error::Error;

    /// Decode a single Compressed_Block body (the bytes after its 3-byte
    /// block header) into the decompressed output. Returns the decoded
    /// bytes. State carried across blocks is **not** preserved — for
    /// multi-block decoding use the [`super::Decoder`] type.
    pub fn decode_compressed_block_body(body: &[u8]) -> Result<alloc::vec::Vec<u8>, Error> {
        use alloc::vec;
        use alloc::vec::Vec;
        let mut lit_state = super::literals::LiteralsState::default();
        let mut seq_state = super::sequences::SequencesState::new();
        let mut lits = Vec::new();
        let lit = super::literals::decode_literals(body, &mut lit_state, &mut lits)?;
        let seq_data = body.get(lit.consumed..).ok_or(Error::Corrupt)?;
        // Block_Maximum_Size with an unknown window defaults to the 128 KiB cap.
        const BLOCK_MAX: usize = 128 * 1024;
        let mut out: Vec<u8> = vec![0; BLOCK_MAX + super::sequences::WILDCOPY_SLACK];
        let end = super::sequences::decode_execute(
            seq_data,
            &mut seq_state,
            &lits,
            lit.regenerated,
            super::sequences::ExecTarget {
                out: &mut out,
                pos: 0,
                frame_start: 0,
                max_offset: usize::MAX,
                max_block_output: BLOCK_MAX,
            },
        )?;
        out.truncate(end);
        Ok(out)
    }

    /// Just the literals section.
    pub fn decode_literals_for_test(body: &[u8]) -> Result<(alloc::vec::Vec<u8>, usize), Error> {
        let mut s = super::literals::LiteralsState::default();
        let mut lits = alloc::vec::Vec::new();
        let r = super::literals::decode_literals(body, &mut s, &mut lits)?;
        lits.truncate(r.regenerated);
        Ok((lits, r.consumed))
    }

    /// Just the sequences section. Returns the number of sequences decoded.
    pub fn decode_sequences_for_test(seq_data: &[u8]) -> Result<usize, Error> {
        let mut s = super::sequences::SequencesState::new();
        let seqs = super::sequences::decode_sequences(seq_data, &mut s)?;
        Ok(seqs.len())
    }

    /// Dump the default LL table for inspection.
    pub fn default_ll_entries() -> alloc::vec::Vec<(u16, u8, u16)> {
        let t = super::fse::default_ll_table();
        t.entries
            .iter()
            .map(|e| (e.symbol, e.num_bits, e.base_state))
            .collect()
    }

    /// Dump the default ML table.
    pub fn default_ml_entries() -> alloc::vec::Vec<(u16, u8, u16)> {
        let t = super::fse::default_ml_table();
        t.entries
            .iter()
            .map(|e| (e.symbol, e.num_bits, e.base_state))
            .collect()
    }

    /// Dump the default OF table.
    pub fn default_of_entries() -> alloc::vec::Vec<(u16, u8, u16)> {
        let t = super::fse::default_of_table();
        t.entries
            .iter()
            .map(|e| (e.symbol, e.num_bits, e.base_state))
            .collect()
    }

    /// Decode the FSE weights from a Huffman tree description and return them.
    /// `data` should point to the literals payload (starting at the Huffman
    /// Header_Byte). Returns `(weights, header_bytes_consumed)`.
    pub fn huff_tree_weights_for_test(data: &[u8]) -> Result<alloc::vec::Vec<u8>, Error> {
        super::huffman::decode_huffman_tree_weights_for_test(data)
    }
}

use crate::traits::Algorithm;

/// Zero-sized marker type implementing [`Algorithm`] for Zstd.
///
/// See the [module-level documentation](self) for the supported subset and
/// known limitations.
#[derive(Debug, Clone, Copy, Default)]
pub struct Zstd;

impl Algorithm for Zstd {
    const NAME: &'static str = "zstd";
    type Encoder = Encoder;
    type Decoder = Decoder;
    type EncoderConfig = EncoderConfig;
    type DecoderConfig = DecoderConfig;

    fn encoder_with(c: Self::EncoderConfig) -> Encoder {
        Encoder::with_config(c)
    }
    fn decoder_with(c: DecoderConfig) -> Decoder {
        Decoder::with_config(c)
    }
}
