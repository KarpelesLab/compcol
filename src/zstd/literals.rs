//! Literals_Section decoder (RFC 8478 §3.1.1.3.1).
//!
//! Inputs: the body of a Compressed_Block. Outputs: the decoded literal byte
//! string plus the offset within the block at which the Sequences_Section
//! starts.
//!
//! Four literal-encoding modes are recognised:
//!
//! - `Raw_Literals_Block` (00): literals copied verbatim.
//! - `RLE_Literals_Block` (01): single byte repeated `regenerated_size` times.
//! - `Compressed_Literals_Block` (10): Huffman-coded; the block carries a
//!   fresh tree.
//! - `Treeless_Literals_Block` (11): Huffman-coded; tree reused from the
//!   previous Compressed_Literals_Block (carried across blocks via
//!   [`LiteralsState`]).
//!
//! Huffman literals may use 1-stream or 4-stream mode depending on whether
//! `Size_Format` was 00 (single 1-stream) or any other value (4-stream).

use alloc::vec::Vec;

use crate::error::Error;
use crate::zstd::huffman::HuffTable;

/// Per-block upper bound on a literals section's `Regenerated_Size`. Per RFC
/// 8478 §3.1.1.3.1.1 a block's literals decode to at most Block_Maximum_Size =
/// min(Window_Size, 128 KiB) bytes, which is itself capped at 128 KiB. We don't
/// thread the frame's window size into this module, so we use the unconditional
/// 128 KiB ceiling — far tighter than the default window cap (128 MiB) and
/// enough to stop a few header bytes from eagerly allocating ~1 MiB (RLE) /
/// large Huffman outputs.
const MAX_BLOCK_REGEN_SIZE: u64 = 128 * 1024;

/// Smallest `Regenerated_Size` a 4-stream Huffman literals section may have
/// (the reference decoder's `MIN_LITERALS_FOR_4_STREAMS`).
const MIN_LITERALS_FOR_4_STREAMS: usize = 6;

/// State carried across blocks: the most recently seen Huffman tree (used by
/// `Treeless_Literals_Block`).
#[derive(Default)]
pub struct LiteralsState {
    pub huff_tree: Option<HuffTable>,
}

/// Bytes the literals buffer holds past the decoded literals, so that the
/// sequence executor may copy literals in fixed-size chunks that run past the
/// end of a run without a bounds check failing. Their content is
/// meaningless: whatever such a chunk copies beyond the run is overwritten by
/// the match that follows it or lies beyond the block's end.
pub const LITERALS_PADDING: usize = 32;

/// Result of decoding the literals section.
pub struct LiteralsResult {
    /// Number of literals decoded into `out[..regenerated]`.
    pub regenerated: usize,
    /// Bytes of the block consumed by the literals section header + payload.
    pub consumed: usize,
}

/// Decode the literals section starting at `block[0]` into `out`, which is
/// grown as needed to hold the literals plus [`LITERALS_PADDING`] bytes (it
/// is not shrunk, and bytes past the literals keep stale content). Reusing
/// one buffer across blocks saves an allocation and a clear per block.
pub fn decode_literals(
    block: &[u8],
    state: &mut LiteralsState,
    out: &mut Vec<u8>,
) -> Result<LiteralsResult, Error> {
    if block.is_empty() {
        return Err(Error::Corrupt);
    }
    let lhd = block[0];
    let lit_block_type = lhd & 0b11;
    let size_format = (lhd >> 2) & 0b11;

    match lit_block_type {
        0 | 1 => decode_raw_or_rle(block, lit_block_type == 1, size_format, out),
        2 => decode_compressed_literals(block, size_format, state, /*reuse=*/ false, out),
        3 => decode_compressed_literals(block, size_format, state, /*reuse=*/ true, out),
        _ => unreachable!(),
    }
}

/// Make `out` hold at least `regen + LITERALS_PADDING` bytes and return the
/// first `regen` of them. `regen` is at most [`MAX_BLOCK_REGEN_SIZE`].
fn literal_slots(out: &mut Vec<u8>, regen: usize) -> &mut [u8] {
    let need = regen + LITERALS_PADDING;
    if out.len() < need {
        out.resize(need, 0);
    }
    &mut out[..regen]
}

fn decode_raw_or_rle(
    block: &[u8],
    is_rle: bool,
    sf: u8,
    out: &mut Vec<u8>,
) -> Result<LiteralsResult, Error> {
    // For Raw/RLE blocks, the header carries only `Regenerated_Size`.
    let (regen_size, header_bytes) = match sf {
        0b00 | 0b10 => {
            // 1-byte header: 5-bit regen size
            let rs = (block[0] >> 3) as usize;
            (rs, 1)
        }
        0b01 => {
            // 2-byte header: 12-bit regen size
            if block.len() < 2 {
                return Err(Error::Corrupt);
            }
            let rs = ((block[0] >> 4) as usize) | ((block[1] as usize) << 4);
            (rs, 2)
        }
        0b11 => {
            // 3-byte header: 20-bit regen size
            if block.len() < 3 {
                return Err(Error::Corrupt);
            }
            let rs = ((block[0] >> 4) as usize)
                | ((block[1] as usize) << 4)
                | ((block[2] as usize) << 12);
            (rs, 3)
        }
        _ => unreachable!(),
    };

    // Guard against decompression-bomb literal blocks: the 20-bit RLE
    // `Regenerated_Size` can request up to ~1 MiB from a few input bytes, and
    // we materialize it eagerly below. The per-block Regenerated_Size is
    // spec-capped at Block_Maximum_Size (<= 128 KiB), so reject anything above
    // that before allocating/resizing.
    if regen_size as u64 > MAX_BLOCK_REGEN_SIZE {
        return Err(Error::Corrupt);
    }

    if is_rle {
        if block.len() < header_bytes + 1 {
            return Err(Error::Corrupt);
        }
        let byte = block[header_bytes];
        literal_slots(out, regen_size).fill(byte);
        Ok(LiteralsResult {
            regenerated: regen_size,
            consumed: header_bytes + 1,
        })
    } else {
        // Check the payload is there before growing the buffer for it.
        if block.len() < header_bytes + regen_size {
            return Err(Error::Corrupt);
        }
        literal_slots(out, regen_size)
            .copy_from_slice(&block[header_bytes..header_bytes + regen_size]);
        Ok(LiteralsResult {
            regenerated: regen_size,
            consumed: header_bytes + regen_size,
        })
    }
}

fn decode_compressed_literals(
    block: &[u8],
    sf: u8,
    state: &mut LiteralsState,
    reuse: bool,
    out: &mut Vec<u8>,
) -> Result<LiteralsResult, Error> {
    // Header layout depends on size_format. For SF=00 (1-stream) we also have
    // the smallest header.
    //   sf = 00: 3-byte header, 1-stream, Regen=10b, Comp=10b
    //   sf = 01: 3-byte header, 4-stream, Regen=10b, Comp=10b
    //   sf = 10: 4-byte header, 4-stream, Regen=14b, Comp=14b
    //   sf = 11: 5-byte header, 4-stream, Regen=18b, Comp=18b
    let (regen_size, comp_size, header_bytes, four_streams) = match sf {
        0b00 | 0b01 => {
            if block.len() < 3 {
                return Err(Error::Corrupt);
            }
            // 10 bits regen, 10 bits comp.
            // Layout: [LHD bits 7..4 = regen lo 4][byte1 = regen hi 6 + comp lo 2][byte2 = comp hi 8]
            let h0 = block[0] as u32;
            let h1 = block[1] as u32;
            let h2 = block[2] as u32;
            let regen = ((h0 >> 4) | ((h1 & 0x3F) << 4)) as usize;
            let comp = ((h1 >> 6) | (h2 << 2)) as usize;
            (regen, comp, 3, sf != 0b00)
        }
        0b10 => {
            if block.len() < 4 {
                return Err(Error::Corrupt);
            }
            // 14 bits regen, 14 bits comp.
            let h0 = block[0] as u32;
            let h1 = block[1] as u32;
            let h2 = block[2] as u32;
            let h3 = block[3] as u32;
            let regen = ((h0 >> 4) | (h1 << 4) | ((h2 & 0x03) << 12)) as usize;
            let comp = ((h2 >> 2) | (h3 << 6)) as usize;
            (regen, comp, 4, true)
        }
        0b11 => {
            if block.len() < 5 {
                return Err(Error::Corrupt);
            }
            // Layout: 4-bit (type+sf) + 18-bit regen + 18-bit comp = 40 bits.
            let bits: u64 = (block[0] as u64)
                | ((block[1] as u64) << 8)
                | ((block[2] as u64) << 16)
                | ((block[3] as u64) << 24)
                | ((block[4] as u64) << 32);
            let regen = ((bits >> 4) & 0x3_FFFF) as usize;
            let comp = ((bits >> 22) & 0x3_FFFF) as usize;
            (regen, comp, 5, true)
        }
        _ => unreachable!(),
    };

    // Same decompression-bomb guard as the Raw/RLE path: reject a
    // `Regenerated_Size` above Block_Maximum_Size (<= 128 KiB) before we
    // allocate an output buffer sized to it.
    if regen_size as u64 > MAX_BLOCK_REGEN_SIZE {
        return Err(Error::Corrupt);
    }

    if block.len() < header_bytes + comp_size {
        return Err(Error::Corrupt);
    }

    // Decode Huffman tree (only when not reusing). The tree's bytes count
    // toward `comp_size` (i.e. the literals payload includes them).
    let payload = &block[header_bytes..header_bytes + comp_size];
    let tree_bytes = if reuse {
        0
    } else {
        // Rebuilt in the previous tree's allocation. A failed build leaves
        // no tree for a later block to reuse.
        let t = state.huff_tree.get_or_insert_with(HuffTable::new);
        match t.read_tree(payload) {
            Ok(n) => n,
            Err(e) => {
                state.huff_tree = None;
                return Err(e);
            }
        }
    };
    let tree = state.huff_tree.as_ref().ok_or(Error::Corrupt)?;

    let bitstreams = &payload[tree_bytes..];

    // Decode the streams. `comp_size` is in hand (checked above), so the
    // buffer grows only for a section whose payload is really there.
    let literals = literal_slots(out, regen_size);
    if !four_streams {
        tree.decode_stream(bitstreams, literals)?;
    } else {
        // 4-stream mode needs at least 6 regenerated bytes: below that the
        // ceil(n / 4) split leaves no room for the fourth stream (n = 5), or
        // the reference decoder refuses the header outright
        // (`MIN_LITERALS_FOR_4_STREAMS`, "literals_headerWrong"), n = 4
        // included.
        if regen_size < MIN_LITERALS_FOR_4_STREAMS {
            return Err(Error::Corrupt);
        }
        // Jump table of three stream sizes, then the streams; the first three
        // regenerate ceil(regen_size / 4) bytes each and the 4th the rest.
        tree.decode_4streams(bitstreams, literals)?;
    }

    Ok(LiteralsResult {
        regenerated: regen_size,
        consumed: header_bytes + comp_size,
    })
}
