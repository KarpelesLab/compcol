//! LHA / LZH compression methods: `-lh1-`, `-lh2-`, `-lh4-`, `-lh5-`,
//! `-lh6-`, `-lh7-`.
//!
//! These are LZSS sliding-dictionary back-reference schemes whose
//! literal/length and position codes are Huffman-coded. They are the
//! *raw method payloads* — there is no LHA container header here, exactly
//! like the rar/zip-method codecs elsewhere in this crate.
//!
//! - `lh1`: 4 KiB dictionary, **adaptive** Huffman (the classic LZHUF
//!   scheme of Yoshizaki & Okumura), fixed position code.
//! - `lh2`: 8 KiB dictionary, **adaptive** Huffman for both literals/lengths
//!   *and* positions: a 286-symbol char tree (literals, lengths 3..=31 and an
//!   escape followed by 8 raw length bits) and a position tree over the high
//!   bits of the position that grows as output accumulates, with the low 6
//!   bits raw (see [`dynamic_huff`]).
//! - `lh4`: 4 KiB dictionary, static Huffman.
//! - `lh5`: 8 KiB dictionary, static Huffman — the dominant method.
//! - `lh6`: 32 KiB dictionary, static Huffman.
//! - `lh7`: 64 KiB dictionary, static Huffman.
//!
//! `lh4`/`lh5`/`lh6`/`lh7` share the static-Huffman block structure
//! (Okumura's public-domain ar002 layout — see [`static_huff`]) and differ
//! only in dictionary size and the number of position-code bits. `lh1`
//! uses the adaptive-Huffman tree-update scheme (see [`lzhuf`]); `lh2`
//! applies the same scheme to a smaller, escaped char alphabet over an
//! 8 KiB window, and codes positions with a second, growing adaptive tree
//! (see [`dynamic_huff`]).
//!
//! ## Framing — none
//!
//! These codecs read and write the **raw** method payload, exactly as stored
//! in a `.lzh`/`.lha` archive: no length prefix, no added framing. How the
//! decoder knows where the stream ends depends on the method (see
//! [`DecoderConfig`]):
//!
//! - `lh4`/`lh5`/`lh6`/`lh7` are block-structured and self-terminate — decode
//!   the input and call `finish()`, like any other codec here.
//! - `lh1` and `lh2` are continuous, size-terminated streams with no in-band
//!   end, so their decoders need the uncompressed length out of band via
//!   [`DecoderConfig::with_len`] (the size a container reader already has).
//!   `with_len` is accepted by every method and bounds decompressed size for
//!   decompression-bomb safety.
//!
//! ## Licensing
//!
//! Clean-room from public LZH / LZHUF format *descriptions* (Okumura's
//! LZHUF / ar002 algorithms are documented and were placed in the public
//! domain). No code or code-length tables were copied from LGPL
//! (The Unarchiver / XADMaster), GPL, or unRAR sources.
//!
//! `lh2` was implemented clean-room from a written functional specification
//! of the format, prepared separately by someone else from the behaviour of
//! LHa for UNIX, and validated black-box against the LHa for UNIX decoder.
//! No LHa code was used.
//!
//! ## What is validated
//!
//! Every method here round-trips arbitrary data through this crate's own
//! encoder and decoder. The `lh2` decoder reproduces the specification's
//! test vectors, and its encoder reproduces their streams bit for bit from
//! the same token sequences. When LHa for UNIX is available (`COMPCOL_LHA`,
//! or `lha` on `PATH`), `tests/lha.rs` also wraps this crate's `lh1`, `lh2`
//! and `lh4`..`lh7` output in `.lzh` archives and checks that LHa tests them
//! OK and extracts the original bytes.

#![cfg_attr(docsrs, doc(cfg(feature = "lha")))]

extern crate alloc;
use alloc::vec::Vec;

mod bits;
pub mod dynamic_huff;
mod huffman;
pub mod lzhuf;
pub mod static_huff;

use crate::error::Error;
use crate::traits::{Algorithm, RawDecoder, RawEncoder, RawProgress};

use static_huff::Params;

/// Which LHA method a codec instance implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Method {
    Lh1,
    Lh2,
    Lh4,
    Lh5,
    Lh6,
    Lh7,
}

impl Method {
    fn name(self) -> &'static str {
        match self {
            Method::Lh1 => "lh1",
            Method::Lh2 => "lh2",
            Method::Lh4 => "lh4",
            Method::Lh5 => "lh5",
            Method::Lh6 => "lh6",
            Method::Lh7 => "lh7",
        }
    }
    /// `lh4`/`lh5`/`lh6`/`lh7` use the static-Huffman block structure; `lh1`
    /// and `lh2` use adaptive (dynamic) Huffman.
    fn is_static(self) -> bool {
        !matches!(self, Method::Lh1 | Method::Lh2)
    }
}

// ─── decoder configuration ───────────────────────────────────────────────

/// Optional out-of-band uncompressed length for the decoder.
///
/// The decoder consumes the **raw** `-lh*-` method payload (exactly the bytes
/// stored in a `.lzh`/`.lha` archive — no length prefix, no extra framing):
///
/// - **Default (`expected_len: None`)** — stream-terminated. Decode the input
///   and call `finish()` at the end, like any other codec in this crate. This
///   works for the block-structured methods (`lh4`/`lh5`/`lh6`/`lh7`), which
///   self-terminate at the final block boundary. It does **not** work for
///   `lh1` (see below).
/// - **`with_len(n)`** — when the original size is known out of band (e.g.
///   from the LHA container header), the decoder stops at exactly `n` bytes
///   and never touches trailing padding. Required for `lh1`, and valid for
///   every method.
///
/// `lh1` (LZHUF) is a continuous, size-terminated code stream with no in-band
/// end marker, so decoding it **requires** `with_len`; a default (`None`)
/// `lh1` decoder returns [`Error::Unsupported`] on non-empty input rather than
/// emit trailing garbage from padding bits.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecoderConfig {
    /// Uncompressed size from the container header, if known out of band.
    pub expected_len: Option<usize>,
}

impl DecoderConfig {
    /// Config for decoding a raw `-lh*-` payload whose uncompressed size is
    /// known out of band (the common container-reader case).
    pub fn with_len(expected_len: usize) -> Self {
        Self {
            expected_len: Some(expected_len),
        }
    }
}

// ─── marker types ────────────────────────────────────────────────────────

macro_rules! define_method {
    ($marker:ident, $variant:ident, $name:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy, Default)]
        pub struct $marker;

        impl Algorithm for $marker {
            const NAME: &'static str = $name;
            type Encoder = Encoder;
            type Decoder = Decoder;
            type EncoderConfig = ();
            type DecoderConfig = DecoderConfig;
            fn encoder_with(_: ()) -> Encoder {
                Encoder::new(Method::$variant)
            }
            fn decoder_with(config: DecoderConfig) -> Decoder {
                Decoder::with_config(Method::$variant, config)
            }
        }
    };
}

define_method!(
    Lh1,
    Lh1,
    "lh1",
    "LHA `-lh1-`: 4 KiB dictionary, adaptive Huffman (LZHUF)."
);
define_method!(
    Lh2,
    Lh2,
    "lh2",
    "LHA `-lh2-`: 8 KiB dictionary, adaptive Huffman for literals/lengths and positions."
);
define_method!(
    Lh4,
    Lh4,
    "lh4",
    "LHA `-lh4-`: 4 KiB dictionary, static Huffman."
);
define_method!(
    Lh5,
    Lh5,
    "lh5",
    "LHA `-lh5-`: 8 KiB dictionary, static Huffman."
);
define_method!(
    Lh6,
    Lh6,
    "lh6",
    "LHA `-lh6-`: 32 KiB dictionary, static Huffman."
);
define_method!(
    Lh7,
    Lh7,
    "lh7",
    "LHA `-lh7-`: 64 KiB dictionary, static Huffman."
);

// ─── encoder ─────────────────────────────────────────────────────────────

/// Streaming LHA encoder.
///
/// Buffers all input, then produces the encoded payload in `raw_finish`
/// (the Huffman tables are built from full-stream statistics, so the
/// whole input is needed before any byte is emitted — the same approach
/// the [`lzss`](crate::lzss) encoder uses). Memory cost is `O(input)`.
#[derive(Debug)]
pub struct Encoder {
    method: Method,
    input: Vec<u8>,
    output: Vec<u8>,
    out_cursor: usize,
    finalized: bool,
}

impl Encoder {
    fn new(method: Method) -> Self {
        Self {
            method,
            input: Vec::new(),
            output: Vec::new(),
            out_cursor: 0,
            finalized: false,
        }
    }

    fn finalize(&mut self) {
        let payload = match self.method {
            Method::Lh1 => lzhuf::encode_payload(&self.input),
            Method::Lh2 => dynamic_huff::encode_payload(&self.input),
            _ => {
                let params = Params::for_method(self.method.name());
                static_huff::encode_payload(&self.input, params)
            }
        };
        self.output.extend_from_slice(&payload);
    }
}

impl RawEncoder for Encoder {
    fn raw_encode(&mut self, input: &[u8], _output: &mut [u8]) -> Result<RawProgress, Error> {
        self.input.extend_from_slice(input);
        Ok(RawProgress {
            consumed: input.len(),
            written: 0,
            done: false,
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if !self.finalized {
            self.finalize();
            self.finalized = true;
        }
        let remaining = self.output.len() - self.out_cursor;
        let take = remaining.min(output.len());
        output[..take].copy_from_slice(&self.output[self.out_cursor..self.out_cursor + take]);
        self.out_cursor += take;
        Ok(RawProgress {
            consumed: 0,
            written: take,
            done: self.out_cursor >= self.output.len(),
        })
    }

    fn raw_reset(&mut self) {
        self.input.clear();
        self.output.clear();
        self.out_cursor = 0;
        self.finalized = false;
    }
}

// ─── decoder ─────────────────────────────────────────────────────────────

/// Most compressed bytes taken from the caller in one go when decoding runs
/// short of input.
const FEED_CHUNK: usize = 64 << 10;

/// The consumed prefix of the input buffer is dropped once it is at least
/// this long and at least half the buffer, so the copying stays linear.
const INPUT_COMPACT_MIN: usize = 4096;

/// The method-specific decoder.
#[derive(Debug)]
enum Engine {
    Static(static_huff::StaticDecoder),
    Lh1(lzhuf::StreamDecoder),
    Lh2(dynamic_huff::StreamDecoder),
}

impl Engine {
    fn decode(&mut self, input: &[u8], out: &mut [u8], input_done: bool) -> Result<usize, Error> {
        match self {
            Engine::Static(d) => d.decode(input, out, input_done),
            Engine::Lh1(d) => d.decode(input, out, input_done),
            Engine::Lh2(d) => d.decode(input, out, input_done),
        }
    }

    fn is_done(&self) -> bool {
        match self {
            Engine::Static(d) => d.is_done(),
            Engine::Lh1(d) => d.is_done(),
            Engine::Lh2(d) => d.is_done(),
        }
    }

    fn bits_mut(&mut self) -> &mut bits::BitState {
        match self {
            Engine::Static(d) => d.bits_mut(),
            Engine::Lh1(d) => d.bits_mut(),
            Engine::Lh2(d) => d.bits_mut(),
        }
    }
}

/// Streaming LHA decoder.
///
/// Decodes incrementally at both ends: `decode` takes the compressed input
/// as it arrives — only what the next codes need, 64 KiB at a time at most,
/// so `consumed` can be less than the input offered — drops it once
/// decoded, and writes straight into the caller's output buffer. The
/// decoder holds the method's dictionary and at most a couple of hundred
/// KiB of compressed data, whatever the size of the member, and a crafted
/// high-ratio stream never materialises more than one buffer of output
/// (wrap it in a [`LimitedDecoder`](crate::limit::LimitedDecoder) to cap
/// the total).
///
/// Decoding never backs out of a code, so each step waits until the most
/// it could read is buffered (2 KiB before a block header of
/// `lh4`..`lh7`); the last stretch of a stream is decoded once `finish()`
/// has declared the input complete. A stream without an out-of-band
/// length ([`DecoderConfig::with_len`]) also ends only at `finish()`.
///
/// A `decode` call with an **empty** output buffer has no room for a
/// result: it decodes nothing and queues all of its input. Feeding a whole
/// stream that way and draining it with `finish()` therefore still works,
/// and reports a bad stream from `finish()` — at the cost of holding the
/// whole stream in memory.
#[derive(Debug)]
pub struct Decoder {
    method: Method,
    /// Uncompressed size supplied out of band, if known (see
    /// [`DecoderConfig`]).
    expected_len: Option<usize>,
    /// Compressed input that has arrived and is not consumed yet.
    input: Vec<u8>,
    /// Created when decoding starts.
    engine: Option<Engine>,
    /// Sticky error.
    failed: Option<Error>,
    /// Input is complete (`raw_finish` was called).
    finishing: bool,
    /// The stream is fully decoded and emitted.
    done: bool,
}

impl Decoder {
    fn with_config(method: Method, config: DecoderConfig) -> Self {
        Self {
            method,
            expected_len: config.expected_len,
            input: Vec::new(),
            engine: None,
            failed: None,
            finishing: false,
            done: false,
        }
    }

    /// Compressed bytes currently held inside the decoder (testing aid:
    /// shows the input is not accumulated while the caller drains).
    #[doc(hidden)]
    pub fn buffered_input(&self) -> usize {
        self.input.len()
    }

    /// `lh1` (LZHUF) and `lh2` are continuous, size-terminated code streams
    /// with no in-band end marker — the uncompressed length must be
    /// supplied out of band via `DecoderConfig::with_len`. Without it we
    /// cannot know where the data ends (the trailing bits are padding), so
    /// such a decoder only queues its input and `finish()` refuses it
    /// rather than emit garbage.
    fn needs_len(&self) -> bool {
        !self.method.is_static() && self.expected_len.is_none()
    }

    /// Create the method's decoder on first use.
    fn ensure_engine(&mut self) -> Result<(), Error> {
        if self.engine.is_none() {
            self.engine = Some(match (self.method, self.expected_len) {
                // lh4/5/6/7 are block-structured: each block declares its
                // code count, so the decoder self-terminates when the
                // bitstream ends at a block boundary. `expected_len`, when
                // supplied, just stops it earlier (and avoids touching
                // trailing padding).
                (m, expected) if m.is_static() => Engine::Static(static_huff::StaticDecoder::new(
                    Params::for_method(m.name()),
                    expected,
                )),
                (Method::Lh2, Some(n)) => Engine::Lh2(dynamic_huff::StreamDecoder::new(n)),
                (_, Some(n)) => Engine::Lh1(lzhuf::StreamDecoder::new(n)),
                (_, None) => return Err(Error::Unsupported),
            });
        }
        Ok(())
    }

    /// Drop the input the decoder has moved past, once that is worth the
    /// copy.
    fn compact_input(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let bits = engine.bits_mut();
        let n = bits.discardable();
        if n >= INPUT_COMPACT_MIN && n >= self.input.len() / 2 {
            self.input.drain(..n);
            bits.rebase(n);
        }
    }

    /// Decode into `output`, taking bytes from `input` when decoding runs
    /// short of them. Returns the bytes taken and written.
    fn step(&mut self, input: &[u8], output: &mut [u8]) -> Result<(usize, usize), Error> {
        let finishing = self.finishing;
        let mut consumed = 0usize;
        let mut written = 0usize;
        if finishing && self.engine.is_none() && self.input.is_empty() {
            // Empty stream (no input at all): zero-length output.
            self.done = true;
        }
        while !self.done {
            self.ensure_engine()?;
            let Some(engine) = self.engine.as_mut() else {
                return Err(Error::Corrupt);
            };
            let n = engine.decode(&self.input, &mut output[written..], finishing)?;
            written += n;
            if engine.is_done() {
                self.done = true;
                // Whatever follows the stream is not ours.
                self.input = Vec::new();
                break;
            }
            if written == output.len() || consumed == input.len() {
                // No room left — or the decoder wants input the caller has
                // not got (after `finish()`, it has room and is not done:
                // the caller's buffer is empty).
                break;
            }
            let take = (input.len() - consumed).min(FEED_CHUNK);
            self.compact_input();
            self.input
                .extend_from_slice(&input[consumed..consumed + take]);
            consumed += take;
        }
        Ok((consumed, written))
    }
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        // Input after `finish` is unexpected; we ignore it, consuming
        // nothing, and keep emitting.
        let input = if self.finishing { &[][..] } else { input };
        if !self.finishing && !self.done && (output.is_empty() || self.needs_len()) {
            // Nowhere to put a result (or no way to produce one): queue.
            self.input.extend_from_slice(input);
            return Ok(RawProgress {
                consumed: input.len(),
                written: 0,
                done: false,
            });
        }
        match self.step(input, output) {
            Ok((consumed, written)) => Ok(RawProgress {
                consumed,
                written,
                done: self.done,
            }),
            Err(e) => {
                self.failed = Some(e);
                Err(e)
            }
        }
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        self.finishing = true;
        match self.step(&[], output) {
            Ok((_, written)) => Ok(RawProgress {
                consumed: 0,
                written,
                done: self.done,
            }),
            Err(e) => {
                self.failed = Some(e);
                Err(e)
            }
        }
    }

    fn raw_reset(&mut self) {
        self.input.clear();
        self.engine = None;
        self.failed = None;
        self.finishing = false;
        self.done = false;
    }
}
