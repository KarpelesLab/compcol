//! PPMd streaming decoder (standalone `.ppmd` framing).
//!
//! The 11-byte framing header (see the module docs, `super`) names the
//! order, the arena size and the output length; the payload behind it is a
//! raw 7z Ppmd7 stream, decoded by the shared streaming engine in
//! [`super::stream7`]. Output is produced as input arrives; memory is the
//! model arena plus a 64 KiB input window. PPMd has no in-band end marker,
//! so the symbols that could still need unseen input are held back until
//! [`finish`](crate::Decoder::finish).
//!
//! With an output limit set
//! ([`set_output_limit`](crate::Decoder::set_output_limit), which
//! [`LimitedDecoder`](crate::limit::LimitedDecoder) does for you) a stream
//! declaring more is refused with [`Error::OutputLimitExceeded`] as soon as
//! the header has arrived, before anything is allocated for it.

use crate::error::Error;
use crate::traits::{RawDecoder, RawProgress};

use super::DecoderConfig;
use super::stream7::Stream7;

const HEADER_LEN: usize = 11;
/// Sentinel length meaning "unknown". PPMd has no in-band end-of-stream
/// marker, so a stream framed with this length can't be decoded reliably
/// (see [`validate_header`]) — it's refused rather than decoded to a
/// guess.
const UNKNOWN_LEN: u64 = u64::MAX;

pub struct Decoder {
    header: [u8; HEADER_LEN],
    header_len: usize,
    engine: Stream7,
    /// Set on the first irrecoverable error; every later call re-reports
    /// the same error (so an early header rejection in `decode` reads the
    /// same from a follow-up `finish`).
    poisoned: Option<Error>,
    /// Caller's output limit (`u64::MAX` = none). Configuration: kept
    /// across `reset`.
    limit: u64,
    /// Largest model arena a header may ask for
    /// ([`DecoderConfig::max_memory`]). Configuration: kept across `reset`.
    max_memory: usize,
}

/// Validate the 11-byte framing header, returning the declared unpacked
/// length. Called as soon as the header is complete, so a hostile stream
/// is rejected after 11 bytes.
fn validate_header(h: &[u8; HEADER_LEN], limit: u64, max_memory: usize) -> Result<u64, Error> {
    let order = h[0] as u32;
    let mem_mb = h[1] as u32;
    let restoration = h[2];
    if !(2..=64).contains(&order) {
        return Err(Error::BadHeader);
    }
    if !(1..=255).contains(&mem_mb) {
        return Err(Error::BadHeader);
    }
    if restoration > 2 {
        return Err(Error::BadHeader);
    }
    // The header names the model arena's size and the arena is allocated
    // whole; refuse one over the configured cap before that happens.
    if (mem_mb as u64) << 20 > max_memory as u64 {
        return Err(Error::Unsupported);
    }
    let [_, _, _, l @ ..] = *h;
    let expected_len = u64::from_le_bytes(l);
    // PPMd carries no in-band end-of-stream marker, so a stream whose
    // header declares an unknown length has no reliable terminal
    // condition: after the true last symbol the range coder's finalisation
    // bytes keep decoding into extra (garbage) symbols, and exhausting the
    // physical input is not an end signal (a high-probability symbol
    // decodes without consuming any input). Refuse rather than emit a
    // guess.
    if expected_len == UNKNOWN_LEN {
        return Err(Error::Unsupported);
    }
    // Decoding runs for exactly the declared length, so a stream that
    // declares more than the caller will take is known to be too long
    // before the model arena or any output is allocated.
    if expected_len > limit {
        return Err(Error::OutputLimitExceeded);
    }
    Ok(expected_len)
}

impl Decoder {
    /// Decoder with the default configuration: any model size a header can
    /// name (up to 255 MiB here) is allocated. See
    /// [`with_config`](Self::with_config) to cap it.
    pub fn new() -> Self {
        Self::with_config(DecoderConfig::default())
    }

    /// Decoder with the given options, e.g.
    /// `DecoderConfig::default().with_max_memory(16 << 20)` to refuse
    /// streams whose header asks for a model arena over 16 MiB.
    pub fn with_config(config: DecoderConfig) -> Self {
        Self {
            max_memory: config.max_memory,
            header: [0; HEADER_LEN],
            header_len: 0,
            engine: Stream7::new(),
            poisoned: None,
            limit: u64::MAX,
        }
    }

    fn poison(&mut self, e: Error) -> Error {
        self.poisoned = Some(e);
        e
    }

    /// Take header bytes from `input`; once the header is complete,
    /// validate it and start the engine. Returns the bytes taken.
    fn read_header(&mut self, input: &[u8]) -> Result<usize, Error> {
        let n = (HEADER_LEN - self.header_len).min(input.len());
        self.header[self.header_len..self.header_len + n].copy_from_slice(&input[..n]);
        self.header_len += n;
        if self.header_len == HEADER_LEN {
            let len = validate_header(&self.header, self.limit, self.max_memory)?;
            let mem = (self.header[1] as u32) << 20;
            self.engine.start(self.header[0] as u32, mem, len);
        }
        Ok(n)
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RawDecoder for Decoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        if let Some(e) = self.poisoned {
            return Err(e);
        }
        let mut consumed = 0;
        if self.header_len < HEADER_LEN {
            match self.read_header(input) {
                Ok(n) => consumed = n,
                Err(e) => return Err(self.poison(e)),
            }
            if self.header_len < HEADER_LEN {
                return Ok(RawProgress {
                    consumed,
                    written: 0,
                    done: false,
                });
            }
        }
        let mut written = 0;
        loop {
            consumed += self.engine.refill(&input[consumed..]);
            if let Err(e) = self.engine.step(output, &mut written, false) {
                return Err(self.poison(e));
            }
            if self.engine.is_done() || written == output.len() || consumed == input.len() {
                break;
            }
        }
        Ok(RawProgress {
            consumed,
            written,
            done: self.engine.is_done(),
        })
    }

    fn raw_finish(&mut self, output: &mut [u8]) -> Result<RawProgress, Error> {
        if let Some(e) = self.poisoned {
            return Err(e);
        }
        if self.header_len < HEADER_LEN {
            return Err(self.poison(Error::UnexpectedEnd));
        }
        let mut written = 0;
        if let Err(e) = self.engine.step(output, &mut written, true) {
            return Err(self.poison(e));
        }
        Ok(RawProgress {
            consumed: 0,
            written,
            done: self.engine.is_done(),
        })
    }

    /// Back to the header of a new stream. The model's arena is kept and
    /// reused if the next header asks for the same memory size.
    fn raw_reset(&mut self) {
        self.header_len = 0;
        self.engine.reset();
        self.poisoned = None;
    }

    fn raw_set_output_limit(&mut self, max_output_bytes: u64) {
        self.limit = max_output_bytes;
    }
}
