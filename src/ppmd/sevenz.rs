//! Streaming decoder for a 7z PPMd coder (variant H, 7z range coder),
//! configured from the coder's properties in the 7z header.

use crate::error::Error;
use crate::traits::{RawDecoder, RawProgress};

use super::DecoderConfig;
use super::stream7::Stream7;

/// Streaming decoder for the packed stream of a 7z PPMd coder (method ID
/// `03 04 01`, PPMd variant H).
///
/// The 7z header gives the coder 5 bytes of properties: the model order
/// (`2..=32`), then the model arena size in bytes as a little-endian
/// `u32` (`2 KiB ..= 4 GiB - 37`; 7-Zip shrinks it for small inputs, so it
/// needn't be a whole number of MiB). The stream itself has no header and
/// no end marker, so the folder's unpack size is needed too. Feed the
/// decoder the coder's packed stream; it produces exactly `unpack_len`
/// bytes and then checks that the range coder ended cleanly.
///
/// Output is produced as the input arrives. Memory is the model arena,
/// allocated (and zeroed) when the stream's first five bytes arrive, plus
/// a 64 KiB input window. The last symbols — those that could need input
/// not seen yet — are held back until [`finish`](crate::Decoder::finish).
///
/// The arena size comes from the archive, so it is capped:
/// [`with_max_memory`](Self::with_max_memory) (default
/// [`MAX_MEMORY`](super::MAX_MEMORY), 256 MiB). A coder asking for more is
/// refused with [`Error::Unsupported`] by the first `decode` or `finish`
/// call, before anything is allocated. The output limit
/// ([`set_output_limit`](crate::Decoder::set_output_limit)) is checked
/// against `unpack_len` the same way.
///
/// ```
/// use compcol::ppmd::SevenZDecoder;
/// use compcol::{Decoder as _, Status};
///
/// // `printf 'hello hello hello\n'` packed by `7zz a -m0=PPMd`: 7-Zip
/// // shrank the model to fit (method `PPMD:o6:mem16`: order 6, 64 KiB).
/// let props = [0x06, 0x00, 0x00, 0x01, 0x00];
/// let packed = [
///     0x00, 0x67, 0xfb, 0x83, 0x7d, 0x70, 0x24, 0x5c, 0x2c, 0xce, 0x87, 0x58, 0x00,
/// ];
/// let text = b"hello hello hello\n";
/// let mut dec = SevenZDecoder::new(&props, text.len() as u64)?;
/// let mut out = [0u8; 64];
/// let (p, _) = dec.decode(&packed, &mut out)?;
/// let mut n = p.written;
/// let (p, status) = dec.finish(&mut out[n..])?;
/// n += p.written;
/// assert_eq!(&out[..n], text);
/// assert_eq!(status, Status::StreamEnd);
/// # Ok::<(), compcol::Error>(())
/// ```
pub struct SevenZDecoder {
    engine: Stream7,
    order: u8,
    mem_size: u32,
    unpack_len: u64,
    /// The checks that depend on configuration (memory cap, output limit)
    /// have passed for the current stream.
    checked: bool,
    poisoned: Option<Error>,
    /// Configuration: kept across `reset`.
    max_memory: usize,
    /// Configuration: kept across `reset`.
    limit: u64,
}

impl SevenZDecoder {
    /// Smallest model order a 7z PPMd coder may use.
    pub const MIN_ORDER: u8 = 2;
    /// Largest model order a 7z PPMd coder may use.
    pub const MAX_ORDER: u8 = 32;
    /// Smallest model arena, in bytes, a 7z PPMd coder may name (2 KiB).
    pub const MIN_MEM_SIZE: u32 = 1 << 11;
    /// Largest model arena, in bytes, a 7z PPMd coder may name (36 bytes
    /// under 4 GiB). Arenas over [`DecoderConfig::max_memory`] (256 MiB by
    /// default) are refused anyway; raise the cap to decode larger ones.
    pub const MAX_MEM_SIZE: u32 = u32::MAX - 36;

    /// Decoder for a 7z PPMd coder with properties `props` (the 5 bytes
    /// from the 7z header) whose output is `unpack_len` bytes long.
    ///
    /// Fails with [`Error::BadHeader`] unless `props` is 5 bytes long with
    /// an order in
    /// [`MIN_ORDER`](Self::MIN_ORDER)`..=`[`MAX_ORDER`](Self::MAX_ORDER) and a memory size in
    /// [`MIN_MEM_SIZE`](Self::MIN_MEM_SIZE)`..=`[`MAX_MEM_SIZE`](Self::MAX_MEM_SIZE). Nothing is
    /// allocated here.
    pub fn new(props: &[u8], unpack_len: u64) -> Result<Self, Error> {
        Self::with_config(props, unpack_len, DecoderConfig::default())
    }

    /// [`new`](Self::new) with options; of [`DecoderConfig`], only
    /// [`max_memory`](DecoderConfig::max_memory) applies.
    pub fn with_config(
        props: &[u8],
        unpack_len: u64,
        config: DecoderConfig,
    ) -> Result<Self, Error> {
        let &[order, m0, m1, m2, m3] = props else {
            return Err(Error::BadHeader);
        };
        let mem_size = u32::from_le_bytes([m0, m1, m2, m3]);
        if !(Self::MIN_ORDER..=Self::MAX_ORDER).contains(&order)
            || !(Self::MIN_MEM_SIZE..=Self::MAX_MEM_SIZE).contains(&mem_size)
        {
            return Err(Error::BadHeader);
        }
        Ok(Self {
            engine: Stream7::new(),
            order,
            mem_size,
            unpack_len,
            checked: false,
            poisoned: None,
            max_memory: config.max_memory,
            limit: u64::MAX,
        })
    }

    /// Cap the model arena at `max_memory` bytes: a coder whose properties
    /// ask for more is refused with [`Error::Unsupported`] before the
    /// arena is allocated. The default is [`MAX_MEMORY`](super::MAX_MEMORY)
    /// (256 MiB). Kept across [`reset`](crate::Decoder::reset).
    ///
    /// ```
    /// use compcol::ppmd::SevenZDecoder;
    /// use compcol::{Decoder as _, Error};
    ///
    /// // Order 6, 1 GiB.
    /// let props = [0x06, 0x00, 0x00, 0x00, 0x40];
    /// let mut dec = SevenZDecoder::new(&props, 1)?.with_max_memory(16 << 20);
    /// let mut out = [0u8; 16];
    /// assert_eq!(dec.decode(&[0; 5], &mut out), Err(Error::Unsupported));
    /// # Ok::<(), compcol::Error>(())
    /// ```
    pub fn with_max_memory(mut self, max_memory: usize) -> Self {
        self.max_memory = max_memory;
        self
    }

    /// The model order from the properties.
    pub fn order(&self) -> u8 {
        self.order
    }

    /// The model arena size in bytes from the properties.
    pub fn mem_size(&self) -> u32 {
        self.mem_size
    }

    fn poison(&mut self, e: Error) -> Error {
        self.poisoned = Some(e);
        e
    }

    /// Run the configuration-dependent checks once per stream.
    fn check(&mut self) -> Result<(), Error> {
        if let Some(e) = self.poisoned {
            return Err(e);
        }
        if !self.checked {
            if self.mem_size as u64 > self.max_memory as u64 {
                return Err(self.poison(Error::Unsupported));
            }
            if self.unpack_len > self.limit {
                return Err(self.poison(Error::OutputLimitExceeded));
            }
            self.engine
                .start(self.order as u32, self.mem_size, self.unpack_len);
            self.checked = true;
        }
        Ok(())
    }
}

impl RawDecoder for SevenZDecoder {
    fn raw_decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<RawProgress, Error> {
        self.check()?;
        let mut consumed = 0;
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
        self.check()?;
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

    /// Back to the start of the same coder's stream. The model's arena is
    /// kept for reuse.
    fn raw_reset(&mut self) {
        self.engine.reset();
        self.checked = false;
        self.poisoned = None;
    }

    fn raw_set_output_limit(&mut self, max_output_bytes: u64) {
        self.limit = max_output_bytes;
    }
}
