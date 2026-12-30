//! The `embed` build of the gzip container: the small codecs behind the same
//! names as the standard build. See [`crate::embed`].
//!
//! The default header is the minimal ten bytes (no name, no flags,
//! `XFL = 0`, `OS = 255`); the trailer's CRC-32 and `ISIZE` are verified on
//! decode. Header fields of incoming streams (`FEXTRA`, `FNAME`, `FCOMMENT`,
//! `FHCRC`) are skipped; concatenated members decode as one stream, as in
//! the standard build.

use super::EncoderConfig;
use crate::embed::codec;
use crate::embed::format::Gzip;

/// The gzip decoder takes no configuration; this mirrors the standard
/// build's `()`.
type DecoderConfig = ();

// No window-size setting: the whole of the decoder's window is used.
codec!(Gzip, |_| usize::MAX);

impl<const BLOCK: usize, const TABLE: usize> BlockEncoder<BLOCK, TABLE> {
    /// Set the original filename (FNAME). This allocation-free encoder
    /// borrows a static Latin-1 basename and adds the terminating NUL.
    /// An empty name omits the field. [`reset`](crate::Encoder::reset)
    /// keeps the name.
    ///
    /// Returns [`BadHeader`](crate::Error::BadHeader) for a name containing
    /// NUL or [`Unsupported`](crate::Error::Unsupported) once the header
    /// has started. Either error leaves the encoder unchanged.
    pub fn set_filename(
        &mut self,
        name: &'static (impl AsRef<[u8]> + ?Sized),
    ) -> Result<(), crate::Error> {
        self.inner.set_filename(name.as_ref())
    }

    /// Builder form of [`set_filename`](Self::set_filename).
    pub fn with_filename(
        mut self,
        name: &'static (impl AsRef<[u8]> + ?Sized),
    ) -> Result<Self, crate::Error> {
        self.set_filename(name)?;
        Ok(self)
    }
}
