//! The `embed` build of the gzip container: the small codecs behind the same
//! names as the standard build. See [`crate::embed`].
//!
//! The header written is the minimal ten bytes (no name, no flags,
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
