//! HTTP/2 HPACK header compression — [RFC 7541].
//!
//! HPACK compresses an ordered list of `(name, value)` header fields against
//! a static table (61 common fields) and a per-connection dynamic table.
//! Unlike the byte-stream codecs elsewhere in this crate, an HPACK codec is
//! **stateful across header blocks** (the dynamic table evolves) and operates
//! on header *lists*, not a byte stream — so it has its own API
//! ([`HpackEncoder`] / [`HpackDecoder`]) rather than the
//! [`Encoder`](crate::Encoder) / [`Decoder`](crate::Decoder) traits.
//!
//! The string-literal Huffman coding (§5.2) is also exposed on its own as the
//! [`Http2Huffman`] codec (name `"h2-huffman"`), which *does* use the uniform
//! trait surface.
//!
//! ```
//! use compcol::hpack::{HpackEncoder, HpackDecoder, HeaderField};
//!
//! let mut enc = HpackEncoder::new();
//! let mut dec = HpackDecoder::with_limits(4096, 64 * 1024);
//! let block = enc.encode(&[
//!     HeaderField::new(b":method", b"GET"),
//!     HeaderField::new(b"custom", b"value"),
//! ]);
//! let out = dec.decode(&block).unwrap();
//! assert_eq!(out[0].name, b":method");
//! assert_eq!(out[1].value, b"value");
//! ```
//!
//! Both codecs can be serialized between header blocks with `export_state`
//! and rebuilt with `import_state` (e.g. [`HpackDecoder::import_state`]), so
//! a live HTTP/2 connection can move to another process without losing its
//! compression context.
//!
//! Clean-room from RFC 7541 (the static/Huffman tables are transcribed from
//! its appendices).
//!
//! [RFC 7541]: https://www.rfc-editor.org/rfc/rfc7541

#![cfg_attr(docsrs, doc(cfg(feature = "hpack")))]

extern crate alloc;
use alloc::vec::Vec;

use crate::error::Error;

pub mod huffman;
mod integer;
mod state;
mod table;

pub use huffman::Http2Huffman;

use integer::{decode_int, encode_int};
use table::DynamicTable;

/// HTTP/2's protocol-default dynamic table size
/// (`SETTINGS_HEADER_TABLE_SIZE`, RFC 7540 §6.5.2).
pub const DEFAULT_TABLE_SIZE: usize = 4096;

/// Default cap on one decoded header list, in RFC 7541 §4.1 field-size units
/// (name + value + 32 bytes per field). Applied by the constructors that
/// don't take a cap ([`HpackDecoder::default`] and the deprecated
/// [`HpackDecoder::new`] / [`HpackDecoder::with_max_table_size`]). See
/// [`HpackDecoder::with_limits`] for why the decoder enforces this itself.
pub const DEFAULT_MAX_HEADER_LIST_SIZE: usize = 64 * 1024;

/// Add one field's RFC 7541 §4.1 size (name + value + 32 bytes of overhead,
/// the unit of HTTP/2 `SETTINGS_MAX_HEADER_LIST_SIZE` and HTTP/3
/// `SETTINGS_MAX_FIELD_SECTION_SIZE`) to `used`, failing with
/// [`Error::OutputLimitExceeded`] if the running total passes `max`.
pub(crate) fn charge_field(
    used: &mut usize,
    max: usize,
    name: &[u8],
    value: &[u8],
) -> Result<(), Error> {
    *used = used
        .saturating_add(name.len())
        .saturating_add(value.len())
        .saturating_add(32);
    if *used > max {
        return Err(Error::OutputLimitExceeded);
    }
    Ok(())
}

/// A decoded/encodable header field.
///
/// `sensitive` marks a field that must never be indexed (RFC 7541 §7.1.3 —
/// e.g. `cookie`/`authorization`); the encoder emits it as "literal never
/// indexed" and never places it in the dynamic table. The decoder sets it on
/// fields received with that representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderField {
    pub name: Vec<u8>,
    pub value: Vec<u8>,
    pub sensitive: bool,
}

impl HeaderField {
    /// A non-sensitive field.
    pub fn new(name: &[u8], value: &[u8]) -> Self {
        HeaderField {
            name: name.to_vec(),
            value: value.to_vec(),
            sensitive: false,
        }
    }

    /// A sensitive field (never indexed).
    pub fn sensitive(name: &[u8], value: &[u8]) -> Self {
        HeaderField {
            name: name.to_vec(),
            value: value.to_vec(),
            sensitive: true,
        }
    }
}

// ─── encoder ─────────────────────────────────────────────────────────────

/// HPACK encoder. Holds the dynamic table across [`encode`](Self::encode)
/// calls, one call per header block.
#[derive(Debug)]
pub struct HpackEncoder {
    table: DynamicTable,
    use_huffman: bool,
    pending_size_update: Option<usize>,
}

impl Default for HpackEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl HpackEncoder {
    /// New encoder with the protocol-default 4096-byte dynamic table and
    /// Huffman string coding enabled.
    pub fn new() -> Self {
        HpackEncoder {
            table: DynamicTable::new(DEFAULT_TABLE_SIZE),
            use_huffman: true,
            pending_size_update: None,
        }
    }

    /// New encoder whose dynamic table is bounded to `max` bytes. A
    /// dynamic-table-size-update (§6.3) is emitted at the start of the next
    /// header block so the peer's decoder tracks the same bound.
    pub fn with_max_table_size(max: usize) -> Self {
        HpackEncoder {
            table: DynamicTable::new(max),
            use_huffman: true,
            pending_size_update: Some(max),
        }
    }

    /// Enable/disable Huffman coding of string literals (default on). When
    /// off, strings are emitted raw; when on, the shorter of Huffman/raw is
    /// chosen per string (§5.2).
    pub fn set_huffman(&mut self, on: bool) {
        self.use_huffman = on;
    }

    /// Encode one header block.
    pub fn encode(&mut self, fields: &[HeaderField]) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(max) = self.pending_size_update.take() {
            // §6.3: 001 pattern, 5-bit prefix.
            encode_int(&mut out, max, 5, 0x20);
        }
        for f in fields {
            self.encode_field(&mut out, f);
        }
        out
    }

    /// Serialize this encoder's full state (dynamic table, pending size
    /// update, Huffman setting) as an opaque, versioned byte blob for
    /// [`import_state`](Self::import_state), e.g. to hand a live HTTP/2
    /// connection to another process. Call it between header blocks.
    pub fn export_state(&self) -> Vec<u8> {
        let mut out = state::header(state::KIND_ENCODER);
        let mut flags = 0;
        if self.use_huffman {
            flags |= state::FLAG_HUFFMAN;
        }
        if self.pending_size_update.is_some() {
            flags |= state::FLAG_PENDING;
        }
        out.push(flags);
        state::put_u64(&mut out, self.pending_size_update.unwrap_or(0));
        state::put_table(&mut out, &self.table);
        out
    }

    /// Rebuild an encoder from an [`export_state`](Self::export_state) blob.
    /// The result encodes exactly as the exporting encoder would have, so the
    /// peer's decoder stays in sync.
    ///
    /// Returns [`Error::Unsupported`] for a blob from an incompatible format
    /// version, and [`Error::Corrupt`] for anything malformed or
    /// inconsistent (including a decoder blob). Either way the compression
    /// context can't be resumed and the connection should be closed.
    pub fn import_state(state: &[u8]) -> Result<Self, Error> {
        let mut r = state::Reader::open(state, state::KIND_ENCODER)?;
        let flags = r.u8()?;
        if flags & !(state::FLAG_HUFFMAN | state::FLAG_PENDING) != 0 {
            return Err(Error::Corrupt);
        }
        let pending = r.u64()?;
        let pending_size_update = if flags & state::FLAG_PENDING != 0 {
            Some(pending)
        } else if pending == 0 {
            None
        } else {
            return Err(Error::Corrupt);
        };
        let table = r.table()?;
        r.finish()?;
        Ok(HpackEncoder {
            table,
            use_huffman: flags & state::FLAG_HUFFMAN != 0,
            pending_size_update,
        })
    }

    fn encode_field(&mut self, out: &mut Vec<u8>, f: &HeaderField) {
        if f.sensitive {
            // §6.2.3 literal never indexed (0001 pattern, 4-bit name index).
            let name_idx = self.table.find(&f.name, &f.value).map(|m| m.index);
            // Use only a name match (never index, so a value match is moot).
            let name_idx = match name_idx {
                Some(i) if self.table.get(i).map(|(n, _)| n == f.name).unwrap_or(false) => Some(i),
                _ => None,
            };
            self.emit_literal(out, 0x10, 4, name_idx, &f.name, &f.value);
            return;
        }
        match self.table.find(&f.name, &f.value) {
            Some(m) if m.value_matched => {
                // §6.1 indexed header field (1 pattern, 7-bit index).
                encode_int(out, m.index, 7, 0x80);
            }
            Some(m) => {
                // Name match → §6.2.1 literal with incremental indexing.
                self.emit_literal(out, 0x40, 6, Some(m.index), &f.name, &f.value);
                self.table.insert(&f.name, &f.value);
            }
            None => {
                self.emit_literal(out, 0x40, 6, None, &f.name, &f.value);
                self.table.insert(&f.name, &f.value);
            }
        }
    }

    fn emit_literal(
        &self,
        out: &mut Vec<u8>,
        pattern: u8,
        prefix: u32,
        name_idx: Option<usize>,
        name: &[u8],
        value: &[u8],
    ) {
        match name_idx {
            Some(i) => encode_int(out, i, prefix, pattern),
            None => {
                encode_int(out, 0, prefix, pattern);
                self.emit_string(out, name);
            }
        }
        self.emit_string(out, value);
    }

    fn emit_string(&self, out: &mut Vec<u8>, s: &[u8]) {
        if self.use_huffman && huffman::encoded_len(s) < s.len() {
            let coded = huffman::encode(s);
            encode_int(out, coded.len(), 7, 0x80); // H flag set
            out.extend_from_slice(&coded);
        } else {
            encode_int(out, s.len(), 7, 0x00);
            out.extend_from_slice(s);
        }
    }
}

// ─── decoder ─────────────────────────────────────────────────────────────

/// HPACK decoder. Holds the dynamic table across [`decode`](Self::decode)
/// calls, one call per header block.
#[derive(Debug)]
pub struct HpackDecoder {
    table: DynamicTable,
    /// Connection limit on the dynamic table size: a peer size-update may not
    /// exceed this (§6.3).
    size_limit: usize,
    /// Cap on one decoded header list, in §4.1 field-size units.
    max_header_list_size: usize,
}

/// Protocol-default table size with the [`DEFAULT_MAX_HEADER_LIST_SIZE`] cap.
impl Default for HpackDecoder {
    fn default() -> Self {
        Self::with_limits(DEFAULT_TABLE_SIZE, DEFAULT_MAX_HEADER_LIST_SIZE)
    }
}

impl HpackDecoder {
    /// New decoder with the protocol-default 4096-byte dynamic table and the
    /// [`DEFAULT_MAX_HEADER_LIST_SIZE`] cap.
    #[deprecated(
        since = "0.7.4",
        note = "choose a decoded-size cap explicitly: use `HpackDecoder::with_limits`"
    )]
    pub fn new() -> Self {
        Self::default()
    }

    /// New decoder whose dynamic table (and the size-update ceiling) is
    /// `max` bytes, with the [`DEFAULT_MAX_HEADER_LIST_SIZE`] cap.
    #[deprecated(
        since = "0.7.4",
        note = "choose a decoded-size cap explicitly: use `HpackDecoder::with_limits`"
    )]
    pub fn with_max_table_size(max: usize) -> Self {
        Self::with_limits(max, DEFAULT_MAX_HEADER_LIST_SIZE)
    }

    /// New decoder whose dynamic table (and the size-update ceiling) is
    /// `max_table_size` bytes ([`DEFAULT_TABLE_SIZE`] unless you advertised
    /// another `SETTINGS_HEADER_TABLE_SIZE`), and which rejects any header
    /// block decoding to more than `max_header_list_size` bytes, counted as in
    /// RFC 7541 §4.1 (name + value + 32 per field), the same unit as HTTP/2
    /// `SETTINGS_MAX_HEADER_LIST_SIZE`. `usize::MAX` disables the cap.
    ///
    /// The decoder enforces the cap itself because a one-byte indexed field
    /// can expand to a whole dynamic-table entry (~4 KiB), so a small block
    /// can decode to gigabytes before the caller sees the result. The budget
    /// is charged as each field is decoded, and decoding stops early. It
    /// applies per [`decode`](Self::decode) call; a caller that splits one
    /// header list across several calls must sum the sizes itself.
    pub fn with_limits(max_table_size: usize, max_header_list_size: usize) -> Self {
        HpackDecoder {
            table: DynamicTable::new(max_table_size),
            size_limit: max_table_size,
            max_header_list_size,
        }
    }

    /// Change the decoded-size cap set by [`with_limits`](Self::with_limits).
    pub fn set_max_header_list_size(&mut self, max: usize) {
        self.max_header_list_size = max;
    }

    /// Decode one header block into its field list. Returns [`Error::Corrupt`]
    /// on any malformed representation, bad table index, or an over-limit
    /// size update; [`Error::UnexpectedEnd`] on truncation;
    /// [`Error::OutputLimitExceeded`] if the decoded list would exceed the
    /// [header list size cap](Self::set_max_header_list_size) (map this to
    /// HTTP 431 or a stream reset). The dynamic table may already reflect
    /// insertions from the rejected block, as with any decode error, so treat
    /// an error as fatal to the connection's compression context.
    pub fn decode(&mut self, block: &[u8]) -> Result<Vec<HeaderField>, Error> {
        let max = self.max_header_list_size;
        let mut used = 0usize;
        let mut fields = Vec::new();
        let mut pos = 0;
        while pos < block.len() {
            let b = block[pos];
            if b & 0x80 != 0 {
                // §6.1 indexed header field.
                let (idx, np) = decode_int(block, pos, 7)?;
                pos = np;
                if idx == 0 {
                    return Err(Error::Corrupt);
                }
                let (n, v) = self.table.get(idx).ok_or(Error::Corrupt)?;
                // Charge before copying: this is the amplifying case.
                charge_field(&mut used, max, n, v)?;
                fields.push(HeaderField::new(n, v));
            } else if b & 0x40 != 0 {
                // §6.2.1 literal with incremental indexing.
                let (name, value, np) = self.read_literal(block, pos, 6)?;
                pos = np;
                let f = HeaderField {
                    name,
                    value,
                    sensitive: false,
                };
                charge_field(&mut used, max, &f.name, &f.value)?;
                self.table.insert(&f.name, &f.value);
                fields.push(f);
            } else if b & 0x20 != 0 {
                // §6.3 dynamic table size update.
                let (new_max, np) = decode_int(block, pos, 5)?;
                pos = np;
                if new_max > self.size_limit {
                    return Err(Error::Corrupt);
                }
                self.table.set_max_size(new_max);
            } else {
                // §6.2.2 (without indexing) or §6.2.3 (never indexed). Both
                // have a 4-bit prefix; bit 0x10 distinguishes "never indexed".
                let sensitive = b & 0x10 != 0;
                let (name, value, np) = self.read_literal(block, pos, 4)?;
                pos = np;
                let f = HeaderField {
                    name,
                    value,
                    sensitive,
                };
                charge_field(&mut used, max, &f.name, &f.value)?;
                fields.push(f);
            }
        }
        Ok(fields)
    }

    /// Serialize this decoder's compression state (dynamic table and the
    /// size-update ceiling) as an opaque, versioned byte blob for
    /// [`import_state`](Self::import_state), e.g. to hand a live HTTP/2
    /// connection to another process. Call it between header blocks. The
    /// header list size cap is local policy and isn't included.
    pub fn export_state(&self) -> Vec<u8> {
        let mut out = state::header(state::KIND_DECODER);
        state::put_u64(&mut out, self.size_limit);
        state::put_table(&mut out, &self.table);
        out
    }

    /// Rebuild a decoder from an [`export_state`](Self::export_state) blob,
    /// with `max_header_list_size` as in [`with_limits`](Self::with_limits).
    /// The result decodes the peer's next header blocks exactly as the
    /// exporting decoder would have, including references to existing
    /// dynamic-table entries.
    ///
    /// Returns [`Error::Unsupported`] for a blob from an incompatible format
    /// version, and [`Error::Corrupt`] for anything malformed or
    /// inconsistent (including an encoder blob). Either way the compression
    /// context can't be resumed and the connection should be closed.
    pub fn import_state(state: &[u8], max_header_list_size: usize) -> Result<Self, Error> {
        let mut r = state::Reader::open(state, state::KIND_DECODER)?;
        let size_limit = r.u64()?;
        let table = r.table()?;
        r.finish()?;
        if table.max_size() > size_limit {
            return Err(Error::Corrupt);
        }
        Ok(HpackDecoder {
            table,
            size_limit,
            max_header_list_size,
        })
    }

    /// Read a literal field's name (indexed or string) and value (string)
    /// starting at `pos`. `prefix` is the index field's prefix width.
    fn read_literal(
        &self,
        block: &[u8],
        pos: usize,
        prefix: u32,
    ) -> Result<(Vec<u8>, Vec<u8>, usize), Error> {
        let (idx, mut p) = decode_int(block, pos, prefix)?;
        let name = if idx == 0 {
            let (n, np) = read_string(block, p)?;
            p = np;
            n
        } else {
            let (n, _) = self.table.get(idx).ok_or(Error::Corrupt)?;
            n.to_vec()
        };
        let (value, np) = read_string(block, p)?;
        Ok((name, value, np))
    }

    /// Current dynamic table size limit (for tests/inspection).
    #[cfg(test)]
    pub(crate) fn table_max_size(&self) -> usize {
        self.table.max_size()
    }
}

/// Read an HPACK string literal (§5.2) at `pos`: H-flagged 7-bit length, then
/// that many octets, Huffman-decoded if H was set.
fn read_string(block: &[u8], pos: usize) -> Result<(Vec<u8>, usize), Error> {
    let first = *block.get(pos).ok_or(Error::UnexpectedEnd)?;
    let huff = first & 0x80 != 0;
    let (len, p) = decode_int(block, pos, 7)?;
    let end = p.checked_add(len).ok_or(Error::Corrupt)?;
    if end > block.len() {
        return Err(Error::UnexpectedEnd);
    }
    let raw = &block[p..end];
    let data = if huff {
        huffman::decode(raw)?
    } else {
        raw.to_vec()
    };
    Ok((data, end))
}

#[cfg(test)]
mod tests;
