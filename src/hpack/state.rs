//! Export/import of HPACK codec state, for handing a live HTTP/2 connection
//! to another process (binary upgrade) without resetting its compression
//! context.
//!
//! Wire format, version 1. All integers are little endian.
//!
//! ```text
//! magic    4 bytes  b"HPAK"
//! version  u8       1
//! kind     u8       b'E' (encoder) or b'D' (decoder)
//! -- encoder only --
//! flags    u8       bit 0: Huffman on, bit 1: size update pending; others 0
//! pending  u64      size update to emit (0 when bit 1 is clear)
//! -- decoder only --
//! limit    u64      ceiling for peer size updates (our advertised
//!                   SETTINGS_HEADER_TABLE_SIZE)
//! -- both --
//! max      u64      current dynamic table max size
//! size     u64      current dynamic table size (RFC 7541 §4.1 units)
//! count    u32      number of entries
//! entries  count × (name_len u32, name, value_len u32, value), newest first
//! ```
//!
//! Import checks every field: `size` must equal the sum of the entry sizes,
//! `size <= max`, and for the decoder `max <= limit`. Entry bytes are copied
//! from the blob itself, so a corrupt length can't allocate more than the
//! blob's own length. Trailing bytes are rejected.

extern crate alloc;
use alloc::collections::VecDeque;
use alloc::vec::Vec;

use super::table::DynamicTable;
use crate::error::Error;

const MAGIC: &[u8; 4] = b"HPAK";
const VERSION: u8 = 1;
pub(super) const KIND_ENCODER: u8 = b'E';
pub(super) const KIND_DECODER: u8 = b'D';

pub(super) const FLAG_HUFFMAN: u8 = 0x01;
pub(super) const FLAG_PENDING: u8 = 0x02;

/// Start a blob: magic, version, kind.
pub(super) fn header(kind: u8) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(kind);
    out
}

pub(super) fn put_u64(out: &mut Vec<u8>, v: usize) {
    out.extend_from_slice(&(v as u64).to_le_bytes());
}

/// Append `max`, `size`, `count` and the entries.
pub(super) fn put_table(out: &mut Vec<u8>, table: &DynamicTable) {
    put_u64(out, table.max_size());
    put_u64(out, table.size());
    let entries = table.entries();
    // Every entry costs at least 32 bytes of table size, and the table size
    // came from a usize-bounded live table, so the count fits in u32 unless
    // max_size is beyond 128 GiB; saturate rather than truncate so such a
    // blob fails to import instead of importing wrong.
    out.extend_from_slice(
        &u32::try_from(entries.len())
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    for (n, v) in entries {
        put_bytes(out, n);
        put_bytes(out, v);
    }
}

fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&u32::try_from(b.len()).unwrap_or(u32::MAX).to_le_bytes());
    out.extend_from_slice(b);
}

/// Cursor over an imported blob.
pub(super) struct Reader<'a> {
    buf: &'a [u8],
}

impl<'a> Reader<'a> {
    /// Check magic, version and kind; return a reader positioned after them.
    pub fn open(buf: &'a [u8], kind: u8) -> Result<Self, Error> {
        let mut r = Reader { buf };
        if r.take(4)? != MAGIC {
            return Err(Error::Corrupt);
        }
        if r.u8()? != VERSION {
            return Err(Error::Unsupported);
        }
        if r.u8()? != kind {
            return Err(Error::Corrupt);
        }
        Ok(r)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if n > self.buf.len() {
            return Err(Error::Corrupt);
        }
        let (head, rest) = self.buf.split_at(n);
        self.buf = rest;
        Ok(head)
    }

    pub fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<usize, Error> {
        let b = self.take(4)?;
        usize::try_from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])).map_err(|_| Error::Corrupt)
    }

    pub fn u64(&mut self) -> Result<usize, Error> {
        let mut b = [0u8; 8];
        b.copy_from_slice(self.take(8)?);
        usize::try_from(u64::from_le_bytes(b)).map_err(|_| Error::Corrupt)
    }

    /// Read `max`, `size`, `count` and the entries, validating them.
    pub fn table(&mut self) -> Result<DynamicTable, Error> {
        let max = self.u64()?;
        let size = self.u64()?;
        let count = self.u32()?;
        // Each entry needs at least its two 4-byte length prefixes; cap the
        // up-front reservation by what the remaining bytes could hold.
        let mut entries = VecDeque::with_capacity(count.min(self.buf.len() / 8));
        for _ in 0..count {
            let n = self.u32()?;
            let name = self.take(n)?.to_vec();
            let n = self.u32()?;
            let value = self.take(n)?.to_vec();
            entries.push_back((name, value));
        }
        let table = DynamicTable::from_parts(entries, max).ok_or(Error::Corrupt)?;
        if table.size() != size {
            return Err(Error::Corrupt);
        }
        Ok(table)
    }

    /// Fail unless every byte was consumed.
    pub fn finish(self) -> Result<(), Error> {
        if self.buf.is_empty() {
            Ok(())
        } else {
            Err(Error::Corrupt)
        }
    }
}
