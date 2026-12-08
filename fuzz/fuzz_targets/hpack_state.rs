#![no_main]
//! HPACK `import_state` on arbitrary bytes: the blob crosses a process
//! boundary, so a corrupt one must be rejected cleanly.
//!
//!   byte 0   selects encoder (even) or decoder (odd) import
//!   rest     the state blob
//!
//! Must not panic. A blob that imports must re-export to the same bytes, and
//! the codec must then keep working on a header block.

use compcol::hpack::{HeaderField, HpackDecoder, HpackEncoder};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&sel, blob)) = data.split_first() else {
        return;
    };
    if sel & 1 == 0 {
        if let Ok(mut enc) = HpackEncoder::import_state(blob) {
            assert_eq!(enc.export_state(), blob);
            let block = enc.encode(&[HeaderField::new(b"custom-key", b"custom-value")]);
            assert!(!block.is_empty());
        }
    } else if let Ok(mut dec) = HpackDecoder::import_state(blob, 64 * 1024) {
        assert_eq!(dec.export_state(), blob);
        // Reference the newest dynamic entry (index 62) if there is one.
        let _ = dec.decode(&[0xbe]);
    }
});
