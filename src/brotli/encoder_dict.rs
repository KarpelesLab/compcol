//! Encoder-side static dictionary matcher (RFC 7932 §8).
//!
//! Builds a hash index from the 13,504-word static dictionary and uses
//! it to find dictionary references at each input position. We only
//! consider transforms of `Tr::Identity` kind — those just wrap the
//! word with a fixed prefix/suffix, which is straightforward to verify
//! against the input. The Uppercase* and Shift* transforms would
//! require trial-decoding into a scratch buffer per candidate; the
//! identity transforms already cover the most-frequent natural-text
//! patterns (`"word"`, `"word "`, `" word "`, `". word"`, etc.) and
//! that's enough to put a sizable dent in the encoded size.
//!
//! The hash table is built lazily and reused across meta-blocks.
//! Memory cost is ~13,504 entries plus a 16-bit hash bucket array
//! (32 K entries), tens of KiB total.

use alloc::boxed::Box;
use alloc::vec::Vec;

use super::dictionary::{self, MAX_DICTIONARY_WORD_LENGTH, MIN_DICTIONARY_WORD_LENGTH};
use super::transforms::{PREFIX_SUFFIX, TRANSFORMS, Tr};

/// log2 of the number of slots in the key table. There are fewer than
/// 13,504 distinct 4-byte word prefixes, so the table stays under half
/// full and a miss usually ends at the first or second probe.
const KEY_BITS: u32 = 15;
const KEY_SLOTS: usize = 1 << KEY_BITS;

/// Longest run of same-prefix words a lookup walks (the most common
/// prefixes have dozens of words; the longest words come first).
const MAX_WORDS_PER_KEY: usize = 32;

/// Total number of dictionary words across all length classes.
/// 13,504 = 2^14 + ε.
const NUM_WORDS: usize = compute_num_words();

const fn compute_num_words() -> usize {
    let mut total = 0usize;
    let mut len = MIN_DICTIONARY_WORD_LENGTH;
    while len <= MAX_DICTIONARY_WORD_LENGTH {
        let bits = dictionary::SIZE_BITS_BY_LENGTH[len];
        if bits > 0 {
            total += 1usize << bits;
        }
        len += 1;
    }
    total
}

/// One dictionary word: its byte offset in [`dictionary::DATA`], its
/// index within its length class, its length, and its bytes 4..8 (as a
/// little-endian `u32`, zero past the end of the word) so most
/// candidates are told apart with one comparison.
#[derive(Clone, Copy, Debug)]
struct WordRef {
    off: u32,
    next4: u32,
    idx: u16,
    len: u8,
}

/// Bytes `at..at + 4` of `b` as a little-endian `u32`, zero past its end.
#[inline(always)]
fn le_u32_padded(b: &[u8], at: usize) -> u32 {
    let mut v = 0u32;
    for (i, &x) in b.iter().skip(at).take(4).enumerate() {
        v |= (x as u32) << (8 * i);
    }
    v
}

impl WordRef {
    fn bytes(self) -> &'static [u8] {
        let off = self.off as usize;
        &dictionary::DATA[off..off + self.len as usize]
    }
}

/// Open-addressing slot: every word whose first four bytes (read as a
/// little-endian `u32`) equal `key` sits in `words[start..start + count]`.
/// `count == 0` marks an empty slot.
#[derive(Clone, Copy, Debug, Default)]
struct KeySlot {
    key: u32,
    start: u16,
    count: u16,
}

/// Transforms that share a prefix and body kind, so one key lookup and
/// one body comparison per word serve all of them; they differ only in
/// the suffix.
#[derive(Debug)]
struct TransformGroup {
    prefix: &'static [u8],
    body: BodyKind,
    /// Index of the group's first transform in `DictIndex::transforms`
    /// (members are contiguous, in increasing transform id).
    first: usize,
    /// Bit `i`: member `first + i` has an empty suffix.
    empty_suffix: u64,
    /// Longest suffix among the members.
    max_suffix: usize,
    /// `by_first[b]` bit `i`: member `first + i` has a suffix starting
    /// with byte `b`.
    by_first: [u64; 256],
}

/// Encoder-side index of the static dictionary: words grouped by their
/// exact 4-byte prefix behind an open-addressing table, plus the
/// identity/uppercase-first transforms grouped by prefix.
pub(crate) struct DictIndex {
    /// Bit `filter_hash(key)` is set for every key in `slots`: most
    /// lookups miss, and this (8 KiB) answers them without touching the
    /// slot table.
    filter: Box<[u64; FILTER_WORDS]>,
    slots: Box<[KeySlot]>,
    words: Box<[WordRef]>,
    transforms: Vec<IdTransform>,
    groups: Vec<TransformGroup>,
    /// `groups_by_first[b]` bit `i`: group `i` could match input starting
    /// with byte `b` (its prefix is empty or starts with `b`).
    groups_by_first: [u32; 256],
}

impl core::fmt::Debug for DictIndex {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DictIndex")
            .field("words", &self.words.len())
            .field("transforms", &self.transforms.len())
            .finish()
    }
}

const FILTER_BITS: u32 = 16;
const FILTER_WORDS: usize = 1 << (FILTER_BITS - 6);

#[inline(always)]
fn filter_hash(key: u32) -> usize {
    (key.wrapping_mul(0x2F0F_1A8B) >> (32 - FILTER_BITS)) as usize
}

#[inline(always)]
fn key_hash(key: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B1) >> (32 - KEY_BITS)) as usize
}

impl DictIndex {
    /// Build the dictionary index: every word of at least four bytes,
    /// grouped by its first four bytes, longest words (then highest
    /// index) first within a group.
    pub(crate) fn build() -> Self {
        let mut all: Vec<(u32, WordRef)> = Vec::with_capacity(NUM_WORDS);
        for len in MIN_DICTIONARY_WORD_LENGTH..=MAX_DICTIONARY_WORD_LENGTH {
            let bits = dictionary::SIZE_BITS_BY_LENGTH[len];
            if bits == 0 {
                continue;
            }
            for idx in 0..1u32 << bits {
                let Some(w) = dictionary::word(len, idx) else {
                    continue;
                };
                let key = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                let off = dictionary::OFFSETS_BY_LENGTH[len] + idx * len as u32;
                all.push((
                    key,
                    WordRef {
                        off,
                        next4: le_u32_padded(w, 4),
                        idx: idx as u16,
                        len: len as u8,
                    },
                ));
            }
        }
        // Bucket the words by key without sorting: claim a slot per key
        // and count its words, lay the slots' runs out one after another,
        // then fill each run walking the words backwards so the longest
        // (then highest index) come first.
        let mut slots = alloc::vec![KeySlot::default(); KEY_SLOTS].into_boxed_slice();
        let mut filter = Box::new([0u64; FILTER_WORDS]);
        let mut total = alloc::vec![0u16; KEY_SLOTS];
        let mut slot_of: Vec<u16> = Vec::with_capacity(all.len());
        for &(key, _) in &all {
            let mut h = key_hash(key);
            while total[h] != 0 && slots[h].key != key {
                h = (h + 1) & (KEY_SLOTS - 1);
            }
            if total[h] == 0 {
                slots[h].key = key;
                let f = filter_hash(key);
                filter[f / 64] |= 1 << (f % 64);
            }
            total[h] += 1;
            slot_of.push(h as u16);
        }
        let mut next = 0usize;
        for (slot, &t) in slots.iter_mut().zip(&total) {
            if t != 0 {
                slot.start = next as u16;
                slot.count = t.min(MAX_WORDS_PER_KEY as u16);
                next += t as usize;
            }
        }
        let mut fill = alloc::vec![0u16; KEY_SLOTS];
        let mut words = alloc::vec![all[0].1; all.len()];
        for (&(_, w), &h) in all.iter().zip(&slot_of).rev() {
            let h = h as usize;
            words[slots[h].start as usize + fill[h] as usize] = w;
            fill[h] += 1;
        }

        let transforms = identity_transforms();
        let mut groups = Vec::new();
        let mut first = 0;
        while first < transforms.len() {
            let t0 = transforms[first];
            let len = (t0.group_rest as usize).clamp(1, 64);
            let mut g = TransformGroup {
                prefix: t0.prefix,
                body: t0.body,
                first,
                empty_suffix: 0,
                max_suffix: 0,
                by_first: [0; 256],
            };
            for (i, t) in transforms[first..first + len].iter().enumerate() {
                g.max_suffix = g.max_suffix.max(t.suffix.len());
                match t.suffix.first() {
                    None => g.empty_suffix |= 1 << i,
                    Some(&b) => g.by_first[b as usize] |= 1 << i,
                }
            }
            groups.push(g);
            first += len;
        }

        assert!(groups.len() <= 32, "transform groups must fit a u32 mask");
        let mut groups_by_first = [0u32; 256];
        for (i, g) in groups.iter().enumerate() {
            match g.prefix.first() {
                None => groups_by_first.iter_mut().for_each(|m| *m |= 1 << i),
                Some(&b) => groups_by_first[b as usize] |= 1 << i,
            }
        }

        Self {
            filter,
            slots,
            words: words.into_boxed_slice(),
            transforms,
            groups,
            groups_by_first,
        }
    }

    /// The words whose first four bytes are `key`, longest first.
    #[inline]
    fn words_with_key(&self, key: u32) -> &[WordRef] {
        let f = filter_hash(key);
        if self.filter[f / 64] & (1 << (f % 64)) == 0 {
            return &[];
        }
        let mut h = key_hash(key);
        loop {
            let s = self.slots[h];
            if s.count == 0 {
                return &[];
            }
            if s.key == key {
                let start = s.start as usize;
                return &self.words[start..start + s.count as usize];
            }
            h = (h + 1) & (KEY_SLOTS - 1);
        }
    }
}

/// What sort of body transform applies to the dictionary word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BodyKind {
    /// Word emitted verbatim.
    Identity,
    /// First ASCII letter of the word is upper-cased.
    UppercaseFirstAscii,
    /// The last `N` bytes of the word are dropped before emission. `N`
    /// is in 1..=9. Supported by [`find_dict_match`] but the default
    /// transform table omits these (see `identity_transforms`).
    #[allow(dead_code)]
    OmitLast(u8),
}

/// Identity / UppercaseFirst-transform table cache. We pre-extract the
/// prefix + suffix byte strings for every transform whose kind is one
/// of those two, so the matcher loop touches contiguous tables instead
/// of `match`-dispatching per word.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IdTransform {
    pub(crate) id: u8,
    /// Index of `prefix` in [`PREFIX_SUFFIX`]; transforms with the same
    /// `prefix_id` and `body` form one group in [`find_dict_match`].
    pub(crate) prefix_id: u8,
    pub(crate) prefix: &'static [u8],
    pub(crate) suffix: &'static [u8],
    pub(crate) body: BodyKind,
    /// Number of transforms from this one to the end of its group
    /// (itself included), as laid out by [`identity_transforms`].
    group_rest: u8,
}

impl IdTransform {
    /// Whether `self` and `other` look up the same words: same prefix
    /// and same body transform, so only the suffix differs.
    fn same_group(&self, other: &Self) -> bool {
        self.prefix_id == other.prefix_id && self.body == other.body
    }
}

/// Build the list of identity- and (ASCII) UppercaseFirst-style
/// transforms. Other transform kinds (`OmitFirst/Last`, `UppercaseAll`,
/// shift) are skipped — they're either rare or non-trivial to invert
/// from a raw input byte. The two kinds we keep cover the most
/// frequent natural-text patterns (verbatim word and capitalised
/// sentence-start word).
///
/// The list is grouped: transforms sharing a prefix and body kind are
/// contiguous (in increasing `id` within a group), so
/// [`find_dict_match`] walks the dictionary hash chain once per group
/// rather than once per transform — 44 of the 82 transforms are the
/// plain word with an empty prefix and differ only in their suffix.
pub(crate) fn identity_transforms() -> Vec<IdTransform> {
    let mut v = Vec::with_capacity(128);
    for (id, &(pre, kind, suf)) in TRANSFORMS.iter().enumerate() {
        let body = match kind {
            Tr::Identity => BodyKind::Identity,
            Tr::UppercaseFirst => BodyKind::UppercaseFirstAscii,
            // OmitLastN transforms are technically supported (see
            // `find_dict_match`) but in practice didn't pay for the
            // extra distance-tree cost on the benchmark corpus, so we
            // skip them by default. Re-enable by uncommenting:
            //     Tr::OmitLast1 => BodyKind::OmitLast(1),
            //     ...
            _ => continue,
        };
        v.push(IdTransform {
            id: id as u8,
            prefix_id: pre,
            prefix: PREFIX_SUFFIX[pre as usize],
            suffix: PREFIX_SUFFIX[suf as usize],
            body,
            group_rest: 1,
        });
    }
    // Stable sort: `id` order is kept inside each group.
    v.sort_by_key(|t| {
        let body = match t.body {
            BodyKind::Identity => 0u16,
            BodyKind::UppercaseFirstAscii => 1,
            BodyKind::OmitLast(n) => 2 + n as u16,
        };
        (t.prefix_id, body)
    });
    for i in (0..v.len().saturating_sub(1)).rev() {
        if v[i].same_group(&v[i + 1]) {
            v[i].group_rest = v[i + 1].group_rest + 1;
        }
    }
    v
}

/// One match candidate produced by [`find_dict_match`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DictMatch {
    /// Dictionary word length, in 4..=24 — goes into the `copy_len` field
    /// of the brotli command.
    pub(crate) word_len: u8,
    /// In-bucket word index.
    pub(crate) word_idx: u32,
    /// Transform id, in 0..121.
    pub(crate) transform_id: u8,
    /// Total bytes consumed from the input by this match (= prefix.len()
    /// + word_len + suffix.len()).
    pub(crate) emit_len: u32,
}

/// Byte-slice equality for the short strings this module compares
/// (transform prefixes/suffixes of 0..=7 bytes, words of at most 24).
///
/// Deliberately an inline loop rather than `==`: slice equality lowers to
/// a libc `memcmp`/`bcmp` call, and glibc's AVX-512 variant implements
/// short lengths with a masked load. With an empty slice (most transform
/// prefixes and suffixes are empty) the mask is all-zero and the load
/// address is the slice's dangling pointer, which takes a fault-
/// suppression microcode assist costing hundreds of cycles. Called for
/// every transform at every input position, that made the dictionary
/// search ~90% of encode time on incompressible input.
#[inline(always)]
fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y)
}

/// Search for a dictionary reference at `input[pos..]`. Returns the
/// longest emit_len found; among equally long matches the lowest
/// transform id wins, then the longest word with that 4-byte prefix.
///
/// Each run of transforms sharing a prefix and body kind shares one key
/// lookup and one body comparison per word; the suffixes worth checking
/// are picked by their first byte.
///
/// Constraints: word_len must be in `[MIN_DICTIONARY_WORD_LENGTH,
/// MAX_DICTIONARY_WORD_LENGTH]` AND the dictionary class for that length
/// must be non-empty.
pub(crate) fn find_dict_match(
    index: &DictIndex,
    input: &[u8],
    pos: usize,
    min_emit_len: u32,
) -> Option<DictMatch> {
    if pos >= input.len() {
        return None;
    }
    let tail = &input[pos..];

    let mut best: Option<DictMatch> = None;
    let mut best_len: u32 = min_emit_len.saturating_sub(1);

    let mut group_mask = index.groups_by_first[tail[0] as usize];
    while group_mask != 0 {
        let group = &index.groups[group_mask.trailing_zeros() as usize];
        group_mask &= group_mask - 1;
        let pre = group.prefix;
        // Nothing in this group can beat `best_len`.
        if pre.len() + MAX_DICTIONARY_WORD_LENGTH + group.max_suffix < best_len as usize {
            continue;
        }
        // Need at least prefix + MIN_DICTIONARY_WORD_LENGTH bytes; each
        // suffix is checked against what is left per candidate word.
        if tail.len() < pre.len() + MIN_DICTIONARY_WORD_LENGTH {
            continue;
        }
        // Verify prefix (the length check above makes the slice in range).
        if !bytes_eq(&tail[..pre.len()], pre) {
            continue;
        }
        let after_pre = &tail[pre.len()..];

        // For UppercaseFirst, the first byte of the emitted body is
        // `to_uppercase(word[0])`. We only handle the ASCII case here:
        // word[0] is an ASCII lowercase letter and the emitted byte is
        // word[0] ^ 32. So the input byte must be an ASCII uppercase
        // letter; we lowercase it to recover the dictionary's first byte.
        //
        // For OmitLast(N), the emitted body is `word[..wl - N]`; its
        // first 4 bytes are the word's only when `wl - N >= 4`, so
        // shorter bodies are skipped.
        let body_kind = group.body;
        let key_first = match body_kind {
            BodyKind::Identity | BodyKind::OmitLast(_) => after_pre[0],
            BodyKind::UppercaseFirstAscii => {
                if !after_pre[0].is_ascii_uppercase() {
                    continue;
                }
                after_pre[0] | 0x20
            }
        };
        let key = u32::from_le_bytes([key_first, after_pre[1], after_pre[2], after_pre[3]]);

        // Every candidate's first four bytes equal the (case-folded)
        // input, so the body comparison starts at byte 4.
        let words = index.words_with_key(key);
        if words.is_empty() {
            continue;
        }
        let in_next4 = le_u32_padded(after_pre, 4);
        for &w in words {
            let wl = w.len as usize;
            // Words come longest first: once even the longest suffix
            // cannot lift one past `best_len`, none of the rest can either
            // (an equal length only wins with a lower transform id, which
            // needs `best_len` to be a match from this same search).
            if pre.len() + wl + group.max_suffix < best_len as usize {
                break;
            }
            let body_len = match body_kind {
                BodyKind::Identity | BodyKind::UppercaseFirstAscii => wl,
                BodyKind::OmitLast(n) => {
                    let n = n as usize;
                    if wl <= n + 3 {
                        continue;
                    }
                    wl - n
                }
            };
            if after_pre.len() < body_len {
                continue;
            }
            // Bytes 4..8 of the body in one go, then the rest.
            let mask = if body_len >= 8 {
                u32::MAX
            } else {
                (1u32 << (8 * (body_len - 4))) - 1
            };
            if (in_next4 ^ w.next4) & mask != 0
                || (body_len > 8 && !bytes_eq(&after_pre[8..body_len], &w.bytes()[8..body_len]))
            {
                continue;
            }
            let after_body = &after_pre[body_len..];
            let mut members = group.empty_suffix
                | after_body
                    .first()
                    .map_or(0, |&b| group.by_first[b as usize]);
            while members != 0 {
                let tr = &index.transforms[group.first + members.trailing_zeros() as usize];
                members &= members - 1;
                // Verify the suffix.
                let suf = tr.suffix;
                if after_body.len() < suf.len() || !bytes_eq(&after_body[..suf.len()], suf) {
                    continue;
                }
                let emit_len = (pre.len() + body_len + suf.len()) as u32;
                // Strictly longer wins; an equal length only from a lower
                // transform id (within one transform the words are walked
                // in order, so the earlier word keeps a tie).
                let better = emit_len > best_len
                    || (emit_len == best_len && best.is_some_and(|b| tr.id < b.transform_id));
                if better {
                    best_len = emit_len;
                    best = Some(DictMatch {
                        word_len: w.len,
                        word_idx: w.idx as u32,
                        transform_id: tr.id,
                        emit_len,
                    });
                }
            }
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_does_not_panic() {
        let _ = DictIndex::build();
    }

    /// Every word of the dictionary by its first four bytes, longest
    /// (then highest index) first, at most `MAX_WORDS_PER_KEY` of them.
    fn words_by_key() -> alloc::collections::BTreeMap<[u8; 4], Vec<(u8, u32)>> {
        let mut m: alloc::collections::BTreeMap<[u8; 4], Vec<(u8, u32)>> = Default::default();
        for len in (MIN_DICTIONARY_WORD_LENGTH..=MAX_DICTIONARY_WORD_LENGTH).rev() {
            let bits = dictionary::SIZE_BITS_BY_LENGTH[len];
            for idx in (0..(1u32 << bits)).rev().filter(|_| bits > 0) {
                let w = dictionary::word(len, idx).unwrap();
                let v = m.entry([w[0], w[1], w[2], w[3]]).or_default();
                if v.len() < MAX_WORDS_PER_KEY {
                    v.push((len as u8, idx));
                }
            }
        }
        m
    }

    /// The search done the slow way: one word lookup per transform, in
    /// transform-id order, strictly-longer wins.
    fn find_dict_match_per_transform(
        words: &alloc::collections::BTreeMap<[u8; 4], Vec<(u8, u32)>>,
        transforms: &[IdTransform],
        input: &[u8],
        pos: usize,
        min_emit_len: u32,
    ) -> Option<DictMatch> {
        let tail = input.get(pos..).filter(|t| !t.is_empty())?;
        let mut by_id: Vec<IdTransform> = transforms.to_vec();
        by_id.sort_by_key(|t| t.id);
        let mut best: Option<DictMatch> = None;
        let mut best_len = min_emit_len.saturating_sub(1);
        for tr in &by_id {
            let (pre, suf) = (tr.prefix, tr.suffix);
            if tail.len() < pre.len() + MIN_DICTIONARY_WORD_LENGTH + suf.len()
                || !tail.starts_with(pre)
            {
                continue;
            }
            let after_pre = &tail[pre.len()..];
            let (k0, flip) = match tr.body {
                BodyKind::UppercaseFirstAscii if !after_pre[0].is_ascii_uppercase() => continue,
                BodyKind::UppercaseFirstAscii => (after_pre[0] | 0x20, 32u8),
                _ => (after_pre[0], 0u8),
            };
            let key = [k0, after_pre[1], after_pre[2], after_pre[3]];
            for &(word_len, word_idx) in words.get(&key).map_or(&[][..], |v| v) {
                let word = dictionary::word(word_len as usize, word_idx).unwrap();
                let body_len = word_len as usize;
                if after_pre.len() < body_len + suf.len()
                    || after_pre[0] ^ flip != word[0]
                    || after_pre[1..body_len] != word[1..body_len]
                    || after_pre[body_len..body_len + suf.len()] != *suf
                {
                    continue;
                }
                let emit_len = (pre.len() + body_len + suf.len()) as u32;
                if emit_len > best_len {
                    best_len = emit_len;
                    best = Some(DictMatch {
                        word_len,
                        word_idx,
                        transform_id: tr.id,
                        emit_len,
                    });
                }
            }
        }
        best
    }

    /// The grouped, indexed search picks exactly what the per-transform
    /// search picks (same word, transform and length).
    #[test]
    fn grouped_search_matches_per_transform_search() {
        let index = DictIndex::build();
        let words = words_by_key();
        // Text stitched from dictionary words, transform prefixes and
        // suffixes, capitalisation and noise, from a fixed LCG.
        let mut s: u32 = 0x2545_F491;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            s >> 8
        };
        let mut input = Vec::new();
        while input.len() < 64 * 1024 {
            let r = next();
            match r % 8 {
                0..=3 => {
                    let len = 4 + (next() as usize % 21);
                    let bits = dictionary::SIZE_BITS_BY_LENGTH[len];
                    if bits == 0 {
                        continue;
                    }
                    let w = dictionary::word(len, next() % (1 << bits)).unwrap();
                    let start = input.len();
                    input.extend_from_slice(w);
                    if r & 0x100 != 0 {
                        input[start] = input[start].to_ascii_uppercase();
                    }
                }
                4 | 5 => input.extend_from_slice(PREFIX_SUFFIX[next() as usize % 50]),
                6 => input.push(b' '),
                _ => input.push(next() as u8),
            }
        }
        let mut found = 0usize;
        for pos in 0..input.len() {
            for min in [4u32, 6, 9] {
                let got = find_dict_match(&index, &input, pos, min);
                let want =
                    find_dict_match_per_transform(&words, &index.transforms, &input, pos, min);
                let key = |m: Option<DictMatch>| {
                    m.map(|m| (m.word_len, m.word_idx, m.transform_id, m.emit_len))
                };
                assert_eq!(key(got), key(want), "pos {pos} min {min}");
                found += got.is_some() as usize;
            }
        }
        assert!(
            found > 10_000,
            "only {found} matches: test input too sparse"
        );
    }

    #[test]
    fn find_time_at_zero() {
        // The first word in the dictionary is "time" (length 4, idx 0).
        // Transform 0 is `(49, Identity, 49)` — i.e. pure identity.
        let index = DictIndex::build();
        let input = b"time";
        let m = find_dict_match(&index, input, 0, 4).expect("should find 'time'");
        assert_eq!(m.word_len, 4);
        assert_eq!(m.word_idx, 0);
        assert_eq!(m.emit_len, 4);
    }

    #[test]
    fn find_time_space_suffix() {
        // "time " — should pick transform 1 (= 49, Identity, 0 = "" + word + " ").
        let index = DictIndex::build();
        let input = b"time ";
        let m = find_dict_match(&index, input, 0, 4).expect("should find 'time '");
        assert!(m.emit_len >= 4);
    }
}
