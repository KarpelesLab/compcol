//! Word-at-a-time move-to-front list operations on a 256-byte list.
//!
//! Shared by the standalone `mtf` codec and bzip2's MTF stages (bzip2
//! includes this file with `#[path]`, so either can be built alone).

/// Input bytes per encoder chunk; each chunk picks one of the two ways
/// of keeping the list (see [`Encoder`]).
const CHUNK: usize = 512;
/// Mean rank above which a chunk is encoded with the rank table.
const RANKED_MEAN: usize = 10;

/// Rank-form batches take up to this many distinct bytes.
const BATCH: usize = 4;

/// The encoder's MTF state, kept in one of two forms, whichever suits
/// the data:
///
/// * **List** (`list`): the bytes front to back. Encoding scans for the
///   byte while sliding each entry it passes back one place, about one
///   cycle per rank: the fastest way when ranks are small.
/// * **Ranks** (`pos`): each byte's index in the list, stored with its
///   top bit flipped so that signed byte compares order them. A rank is
///   a single load, and the list is updated a batch of up to
///   [`BATCH`] distinct bytes at a time: a byte not in the batch moves
///   back one place for each batch byte that was behind it, a
///   branch-free pass over all 256 entries that vectorises, and the
///   batch bytes then take the front places, the last one first. A
///   constant cost per byte, cheaper once ranks are large (noisy data).
///
/// Each chunk of input uses the form its predecessor's mean rank calls
/// for; switching rebuilds the other form (256 steps). Both give the
/// same ranks, so the choice never shows in the output.
#[derive(Debug, Clone)]
pub(crate) struct Encoder {
    list: [u8; 256],
    pos: [i8; 256],
    /// Whether `pos`, rather than `list`, is the current form.
    ranked: bool,
}

/// A rank as stored in [`Encoder::pos`], and back.
#[inline(always)]
fn biased(r: u8) -> i8 {
    (r ^ 0x80) as i8
}

#[inline(always)]
fn unbiased(p: i8) -> u8 {
    p as u8 ^ 0x80
}

impl Encoder {
    /// The list `0, 1, …, 255`.
    pub(crate) const IDENTITY: Self = {
        let mut list = [0u8; 256];
        let mut pos = [0i8; 256];
        let mut i = 0;
        while i < 256 {
            list[i] = i as u8;
            pos[i] = (i as u8 ^ 0x80) as i8;
            i += 1;
        }
        Self {
            list,
            pos,
            ranked: false,
        }
    };

    /// Write the rank of each `input` byte to `out` (same length),
    /// moving each to the front in turn.
    pub(crate) fn encode(&mut self, input: &[u8], out: &mut [u8]) {
        for (inp, o) in input.chunks(CHUNK).zip(out.chunks_mut(CHUNK)) {
            let sum = if self.ranked {
                self.encode_ranked(inp, o)
            } else {
                self.encode_list(inp, o)
            };
            let ranked = sum > RANKED_MEAN * inp.len();
            if ranked != self.ranked {
                if ranked {
                    for (k, &b) in self.list.iter().enumerate() {
                        self.pos[b as usize] = biased(k as u8);
                    }
                } else {
                    for (b, &k) in self.pos.iter().enumerate() {
                        self.list[unbiased(k) as usize] = b as u8;
                    }
                }
                self.ranked = ranked;
            }
        }
    }

    /// [`encode`](Self::encode) on the list form; returns the rank sum.
    fn encode_list(&mut self, input: &[u8], out: &mut [u8]) -> usize {
        let list = &mut self.list;
        let mut sum = 0usize;
        for (&b, o) in input.iter().zip(out.iter_mut()) {
            let mut carry = list[0];
            let mut r = 0usize;
            if carry != b {
                list[0] = b;
                // `b` is in the list, so this stops by index 255.
                r = 1;
                loop {
                    let cur = list[r];
                    list[r] = carry;
                    if cur == b {
                        break;
                    }
                    carry = cur;
                    r += 1;
                }
            }
            *o = r as u8;
            sum += r;
        }
        sum
    }

    /// [`encode`](Self::encode) on the rank form; returns the rank sum.
    fn encode_ranked(&mut self, input: &[u8], out: &mut [u8]) -> usize {
        let pos = &mut self.pos;
        let mut sum = 0usize;
        let mut i = 0;
        while i < input.len() {
            // The batch: up to `BATCH` bytes, none twice. `old[j]` is the
            // `j`th one's rank before the batch; unused slots hold the
            // lowest value, behind nothing.
            let rest = &input[i..];
            let mut old = [i8::MIN; BATCH];
            let mut m = 0;
            while m < BATCH.min(rest.len()) {
                let b = rest[m];
                if rest[..m].contains(&b) {
                    break;
                }
                let r0 = pos[b as usize];
                // Each earlier batch byte that was behind `b` is now in
                // front of it.
                let ahead: u8 = old.iter().map(|&x| u8::from(x > r0)).sum();
                let r = unbiased(r0) + ahead;
                out[i + m] = r;
                sum += r as usize;
                old[m] = r0;
                m += 1;
            }
            for p in pos.iter_mut() {
                let behind: i8 = old.iter().map(|&x| i8::from(x > *p)).sum();
                *p = p.wrapping_add(behind);
            }
            for (j, &b) in rest[..m].iter().enumerate() {
                pos[b as usize] = biased((m - 1 - j) as u8);
            }
            i += m;
        }
        sum
    }
}

/// The decoder's MTF list, front first.
#[derive(Debug, Clone)]
pub(crate) struct DecodeList {
    list: [u8; 256],
}

impl DecodeList {
    /// The list `bytes[0], bytes[1], …` (front first).
    pub(crate) const fn new(bytes: &[u8; 256]) -> Self {
        Self { list: *bytes }
    }

    /// The list `0, 1, …, 255`.
    #[allow(dead_code)] // bzip2 starts from the block's alphabet
    pub(crate) const IDENTITY: Self = Self::new(&Encoder::IDENTITY.list);

    /// The entry at rank 0.
    #[allow(dead_code)] // the standalone codec does not need it
    #[inline(always)]
    pub(crate) fn front(&self) -> u8 {
        self.list[0]
    }

    /// Move the entry at rank `r` to the front and return it.
    ///
    /// Below rank 16 the first 16 entries are shifted as one `u128`: a
    /// load and a store at the list's start, which the next call's load
    /// can take straight from the store buffer. A `memmove` instead
    /// writes them one place further on, so the next call's loads,
    /// straddling those stores, wait for them to reach the cache.
    #[inline(always)]
    pub(crate) fn decode(&mut self, r: u8) -> u8 {
        let r = r as usize;
        let b = self.list[r];
        if r < 16 {
            let (head, _) = self.list.split_first_chunk_mut::<16>().unwrap();
            let x = u128::from_le_bytes(*head);
            let low = ((1u128 << (8 * r)) << 8).wrapping_sub(1);
            *head = ((x & !low) | (((x << 8) | u128::from(b)) & low)).to_le_bytes();
        } else {
            self.list.copy_within(0..r, 1);
            self.list[0] = b;
        }
        b
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn matches_naive() {
        let front: [u8; 5] = [9, 3, 200, 0, 17];
        let mut enc = Encoder::IDENTITY;
        let mut scratch = [0u8; 5];
        let rev: Vec<u8> = front.iter().rev().copied().collect();
        enc.encode(&rev, &mut scratch);
        let mut naive = enc.list;
        assert_eq!(naive[..5], front);
        let mut dec = DecodeList::new(&naive);
        let mut s = 7u32;
        // Stretches of small and of large ranks, so both forms and the
        // switches between them are exercised.
        let mut input = Vec::new();
        let mut want = Vec::new();
        for i in 0..40000 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let b = if (i / 3000) % 2 == 0 {
                (s >> 24) as u8
            } else {
                naive[(s >> 29) as usize]
            };
            let r = naive.iter().position(|&x| x == b).unwrap();
            naive.copy_within(0..r, 1);
            naive[0] = b;
            input.push(b);
            want.push(r as u8);
        }
        let mut got = vec![0u8; input.len()];
        // Uneven pieces, as a streaming caller would pass them.
        let mut at = 0;
        for step in [1usize, 700, 5, 3000, 9000].iter().cycle() {
            let end = (at + step).min(input.len());
            enc.encode(&input[at..end], &mut got[at..end]);
            at = end;
            if at == input.len() {
                break;
            }
        }
        assert_eq!(got, want);
        for (&r, &b) in want.iter().zip(&input) {
            assert_eq!(dec.decode(r), b);
            assert_eq!(dec.front(), b);
        }
        assert_eq!(dec.list, naive);
    }
}
