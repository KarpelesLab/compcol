# Benchmark snapshot

Output of `cargo run --release --features all --example bench` on
2026-12-07 (Linux 6.18, AMD Ryzen Threadripper PRO 9995WX, a shared host
with other jobs running, so expect ±10–15% noise on any single cell).
Reproduce via:

```sh
cargo run --release --features all --example bench
```

For a single codec + input without the reference subprocess overhead,
`examples/micro.rs` gives cleaner before/after numbers (it reuses
pre-faulted buffers across runs, so allocator page faults don't skew
the fast codecs):

```sh
cargo run --release --features all --example micro -- lz4 lorem 1048576 20 enc
```

The previous snapshot (2026-07) was taken on an Intel i9-14900K; the
absolute numbers below are not comparable with it, the Δ columns are.

## Quick "which algorithm should I use?" guide

Numbers below are for **1 MiB Lorem ipsum** input on this host —
roughly representative of highly repetitive text, so they flatter every
LZ codec; see the per-codec notes below for real-file numbers. Higher
MB/s is faster; lower output is smaller.

| Goal | Algorithm | Output (B) | Our enc MB/s | Our dec MB/s |
|---|---|---|---|---|
| **Fastest encode + decode** | `lz4` | 11109 | 14809 | 21885 |
| **Fastest, tiny LZ output** | `lzo` | 13325 | 13367 | 15854 |
| **Best ratio + good speed** | `zstd` | 394 | 5495 | 15534 |
| **Best ratio (general data)** | `xz` / `lzma` | 588 / 564 | 209 / 201 | 3048 / 5678 |
| **Most universal (Unix tooling)** | `gzip` | 5729 | 1073 | 3085 |
| **Web content** | `brotli` | 375 | 2358 | 14796 |
## How to read this

- **Bytes** — input size.
- **Ours: out** — output size from our encoder.
- **Ours: ratio** — `out / input` (lower is better).
- **Ours: enc ms / dec ms** — median wall-clock time for the full
  streaming codec round-trip with 64 KiB caller-side buffers.
- **Ours: enc MB/s / dec MB/s** — throughput. **`bytes / 1e6 / sec`**
  i.e. decimal MB/s.
- **Reference** — system tool we shelled out to.
- **Ref: enc / dec MB/s** — throughput of the reference, **including
  subprocess fork+exec startup** (~1–3 ms on Linux). Inputs are
  1 MiB+ so the overhead is <5% of the work for slow codecs and
  5–20% for very fast ones (`lz4`, `snappy`, `lzo`).
- **Δ enc / Δ dec** — `ours / ref` MB/s. **`1.0` means equal,
  `>1` means ours is faster, `<1` means ours is slower.**

## Detailed results

Throughput in MB/s (decimal). Time in ms. Median of 3 timed runs
after 1 warmup.

| Algorithm | Input | Bytes | Ours: out | Ours: ratio | Ours: enc ms | Ours: enc MB/s | Ours: dec ms | Ours: dec MB/s | Reference | Ref: ratio | Ref: enc ms | Ref: enc MB/s | Ref: dec ms | Ref: dec MB/s | Δ enc | Δ dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `adc` | Lorem 1 MiB | 1048576 | 103789 | 0.10 | 1.54 | 679.1 | 0.15 | 7137 | — | — | — | — | — | — | — | — |
| `adc` | Zeros 1 MiB | 1048576 | 46955 | 0.04 | 1.23 | 850.0 | 0.17 | 6260 | — | — | — | — | — | — | — | — |
| `adc` | Random 1 MiB | 1048576 | 1056742 | 1.01 | 2.62 | 399.6 | 0.05 | 19677 | — | — | — | — | — | — | — | — |
| `amiga_lzx` | Lorem 1 MiB | 1048576 | 1049092 | 1.00 | 0.11 | 9875 | 0.07 | 16085 | — | — | — | — | — | — | — | — |
| `amiga_lzx` | Zeros 1 MiB | 1048576 | 1049092 | 1.00 | 0.10 | 10042 | 0.06 | 16275 | — | — | — | — | — | — | — | — |
| `amiga_lzx` | Random 1 MiB | 1048576 | 1049092 | 1.00 | 0.10 | 10084 | 0.06 | 16771 | — | — | — | — | — | — | — | — |
| `arsenic` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `arsenic` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `arsenic` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `bcj-arm` | Lorem 1 MiB | 1048576 | 1048576 | 1.00 | 0.13 | 7820 | 0.15 | 7043 | — | — | — | — | — | — | — | — |
| `bcj-arm` | Zeros 1 MiB | 1048576 | 1048576 | 1.00 | 0.13 | 8253 | 0.15 | 7049 | — | — | — | — | — | — | — | — |
| `bcj-arm` | Random 1 MiB | 1048576 | 1048576 | 1.00 | 0.15 | 7212 | 0.16 | 6611 | — | — | — | — | — | — | — | — |
| `bcj-arm64` | Lorem 1 MiB | 1048576 | 1048576 | 1.00 | 0.37 | 2816 | 0.37 | 2861 | — | — | — | — | — | — | — | — |
| `bcj-arm64` | Zeros 1 MiB | 1048576 | 1048576 | 1.00 | 0.36 | 2942 | 0.38 | 2782 | — | — | — | — | — | — | — | — |
| `bcj-arm64` | Random 1 MiB | 1048576 | 1048576 | 1.00 | 0.42 | 2510 | 0.41 | 2580 | — | — | — | — | — | — | — | — |
| `bcj-armt` | Lorem 1 MiB | 1048576 | 1048576 | 1.00 | 0.23 | 4577 | 0.23 | 4637 | — | — | — | — | — | — | — | — |
| `bcj-armt` | Zeros 1 MiB | 1048576 | 1048576 | 1.00 | 0.22 | 4729 | 0.23 | 4638 | — | — | — | — | — | — | — | — |
| `bcj-armt` | Random 1 MiB | 1048576 | 1048576 | 1.00 | 0.36 | 2919 | 0.35 | 2960 | — | — | — | — | — | — | — | — |
| `bcj-ia64` | Lorem 1 MiB | 1048576 | 1048576 | 1.00 | 0.12 | 8960 | 0.11 | 9164 | — | — | — | — | — | — | — | — |
| `bcj-ia64` | Zeros 1 MiB | 1048576 | 1048576 | 1.00 | 0.10 | 10697 | 0.10 | 10178 | — | — | — | — | — | — | — | — |
| `bcj-ia64` | Random 1 MiB | 1048576 | 1048576 | 1.00 | 0.28 | 3694 | 0.28 | 3746 | — | — | — | — | — | — | — | — |
| `bcj-ppc` | Lorem 1 MiB | 1048576 | 1048576 | 1.00 | 0.15 | 6992 | 0.16 | 6462 | — | — | — | — | — | — | — | — |
| `bcj-ppc` | Zeros 1 MiB | 1048576 | 1048576 | 1.00 | 0.14 | 7325 | 0.16 | 6416 | — | — | — | — | — | — | — | — |
| `bcj-ppc` | Random 1 MiB | 1048576 | 1048576 | 1.00 | 0.19 | 5549 | 0.20 | 5259 | — | — | — | — | — | — | — | — |
| `bcj-riscv` | Lorem 1 MiB | 1048576 | 1048576 | 1.00 | 0.21 | 5108 | 0.20 | 5123 | — | — | — | — | — | — | — | — |
| `bcj-riscv` | Zeros 1 MiB | 1048576 | 1048576 | 1.00 | 0.20 | 5275 | 0.20 | 5163 | — | — | — | — | — | — | — | — |
| `bcj-riscv` | Random 1 MiB | 1048576 | 1048576 | 1.00 | 0.31 | 3411 | 0.30 | 3487 | — | — | — | — | — | — | — | — |
| `bcj-sparc` | Lorem 1 MiB | 1048576 | 1048576 | 1.00 | 0.17 | 6028 | 0.16 | 6643 | — | — | — | — | — | — | — | — |
| `bcj-sparc` | Zeros 1 MiB | 1048576 | 1048576 | 1.00 | 0.17 | 6285 | 0.16 | 6654 | — | — | — | — | — | — | — | — |
| `bcj-sparc` | Random 1 MiB | 1048576 | 1048576 | 1.00 | 0.20 | 5152 | 0.18 | 5967 | — | — | — | — | — | — | — | — |
| `bcj-x86` | Lorem 1 MiB | 1048576 | 1048576 | 1.00 | 0.10 | 9990 | 0.10 | 10134 | — | — | — | — | — | — | — | — |
| `bcj-x86` | Zeros 1 MiB | 1048576 | 1048576 | 1.00 | 0.10 | 10633 | 0.10 | 10157 | — | — | — | — | — | — | — | — |
| `bcj-x86` | Random 1 MiB | 1048576 | 1048576 | 1.00 | 0.16 | 6594 | 0.15 | 6886 | — | — | — | — | — | — | — | — |
| `brotli` | Lorem 1 MiB | 1048576 | 375 | 0.00 | 0.44 | 2358 | 0.07 | 14796 | brotli | 0.00 | 12.0 | 87.7 | 2.02 | 519.9 | 26.9 | 28.5 |
| `brotli` | Zeros 1 MiB | 1048576 | 88 | 0.00 | 0.55 | 1922 | 0.06 | 18362 | brotli | 0.00 | 18.1 | 57.9 | 3.41 | 307.7 | 33.2 | 59.7 |
| `brotli` | Random 1 MiB | 1048576 | 1048590 | 1.00 | 9.66 | 108.6 | 0.10 | 10655 | brotli | 1.00 | 237.6 | 4.41 | 1.77 | 591.5 | 24.6 | 18.0 |
| `bwt` | Lorem 1 MiB | 1048576 | 1048608 | 1.00 | 15.8 | 66.4 | 2.75 | 380.7 | — | — | — | — | — | — | — | — |
| `bwt` | Zeros 1 MiB | 1048576 | 1048608 | 1.00 | 3.72 | 282.1 | 2.16 | 484.9 | — | — | — | — | — | — | — | — |
| `bwt` | Random 1 MiB | 1048576 | 1048608 | 1.00 | 14.9 | 70.4 | 3.40 | 308.5 | — | — | — | — | — | — | — | — |
| `bzip2` | Lorem 1 MiB | 1048576 | 1849 | 0.00 | 18.0 | 58.1 | 3.75 | 279.9 | — | — | — | — | — | — | — | — |
| `bzip2` | Zeros 1 MiB | 1048576 | 45 | 0.00 | 1.49 | 702.4 | 0.64 | 1646 | — | — | — | — | — | — | — | — |
| `bzip2` | Random 1 MiB | 1048576 | 1050728 | 1.00 | 30.8 | 34.1 | 19.4 | 54.0 | — | — | — | — | — | — | — | — |
| `crunch` | Lorem 1 MiB | 1048576 | 251093 | 0.24 | 5.85 | 179.2 | 2.06 | 508.0 | — | — | — | — | — | — | — | — |
| `crunch` | Zeros 1 MiB | 1048576 | 1864 | 0.00 | 2.16 | 486.5 | 0.09 | 11715 | — | — | — | — | — | — | — | — |
| `crunch` | Random 1 MiB | 1048576 | 1435991 | 1.37 | 6.71 | 156.2 | 5.10 | 205.6 | — | — | — | — | — | — | — | — |
| `deflate` | Lorem 1 MiB | 1048576 | 5711 | 0.01 | 0.82 | 1283 | 0.19 | 5520 | py-deflate | 0.00 | 13.7 | 76.3 | 12.0 | 87.2 | 16.8 | 63.3 |
| `deflate` | Zeros 1 MiB | 1048576 | 1812 | 0.00 | 0.77 | 1353 | 0.20 | 5253 | py-deflate | 0.00 | 13.0 | 80.7 | 12.8 | 81.8 | 16.8 | 64.2 |
| `deflate` | Random 1 MiB | 1048576 | 1048898 | 1.00 | 16.5 | 63.7 | 0.06 | 17238 | py-deflate | 1.00 | 31.5 | 33.3 | 11.6 | 90.6 | 1.91 | 190.2 |
| `deflate64` | Lorem 1 MiB | 1048576 | 358 | 0.00 | 1.23 | 849.3 | 0.05 | 19411 | — | — | — | — | — | — | — | — |
| `deflate64` | Zeros 1 MiB | 1048576 | 81 | 0.00 | 1.22 | 859.3 | 0.05 | 19607 | — | — | — | — | — | — | — | — |
| `deflate64` | Random 1 MiB | 1048576 | 1048738 | 1.00 | 20.4 | 51.4 | 0.05 | 19120 | — | — | — | — | — | — | — | — |
| `delta` | Lorem 1 MiB | 1048576 | 1048576 | 1.00 | 0.04 | 24916 | 0.36 | 2875 | — | — | — | — | — | — | — | — |
| `delta` | Zeros 1 MiB | 1048576 | 1048576 | 1.00 | 0.04 | 27174 | 0.37 | 2865 | — | — | — | — | — | — | — | — |
| `delta` | Random 1 MiB | 1048576 | 1048576 | 1.00 | 0.04 | 24769 | 0.37 | 2848 | — | — | — | — | — | — | — | — |
| `gzip` | Lorem 1 MiB | 1048576 | 5729 | 0.01 | 0.98 | 1073 | 0.34 | 3085 | gzip | 0.00 | 1.82 | 577.5 | 0.84 | 1249 | 1.86 | 2.47 |
| `gzip` | Zeros 1 MiB | 1048576 | 1830 | 0.00 | 0.92 | 1138 | 0.35 | 2978 | gzip | 0.00 | 1.71 | 613.0 | 2.43 | 431.9 | 1.86 | 6.90 |
| `gzip` | Random 1 MiB | 1048576 | 1048916 | 1.00 | 16.5 | 63.7 | 0.21 | 5066 | gzip | 1.00 | 21.6 | 48.5 | 2.00 | 525.0 | 1.31 | 9.65 |
| `h2-huffman` | Lorem 1 MiB | 1048576 | 733534 | 0.70 | 0.83 | 1258 | 1.54 | 682.9 | — | — | — | — | — | — | — | — |
| `h2-huffman` | Zeros 1 MiB | 1048576 | 1703936 | 1.62 | 0.80 | 1313 | 3.92 | 267.3 | — | — | — | — | — | — | — | — |
| `h2-huffman` | Random 1 MiB | 1048576 | 2384877 | 2.27 | 4.45 | 235.8 | 5.70 | 183.9 | — | — | — | — | — | — | — | — |
| `huffman` | Lorem 1 MiB | 1048576 | 543734 | 0.52 | 1.41 | 741.2 | 1.61 | 650.5 | — | — | — | — | — | — | — | — |
| `huffman` | Zeros 1 MiB | 1048576 | 131078 | 0.13 | 1.21 | 869.8 | 0.09 | 11591 | — | — | — | — | — | — | — | — |
| `huffman` | Random 1 MiB | 1048576 | 1048582 | 1.00 | 1.38 | 757.8 | 2.60 | 403.4 | — | — | — | — | — | — | — | — |
| `lh1` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lh1` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lh1` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lh2` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lh2` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lh2` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lh4` | Lorem 1 MiB | 1048576 | 5435 | 0.01 | 1.99 | 525.6 | 0.12 | 9042 | — | — | — | — | — | — | — | — |
| `lh4` | Zeros 1 MiB | 1048576 | 527 | 0.00 | 1.86 | 564.1 | 0.09 | 11423 | — | — | — | — | — | — | — | — |
| `lh4` | Random 1 MiB | 1048576 | 1049712 | 1.00 | 9.02 | 116.3 | 3.22 | 326.0 | — | — | — | — | — | — | — | — |
| `lh5` | Lorem 1 MiB | 1048576 | 5435 | 0.01 | 2.02 | 518.2 | 0.11 | 9182 | — | — | — | — | — | — | — | — |
| `lh5` | Zeros 1 MiB | 1048576 | 527 | 0.00 | 1.86 | 564.9 | 0.09 | 11512 | — | — | — | — | — | — | — | — |
| `lh5` | Random 1 MiB | 1048576 | 1049686 | 1.00 | 9.93 | 105.6 | 3.23 | 325.1 | — | — | — | — | — | — | — | — |
| `lh6` | Lorem 1 MiB | 1048576 | 5436 | 0.01 | 1.96 | 536.1 | 0.11 | 9355 | — | — | — | — | — | — | — | — |
| `lh6` | Zeros 1 MiB | 1048576 | 527 | 0.00 | 1.86 | 564.4 | 0.09 | 11170 | — | — | — | — | — | — | — | — |
| `lh6` | Random 1 MiB | 1048576 | 1049815 | 1.00 | 16.5 | 63.7 | 3.25 | 322.4 | — | — | — | — | — | — | — | — |
| `lh7` | Lorem 1 MiB | 1048576 | 5436 | 0.01 | 1.92 | 546.9 | 0.11 | 9242 | — | — | — | — | — | — | — | — |
| `lh7` | Zeros 1 MiB | 1048576 | 527 | 0.00 | 1.84 | 570.9 | 0.09 | 11568 | — | — | — | — | — | — | — | — |
| `lh7` | Random 1 MiB | 1048576 | 1050216 | 1.00 | 21.4 | 49.0 | 3.30 | 318.1 | — | — | — | — | — | — | — | — |
| `lz4` | Lorem 1 MiB | 1048576 | 11109 | 0.01 | 0.07 | 14809 | 0.05 | 21885 | lz4 | 0.00 | 1.68 | 624.4 | 2.27 | 461.9 | 23.7 | 47.4 |
| `lz4` | Zeros 1 MiB | 1048576 | 4340 | 0.00 | 0.06 | 17638 | 0.05 | 21804 | lz4 | 0.00 | 1.53 | 685.0 | 2.03 | 516.4 | 25.7 | 42.2 |
| `lz4` | Random 1 MiB | 1048576 | 1052772 | 1.00 | 0.21 | 4886 | 0.07 | 16041 | lz4 | 1.00 | 2.34 | 447.5 | 2.45 | 428.2 | 10.9 | 37.5 |
| `lz4-frame` | Lorem 1 MiB | 1048576 | 7626 | 0.01 | 0.17 | 6062 | 0.15 | 6967 | — | — | — | — | — | — | — | — |
| `lz4-frame` | Zeros 1 MiB | 1048576 | 4336 | 0.00 | 0.16 | 6503 | 0.15 | 6968 | — | — | — | — | — | — | — | — |
| `lz4-frame` | Random 1 MiB | 1048576 | 1048655 | 1.00 | 0.44 | 2403 | 0.15 | 6994 | — | — | — | — | — | — | — | — |
| `lz5` | Lorem 1 MiB | 1048576 | 1048619 | 1.00 | 0.08 | 13862 | 0.05 | 21763 | — | — | — | — | — | — | — | — |
| `lz5` | Zeros 1 MiB | 1048576 | 1048619 | 1.00 | 0.07 | 15454 | 0.05 | 21359 | — | — | — | — | — | — | — | — |
| `lz5` | Random 1 MiB | 1048576 | 1048619 | 1.00 | 0.07 | 14046 | 0.05 | 21442 | — | — | — | — | — | — | — | — |
| `lzah` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lzah` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lzah` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lzf` | Lorem 1 MiB | 1048576 | 18406 | 0.02 | 0.87 | 1199 | 0.07 | 14033 | — | — | — | — | — | — | — | — |
| `lzf` | Zeros 1 MiB | 1048576 | 11918 | 0.01 | 0.81 | 1289 | 0.06 | 16865 | — | — | — | — | — | — | — | — |
| `lzf` | Random 1 MiB | 1048576 | 1081085 | 1.03 | 3.50 | 299.4 | 0.09 | 11994 | — | — | — | — | — | — | — | — |
| `lzfse` | Lorem 1 MiB | 1048576 | 1065 | 0.00 | 1.10 | 949.0 | 0.11 | 9209 | — | — | — | — | — | — | — | — |
| `lzfse` | Zeros 1 MiB | 1048576 | 763 | 0.00 | 1.06 | 986.2 | 0.11 | 9973 | — | — | — | — | — | — | — | — |
| `lzfse` | Random 1 MiB | 1048576 | 1048796 | 1.00 | 43.4 | 24.2 | 0.10 | 10983 | — | — | — | — | — | — | — | — |
| `lzham` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lzham` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lzham` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lzma` | Lorem 1 MiB | 1048576 | 564 | 0.00 | 5.21 | 201.2 | 0.18 | 5678 | py-lzma | 0.00 | 31.1 | 33.7 | 12.3 | 85.1 | 5.96 | 66.7 |
| `lzma` | Zeros 1 MiB | 1048576 | 255 | 0.00 | 4.53 | 231.3 | 0.38 | 2765 | py-lzma | 0.00 | 25.9 | 40.6 | 14.2 | 73.7 | 5.70 | 37.5 |
| `lzma` | Random 1 MiB | 1048576 | 1062892 | 1.01 | 105.5 | 9.94 | 22.9 | 45.8 | py-lzma | 1.01 | 169.0 | 6.20 | 35.0 | 30.0 | 1.60 | 1.53 |
| `lzma2` | Lorem 1 MiB | 1048576 | 535 | 0.00 | 4.90 | 214.1 | 0.20 | 5136 | xz-raw | 0.00 | 15.7 | 66.9 | 1.08 | 969.2 | 3.20 | 5.30 |
| `lzma2` | Zeros 1 MiB | 1048576 | 225 | 0.00 | 4.05 | 259.1 | 0.19 | 5460 | xz-raw | 0.00 | 11.1 | 94.2 | 3.28 | 319.8 | 2.75 | 17.1 |
| `lzma2` | Random 1 MiB | 1048576 | 1048634 | 1.00 | 104.1 | 10.1 | 0.09 | 11097 | xz-raw | 1.00 | 155.3 | 6.75 | 1.16 | 903.0 | 1.49 | 12.3 |
| `lznt1` | Lorem 1 MiB | 1048576 | 229980 | 0.22 | 1.60 | 654.8 | 0.34 | 3117 | — | — | — | — | — | — | — | — |
| `lznt1` | Zeros 1 MiB | 1048576 | 1538 | 0.00 | 0.78 | 1344 | 0.04 | 27713 | — | — | — | — | — | — | — | — |
| `lznt1` | Random 1 MiB | 1048576 | 1049090 | 1.00 | 3.14 | 333.5 | 0.04 | 27487 | — | — | — | — | — | — | — | — |
| `lzo` | Lorem 1 MiB | 1048576 | 13325 | 0.01 | 0.08 | 13367 | 0.07 | 15854 | — | — | — | — | — | — | — | — |
| `lzo` | Zeros 1 MiB | 1048576 | 4386 | 0.00 | 0.06 | 16400 | 0.05 | 20135 | — | — | — | — | — | — | — | — |
| `lzo` | Random 1 MiB | 1048576 | 1052874 | 1.00 | 0.14 | 7420 | 0.06 | 16622 | — | — | — | — | — | — | — | — |
| `lzs` | Lorem 1 MiB | 1048576 | 35298 | 0.03 | 0.11 | 9932 | 0.14 | 7548 | — | — | — | — | — | — | — | — |
| `lzs` | Zeros 1 MiB | 1048576 | 34965 | 0.03 | 0.07 | 14596 | 0.15 | 6903 | — | — | — | — | — | — | — | — |
| `lzs` | Random 1 MiB | 1048576 | 1169298 | 1.12 | 2.61 | 402.4 | 1.43 | 731.5 | — | — | — | — | — | — | — | — |
| `lzss` | Lorem 1 MiB | 1048576 | 124153 | 0.12 | 1.62 | 647.0 | 0.24 | 4327 | — | — | — | — | — | — | — | — |
| `lzss` | Zeros 1 MiB | 1048576 | 123797 | 0.12 | 1.21 | 863.1 | 0.31 | 3399 | — | — | — | — | — | — | — | — |
| `lzss` | Random 1 MiB | 1048576 | 1179350 | 1.12 | 5.41 | 193.6 | 0.82 | 1280 | — | — | — | — | — | — | — | — |
| `lzw` | Lorem 1 MiB | 1048576 | 52217 | 0.05 | 6.91 | 151.7 | 1.18 | 888.4 | compress | 0.05 | 7.94 | 132.0 | 2.76 | 380.3 | 1.15 | 2.34 |
| `lzw` | Zeros 1 MiB | 1048576 | 1866 | 0.00 | 2.23 | 470.4 | 0.09 | 11439 | compress | 0.00 | 3.10 | 337.8 | 1.94 | 539.7 | 1.39 | 21.2 |
| `lzw` | Random 1 MiB | 1048576 | 1299379 | 1.24 | 15.8 | 66.4 | 6.96 | 150.7 | — | — | — | — | — | — | — | — |
| `lzx` | Lorem 1 MiB | 1048576 | 1049093 | 1.00 | 0.11 | 9477 | 0.07 | 15963 | — | — | — | — | — | — | — | — |
| `lzx` | Zeros 1 MiB | 1048576 | 1049093 | 1.00 | 0.11 | 9572 | 0.07 | 15897 | — | — | — | — | — | — | — | — |
| `lzx` | Random 1 MiB | 1048576 | 1049093 | 1.00 | 0.11 | 9575 | 0.07 | 15851 | — | — | — | — | — | — | — | — |
| `mtf` | Lorem 1 MiB | 1048576 | 1048576 | 1.00 | 3.01 | 348.1 | 3.78 | 277.1 | — | — | — | — | — | — | — | — |
| `mtf` | Zeros 1 MiB | 1048576 | 1048576 | 1.00 | 0.37 | 2872 | 3.10 | 337.7 | — | — | — | — | — | — | — | — |
| `mtf` | Random 1 MiB | 1048576 | 1048576 | 1.00 | 4.80 | 218.3 | 8.00 | 131.1 | — | — | — | — | — | — | — | — |
| `packbits` | Lorem 1 MiB | 1048576 | 1056768 | 1.01 | 0.62 | 1700 | 0.05 | 19651 | — | — | — | — | — | — | — | — |
| `packbits` | Zeros 1 MiB | 1048576 | 16384 | 0.02 | 0.10 | 10731 | 0.06 | 17576 | — | — | — | — | — | — | — | — |
| `packbits` | Random 1 MiB | 1048576 | 1056760 | 1.01 | 0.48 | 2190 | 0.05 | 19232 | — | — | — | — | — | — | — | — |
| `ppmd` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `ppmd` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `ppmd` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `quantum` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `quantum` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `quantum` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `range` | Lorem 1 MiB | 1048576 | 559034 | 0.53 | 18.7 | 55.9 | 11.9 | 88.4 | — | — | — | — | — | — | — | — |
| `range` | Zeros 1 MiB | 1048576 | 23127 | 0.02 | 15.3 | 68.4 | 9.26 | 113.3 | — | — | — | — | — | — | — | — |
| `range` | Random 1 MiB | 1048576 | 1060557 | 1.01 | 24.6 | 42.6 | 29.2 | 35.9 | — | — | — | — | — | — | — | — |
| `rar1` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rar1` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rar1` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rar2` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rar2` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rar2` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rar3` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rar3` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rar3` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rar5` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rar5` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rar5` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `rle` | Lorem 1 MiB | 1048576 | 2059536 | 1.96 | 0.62 | 1696 | 0.43 | 2416 | — | — | — | — | — | — | — | — |
| `rle` | Zeros 1 MiB | 1048576 | 8226 | 0.01 | 0.08 | 13358 | 0.04 | 25108 | — | — | — | — | — | — | — | — |
| `rle` | Random 1 MiB | 1048576 | 2088794 | 1.99 | 0.53 | 1978 | 0.41 | 2587 | — | — | — | — | — | — | — | — |
| `rle90` | Lorem 1 MiB | 1048576 | 1048576 | 1.00 | 0.50 | 2091 | 0.31 | 3355 | — | — | — | — | — | — | — | — |
| `rle90` | Zeros 1 MiB | 1048576 | 12339 | 0.01 | 0.09 | 12321 | 0.06 | 18957 | — | — | — | — | — | — | — | — |
| `rle90` | Random 1 MiB | 1048576 | 1052714 | 1.00 | 0.64 | 1629 | 0.40 | 2591 | — | — | — | — | — | — | — | — |
| `sit13` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `sit13` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `sit13` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `snappy` | Lorem 1 MiB | 1048576 | 49552 | 0.05 | 0.11 | 9985 | 0.12 | 8923 | — | — | — | — | — | — | — | — |
| `snappy` | Zeros 1 MiB | 1048576 | 49157 | 0.05 | 0.10 | 10087 | 0.15 | 6939 | — | — | — | — | — | — | — | — |
| `snappy` | Random 1 MiB | 1048576 | 1048583 | 1.00 | 0.10 | 10284 | 0.08 | 12912 | — | — | — | — | — | — | — | — |
| `squashed` | Lorem 1 MiB | 1048576 | 164576 | 0.16 | 7.03 | 149.1 | 1.23 | 851.2 | — | — | — | — | — | — | — | — |
| `squashed` | Zeros 1 MiB | 1048576 | 2353 | 0.00 | 2.15 | 488.5 | 0.09 | 11236 | — | — | — | — | — | — | — | — |
| `squashed` | Random 1 MiB | 1048576 | 1611120 | 1.54 | 10.7 | 98.1 | 5.64 | 186.0 | — | — | — | — | — | — | — | — |
| `squeeze` | Lorem 1 MiB | 1048576 | 544094 | 0.52 | 2.26 | 464.3 | 4.08 | 257.2 | — | — | — | — | — | — | — | — |
| `squeeze` | Zeros 1 MiB | 1048576 | 3104 | 0.00 | 0.46 | 2303 | 0.08 | 12438 | — | — | — | — | — | — | — | — |
| `squeeze` | Random 1 MiB | 1048576 | 1054207 | 1.01 | 2.40 | 436.5 | 3.32 | 315.9 | — | — | — | — | — | — | — | — |
| `xpress` | Lorem 1 MiB | 1048576 | 438 | 0.00 | 0.06 | 18231 | 0.05 | 21037 | — | — | — | — | — | — | — | — |
| `xpress` | Zeros 1 MiB | 1048576 | 23 | 0.00 | 0.05 | 19717 | 0.05 | 19425 | — | — | — | — | — | — | — | — |
| `xpress` | Random 1 MiB | 1048576 | 1179301 | 1.12 | 3.30 | 318.0 | 1.22 | 857.4 | — | — | — | — | — | — | — | — |
| `xpress-huffman` | Lorem 1 MiB | 1048576 | 8102 | 0.01 | 1.25 | 836.5 | 0.28 | 3784 | — | — | — | — | — | — | — | — |
| `xpress-huffman` | Zeros 1 MiB | 1048576 | 4476 | 0.00 | 1.08 | 968.4 | 0.25 | 4205 | — | — | — | — | — | — | — | — |
| `xpress-huffman` | Random 1 MiB | 1048576 | 1053560 | 1.00 | 16.6 | 63.1 | 3.30 | 317.5 | — | — | — | — | — | — | — | — |
| `xz` | Lorem 1 MiB | 1048576 | 588 | 0.00 | 5.01 | 209.1 | 0.34 | 3048 | xz | 0.00 | 15.9 | 65.8 | 1.81 | 579.3 | 3.18 | 5.26 |
| `xz` | Zeros 1 MiB | 1048576 | 280 | 0.00 | 4.42 | 237.5 | 0.34 | 3104 | xz | 0.00 | 11.0 | 95.2 | 3.57 | 294.0 | 2.50 | 10.6 |
| `xz` | Random 1 MiB | 1048576 | 1048688 | 1.00 | 100.8 | 10.4 | 0.23 | 4478 | xz | 1.00 | 156.6 | 6.69 | 1.77 | 590.9 | 1.55 | 7.58 |
| `zip-implode` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `zip-implode` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `zip-implode` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `zip-reduce` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `zip-reduce` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `zip-reduce` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `zip-shrink` | Lorem 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `zip-shrink` | Zeros 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `zip-shrink` | Random 1 MiB | 1048576 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `zlib` | Lorem 1 MiB | 1048576 | 5717 | 0.01 | 0.90 | 1165 | 0.27 | 3934 | py-zlib | 0.00 | 13.3 | 78.7 | 11.6 | 90.1 | 14.8 | 43.6 |
| `zlib` | Zeros 1 MiB | 1048576 | 1818 | 0.00 | 0.84 | 1243 | 0.27 | 3869 | py-zlib | 0.00 | 13.6 | 77.3 | 12.8 | 82.0 | 16.1 | 47.2 |
| `zlib` | Random 1 MiB | 1048576 | 1048904 | 1.00 | 16.4 | 64.0 | 0.14 | 7616 | py-zlib | 1.00 | 32.0 | 32.7 | 11.6 | 90.3 | 1.95 | 84.4 |
| `zstd` | Lorem 1 MiB | 1048576 | 394 | 0.00 | 0.19 | 5495 | 0.07 | 15534 | zstd | 0.00 | 3.74 | 280.2 | 1.40 | 748.8 | 19.6 | 20.7 |
| `zstd` | Zeros 1 MiB | 1048576 | 41 | 0.00 | 0.38 | 2784 | 0.05 | 21672 | zstd | 0.00 | 3.79 | 276.6 | 1.56 | 670.2 | 10.1 | 32.3 |
| `zstd` | Random 1 MiB | 1048576 | 1048609 | 1.00 | 0.17 | 6352 | 0.06 | 18913 | zstd | 1.00 | 3.95 | 265.3 | 1.67 | 626.1 | 23.9 | 30.2 |

## What the numbers say

The 2026-12 speed pass (see the git log) touched nearly every codec.
Highlights on this host, measured with `micro` or on real files as noted:

- **`zstd`**: encode on Lorem/Random 6–8 GB/s (incompressible blocks
  are detected and stored raw). On real files, level 1 runs at 85–94%
  of system `zstd -1 --single-thread`, level 2 at 77–85% and level 3 at
  89–93%, with output smaller than the reference's at levels 1–3.
  Levels ≤ 3 declare the same small windows as the reference
  (512 KiB / 1 MiB / 2 MiB). Decode is at 96–107% of libzstd 1.5.7 in
  cycles per byte on real files (system zstd output at levels 1, 3, 9
  and 19), one-shot and streaming.
- **`lz4` / `lz4-frame`**: the frame encoder uses the fast parse by
  default (sizes within 0.1% of `lz4 -1`; levels ≥ 3 keep the HC parse)
  and runs at 3–8 GB/s; frame decode is 8.5 GB/s on Lorem.
- **`xz` / `lzma`**: one shared decoder kernel; decode matches liblzma
  on binaries and is 6–9% behind on text and source in cycles per byte
  (part of it is the CRC-64, table-driven here, CLMUL in system xz).
  Level 6 encode is level with or faster than `xz -6` with sizes within
  ~1%; level 3 is 3–8% smaller than `xz -3` but 2–3× slower. Zeros
  encode ~230 MB/s at level 6.
- **`deflate` / `zlib` / `gzip`**: inflate runs at 2.0–2.5× the system
  zlib 1.3 and 1.2–1.55× zlib-rs on real data, and streaming into
  output buffers as small as 256 B runs at whole-buffer speed (the
  decoder holds 3× its window, 96 KiB for the default 32 KiB window, and
  decodes ahead into it). `deflate64` does the same inside its 64 KiB
  ring, and its level 6 encode is level with `deflate` level 6. CRC-32
  ~9–10 GB/s, Adler-32 17–20 GB/s.
- **`brotli`**: 4 MiB window by default (`Encoder::with_window_bits`);
  quality 6 output is now within −4% … +2.3% of `brotli -q 6` on real
  files (it was ~24% larger with the old 64 KiB window). Random input is
  stored, at ~110 MB/s.
- **`bzip2`**: output stays byte-identical to `/usr/bin/bzip2`; on real
  files encode is ~2× and decode ~2.3× the system tool. Highly
  repetitive blocks (Lorem) no longer hit libbzip2's slow fallback sort.
  The inverse BWT walks 12 chains at once at every block size, so the
  standalone `bwt` codec decodes 4 MiB blocks 3–5× faster than before.
- **RAR3 / RAR5 / LZX**: windows are no longer zeroed up front (short
  streams with large windows decode 6–30× faster), the E8 filters scan a
  word at a time, and RAR5 output goes straight from the window to the
  caller.
- **LZX / LHA / deflate64 / lzf / lznt1 / xpress / lzs / bcj filters**:
  decoders 5–100× faster on runs and repeats (overlapping copies are
  no longer byte-at-a-time); bcj filters 3–14 GB/s.

**Ratio notes**:
- `lz4`, `zstd` match or beat the reference on text.
- `lzw` Random: **1.24** — bit-for-bit identical to system `compress
  -cf`; 1.24 is the `.Z` format floor on incompressible input.
- `lzma` is **1.01×** on Random (no stored chunks in `.lzma`); `xz`
  stores incompressible LZMA2 chunks and lands at 1.00.

## Deflate encoder vs in-process zlib (2026-10)

*Historical (2026-10, Apple M5 Max). Superseded by the 2026-12 numbers in
"What the numbers say" above; kept for the before/after context.*

The snapshot above times the system tools as subprocesses. This table
compares the raw deflate encoder against zlib called **in-process**
(Python's `zlib.compressobj(level, DEFLATED, -15)`, system zlib 1.2.12),
on a different host: Apple M5 Max, macOS. Each row is the best of 5
runs over a 4 MB input (words: `/usr/share/dict/words`, 2.5 MB; rust:
this crate's `src/**/*.rs` concatenated; mixed: `/bin/zsh`,
`/usr/bin/ssh` and `/bin/bash` concatenated; lorem: one 120-byte
sentence repeated; random: `/dev/urandom`). Our encoder streams into a
64 KiB output buffer. "Before" is the encoder as of v0.7.7 plus the
level-0/strategy work, before the speed pass.

| Input | Level | Before: size | Before: MB/s | After: size | After: MB/s | zlib: size | zlib: MB/s | After / zlib speed |
|---|---|---|---|---|---|---|---|---|
| words | 1 | 794984 | 148.7 | 793690 | 264.0 | 901742 | 190.0 | 1.39× |
| words | 6 | 759754 | 30.9 | 759623 | 43.0 | 754211 | 33.3 | 1.29× |
| words | 9 | 759666 | 14.2 | 759666 | 15.7 | 754271 | 14.3 | 1.10× |
| rust | 1 | 1121787 | 141.9 | 1092160 | 303.8 | 1166315 | 222.9 | 1.36× |
| rust | 6 | 948438 | 55.5 | 948378 | 89.4 | 943056 | 70.1 | 1.28× |
| rust | 9 | 942202 | 17.9 | 942202 | 21.3 | 934739 | 18.0 | 1.18× |
| mixed | 1 | 1975095 | 88.4 | 1958677 | 177.9 | 2008434 | 123.3 | 1.44× |
| mixed | 6 | 1880291 | 33.8 | 1879457 | 59.0 | 1894491 | 38.0 | 1.55× |
| mixed | 9 | 1870112 | 12.6 | 1870110 | 16.4 | 1883868 | 14.1 | 1.16× |
| lorem | 1 | 16914 | 814.2 | 16914 | 1958 | 27300 | 1559 | 1.26× |
| lorem | 6 | 16914 | 817.2 | 16914 | 1910 | 13680 | 701.8 | 2.72× |
| lorem | 9 | 16914 | 820.6 | 16914 | 1962 | 13680 | 704.9 | 2.78× |
| random | 1 | 4001225 | 83.7 | 4001225 | 117.6 | 4001220 | 88.9 | 1.32× |
| random | 6 | 4001225 | 82.2 | 4001225 | 116.3 | 4001225 | 88.0 | 1.32× |
| random | 9 | 4001225 | 80.5 | 4001225 | 115.1 | 4001225 | 87.8 | 1.31× |

Output sizes moved by at most +0.1% at any level 1–9 on these inputs
(most shrank; level 1 by up to 2.6%). The zlib and gzip wrappers add
the trailer checksums, which are cheap next to the encoder (Adler-32
~20 GB/s, CRC-32 ~7 GB/s on this host, see the decoding section), so
e.g. rust level 6 encodes at ~88 MB/s in all three containers.

What changed: a multiplicative 3-byte hash (fewer collisions, shorter
chains); a chain walk that starts from the head returned by the insert,
rejects candidates on the four bytes ending at the current best length,
and only looks for matches longer than the pending lazy one; zlib's
`max_lazy` cut-off at levels 6–7; literal/length and distance
histograms tallied during the LZ77 pass (no second pass, no per-block
copy of the block bytes for the stored fallback); an in-place
Moffat–Katajainen Huffman builder (package-merge only when a code would
exceed 15 bits); and a branch-free 64-bit bit writer over a pre-sized
buffer, with length/distance codes and extra bits merged into one write.

## Known issues surfaced by the bench

1. **`brotli` quality 9** keeps a full optimal parse: its output is
   about 8% smaller than `brotli -q 9`, but it is about 7× slower.
   Quality 10 is smaller and faster than `brotli -q 10`; quality 11 is
   ~2.6× faster than `brotli -q 11` and ~0.7% larger (2,439,344 vs
   2,422,155 bytes on 4 MB each of XML, `oui.txt`, Rust source and an
   ELF binary; most of the gap is on the binary, whose parse still takes
   ~8% more explicit distances).
2. **`lzma` / `xz` level 3** uses the binary tree with an optimal parse:
   smaller than `xz -3` but 2–3× slower.
3. **`zstd` level 2 encode** runs at 77–85% of the reference; closing
   the gap costs output size with the two-table matcher.
4. **`lzma` / `xz` decode** is 6–9% behind liblzma on text (compiler
   output vs liblzma's hand-written assembly, and a table-driven
   CRC-64 since `forbid(unsafe_code)` rules out CLMUL).

## Deflate / zlib / gzip decoding vs zlib

*Historical (2026-10, Apple M5 Max). Superseded by the 2026-12 numbers in
"What the numbers say" above; kept for the before/after context.*

The `deflate` / `zlib` / `gzip` decode rows in the table above predate
the 2026-10 table-driven inflate (fast loop, decoding straight into the
caller's buffer) and the faster Adler-32 / CRC-32. Measured on
2026-10-31 on an Apple M5 Max (macOS 26) against the system zlib 1.2.12
through Python's `zlib.decompress` on the same inputs, each compressed by
zlib at the given level. Decimal MB/s of decompressed output, best of 15,
whole stream decoded into one buffer:

| Input (size) | Format | Level | Before | Now | zlib | Now / zlib |
|---|---|---|---|---|---|---|
| `/usr/share/dict/words` (2.5 MB) | raw deflate | 1 | 197 | 923 | 1007 | 0.92 |
| | raw deflate | 6 | 223 | 898 | 878 | 1.02 |
| | raw deflate | 9 | 224 | 902 | 885 | 1.02 |
| Rust sources (3.8 MB) | raw deflate | 1 | 249 | 1235 | 1536 | 0.80 |
| | raw deflate | 6 | 313 | 1534 | 1685 | 0.91 |
| | raw deflate | 9 | 328 | 1559 | 1691 | 0.92 |
| Mach-O binaries (4.3 MB) | raw deflate | 1 | 226 | 862 | 931 | 0.93 |
| | raw deflate | 6 | 242 | 975 | 1029 | 0.95 |
| | raw deflate | 9 | 248 | 1003 | 1037 | 0.97 |
| Runs (4 MB) | raw deflate | 1 | 964 | 4663 | 5061 | 0.92 |
| | raw deflate | 6 | 6888 | 25196 | 22668 | 1.11 |
| | raw deflate | 9 | 15607 | 37122 | 27706 | 1.34 |
| words | zlib (Adler-32) | 6 | 218 | 866 | 857 | 1.01 |
| Rust sources | zlib | 6 | 291 | 1392 | 1574 | 0.88 |
| binaries | zlib | 6 | 232 | 908 | 985 | 0.92 |
| runs | zlib | 6 | 2513 | 12844 | 11392 | 1.13 |
| words | gzip (CRC-32) | 6 | 211 | 793 | 848 | 0.94 |
| Rust sources | gzip | 6 | 276 | 1214 | 1627 | 0.75 |
| binaries | gzip | 6 | 221 | 817 | 1027 | 0.80 |
| runs | gzip | 6 | 1863 | 5259 | 15404 | 0.34 |

With 64 KiB output buffers (the usual streaming loop) ours runs 5–10%
below the whole-buffer numbers (zlib through Python's `decompressobj`,
which adds interpreter overhead, drops 13–40%). The remaining gzip gap
is CRC-32: the system zlib uses the ARMv8 CRC instructions, which safe
Rust cannot reach, so ours is a four-way interleaved slice-by-8 at
~7 GB/s (Adler-32 vectorises to ~20 GB/s).

## Caveats

- All numbers outside the deflate-vs-zlib section reflect a **single
  host** (Linux 6.18 / AMD Ryzen Threadripper PRO 9995WX, shared with other jobs). Throughputs scale with the host's L1/L2 sizes and DRAM
  bandwidth; the **Δ ratios** are more portable than the absolute
  MB/s numbers.
- Reference timings are **single-shot subprocesses**: each median
  run pays one fork+exec. For very fast codecs (lz4 at <1 ms encode
  / decode) the subprocess overhead is a meaningful fraction of the
  measured time, so the reference looks artificially slow there.
  Read those `Δ` cells as "ours including no startup vs reference
  including ~2 ms startup" and adjust mentally.
- A more rigorous comparison would link against the reference
  libraries directly (in-process). That requires FFI dependencies
  (`libdeflate-sys`, `zstd-sys`, etc.) which compcol's zero-dep
  policy forbids.
