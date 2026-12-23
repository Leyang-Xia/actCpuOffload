# PivCo vs AdaCode per-tensor comparison fields

Output JSONL: one object per tensor from `saved/*.bf16.index.jsonl` (sliced by `offset`/`nbytes`).
Non-BF16 files (`.bool`/`.i64`/`.i32`/`.u64`) are excluded.

## Protocol
- **warmup**: discarded timed calls before sampling
- **repeats**: number of timed samples; reported time is the **median** (index `repeats/2` after sort)
- **threads_fixed**: always `[1, 4]` — never `hardware_concurrency()`
- **online**: `encode(..., prior=nullptr)` — codebook/window fit on the **current** tensor inside encode
- **reuse-prior**: `fit_prior` on the **previous tensor in the same operator `.bf16` file** (ascending `tensor_index`), then `encode(..., &prior)`
  - AdaCode: always applies the provided `Prior` (`reuse_prior_applied=true` when measured)
  - PivCo: applies only if prior covers all present exponents; otherwise encode refits and `reuse_prior_applied=false`
- First tensor in each operator file has `reuse_measured=false` (no prior)
- Online decode times (`online_dec_ns_*`) are for the **online-encoded** payload
- Reuse decode times (`reuse_dec_ns_*`) are for the **reuse-prior encoded** payload, which can store a different codebook and code lengths
- Reuse encode time does **not** include `fit_prior` of the previous tensor; the prior is treated as already built
- Reuse-prior source is the previous tensor in the same operator `.bf16` file
- PivCo may refit internally when the prior does not cover current exponents; `reuse_prior_applied` records whether the supplied prior was actually used
- When `reuse_measured` is false (first tensor of an operator `.bf16` file, or no previous tensor), reuse numeric fields are `-1` and `reuse_roundtrip_ok` is `false`
- Roundtrip: bit-exact `decode(online_encode(x)) == x` for each codec (`roundtrip_ok`), and bit-exact `decode(reuse_encode(x)) == x` when reuse is measured (`reuse_roundtrip_ok`)
- Throughput (original bytes/s) = `orig_bytes / (ns * 1e-9)`

## Top-level fields
| field | meaning |
|---|---|
| model | model directory name |
| operator | operator name |
| bin_file / index_file | paths under data/raw (read-only) |
| tensor_index | 0-based line index within that index file |
| step / layer / shape / dtype | from index JSONL |
| offset / orig_bytes | byte offset and tensor byte size |
| warmup / repeats / threads_fixed / timing_agg | protocol |
| reuse_prior_definition | exact reuse definition used |
| isa_bf16_simd | BF16 split/merge backend for PivCo wrapper |
| isa_pivco_prims | PivCo-Huffman primitive table actually selected |
| isa_adacode_simd | AdaCode SIMD backend name |
| comp_size_rule_pivco / comp_size_rule_adacode | what compressed bytes include |

## Per-codec object (`pivco_bf16`, `adacode_contiguous_opt`, `adacode_zero_aware`)
| field | meaning |
|---|---|
| comp_bytes | compressed payload size with **all wire overhead** |
| roundtrip_ok | bit-exact online encode→decode |
| online_enc_ns_1t / online_enc_ns_4t | median online encode time (ns) |
| online_dec_ns_1t / online_dec_ns_4t | median decode time (ns) of online payload |
| reuse_measured | whether a previous same-file tensor prior existed |
| reuse_prior_applied | whether prior was actually used without refit |
| reuse_prior_source_tensor_index | source tensor_index of the prior, or -1 |
| reuse_enc_ns_1t / reuse_enc_ns_4t | median reuse-prior encode time (ns), or -1. Does not include fitting the prior of the previous tensor |
| reuse_comp_bytes | size of the reuse-prior encoded payload, including all wire overhead, same rule as `comp_bytes`; `-1` when reuse is not measured |
| reuse_dec_ns_1t / reuse_dec_ns_4t | median decode time (ns) of the reuse-prior payload, same warmup and repeats as online; `-1` when reuse is not measured |
| reuse_roundtrip_ok | bit-exact decode of the reuse-prior payload; `false` when reuse is not measured |

## Not included
- Python `HuffmanExpCodec` throughput (no same-language SIMD). Ratio-only comparisons were not run in this pass.
- No “better than AdaCode” conclusion is written into the output.
