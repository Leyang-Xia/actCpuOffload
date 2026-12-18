# Ascend 910B + Kunpeng ARM64 SwapCore Experiment Kit (Qwen3-VL 8B)

> **Scope Notice (Phase A)**: This kit provides the preflight probe, `ARM64-NEON` native build/bench script, `MindSpeed-MM` AST inspector, standalone NPU/CPU SwapCore reference gate, controlled-variable YAML overlays, and A/B log/JSON parser. It **does not** contain upstream `MindSpeed-MM` 4-file source patches, and **no Ascend 910B real-machine training numbers exist yet** (`288 MiB/rank` / `2.25 GiB` across 8 ranks are design estimates; real integration and metrics are collected in intranet Stage 2–4).

Standalone preflight, native ARM64-NEON build/benchmark, MindSpeed MM AST audit, NPU SwapCore lossless A/B gate, and multi-rank log/JSON parser for validating AdaCode activation compression on MindSpeed MM FSDP2 (`NON_MEGATRON=true`).

## Directory Layout

```text
experiments/ascend_qwen3vl_swapcore/
├── README.md
├── configs/
│   ├── qwen3vl_8b_stash_baseline_ondemand.overlay.yaml
│   ├── qwen3vl_8b_stash_adacode_ondemand.overlay.yaml
│   ├── qwen3vl_8b_stash_adacode_slab2g.overlay.yaml
│   └── qwen3vl_8b_stash_adacode_native_arena.overlay.yaml
└── scripts/
    ├── 00_preflight_env.sh
    ├── 01_build_and_bench_native.sh
    ├── 02_inspect_mindspeed_mm.py
    ├── 03_run_npu_standalone_bench.py
    └── 04_parse_ab_results.py
```

## Controlled-Variable YAML Overlays

All four overlays under `configs/` explicitly disable orthogonal offload/recompute/quantization features (`fsdp2_cpu_offload_policy: false`, `adamw_swap: false`, `op_replay: false`, `device_payload_quantization: false`) and pin `features.activation_offload_plan` to `impl: stash`, `capacity_mb: 0`, and `enable_prefetch: false`:

| Overlay | `cpu_arena_slab_size_mb` | `cpu_compression` | Purpose |
|---|---:|---|---|
| `qwen3vl_8b_stash_baseline_ondemand.overlay.yaml` | `null` | `enabled: false` | Round 1 uncompressed on-demand baseline |
| `qwen3vl_8b_stash_adacode_ondemand.overlay.yaml` | `null` | `enabled: true`, `storage_mode: cpu_bytes`, `codec_threads: 1` | Round 1 pure net-saving A/B without 2 GiB slab retention |
| `qwen3vl_8b_stash_adacode_slab2g.overlay.yaml` | `2048` | `enabled: true`, `storage_mode: cpu_bytes`, `codec_threads: 1` | Round 2 measurement of MindSpeed MM 2 GiB default slab retention |
| `qwen3vl_8b_stash_adacode_native_arena.overlay.yaml` | `null` | `enabled: true`, `storage_mode: native_arena`, `arena_chunk_bytes: 16777216`, `nt_store_policy: auto` | Phase B C++ `SharedArenaPool` + adaptive NT-store probe |

## Step-by-Step Execution

### 1. Environment & Hardware Preflight

```bash
./experiments/ascend_qwen3vl_swapcore/scripts/00_preflight_env.sh \
  --output-dir ./ascend_preflight_out
```

Generates `preflight_report.txt` and `preflight_report.json` (OS/kernel, `uname -m`, CPU/NUMA/cache topology, RAM, `ulimit -l` memlock limit, `g++`/`cmake`, `npu-smi info`, CANN env vars, and `torch`/`torch_npu`/`mindspeed_mm` paths). Safe to run on macOS or CPU-only hosts.

### 2. Build & Benchmark Native C++17 AdaCode (Kunpeng ARM64-NEON)

```bash
./experiments/ascend_qwen3vl_swapcore/scripts/01_build_and_bench_native.sh \
  --output-dir ./ascend_native_out \
  --march-native
```

Builds `native/build` (Release), verifies `actc_simd_backend` (`ARM64-NEON` on `aarch64`), runs `ctest`, `./native/build/bench_phase0`, and `PYTHONPATH=src python3 -m unittest discover -s tests -q`.

### 3. Inspect MindSpeed MM SwapCore Target Files via AST

```bash
python3 experiments/ascend_qwen3vl_swapcore/scripts/02_inspect_mindspeed_mm.py \
  --repo-root /path/to/MindSpeed-MM \
  --output ./mindspeed_mm_audit.json
```

Omit `--repo-root` to auto-discover an installed `mindspeed_mm` package. Extracts exact line numbers and signatures for `swap_core.py`, `slab_arena.py`, `swap_manager.py`, `act_stash.py`, `apply_features.py`, `feature_args.py`, and the corresponding `tests/ut_fsdp/features/memory/` unit tests.

### 4. Standalone NPU / CPU SwapCore Gate & 36-Layer Synthetic A/B

```bash
PYTHONPATH=src python3 experiments/ascend_qwen3vl_swapcore/scripts/03_run_npu_standalone_bench.py \
  --device auto \
  --layers 36 \
  --seq-len 1024 \
  --hidden-size 4096 \
  --steps 3 \
  --warmup 1 \
  --storage-mode both \
  --codec-threads 1 \
  --output ./npu_standalone_bench.json
```

Pass `--run-offload-modes` on `npu` or `cuda` to also run Suite C (5-mode `CudaAdaCodeOffload` / `AsyncCudaAdaCodeOffload` benchmark).

### 5. Parse Single-Rank or 8-Rank A/B Logs & JSONs

```bash
python3 experiments/ascend_qwen3vl_swapcore/scripts/04_parse_ab_results.py \
  --baseline logs/baseline/ \
  --compressed logs/adacode/ \
  --output-md ./ab_report.md \
  --output-json ./ab_report.json
```

Supports single files, comma-separated paths, glob patterns, or directories. Evaluates bit-exactness / loss & grad-norm alignment, 4-way compression outcomes and effective CR (`allocated_bytes + metadata_bytes`), pinned pool peak & step-end retention, host peak (per-rank + same-timestamp sum + sum-of-peaks upper bound) & process RSS delta, first-step vs steady-state step time overhead, and outputs `PASS` / `WARN` / `FAIL`.

## Related Documentation

- Architecture & MindSpeed MM integration design: [`docs/ascend/migration_architecture.md`](../../docs/ascend/migration_architecture.md)
- Full Stage 0–4 Qwen3-VL 8B experiment handbook: [`docs/ascend/qwen3vl_8b_experiment_handbook.md`](../../docs/ascend/qwen3vl_8b_experiment_handbook.md)
- Intranet DeepSeek handoff & diagnostic report protocol: [`docs/ascend/deepseek_handoff_and_feedback_protocol.md`](../../docs/ascend/deepseek_handoff_and_feedback_protocol.md)
