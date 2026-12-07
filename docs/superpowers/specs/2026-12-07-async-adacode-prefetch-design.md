# Async AdaCode Activation Prefetch Design

## Goal

Add an experimental asynchronous activation-offload path that overlaps GPU computation with D2H copies and CPU encoding during forward, then prefetches decode and H2D transfers ahead of backward use. Keep the current synchronous path unchanged as the correctness and timing baseline.

## Scope

The change targets the existing `CudaAdaCodeOffload` experiment harness and its ToyTransformer benchmark. It adds two opt-in modes, `async_raw` and `async_adacode`, plus telemetry and a Colab reproducibility notebook.

The synchronous `resident`, `raw`, and `adacode` modes retain their current behavior and output fields.

## Design

### Runtime objects

`AsyncCudaAdaCodeOffload` owns the asynchronous lifecycle and reuses `OffloadStats` for aggregate accounting. Each packed tensor is represented by an internal handle containing:

- original shape, dtype, device, and raw byte count
- pinned host storage or an AdaCode block
- D2H-ready event
- encode future when compression is enabled
- H2D-ready GPU tensor and event after prefetch
- lifecycle state used to prevent double scheduling and premature release

The public constructor accepts `mode`, `selector`, `min_elements`, `pin_memory`, `prefetch_depth`, `codec_threads`, and `record_metadata`.

### Forward pack path

1. The hook obtains a contiguous detached CUDA view and makes the D2H stream wait for the current compute stream.
2. It submits a nonblocking copy into pinned host storage on the dedicated D2H stream and records an event.
3. The hook returns the handle immediately. CUDA allocator lifetime is protected with `record_stream`.
4. A background worker waits for the D2H event. `async_raw` publishes the pinned buffer. `async_adacode` converts the BF16 bits and calls the native codec with the configured thread count.

The forward compute stream does not wait for D2H or encode unless host staging capacity or an internal error requires bounded fallback.

### Backward prefetch path

The first version uses the observed saved-tensor pack order and reverse access heuristic used by the sequential ToyTransformer. When a handle is requested by `_unpack`, the manager:

1. schedules the requested handle if it is not already ready
2. schedules up to `prefetch_depth` earlier handles for CPU decode and H2D
3. returns a GPU tensor whose ready event is waited on by the current compute stream

The H2D stream records a ready event after the copy. The current compute stream waits on that event before returning the tensor to Autograd. If access order diverges from the heuristic, the requested handle falls back to an immediate wait and remains correct.

### Resource bounds

`prefetch_depth` bounds speculative GPU residency. A bounded executor and `codec_threads` prevent unlimited CPU work. Decode tasks have priority over encode tasks when both queues are ready. Host buffers remain live until their corresponding H2D event completes.

### Failure handling

- Unsupported dtype or tensor size follows the existing raw pinned path.
- A codec expansion uses the existing raw fallback payload.
- A failed background future is re-raised from `_unpack` and all outstanding streams are synchronized during context exit.
- `__exit__` waits for worker futures, synchronizes dedicated streams, and releases pinned and compressed buffers before returning.

## Telemetry

The async result records the existing counters plus:

- `prefetch_requests`
- `prefetch_hits`
- `prefetch_waits`
- `prefetch_depth`
- `deadline_wait_s`
- `encode_queue_wait_s`
- `decode_queue_wait_s`

Training timing remains a full iteration from just before forward through `optimizer.step()` and the final device synchronization. The report adds mean, p50, and p95 step time when enough measured steps are available.

## Benchmark contract

The CUDA benchmark runs the following modes with identical model, seed, input, warmup, and measured steps:

1. `resident`
2. synchronous `raw`
3. `async_raw`
4. synchronous `adacode`
5. `async_adacode`

The JSON and HTML outputs report step timing, loss equality, GPU peak, host peak, raw traffic, stored bytes, compression ratio, prefetch hit rate, and deadline waits. The benchmark must preserve the existing synchronous artifact fields.

## Colab artifact

Add a notebook under `notebooks/` that clones or uses the repository, builds the native codec, installs the CUDA PyTorch dependency when needed, runs the fixed comparison, and saves JSON and HTML artifacts. The notebook prints the GPU name, PyTorch/CUDA versions, commit SHA, command line, and output paths so results remain attributable to a specific runtime.

## Validation

- Existing non-CUDA unit tests continue to pass.
- New unit tests cover handle state transitions, reverse-order prefetch scheduling, duplicate scheduling, raw fallback, and error propagation without requiring CUDA.
- CUDA tests cover bit-exact roundtrip and equality of resident, synchronous, and asynchronous losses when CUDA is available.
- Colab validation compares all five modes and records deadline waits. A successful run does not claim that one Colab GPU generalizes to other hardware.

## Non-goals

- Changing the synchronous implementation.
- Reducing PCIe bytes through GPU-side compression.
- Supporting arbitrary Autograd graph scheduling beyond the reverse-order heuristic in this experiment.
