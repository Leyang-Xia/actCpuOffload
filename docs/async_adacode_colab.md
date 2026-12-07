# Colab T4 Asynchronous AdaCode Offload Runbook

Use [async_adacode_colab_t4.ipynb](../notebooks/async_adacode_colab_t4.ipynb) to compare synchronous and asynchronous activation offload on a Google Colab **NVIDIA Tesla T4** runtime.

## Runtime Prerequisites

1. Select **Runtime -> Change runtime type -> T4 GPU** in Google Colab.
2. Confirm `torch.cuda.get_device_name(0)` reports `Tesla T4`.
3. Note that Turing (`sm_75`) GPUs do not support native BF16 Tensor Core GEMMs (`torch.cuda.is_bf16_supported() == False`). The benchmark passes `--bf16-fallback auto` by default, which automatically activates `BF16EmulatedLinear` (FP32 matrix multiplication with genuine `torch.bfloat16` saved input activations) so AdaCode compression and async prefetch still exercise real BF16 activations on T4.

## Exact Reproduction Commands

```bash
git clone --branch feat/cuda-adacode-offload https://github.com/Leyang-Xia/actCpuOffload.git
cd actCpuOffload

cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build -j --target act_codec_shared test_adacode
./native/build/test_adacode

PYTHONPATH=src python3 -m unittest discover -s tests -v

PYTHONPATH=src python3 scripts/run_cuda_adacode_offload.py \
  --mode all \
  --steps 5 \
  --warmup 2 \
  --prefetch-depth 2 \
  --codec-threads 0 \
  --max-workers 2 \
  --bf16-fallback auto \
  --no-archive \
  --output results/async_adacode_colab_t4.json \
  --html results/async_adacode_colab_t4.html
```

## Outputs & Scope Caveats

- JSON artifact: `results/async_adacode_colab_t4.json` (plus timestamped copy under `results/colab_t4_<timestamp>/`)
- Self-contained HTML report: `results/async_adacode_colab_t4.html`
- Standard Colab T4 instances expose few host vCPUs (typically 2) and PCIe Gen3 x16 links, while using emulated FP32 GEMMs for BF16 linear layers. Step-time ratios and deadline waits measured on T4 reflect that host/PCIe balance and do not directly generalize to higher-core workstations or native-BF16 Ampere/Blackwell GPUs.
