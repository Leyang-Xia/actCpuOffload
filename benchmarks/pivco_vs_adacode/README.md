# How to run compare_saved_tensors

```bash
cmake -S native -B cmake-build-release -DCMAKE_BUILD_TYPE=Release
cmake --build cmake-build-release -j$(nproc) --target compare_saved_tensors

OUT=benchmarks/pivco_vs_adacode
mkdir -p "$OUT"
RAW=/home/leyang/projects/actCpuOffload/data/raw/gpu_activation_datasets

# Full run (warmup=1, repeats=5)
for m in Qwen3-1.7B opt-1.3b granite-3.1-1b-a400m-base; do
  ./cmake-build-release/compare_saved_tensors "$m" "$RAW/$m/saved" \
    "$OUT/${m}.jsonl" 1 5
done
```

See `FIELDS.md` for field meanings.
