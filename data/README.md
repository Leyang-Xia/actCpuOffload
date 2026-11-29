# Data Directory

- 将真实训练采集得到的 `*.jsonl` Activation Trace 或原始 `.bf16` Tensor 样本放入 `data/raw/`（该子目录已在 `.gitignore` 中排除，不会意外提交大文件）。
- 可以使用 `src/act_cpu_offload/traces/pytorch_hook.py` 中的 `ActivationTraceRecorder` 或 `src/act_cpu_offload/traces/synthetic.py` 生成标准格式的 Trace 文件。
