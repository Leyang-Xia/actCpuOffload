# FP8 AdaCode 内网激活压缩实验结果记录（act_dump_fp8）

> 本文记录 Leyang Xia 回传的 FP8 内网实验结果，来源为回传报告全文。执行指令见 `docs/reports/fp8_adacode_intranet_handoff.md`，本文不修改 handoff。
>
> 压缩率只用唯一口径：`压缩率 = (1 - 压后大小 / 压前大小) × 100%`。无压缩为 0.00%，膨胀记负值。FP8 压前按每元素 1 字节，压后为编码器完整输出，包含每张量 20 字节头。主表两侧都不含 scale 元数据。
>
> 回传报告中的压缩率本身已按上述百分比口径给出，本文直接转录，没有换算。
>
> 实验时间：2026-12-23 18:05–18:11（UTC+8）；节点为 Kunpeng-920 / aarch64 / 192 核 / 1.0 TiB 内存。
>
> 回传报告引用的 `results/fp8_adacode_intranet/` 下 JSON、CSV、日志（含 `data_manifest.csv`、`fp8_synth_check.json`、`fp8_intranet_e4m3_tensor.json`、`fp8_intranet_e4m3_token.json`、`per_tensor_table.md`、`log_e4m3_tensor.txt`、`log_e4m3_token.txt`），以及 nbits 分析产物 `nbits_per_tensor_per-tensor.csv`、`nbits_per_tensor_per-token.csv`、`nbits_summary_tensor.txt`、`nbits_summary_token.txt`，均为内网产物，未随本次记录带回。本机没有这些文件，本文数字均转录自回传报告；能由报告给出的字节数复算的，已复算核对。

## 1. 结论摘要

范围限定：以下结论只针对本次数据，即 layer 0、rank 16–31、E4M3、`shape=(274,1,2048)` 的 128 个张量。不外推到其他层、其他 rank、其他序列长度、其他模型或 E5M2。

| 实验组 | 配置说明 | 元素数 | FP8 指数窗口最优 | FP8 指数窗口 contiguous | FP8 字节窗口 | BF16 contiguous | BF16 zero_aware |
|---|---|---|---|---|---|---|---|
| tensor/ 子集（per-tensor scale，128 张量，按字节加权） | 原始 E4M3 字节，per-tensor scale 导出；最优 50×nbits=2 + 78×nbits=3，均 contiguous；不含 scale | 71,827,456 | 10.31% | 10.31% | -0.00%（128/128 raw fallback） | N/A | N/A |
| token/ 子集（per-token scale，128 张量，按字节加权） | 原始 E4M3 字节，per-token scale 导出；最优 7×nbits=2 + 121×nbits=3，均 contiguous；不含 scale | 71,827,456 | 9.73% | 9.73% | -0.00%（128/128 raw fallback） | N/A | N/A |
| 合计（两种导出的按字节加权合并） | 同一批 128 个张量的两种 scale 导出合并，共 256 行，不是 256 个独立张量；不含 scale | 143,654,912 | 10.02% | 10.02% | -0.00% | N/A | N/A |

字节窗口的 -0.00% 是 -0.003564% 保留两位小数的结果，对应 raw fallback 时每张量多出的 20 字节头。

- 回传状态 SUCCESS：全部 256 行 `roundtrip=PASS`，`errors=0`，退出码 0。
- 在这批 layer 0 数据上，FP8 指数窗口编码的压缩率为 tensor/ 子集 10.31%、token/ 子集 9.73%；合计 10.02% 是同一批 128 个张量两种 scale 导出的按字节加权合并。
- 逐张量压缩率范围分开记录：tensor/ 子集逐张量 10.08%–10.69%，token/ 子集逐张量 9.16%–10.31%。
- `selector=both` 在 256/256 行上都没有选中 `zero_aware`，最优与 `contiguous` 逐字节相同。回传报告给出的零字节占比约 0.06%。
- nbits：tensor/ 子集 50 个张量选 `nbits=2`、78 个选 `nbits=3`；token/ 子集为 7 / 121。`nbits=4` 恒为 raw fallback。
- 逐张量搜索 nbits 相对全局固定 `contiguous/nbits=3`，tensor/ 子集只多 0.05 个百分点，token/ 子集多 0.00 个百分点。回传报告据此认为收益来自指数窗口本身，而不是 nbits 搜索。
- 字节窗口在 256/256 行上全部 raw fallback。
- 这批 layer 0 数据的池化指数分布是单峰的。这与 handoff 第 2 部分合成数据里 relu_sparse / moe_expert 的指数多峰现象不同；合成数据结论不适用于本批数据，本批结论也不外推。

## 2. 数据范围与环境

### 2.1 数据

| 实验组 | 配置说明 | 张量数 | 元素数 | 文件内容 | shape | scale 元数据 |
|---|---|---|---|---|---|---|
| tensor/ 子集 | per-tensor scale 导出，每个张量 1 个 FP32 scale | 128 | 71,827,456 | e4m3fn 原始小端字节，无文件头，C 顺序 | (274,1,2048) | 512 B |
| token/ 子集 | per-token scale 导出，每个序列位置 1 个 FP32 scale | 128 | 71,827,456 | e4m3fn 原始小端字节，无文件头，C 顺序 | (274,1,2048) | 140,288 B |
| 合计 | 同一批 128 个张量的两种导出 | 256 行 | 143,654,912 | 同上 | (274,1,2048) | 140,800 B |

- 每个文件 `numel=561152`。
- 数据来源（回传报告摘自随附 JSON 与 `index.json`）：128 个 `torch.bfloat16` 激活，导出时间 2026-12-16 11:25:31（UTC+8），导出脚本 `schema_version=1`。文件名为 `rank{16..31}_language_model_decoder_layers_0_c{1..8}`，即 layer 0、rank 16–31、每 rank 8 个通道组。
- 完整性：回传报告称对全部 256 个 `.fp8` 文件重算 SHA-256，与随附 JSON 的 `fp8_sha256` 全部一致（0 个 mismatch）。本次记录无法复核。
- 格式核验：回传报告称逐个读取 256 个 `.fp8.json`，`fp8_dtype` 全部为 `e4m3fn`，`scale_mode` 与所在子集一致，`numel == 文件字节数`，没有混入 BF16 或 E5M2；运行时用 `--suffix .fp8` 限定只读数据文件。
- 两种 scale 模式是同一批 128 个张量的两种量化导出，不是两组独立样本。
- 逐文件清单 `results/fp8_adacode_intranet/data_manifest.csv`：内网产物，未随本次记录带回。

### 2.2 代码与环境

| 项 | 值 |
|---|---|
| 分支 / HEAD | `feat/fp8-adacode-verify` / `9568663` |
| `git status --porcelain` | 回传报告称只有未跟踪目录，编码器与 runner 无本地修改 |
| Python | 3.10.12（`pyproject.toml` 要求 ≥3.11，见第 7 节） |
| numpy | 1.26.4 |
| torch | 2.6.0+cpu（需 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`；仅合成自检用到 torch） |

合成自检（Step 1）：回传报告称 14 行全部 `roundtrip=PASS`，14 行的三列压缩率与 handoff 第 2 部分本地合成表逐格一致。结果文件 `fp8_synth_check.json` 为内网产物，未随本次记录带回。

## 3. 实际执行命令

回传报告记录的命令如下。内网数据目录与内网用户路径已替换为占位符 `<内网数据根目录>`，输出目录保留相对路径。

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

# Step 0
git rev-parse --short HEAD                      # 9568663
git status --porcelain
python3 -c "import numpy, torch; print(numpy.__version__, torch.__version__)"

# Step 1 合成自检
python3 experiments/fp8_adacode/run_fp8_intranet.py --synthetic \
    --output-json results/fp8_adacode_intranet/fp8_synth_check.json

# Step 2 全量测量：per-tensor scale 子集
python3 experiments/fp8_adacode/run_fp8_intranet.py \
    --input <内网数据根目录>/act_dump_fp8/act_dump_fp8/tensor \
    --input-format fp8-e4m3 --suffix .fp8 \
    --output-json results/fp8_adacode_intranet/fp8_intranet_e4m3_tensor.json

# Step 2 全量测量：per-token scale 子集
python3 experiments/fp8_adacode/run_fp8_intranet.py \
    --input <内网数据根目录>/act_dump_fp8/act_dump_fp8/token \
    --input-format fp8-e4m3 --suffix .fp8 \
    --output-json results/fp8_adacode_intranet/fp8_intranet_e4m3_token.json
```

- 命令比 handoff 示例多了 `--suffix .fp8`。两个子集分开跑，以区分两种量化模式。
- 汇总与分布统计使用仓库外的临时脚本 `fp8_aggregate.py`。nbits 候选分析使用 `fp8_nbits_analysis.py`，回传报告称它从提交 `9568663` 导出 `fp8_adacode.py` 后导入其中的 `_best_window` / `_build_lut`，用与 `_encode_symbols` 相同的 wire 公式复算候选大小，并与 runner 输出逐行核对（128/128 一致）；编码器文件本身未修改。这些脚本不在本机。

## 4. 结果明细

### 4.1 逐张量分位数与压后字节

| 实验组 | 配置说明 | 均值 | 中位数 | 最小 | 最大 | p5 | p95 |
|---|---|---|---|---|---|---|---|
| tensor/ 子集 | E4M3，per-tensor scale；指数窗口最优的逐张量压缩率 | 10.31% | 10.32% | 10.08%（`rank17_..._c6`） | 10.69%（`rank19_..._c8`） | 10.14% | 10.51% |
| token/ 子集 | E4M3，per-token scale；指数窗口最优的逐张量压缩率 | 9.73% | 9.76% | 9.16%（`rank17_..._c7`） | 10.31%（`rank19_..._c1`） | 9.27% | 10.31% |

| 实验组 | 配置说明 | 压前 | 指数窗口最优压后（含每张量 20 字节头） | 字节窗口压后 | 指数窗口最优压缩率 | 字节窗口压缩率 |
|---|---|---|---|---|---|---|
| tensor/ 子集 | E4M3，per-tensor scale；不含 scale | 71,827,456 B | 64,424,036 B（61.44 MiB） | 71,830,016 B（原字节 + 128×20 B 头） | 10.31% | -0.00% |
| token/ 子集 | E4M3，per-token scale；不含 scale | 71,827,456 B | 64,837,627 B（61.83 MiB） | 71,830,016 B（原字节 + 128×20 B 头） | 9.73% | -0.00% |
| 合计 | 两种导出按字节加权合并；不含 scale | 143,654,912 B | 129,261,663 B | 143,660,032 B | 10.02% | -0.00% |

复算：由上表字节数按 `(1 - 压后 / 压前) × 100%` 计算，tensor/ 为 10.3072%，token/ 为 9.7314%，合计为 10.0193%，字节窗口为 -0.003564%，与回传报告的 10.31%、9.73%、10.02%、-0.00% 一致。合计行的压后字节由两个子集相加得到。

### 4.2 编码器配置选择

| 实验组 | 配置说明 | 最优选中 contiguous/nbits=2 | 最优选中 contiguous/nbits=3 | 最优选中 zero_aware | 指数窗口 raw fallback | 字节窗口 raw fallback |
|---|---|---|---|---|---|---|
| tensor/ 子集 | E4M3，per-tensor scale，128 张量 | 50 | 78 | 0 | 0 | 128 |
| token/ 子集 | E4M3，per-token scale，128 张量 | 7 | 121 | 0 | 0 | 128 |

- `selector=both` 与 `selector=contiguous` 在 256 行上压缩率完全相同。
- 字节窗口失败原因：回传报告称每行 `byte_window_config` 记录为“候选 contiguous/nbits=1 不划算”。FP8 字节的符号位是最高位，正负两簇把字节分布拉成双峰，nbits=1 的窗口只能覆盖 2 个字节值，覆盖率低，最终触发 raw fallback。

### 4.3 nbits 选择与候选比较

回传报告称以下候选大小由编码器自己的候选评分复算，并与 runner 输出逐行核对一致。复算脚本与明细均为内网产物，未随本次记录带回，本次记录未重算候选。

| 实验组 | 配置说明 | 选 nbits=2 的张量数 | 选 nbits=3 的张量数 | 组内加权压缩率（nbits=2 / nbits=3） | base_exp 分布 | 异常比例（逐张量） |
|---|---|---|---|---|---|---|
| tensor/ 子集 | E4M3，per-tensor scale；指数窗口最优选中的 nbits | 50 | 78 | 10.44% / 10.22% | exp=4 ×14、5 ×72、8 ×42 | 3.52%–28.55%（中位 3.89%） |
| token/ 子集 | E4M3，per-token scale；指数窗口最优选中的 nbits | 7 | 121 | 10.31% / 9.70% | exp=6 ×57、7 ×64、9 ×7 | 3.64%–28.60%（中位 4.69%） |

回传报告称：选 `nbits=3` 的张量异常比例只有 3.5%–5.9%；选 `nbits=2` 的张量异常比例约 28%，但每个异常只花 4 bit，总体仍略优。

| 实验组 | 配置说明 | contiguous nbits=1 | contiguous nbits=2 | contiguous nbits=3 | contiguous nbits=4 | zero_aware nbits=2 | zero_aware nbits=3 | zero_aware nbits=4 | 逐张量取最优（实际采用） |
|---|---|---|---|---|---|---|---|---|---|
| tensor/ 子集 | E4M3，per-tensor scale；各候选按元素加权的压缩率，括号内为该候选被选中的张量数 | 1.86%（0） | 10.05%（50） | 10.26%（78） | -0.00%（0，全部 raw fallback） | 1.89%（0） | 9.23%（0） | -0.00%（0） | 10.31% |
| token/ 子集 | E4M3，per-token scale；各候选按元素加权的压缩率，括号内为该候选被选中的张量数 | 0.45%（0） | 8.29%（7） | 9.73%（121） | -0.00%（0，全部 raw fallback） | 0.23%（0） | 8.30%（0） | -0.00%（0） | 9.73% |

- `nbits=4` 在指数模式下为 4 bit lane + 4 bit payload = 8 bit/元素，再加 20 B 头与 block 表，不短于原字节，因此每次都 raw fallback。
- `zero_aware` 的 `nbits=3` 比 contiguous `nbits=3` 低 1.03 个百分点（tensor/）/ 1.43 个百分点（token/）。
- 相对固定 `contiguous/nbits=3`：tensor/ 子集从 10.26% 到 10.31%（+0.05 个百分点），token/ 子集从 9.73% 到 9.73%（+0.00 个百分点）。

| 实验组 | 配置说明 | nbits=2 相对 nbits=3 的差值中位数（百分点，正值表示 nbits=2 更好） | 范围 |
|---|---|---|---|
| tensor/ 子集，选 nbits=2 的 50 个 | E4M3，per-tensor scale | +0.156 | +0.013 … +0.325 |
| tensor/ 子集，选 nbits=3 的 78 个 | E4M3，per-tensor scale | -0.359 | -1.028 … -0.074 |
| token/ 子集，选 nbits=2 的 7 个 | E4M3，per-token scale | +0.064 | 7 个张量完全相同 |
| token/ 子集，选 nbits=3 的 121 个 | E4M3，per-token scale | -1.392 | -2.881 … -0.020 |

| 实验组 | 配置说明 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 |
|---|---|---|---|---|---|---|---|---|---|
| tensor/ 子集 | E4M3，per-tensor scale；按通道组统计选 nbits=2 / nbits=3 的张量数 | 6 / 10 | 6 / 10 | 6 / 10 | 6 / 10 | 6 / 10 | 6 / 10 | 6 / 10 | 8 / 8 |
| token/ 子集 | E4M3，per-token scale；按通道组统计选 nbits=2 / nbits=3 的张量数 | 1 / 15 | 1 / 15 | 1 / 15 | 1 / 15 | 1 / 15 | 1 / 15 | 1 / 15 | 0 / 16 |

字节窗口：回传报告称 128/128 个最优候选都是 `contiguous/nbits=1`。即使这个候选，其 wire 大小也比原样存储大 10.25%–10.58%（tensor/）/ 10.52%–10.93%（token/），所以全部 raw fallback。这里的“大 10.25%”等是候选 wire 大小相对原字节的超出幅度，不是压缩率；raw fallback 后实际记录的压缩率为 -0.00%。

### 4.4 逐张量明细

256 行逐张量完整表格 `per_tensor_table.md`、原始 JSON `fp8_intranet_e4m3_tensor.json` / `fp8_intranet_e4m3_token.json`、终端输出 `log_e4m3_tensor.txt` / `log_e4m3_token.txt` 均为内网产物，未随本次记录带回。

## 5. 分布观察

回传报告称对 256 个 `.fp8` 文件的全部 143,654,912 个字节做统计，E4M3 指数 = `(byte>>3)&0xF`。原始直方图文件为内网产物，未随本次记录带回。

| 实验组 | 配置说明 | exp 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tensor/ 子集 | E4M3，per-tensor scale；128 文件池化的指数占比 | 0.30% | 0.32% | 0.62% | 1.23% | 2.37% | 4.29% | 6.67% | 10.39% | 18.19% | 26.57% | 21.61% | 6.51% | 0.80% | 0.09% | 0.03% | 0.01% |
| token/ 子集 | E4M3，per-token scale；128 文件池化的指数占比 | 0.09% | 0.07% | 0.15% | 0.30% | 0.60% | 1.21% | 2.40% | 4.78% | 9.33% | 17.14% | 25.84% | 24.05% | 11.05% | 2.60% | 0.32% | 0.08% |

- 这批 layer 0 数据的池化指数分布是单峰的：tensor/ 子集峰值在 exp 9（26.57%），token/ 子集峰值在 exp 10（25.84%），exp 11 为 24.05%。
- “128/128 个张量都不存在占 ≥2% 质量的次峰”是回传报告的陈述。本次记录没有逐张量直方图，无法复核。
- FP8 字节因符号位分成正负两簇：回传报告记为“是”。符号位为 1 的比例逐张量 49.98%–50.70%（均值 50.30%）。这是字节层面的正负分簇，不是指数双峰。
- 零字节逐张量占比 0.05%–0.10%（均值 0.06%）。
- 单张量内指数集中度：单个张量最热的一个指数 bin 占 24.29%–30.71%；覆盖 99% 元素需要 9–11 个不同指数值（中位数 10）。
- token/ 子集的指数分布比 tensor/ 子集略宽：token/ 子集 exp 8–11 占 76.4%，tensor/ 子集 exp 8–10 占 66.4%。回传报告认为这与 token/ 子集压缩率低约 0.58 个百分点一致。
- 按通道组 `c1..c8` 的加权压缩率：tensor/ 子集 10.30%–10.35%，token/ 子集 9.72%–9.74%。

## 6. 与本地合成结果的关系（仅供对照，不是结论）

| 实验组 | 配置说明 | 指数窗口最优 | 字节窗口 | zero_aware 被选中 | 指数分布 |
|---|---|---|---|---|---|
| 本地合成 BF16→E4M3（handoff 第 2 部分） | 合成 BF16 转 E4M3，7 个算子 | 4.07%–18.00% | 除 relu_sparse（32.53%）外全部 raw fallback | swiglu E4M3、relu_sparse | relu_sparse 零值双峰、moe_expert 次峰 |
| 本次内网 E4M3 | layer 0、rank 16–31，shape (274,1,2048)，128 个张量的两种导出 | 逐张量范围：tensor/ 子集 10.08%–10.69%，token/ 子集 9.16%–10.31% | 256/256 行 raw fallback | 0/256 行 | 池化分布单峰，无零值峰 |

本批数据的压缩率落在合成算子区间的中段，但分布形态不同。结论只以本批内网数据为准，且只适用于第 1 节限定的范围。

## 7. 限制与口径备注

### 7.1 数据覆盖

- 只有 layer 0、rank 16–31、每 rank 8 个通道组的 128 个张量，全部 shape `(274,1,2048)`。不代表其他层、其他 rank、其他序列长度或其他模型。
- 回传报告称原始 BF16 `.pt` 在内网机器上已不存在，因此 BF16 contiguous / zero_aware 两列为 `N/A`。用 FP8 反量化再转 BF16 得到的数据不是同一份原始 BF16，未采用。
- 数据只有 E4M3，未测 E5M2。
- 两种 scale 模式是同一批 128 个张量的两种量化导出，不是两组独立样本。合计 10.02% 是这两种导出的按字节加权合并。

### 7.2 度量边界与 scale 口径

- 只测压缩率。两次运行各约 8.1 s，是单线程 Python + numpy 参考实现的运行时间，不作为编码/解码性能结论，也不代表 C++/NEON 后端性能。未测吞吐和内存占用。
- 主表口径：压前 = 1 字节/元素，压后 = 编码器完整输出（含 20 字节/张量头，每子集共 2,560 B，占 0.0036%），两侧都不含 scale。
- scale 口径备注：
  - 如果存储对象包含 scale，scale 应同时计入压前和压后。按此口径，tensor/ 子集为 10.31%，token/ 子集约 9.71%，合计约 10.01%。
  - 回传报告写的是：把 scale 一并存储时，tensor/ 子集 10.31%，token/ 子集从 9.73% 降为 9.54%，合计从 10.02% 降为 9.92%。这组数只把 scale 加到压后，压前仍是 FP8 字节、不含 scale，两侧口径不一致，因此本文不把它称为计入 scale 后的压缩率。
  - 主表仍按任务口径，不含 scale。

| 实验组 | 配置说明 | 压前（FP8 字节） | 指数窗口最优压后 | scale 字节 | 主表口径（两侧不含 scale） | scale 只加到压后、压前不含 scale（两侧不一致） | 压前和压后都计入 scale |
|---|---|---|---|---|---|---|---|
| tensor/ 子集 | E4M3，per-tensor scale，每张量 1 个 FP32 scale | 71,827,456 B | 64,424,036 B | 512 B | 10.31% | 10.31% | 10.31% |
| token/ 子集 | E4M3，per-token scale，每序列位置 1 个 FP32 scale | 71,827,456 B | 64,837,627 B | 140,288 B | 9.73% | 9.54% | 9.71% |
| 合计 | 两种导出按字节加权合并 | 143,654,912 B | 129,261,663 B | 140,800 B | 10.02% | 9.92% | 10.01% |

复算：scale 只加到压后时，tensor/ 为 10.3065%，token/ 为 9.5361%，合计为 9.9213%；两侧都计入 scale 时，tensor/ 为 10.3072%，token/ 为 9.7124%，合计为 10.0095%。与上表两位小数一致。

- `roundtrip=PASS` 只证明 FP8 字节级无损，不涉及反量化后的数值误差。
- 内网 Python 为 3.10.12，低于 `pyproject.toml` 声明的 3.11。回传报告称合成自检与本地结果逐格一致，未发现版本相关差异；本次记录无法复核。

### 7.3 未执行

- 未做步时/显存/内存测量。
- 回传报告称未修改 `experiments/fp8_adacode/fp8_adacode.py` 的编解码逻辑；未做抽样，256 个文件全部处理。
- 本次记录没有在本机重跑实验，也没有拿到内网产物文件。
