# Qwen3-0.6B BF16 Activation 与 AdaCode 实验报告

> 本文记录 Qwen3-0.6B CPU BF16 前向采样、逐层逐 Operator 统计和 AdaCode 无损压缩测试。原始明细保存在 JSON 和 CSV 文件中，图形为本仓库根据同一数据重新生成的 SVG。

## 1. 结论摘要

本次实验覆盖 28 层、16 类 Operator 和 448 个 `(layer, operator)` 组合。每个组合最多抽取 32,768 个 BF16 值，全部三个 AdaCode 选择器都完成 bit-exact round-trip。`contiguous_opt` 汇总压缩比为 **1.3731×**，压缩后容量为原始的 **72.83%**。

| 指标 | 结果 |
|---|---:|
| 统计组合 | 448 |
| 原始采样数据 | 28.00 MiB |
| AdaCode 压缩数据 | 20.39 MiB |
| `adacode_topk` | 1.3728× |
| `contiguous_opt` | 1.3731× |
| `zero_aware` | 1.3731× |
| Bit-exact round-trip | 448 / 448 |
| Raw Fallback | 0 / 448 |

### 1.1 论文定位

AdaCode 论文题目为 *AdaCode: Adaptive Lossless Compression for BFloat16 KV Cache*，发表在 EMNLP 2026，作者为 Changshi Li、Peiyu Liu、Liang Chen、Yuyao Zhai 和 Jerry Zhijian Yang，研究机构包括武汉大学、北京大学、对外经济贸易大学和北京工商大学。论文报告 LLM 平均压缩后容量为原始的 71.78%，按 `原始大小 / 压缩大小` 计算对应 1.393×，容量缩减 28.22%，恢复结果 bit-exact。

| 论文模型 | 压缩后占比 | 按本项目定义的压缩比 | 容量缩减 |
|---|---:|---:|---:|
| Qwen3-4B | 71.83% | 1.392× | 28.17% |
| Mistral-7B-Instruct-v0.3 | 71.22% | 1.404× | 28.78% |
| Qwen1.5-MoE-A2.7B-Chat | 71.85% | 1.392× | 28.15% |
| Huihui-MoE-1.2B-A0.6B | 72.21% | 1.385× | 27.79% |
| DeepSeek-V2-Lite MLA | 71.94% | 1.390× | 28.06% |
| Qwen3-VL-8B | 70.26% | 1.423× | 29.74% |

论文中的 Compression Ratio 表示压缩后大小除以原始大小。本文和仓库中的 `compression_ratio` 使用原始字节数除以压缩字节数，因此两个数值方向相反。

论文附录对其他格式的算术平均容量缩减约为 BF16 26.78%、FP16 7.85%、FP8 E4M3 8.27% 和 FP8 E5M2 20.01%。BF16 的 exponent 占总位宽的一半，因此仅处理 exponent 就能获得较高收益。FP16 的 exponent 只有 5 bit，收益空间明显更小。

论文统计的 LongBench exception rate 约为 3% 到 8%，中位数低于 6%。代入 3-bit 成本模型后，对应压缩比约为 1.423× 到 1.375×，与论文平均 1.393× 相符。论文还报告 3-bit 在四个主要模型的层配置中占绝对主流。

### 1.2 KV Cache 与动态数据压缩动机

自回归生成需要保存历史 token 的 Key 和 Value，KV Cache 容量近似为：

$$M_{KV}=2\times B\times T\times N_l\times N_{kv}\times d_h\times s$$

其中 `B` 是 batch size，`T` 是序列长度，`N_l` 是 Transformer 层数，`N_kv` 是 KV head 数，`d_h` 是 head dimension，`s` 是每个元素的字节数，BF16 取 2。以 32 层、8 个 KV head、head dimension 128、batch size 1 为例，KV Cache 在 4K、16K、32K、64K、128K token 下约为 0.5、2、4、8、16 GiB。

AdaCode 面对的是动态生成的数据。与静态权重相比，KV Cache 每生成一个 token 都需要追加新的数据，因此在线编码延迟、并行布局和解码路径都需要纳入设计。这个约束与训练 Activation Offload 的动态 saved tensor 流程相近。

| 方案类别 | 代表方法 | 数据精度 | 主要机制 | 主要代价 |
|---|---|---|---|---|
| 有损量化 | KIVI、HQQ、KVQuant | 有损 | 降低表示精度 | 可能影响推理结果 |
| 传统无损压缩 | ZipNN、DFloat11、Neuzip | bit-exact | 消除统计冗余 | 动态变长编解码开销 |
| AdaCode | BF16 KV Cache | bit-exact | 连续指数窗口、固定短码、异常流 | 指数窗口和异常流管理 |

## 2. 实验设置

| 项目 | 设置 |
|---|---|
| 模型 | Qwen3-0.6B，28 层，hidden size 1024，MLP intermediate size 3072 |
| 前向精度 | CPU BF16，`use_cache=False` |
| 输入 | 8 条压缩、数学、代码、翻译、MoE 和系统实验文本 |
| 序列长度 | 每条最多 96 token |
| 采样策略 | 每个组合最多 32,768 个 BF16 bit pattern |
| AdaCode 模式 | `adacode_topk`、`contiguous_opt`、`zero_aware` |
| 验证内容 | BF16 bit-exact round-trip、指数统计、局部相似度、压缩率 |

抓取节点包括 `resid_pre`、`input_layernorm`、`q_proj`、`k_proj`、`v_proj`、`q_norm`、`k_norm`、`attention_out`、`resid_mid`、`post_attention_layernorm`、`gate_proj`、`up_proj`、`mlp_act`、`down_proj`、`mlp_out` 和 `resid_post`。`mlp_out` 与 `down_proj` 在 Qwen3 dense MLP 中对应同一个下投影输出。

![BF16 layout](assets/adacode_bf16_layout.svg)

## 3. AdaCode 原理

BF16 每个值由 1 个 sign bit、8 个 exponent bit 和 7 个 mantissa bit 组成。AdaCode 将 sign 与 mantissa 合成 `sign_mass`，每个值固定占 1 byte。指数部分选择一个连续窗口，窗口内指数使用短码表示，窗口外的值使用 `code=0`，并把完整 8-bit exponent 写入 exception stream。

![AdaCode pipeline](assets/adacode_pipeline.svg)

对 `nbits=k` 的普通短码，连续窗口最多覆盖 `2^k−1` 个 exponent，留出一个 code 作为异常值标记。每 8 个值组成一个 lane，lane 的指数短码占 `k` 个 byte。每个 block 保存异常值前缀位置 `block_base`，解码可以并行定位 exception stream。

![Exponent window](assets/adacode_exponent_window.svg)

### 3.1 一个 8 元素算例

取 `offset=119`、`L=3`，输入 exponent 为 `[123, 125, 119, 120, 126, 124, 130, 122]`，得到：

| index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exponent | 123 | 125 | 119 | 120 | 126 | 124 | 130 | 122 |
| code | 100 | 110 | 000 | 001 | 111 | 101 | 000 | 011 |
| outlier rank | — | — | 0 | — | — | — | 1 | — |

主体指数流使用 3 byte，异常流保存 `[119, 130]` 共 2 byte，sign 和 mantissa 流使用 8 byte，合计 13 byte，原始数据为 16 byte。这个算例的异常率为 25%，压缩后容量为 81.25%，不计 header 和 block metadata。

异常值的 rank 为：

$$Rank_i=\sum_{j=0}^{i-1}\mathbf{1}(c_j=0)$$

实际并行实现需要 block 内 prefix sum 和 block base 来计算异常流的全局索引，解码阶段再用 gather 读取完整 exponent。

### 3.2 三个统计洞察

**指数低熵。** BF16 KV Cache 中 sign 和 mantissa 的边缘分布相对平坦，指数频率集中在少数区间。指数低熵提供了短码机会。

**指数连续。** 高频 exponent 通常数值相邻，因此可以用 `exponent - offset` 做算术映射，避免保存一张逐符号 LUT。连续性是 AdaCode 相对 Huffman 的额外利用点。

**分布具有尺度稳定性。** 在未发生上溢、下溢和非规格化变化时，`X' = 2X` 会让 exponent 整体增加 1。不同层的数值尺度变化有机会通过 offset 调整来吸收。这个结论建立在特定分布假设上，ReLU 零值、MoE 混合分布和训练异常值仍需独立测量。

对于对称连续分布，其指数桶的概率可以近似写成：

$$P(E=e)\approx2\left[F(2^{e-126})-F(2^{e-127})\right]$$

这可以理解为对原始数值做以 2 为底的对数分桶。它解释了指数分布为何具有相对集中的形状，也说明尺度变化更接近 histogram 的平移。

### 3.3 离线校准与在线调整

离线阶段使用代表性语料运行模型，收集各层或各分组的 exponent histogram，搜索初始 `offset` 和 `code length`。Decode 阶段持续观察分布漂移，在线调整器周期性更新后续 block 的参数。论文的示例调整周期为 128 generation steps。

![Calibration and adaptation](assets/adacode_adaptation.svg)

对 HHA–MC 或 CPU offload 硬件，参数更新还需要携带 codebook version 或 region-level parameter ID，避免已经驻留的旧 block 被新 offset 错解。大范围重压缩会引入额外带宽和写放大。

## 4. 比特模式与理论压缩上限

### 4.1 固定短码的理想上限

忽略 header、block_base、lane 对齐和异常值时，固定短码的 bits/value 为 `8+k`，其中 8 bit 来自 sign 与 mantissa。因此：

$$CR_{ideal}(k)=\frac{16}{8+k}$$

| `k` | 连续 exponent 数 | 理想 bits/value | 理想压缩比 |
|---:|---:|---:|---:|
| 1 | 1 | 9.0 | 1.778× |
| 2 | 3 | 10.0 | 1.600× |
| 3 | 7 | 11.0 | 1.455× |
| 4 | 15 | 12.0 | 1.333× |

![AdaCode theoretical ceiling](assets/adacode_theory.svg)

### 4.2 异常值比例的影响

设指数异常值比例为 `q`，每个异常值额外写入 8 bit exponent。忽略 header 时：

$$CR(k,q)=\frac{16}{8+k+8q}$$

对于 3-bit code，`q=0%` 时上限为 1.455×，`q=3%` 时约为 1.423×，`q=6%` 时约为 1.394×，`q=8%` 时约为 1.375×。这解释了实际 AdaCode 结果通常低于 1.455×。

### 4.3 短码长度的选择

设 Tensor 有 `n` 个 BF16 值，短码覆盖 `m` 个值，异常数为 `n−m`，则指数部分的成本为 `Ln + 8(n−m)`，再加上 sign 和 mantissa 的 `8n`，平均 bits/value 为：

$$B(L,q)=8+L+8q,\qquad q=\frac{n-m}{n}$$

当从 `L` 增加到 `L+1` 时，额外的 1 bit/value 只有在异常率至少下降 12.5 个百分点时才值得：

$$q_L-q_{L+1}>\frac{1}{8}=12.5\%$$

这条阈值可以直接用于硬件模式选择和码本搜索。对本次 Qwen3 数据，3-bit 在 448 个组合中占 400 个，4-bit 占 48 个。

### 4.4 指数熵上限

如果指数使用理想熵编码，指数熵为 `H(E)` 时的理论上限为：

$$CR_{entropy}=\frac{16}{8+H(E)}$$

这个上限描述 BF16 指数分布的信息论潜力。AdaCode 使用固定短码和异常值流，实际结果还会受到连续窗口覆盖率、exception stream、block metadata 和 alignment 的影响。

## 5. Operator 统计与压缩结果

![Operator compression](assets/qwen3_operator_compression.svg)

| Operator | H(exp) | Zero | Range-7 | Adj. cosine | Adj. delta | AdaCode CR | Mean nbits |
|---|---:|---:|---:|---:|---:|---:|---:|
| attention_out | 2.703 | 0.0000% | 0.960 | 0.586 | 0.957 | 1.410x | 3.000 |
| down_proj | 2.868 | 0.0000% | 0.921 | 0.363 | 4.605 | 1.370x | 3.000 |
| gate_proj | 2.696 | 0.0000% | 0.962 | 0.703 | 1.277 | 1.408x | 3.000 |
| input_layernorm | 2.982 | 0.0698% | 0.901 | 0.587 | 0.987 | 1.351x | 3.000 |
| k_norm | 3.405 | 0.0000% | 0.827 | 0.823 | 0.591 | 1.315x | 3.821 |
| k_proj | 3.044 | 0.0000% | 0.903 | 0.695 | 0.979 | 1.352x | 3.000 |
| mlp_act | 3.271 | 0.0007% | 0.859 | 0.306 | 4.984 | 1.326x | 3.857 |
| mlp_out | 2.868 | 0.0000% | 0.921 | 0.363 | 4.605 | 1.370x | 3.000 |
| post_attention_layernorm | 2.933 | 0.0489% | 0.912 | 0.548 | 1.497 | 1.362x | 3.000 |
| q_norm | 2.956 | 0.0000% | 0.927 | 0.743 | 0.689 | 1.376x | 3.036 |
| q_proj | 2.920 | 0.0000% | 0.930 | 0.778 | 1.168 | 1.380x | 3.000 |
| resid_mid | 2.802 | 0.0489% | 0.947 | 0.588 | 0.886 | 1.397x | 3.000 |
| resid_post | 2.806 | 0.0715% | 0.947 | 0.597 | 0.879 | 1.396x | 3.000 |
| resid_pre | 2.795 | 0.0698% | 0.948 | 0.569 | 0.907 | 1.397x | 3.000 |
| up_proj | 2.806 | 0.0000% | 0.945 | 0.489 | 1.859 | 1.389x | 3.000 |
| v_proj | 2.874 | 0.0000% | 0.930 | 0.297 | 1.774 | 1.378x | 3.000 |

### 5.1 Operator 特征

- `resid_pre`、`resid_mid`、`resid_post` 和 `attention_out` 的指数熵集中在 2.70 到 2.81 bit，AdaCode 约为 1.40×。
- `mlp_act` 的相邻 token 余弦约 0.306，归一化相邻差值约 4.984，是局部变化最剧烈的节点，AdaCode 约为 1.326×。
- `k_norm` 的相邻余弦约 0.823，但指数熵约 3.405 bit，AdaCode 约为 1.315×。局部相似度与指数可压缩性来自不同统计维度。
- `input_layernorm`、`resid_pre`、`resid_mid` 和 `resid_post` 的零值率低于 0.08%，本轮 `zero_aware` 没有形成明显收益。
- `down_proj` 与 `mlp_out` 统计一致，说明下投影输出是 MLP 分支的主要压缩观察点。

## 6. Layer 统计与趋势

![Layer trends](assets/qwen3_layer_trends.svg)

| Layer | H(exp) | Zero | Adj. cosine | AdaCode CR | Mean nbits |
|---:|---:|---:|---:|---:|---:|
| 0 | 2.767 | 0.0075% | 0.393 | 1.404x | 3.000 |
| 1 | 2.709 | 0.0178% | 0.501 | 1.406x | 3.000 |
| 2 | 2.783 | 0.0166% | 0.470 | 1.393x | 3.000 |
| 3 | 2.899 | 0.0154% | 0.480 | 1.366x | 3.167 |
| 4 | 2.894 | 0.0168% | 0.485 | 1.367x | 3.000 |
| 5 | 2.930 | 0.0171% | 0.478 | 1.366x | 3.125 |
| 6 | 2.920 | 0.0156% | 0.503 | 1.368x | 3.167 |
| 7 | 2.915 | 0.0170% | 0.528 | 1.370x | 3.167 |
| 8 | 2.939 | 0.0121% | 0.534 | 1.368x | 3.167 |
| 9 | 2.939 | 0.0147% | 0.558 | 1.370x | 3.167 |
| 10 | 2.942 | 0.0136% | 0.580 | 1.370x | 3.167 |
| 11 | 2.967 | 0.0135% | 0.568 | 1.366x | 3.167 |
| 12 | 2.963 | 0.0133% | 0.559 | 1.366x | 3.167 |
| 13 | 2.968 | 0.0121% | 0.577 | 1.367x | 3.167 |
| 14 | 2.985 | 0.0130% | 0.563 | 1.365x | 3.167 |
| 15 | 2.969 | 0.0117% | 0.607 | 1.370x | 3.167 |
| 16 | 2.993 | 0.0120% | 0.596 | 1.369x | 3.167 |
| 17 | 2.962 | 0.0145% | 0.609 | 1.373x | 3.167 |
| 18 | 2.948 | 0.0133% | 0.599 | 1.375x | 3.167 |
| 19 | 2.942 | 0.0122% | 0.594 | 1.376x | 3.167 |
| 20 | 2.963 | 0.0117% | 0.588 | 1.369x | 3.167 |
| 21 | 2.965 | 0.0095% | 0.597 | 1.368x | 3.167 |
| 22 | 2.952 | 0.0097% | 0.601 | 1.368x | 3.167 |
| 23 | 2.917 | 0.0093% | 0.591 | 1.372x | 3.167 |
| 24 | 2.932 | 0.0085% | 0.620 | 1.372x | 3.167 |
| 25 | 2.941 | 0.0085% | 0.624 | 1.371x | 3.167 |
| 26 | 2.940 | 0.0123% | 0.637 | 1.377x | 3.250 |
| 27 | 2.896 | 0.0135% | 0.769 | 1.376x | 3.167 |

Layer 0 到 Layer 2 的指数熵约为 2.71 到 2.78 bit，AdaCode 约为 1.39 到 1.41×。Layer 3 到 Layer 26 的指数熵约为 2.90 到 2.99 bit，AdaCode 约为 1.365 到 1.377×。Layer 27 的相邻余弦升到约 0.769，局部稳定性明显提高，AdaCode 约为 1.376×。

## 7. 选择器对比

`adacode_topk`、`contiguous_opt` 和 `zero_aware` 在全部 448 个组合上都完成 bit-exact 恢复。`contiguous_opt` 和 `zero_aware` 的总体压缩比为 1.3731×，`adacode_topk` 为 1.3728×。本轮分布主要是 dense Qwen MLP 和 attention activation，零值双峰结构较弱，因此 `zero_aware` 的收益有限。

## 8. 论文结果与本次 Activation 结果

| 对象 | 数据类型 | 平均压缩比 | 压缩后容量 | 主要观察 |
|---|---|---:|---:|---|
| AdaCode 论文 LLM | BF16 KV Cache | 1.393× | 71.78% | 多模型、动态 Decode，3-bit 占主流 |
| 本次 Qwen3-0.6B | CPU BF16 activation | 1.373× | 72.83% | 448 个 layer/operator 组合，3-bit 占 400 个 |

两组结果在压缩后容量上接近，说明 BF16 exponent concentration 在本次 Qwen activation 样本中仍然存在。实验对象和数据路径不同，论文统计的是推理 KV Cache，本次统计的是模型前向节点输出，实际训练 offload 还需要基于 autograd saved tensor 采样继续验证。

## 9. 对 Activation Offload 与硬件实现的启示

- AdaCode 的算术映射路径适合固定功能流水线，正常值只需要范围判断、减法和定长打包。
- 异常值路径需要 block 内 prefix sum、exception compaction、block base 和 decode gather。硬件成本应按完整异常流处理网络评估。
- 连续窗口依赖 histogram 的局部最优区间。训练 activation 可能出现零值和正常 exponent 远距离双峰，需要比较普通 Range-K、Top-K LUT 和 Zero-aware Range-K。
- 对 HHA–MC 或 CPU offload，建议优先比较全局固定 3-bit、Operator 级 offset、少量共享 offset、每 block 最优 offset 和 Zero-aware 版本。
- 论文的吞吐/内存指标不能替代绝对 Token/s、编码 GB/s、解码 GB/s、端到端 latency 和 DRAM traffic 测量。
- 训练系统应把 `codebook_version`、`offset`、`nbits` 和 exception metadata 放进压缩块头，保证异步 prefetch 与在线码本更新之间的版本一致性。

## 10. 结论

1. 当前 Qwen3-0.6B CPU BF16 activation 的 AdaCode 实测工作点约为 **1.37×**，压缩后容量约为原始的 **72.8%**。
2. Operator 差异大于层间差异。`mlp_act`、`k_norm` 和 `down_proj` 的指数熵或异常值率更高，是后续码本和 fallback 策略的重点。
3. 指数熵约 2.7 到 3.0 bit，3-bit 短码在 448 个组合中占 400 个。理论 1.455× 上限需要接近零异常值并且不计元数据，实际结果低于该上限符合 bit budget。
4. 相邻 token 余弦不能单独预测 AdaCode 压缩率。`k_norm` 局部余弦最高，但压缩比低于 residual stream。
5. 当前数据没有触发 Raw Fallback，训练场景仍应按 Operator 使用独立码本，并保留异常值率监控和 Raw Fallback。
6. 真实训练评估应继续接入 `saved_tensors_hooks`，记录实际进入 offload 队列的 Tensor，并增加长序列、microbatch、MoE expert 输出和多步分布漂移。

## 11. 可复现实验

```bash
PYTHONPATH=src python scripts/run_qwen_activation_adacode.py \
  --device cpu --max-prompts 8 --max-prompt-tokens 96 \
  --sample-cap 32768 \
  --output results/qwen3_0p6b_activation_adacode_cpu_bf16.json

PYTHONPATH=src python scripts/generate_adacode_report_assets.py

PYTHONPATH=src python -m unittest discover -s tests -v
```

## 12. 参考资料

- [AdaCode: Adaptive Lossless Compression for BFloat16 KV Cache](https://aclanthology.org/2026.emnlp-main.269/)
- [AdaCode reference implementation](https://github.com/lichangshiwhu/Adacode)
- [本仓库的 AdaCode 机制分析](adacode_analysis.md)
- [本次实验原始 JSON](../results/qwen3_0p6b_activation_adacode_cpu_bf16.json)
- [本次实验逐组合 CSV](../results/qwen3_0p6b_activation_adacode_rows.csv)
