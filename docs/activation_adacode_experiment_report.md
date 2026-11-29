# 大模型训练期 GPU→CPU Activation Offload 背景、多架构实测特征与 AdaCode 无损压缩实验报告

> 本文在原有 `Qwen3-0.6B` CPU BF16 前向采样报告的基础上进行完整拉通整合：从**训练期 GPU→CPU Activation Offload 的真实工程背景与算子粒度**出发，系统推导 **AdaCode 无损压缩原理与 bit-budget 上限**，并基于本地 **NVIDIA GeForce RTX 5070 Ti（16 GiB）** 与 **AMD Ryzen 7 9800X3D** 平台完成 **4 种代表性模型架构（Dense SwiGLU、ReLU+LayerNorm、Sparse MoE、Selective SSM）的真实 BF16 全参训练与 `torch.autograd.graph.saved_tensors_hooks` CPU Offload 实验**，给出跨架构数据特征、选择器消融（`adacode_topk` vs `contiguous_opt` vs `zero_aware`）、多 Codec 对比、框架卸载策略收益与本地 CPU 吞吐/DRAM 带宽闭环结论。

---

## 1. 结论摘要与跨架构全景总览

本报告共覆盖 **5 个模型、4 类架构家族**：既完整保留 `Qwen3-0.6B`（28 层，448 个 `(layer, operator)` 组合，CPU BF16 前向基线），又在本地 RTX 5070 Ti 上执行了 **4 组真实全参数 BF16 训练 + `saved_tensors_hooks` 真实 CPU Offload 实验**（`Qwen3-1.7B`、`OPT-1.3B`、`Granite-3.1-1B-A400M` MoE、`Mamba-1.4B` Selective SSM）。所有前向与反向保存张量采样均完成 **100% Bit-Exact Round-Trip** 验证。

| 模型 | 核心架构 | 运行模式 | 峰值显存 | 前向 Top-K | 前向 Contig | Saved BF16 AdaCode* | Saved 去重总流量 | Saved BF16 占比 | ExpHuffman | BitPlane | Bit-Exact |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B (基线) | Dense SwiGLU + GQA + QK-Norm | CPU BF16 前向 | — | 1.3728× | 1.3731× | —（前向 1.3731×） | — | — | — | — | 448/448 |
| Qwen3-1.7B | Dense SwiGLU + GQA | 5070 Ti BF16 (8 步, bs=2, seq=256) | 7.78 GiB | 1.3970× | 1.3970× | 1.3489× | 15,495.3 MB (1.50× 去重) | 62.4% | 1.4191× | 1.1928× | 448/448 |
| OPT-1.3B | ReLU + LayerNorm + MHA | 5070 Ti BF16 (8 步, bs=2, seq=256) | 5.40 GiB | 1.3713× | 1.4399× | 1.4559× | 6,106.0 MB (1.60× 去重) | 79.7% | 1.5148× | 1.3784× | 288/288 |
| Granite-3.1-1B-A400M | Sparse MoE (32E Top-8) | 5070 Ti BF16 (8 步, bs=2, seq=256) | 5.27 GiB | 1.4050× | 1.4050× | 1.3485× | 9,534.3 MB (1.24× 去重) | 82.6% | 1.4196× | 1.2012× | 336/336 |
| Mamba-1.4B | Selective SSM (48L) | 5070 Ti BF16 (6 步, bs=2, seq=64) | 5.59 GiB | 1.4080× | 1.4080× | 1.3231× | 48,126.5 MB (1.02× 去重) | 16.5% | 1.3837× | 1.1991× | 336/336 |

> *注：`Saved BF16 AdaCode*`、`ExpHuffman`、`BitPlane` 列采用各 `saved_tensors_hooks` 算子类别的 16,384 元素池化样本按真实物理去重 BF16 字节加权得出（100% Bit-Exact）；第 7.2 节策略仿真采用 32,768 元素样本（`all_saved_bf16` 对应为 `1.3500×` / `1.4561×` / `1.3494×` / `1.3237×`，两者口径差异 $\le 0.0011\times$）。在所有已测模型上 `contiguous_opt` 与 `zero_aware` 压缩比相等（而在 C++ `relu_sparse` 52% 零值场景下 `zero_aware` 显著领先）。

### 核心发现速览

1. **真实训练中 GPU→CPU Offload 的定位高度依赖互联与上下文长度**：在 PCIe Gen4/Gen5 集群上，FlashAttention + 选择性重计算（SAC）+ 序列并行仍是第一防线；但在**超长上下文（32K–1M）**、**流水线 1F1B/ZB 早期 Stage**、**稀疏 MoE**、**GH200/GB200 NVLink-C2C（900 GB/s–1.8 TB/s）** 以及 **16–24 GiB 显存受限微调/RLHF** 五大场景下，Activation Offload 正成为刚需甚至直接替代部分重计算（Poolside 实测 **+6%–13%** 吞吐，MaxText DeepSeek-V3 实测 **+57%**）。
2. **前向采样高估真实卸载压缩比——真实 `saved_tensors_hooks` 必须做字节加权与存储去重**：`Qwen3-0.6B`（`1.3731×`）与 `Qwen3-1.7B`（前向 `1.3970×`）的等权算子均值明显高于真实物理卸载流量（`Qwen3-1.7B` 16K 池化加权为 **`1.3489×`**，32K 全量策略口径为 **`1.3500×`**；`Granite-MoE-1B` 前向 `1.4050×` → 真实 **`1.3485×`**）。原因是真实卸载流量高度集中于 SwiGLU MLP 家族（4 类张量合计占 Qwen3-1.7B BF16 字节的 **63.2%**，其中 `mlp_gate_mul` 与 `mlp_down` 共占 **43.7%**）与 `moe_experts`（占 Granite-MoE BF16 字节的 **79.3%**），这些张量指数熵更高（`3.15–3.44 bit`）。
3. **官方 `adacode_topk` 在 ReLU 双峰分布上严重失效，`contiguous_opt`/`zero_aware` 提升至 1.4559×**：在 `OPT-1.3B`（ReLU+LayerNorm）真实训练中，`relu_act`/`mlp_act_fn` 精确零值率高达 **96.28%–96.32%**（占全模型 BF16 卸载字节的 **33.1%**），导致原版论文 `adacode_topk` 在 **24 / 24 层全部触发 Raw Fallback（1.000×）**，全局可卸载 BF16 压缩比跌至 **1.2143×**（32K 策略口径 **1.2144×**）；而修复窗口选择后的 `contiguous_opt`/`zero_aware` 在 `relu_act` 上达到 **1.714×**（池化 **1.702×**），将全局有效压缩比提升 **+0.242×** 至 **1.4559×**（32K 策略口径 **1.4561×**，容量降幅由 17.65% 增至 31.32%，扩大 **13.67 个百分点**；在 52% 零值的 C++ `relu_sparse` 中，`zero_aware` 更是以 **1.429×** 领先 `contiguous_opt` 1.243× 与 `adacode_topk` 0.999×）。
4. **非 Transformer 架构与混合精度暴露出 FP32 隐形流量瓶颈**：在 `Mamba-1.4B` 纯 PyTorch Selective Scan 训练中，83.5% 的唯一保存激活字节为 **FP32 跨时间步扫描隐状态**（40.19 GB / 48.13 GB），BF16 仅占 **16.5%** 且 `ssm_scan_proj` 指数熵达 `4.081 bit`（BF16 压缩比 `1.323×`）；即使在 `Qwen3-1.7B` 中，未融合 `Qwen3RMSNorm` 也保存了占 `norm` 总字节 66.7% 的 FP32 中间态。**Operator 融合与 FP32 压缩/消除必须与 BF16 Codec 协同设计。**
5. **多步漂移稳定且本地 C++17 并行解码可匹配中低速卸载流，但受制于 $(4+2/r)D$ DRAM 放大**：6–8 步真实训练内 KL 漂移不超过 **0.00445 bit**，Frozen Step-0 码本与 Oracle 几乎重合；Ryzen 7 9800X3D 上 C++17 单核编码 **1.11–1.92 GB/s**、4 线程并行解码 **5.25–8.48 GB/s**，工程部署必须配合策略级选择性卸载，避免无差别压缩引发 2.7× 主机 DRAM 流量放大。

### 1.1 AdaCode 论文定位与动态数据压缩动机

AdaCode 论文题目为 *AdaCode: Adaptive Lossless Compression for BFloat16 KV Cache*（[EMNLP 2026](https://aclanthology.org/2026.emnlp-main.269/)，作者 Changshi Li、Peiyu Liu、Liang Chen、Yuyao Zhai、Jerry Zhijian Yang，开源实现见 [`lichangshiwhu/Adacode`](https://github.com/lichangshiwhu/Adacode)）。论文针对推理期 KV Cache 报告多模型平均压缩后容量为原始的 **71.78%**（按本仓库 `原始字节 / 压缩字节` 口径对应 **1.393×**，容量缩减 **28.22%**），恢复结果 100% bit-exact。

| 论文模型 | 压缩后占比 | 按本项目定义的压缩比 | 容量缩减 |
|---|---:|---:|---:|
| Qwen3-4B | 71.83% | 1.392× | 28.17% |
| Mistral-7B-Instruct-v0.3 | 71.22% | 1.404× | 28.78% |
| Qwen1.5-MoE-A2.7B-Chat | 71.85% | 1.392× | 28.15% |
| Huihui-MoE-1.2B-A0.6B | 72.21% | 1.385× | 27.79% |
| DeepSeek-V2-Lite MLA | 71.94% | 1.390× | 28.06% |
| Qwen3-VL-8B | 70.26% | 1.423× | 29.74% |

> **口径说明**：AdaCode 原论文中的 Compression Ratio 定义为 `压缩后大小 / 原始大小`（越小越好）；本仓库与本文统一使用 `compression_ratio = 原始字节数 / 压缩后字节数`（越大越好），二者互为倒数。

论文附录指出，不同浮点格式的算术平均无损容量缩减为 **BF16 26.78%**、FP16 7.85%、FP8 E4M3 8.27%、FP8 E5M2 20.01%。BF16 的 exponent 占总位宽的一半（8/16 bit），使得只针对指数域编码即可获得显著无损收益；同时，LongBench 实测 exception rate 约 3%–8%（中位数 <6%），在 3-bit 短码模型下对应 **1.423×–1.375×**，3-bit 在各层配置中占绝对主流。

自回归推理需要持续追加历史 token 的 KV Cache：

$$M_{KV}=2\times B\times T\times N_l\times N_{kv}\times d_h\times s$$

例如在 32 层、8 KV head、$d_h=128$、$B=1$、BF16（$s=2$）配置下，4K 到 128K 上下文的 KV Cache 从 0.5 GiB 增长至 16 GiB。与静态权重相比，KV Cache 每步生成都动态产生新张量，因此要求极低的在线编码延迟、并行可解码布局与自适应码本机制——这与**训练期 Activation Offload 的动态 `saved_tensors` 卸载与反向预取约束高度相通，但训练态的算子多样性（SwiGLU、ReLU、MoE、SSM）与精度混合更为复杂**。

| 方案类别 | 代表方法 | 数据精度 | 主要机制 | 在训练 Offload 中的主要代价 |
|---|---|---|---|---|
| 有损量化 | KIVI、HQQ、KVQuant | 有损 | 降低表示精度 | 可能影响梯度方向与收敛稳定性 |
| 通用无损压缩 | ZipNN、DFloat11、Neuzip | bit-exact | 消除统计冗余（Huffman/ANS） | 动态建表、变长位流串行解码延迟高 |
| AdaCode 路线 | BF16 连续指数窗短码 | bit-exact | 连续指数窗口、固定短码、异常流 | 需处理双峰零值、异常流前缀和与版本一致性 |

---

## 2. 训练期 GPU→CPU Activation Offload 背景与工程定位

### 2.1 现实工程边界：PCIe 带宽墙与五大真实应用/增长场景

在评估 Activation Offload 压缩的价值前，必须先回答一个关键工程问题：**真实大模型训练中，把 GPU Activation Offload 到 CPU 的场景到底多不多？**

答案是**“分硬件互联与工作负载而定”**：在传统 PCIe 集群上并非无条件默认开启，而在超长上下文、流水线并行、MoE 以及新一代一致性超节点上正快速普及。

- **为什么常规 PCIe 短序列训练优先用重计算（Activation Checkpointing）？** 以 NVIDIA H100 SXM 为例，其 BF16 稠密算力达 **989 TFLOPS**、HBM3 带宽 **3.35 TB/s**（[NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/)）；而 PCIe Gen5 x16 理论单向带宽仅 **~64 GB/s**（Gen4 x16 仅 **~31.5 GB/s**），存在超过 **50×** 带宽落差。在中等序列长度下，FlashAttention 配合 Selective Activation Checkpointing (SAC) 与 TP/SP/CP 即可把显存压入 HBM，朴素全量 PCIe Offload 反而容易让 GPU 等 H2D 传输。
- **五大真实使用或快速增长的 GPU→CPU Activation Offload 场景：**

| 场景类别 | 触发机制与痛点 | 代表框架 / 论文 | 公开量化数据 / 工程事实 |
|---|---|---|---|
| **1. 超长上下文训练 (32K–1M)** | FlashAttention 消除 $O(s^2)$ 后，线性激活项 $O(sbh)$ 仍随序列长度线性撑爆单卡 HBM | Megatron-Core、Ulysses ([arXiv:2309.14509](https://arxiv.org/abs/2309.14509))、Ring Attention ([arXiv:2310.01889](https://arxiv.org/abs/2310.01889))、SuperOffload-Ulysses ([arXiv:2509.21271](https://arxiv.org/abs/2509.21271)) | SuperOffload-Ulysses 在 8× GH200 上将 13B 模型上下文推至 **1M token**（较 Ulysses-SP **8×** 扩展） |
| **2. 流水线并行 (1F1B / Interleaved / ZB)** | 第 $i$ 阶段需滞留 $p-i$ 个 in-flight microbatch；Interleaved 1F1B 增加 $\frac{p-1}{vp}$ 倍；ZB2P 达 2× 1F1B；DualPipe 压至 $PP+1$ | Megatron-Core `PipelineOffloadManager`、PipeOffload ([arXiv:2503.01328](https://arxiv.org/abs/2503.01328))、ZB2P ([arXiv:2401.10241](https://arxiv.org/abs/2401.10241))、DualPipe ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)) | PipeOffload 实测大多数流水线配置下 **$\ge 50\%$ 至 100%** 激活可卸载且吞吐损可忽略，峰值显存降最高 **3/4**，吞吐提升最高 **19%** |
| **3. 稀疏 MoE 训练** | Top-$k$ 路由使 `expert_fc1` / `moe_act` 激活随路由倍数膨胀，而单专家计算密度分摊后重算代价高 | Megatron-Core `--fine-grained-activation-offloading` ([文档](https://docs.nvidia.com/megatron-core/developer-guide/latest/api/core.pipeline_parallel.fine_grained_activation_offload.html)) | 精确对 `expert_fc1`、`moe_act`、`fused_group_mlp` 异步卸载以绕过专家激活显存墙 |
| **4. NVLink-C2C 一致性超节点 (GH200 / GB200)** | 900 GB/s 双向 C2C 带宽（下一代 Vera-Rubin 达 1.8 TB/s）+ 海量主机 LPDDR5X，让**异步卸载比选择性重计算更快** | Poolside GB200 ([Blog](https://poolside.ai/blog/tools-of-the-trade-c2c-activation-offloading-on-grace-blackwell))、NVIDIA MaxText ([Blog](https://developer.nvidia.com/blog/reducing-high-bandwidth-memory-bottlenecks-in-jax-based-llm-training-with-host-offloading/))、SuperOffload ([arXiv:2509.21271](https://arxiv.org/abs/2509.21271)) | Poolside (Qwen3-30B-3A, 4× GB200) 比 SAC 快 **6%–13%**（额外峰值 HBM ~0.5%）；MaxText DeepSeek-V3 671B (128× GB200) 达 **908.2 TFLOP/s/卡**（比重计算 **+57%**） |
| **5. 显存受限微调与 RLHF 后训练** | SFT/GRPO/PPO 在 16–80 GiB 卡上需同卡共存参考模型、Rollout 与梯度的激活缓存 | PyTorch [`save_on_cpu`](https://pytorch.org/docs/stable/generated/torch.autograd.graph.saved_tensors_hooks.html)、`torchtune` `OffloadActivations`、`verl` `enable_activation_offload`、DeepSpeed `cpu_checkpointing` | 使单卡/小集群在不暴跌 batch size 下完成全参 BF16 训练（本实验即在 16 GiB RTX 5070 Ti 上以 **5.3–7.8 GiB** 峰值跑通 1.3B–1.7B 训练） |

### 2.2 Checkpointing 与 Offloading 的定量权衡：从经典 $34sbh+5as^2b$ 到现代 SwiGLU+FlashAttention

在传统 Pre-LN Transformer（MHA + GELU MLP + Dropout，16-bit 精度 $N_b=2$，Dropout mask 1 byte/elem）中，[Korthikanti et al. (arXiv:2205.05198, Sec. 4.1)](https://arxiv.org/abs/2205.05198) 给出单层激活内存总公式：

$$\text{Memory}_{\text{classic}} = 34\,sbh + 5\,as^2b = sbh\left(34 + 5\frac{as}{h}\right)\;\text{bytes}$$

其中 LayerNorm 占 $4sbh$，Attention 线性部分+二次注意力矩阵占 $11sbh + 5as^2b$，MLP（$h \to 4h \to h$）占 $19sbh$。由于 $5as^2b$ 在长序列下占比超过 70% 且重算 FLOPs 低于 4%，Selective Activation Recomputation (SAC) 优先重算这部分注意力分数。

然而在现代 LLM（**FlashAttention-2** [[arXiv:2307.08691](https://arxiv.org/abs/2307.08691)] + **GQA** 分组比 $g=N_q/N_{kv}$ + **RMSNorm** + **SwiGLU** $d_{ff}=\alpha h$ + 无 Dropout）中，激活结构发生根本迁移：

1. **Attention 二次项消失**：FlashAttention-2 仅保存 $(Q, K, V, O, \text{LSE})$，经 PyTorch 底层存储去重（`q/k/v_proj` 共享输入，`o_proj` 消费 $O$）后，Attention + 2×RMSNorm 仅占约 $(8 + 4/g + 4/d_h)\,sbh$（例如 $g=2, d_h=128$ 时约 **$10.03\,sbh$**）。
2. **SwiGLU MLP 成为绝对主体**：Eager PyTorch 执行 `down_proj(silu(gate_proj(x)) * up_proj(x))` 需保存共享输入（$2sbh$）、`gate_out`（$2\alpha sbh$）、`silu(gate)`（$2\alpha sbh$）、`up_out`（$2\alpha sbh$）和 `down_proj` 输入（$2\alpha sbh$），合计 **$(2 + 8\alpha)\,sbh$**（在 Qwen3 $\alpha=3$ 下达 **$26.0\,sbh$**，占单层理论激活 **~72.2%**）。

![Activation memory breakdown](assets/offload_operator_memory_breakdown.svg)

决定一个算子采用 **Recompute** 还是 **Offload**，取决于其**重算算术强度（FLOP/Byte）**：
- **优先 Recompute**：Elementwise/SiLU/ReLU（0.5–4 FLOP/B）、RMSNorm/LayerNorm（2.5–5 FLOP/B）以及非 FA 下的 $QK^T$ Softmax；
- **优先 Offload**：Linear GEMM 输入（`qkv_proj`、`o_proj`、`gate/up`、`down_proj`，重算需 $O(h)$–$O(d_{ff})$ FLOP/B）、MoE 专家中间态（`expert_fc1` / `moe_act`）、超长上下文下的 FlashAttention `core_attn`，以及 Checkpoint 层边界张量（`resid_pre`，仅 $2sbh$/层）。

### 2.3 Offload 的一般是哪些层（Layer-Level）与哪些 Operator（Submodule-Level）？

**层级（Layer-Level）策略**围绕反向传播的 **严格 LIFO（后进先出）** 顺序展开：
- **前缀连续层卸载（$0 \dots N_{\text{offload}}-1$）**：Megatron-Core `cpu_offloading_num_layers`（[`transformer_config.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/transformer_config.py) 强制 $< N_{\text{layers}}$）与 Transformer Engine [`get_cpu_offload_context`](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/api/py.html#transformer_engine.pytorch.get_cpu_offload_context) 仅卸载前缀层，保留末尾层在 GPU 上，使反向开始后能立即计算末尾层梯度并掩盖早期层的 H2D 预取延迟。
- **流水线非对称卸载**：在 1F1B 中 Stage 0 持有 $p$ 份 microbatch 而末尾 Stage 仅 1 份，PipeOffload 与 Megatron-Core `PipelineOffloadManager` 对早期 Stage 分配更高卸载比例。
- **混合 Checkpointing + Offload**：DeepSpeed [`cpu_checkpointing`](https://deepspeed.readthedocs.io/en/latest/activation-checkpointing.html) 与 PyTorch [`checkpoint(..., respect_saved_tensors_hooks=True)`](https://pytorch.org/docs/stable/checkpoint.html) 丢弃层内激活，仅将每层入口边界 `resid_pre` 卸载到 CPU。

**算子级（Operator/Submodule-Level）**主流框架支持如下：

| 框架 / 系统 | 卸载粒度 | 显式卸载目标与配置 | 异步与重叠机制 |
|---|---|---|---|
| **Megatron-Core** | 粗粒度层级 + **细粒度 Submodule 级** | `--fine-grained-activation-offloading --offload-modules`: `attn_norm`, `qkv_linear`, `core_attn`, `attn_proj`, `mlp_norm`, `expert_fc1`, `moe_act`, `fused_group_mlp`, `gdp_qkv`, `shortcut_post_norm` | [`fine_grained_activation_offload.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/pipeline_parallel/fine_grained_activation_offload.py) 独立 CUDA Stream 异步 D2H/H2D |
| **Transformer Engine** | 连续前 $k$ 层区间 | `get_cpu_offload_context(num_layers, model_layers, offload_activations=True, retain_pinned_cpu_buffers, offload_stream)` | [`cpu_offload.py`](https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/pytorch/cpu_offload.py) Pinned Buffer + 专用 Stream |
| **PyTorch / torchtune / verl / TorchTitan** | `saved_tensors_hooks` 拦截（阈值过滤 + SAC/图 pass） | `save_on_cpu`、`OffloadActivations(min_offload_size, use_pin_memory, use_streams)`、`enable_activation_offload`（注意 FSDP2 `CPUOffloadPolicy` 仅管参数/梯度/优化器，不含激活） | [`_activation_offloading.py`](https://github.com/meta-pytorch/torchtune/blob/main/torchtune/training/_activation_offloading.py) 按 Storage 去重 + 异步流；[TorchTitan `graph_trainer`](https://github.com/pytorch/torchtitan/tree/main/torchtitan/experiments/graph_trainer/README.md) 图级 SAC+Offload |
| **DeepSpeed / SuperOffload** | 层边界 / Superchip 全栈协同 | `activation_checkpointing.cpu_checkpointing`、`partition_activations`；SuperOffload STV + GraceAdam | DeepSpeed 卸载重算边界；SuperOffload 面向 GH200 NVLink-C2C 比传统 ZeRO/FSDP-Offload 快 **2.5×–4×** |
| **JAX / MaxText** | XLA 命名张量策略 | `remat_policy` 为 `decoder_layer_input`、`qkv_proj` 配置 `'offload'` (`pinned_host`) | XLA Latency-Hiding Scheduler 自动隐藏 HBM↔Host 传输 |

### 2.4 PyTorch `saved_tensors_hooks` 真实机制与存储去重

仅有前向 Hook 无法反映真实进入卸载队列的数据流，原因在于 PyTorch Autograd（`derivatives.yaml`）在反向图中保存的对象遵循特定规则：
1. **权重剔除**：`MmBackward0` 同时保存激活输入 $X$ 与权重 $W$，必须按参数/Buffer 的 `data_ptr()` 过滤常驻 GPU 权重。
2. **保存输入 vs 保存输出**：线性层保存**输入** $X$；`SiluBackward0`/`GeluBackward0` 保存**输入** `self`；**`ReluBackward0` (`threshold_backward`) 保存激活后输出 `result`**（与后续 `fc2` 输入相同！）；`RMSNorm`/`LayerNorm` 保存输入、归一化缩放方差 `rstd`（eager PyTorch 中常以 **FP32** 保存）；MoE 内部循环（如 `GraniteMoeExperts`）直接调用 `F.linear` 与 `act_fn`，唯有 `saved_tensors_hooks` 能捕获路由切片后的真实专家张量。
3. **物理存储去重**：`q/k/v_proj` 共享同一份输入（**3× 逻辑冗余**），`gate/up_proj` 共享同一份输入（**2× 逻辑冗余**），OPT 中 `ReluBackward0` 与 `fc2` 共享同一份 `relu_out`。若不去重会高估卸载流量 **1.2×–1.6×**。

---

## 3. AdaCode 原理与理论压缩上限

面对动态生成的训练 Activation，需要编解码路径极简、支持无锁多线程并行且 100% Bit-Exact 的专用 BF16 Codec。BF16 每个值由 **1 个 sign bit、8 个 exponent bit 和 7 个 mantissa bit** 组成。AdaCode 将 sign 与 mantissa 合成为 `sign_mass`（固定 1 byte/值），仅对指数部分搜索连续窗口（宽度 $2^k-1$）：窗口内指数用 $k$-bit 短码 `exponent - base_exp + 1` 表示，窗口外指数统一写 `code=0` 并把完整 8-bit exponent 写入 `exception stream`。

![BF16 layout](assets/adacode_bf16_layout.svg)

![AdaCode pipeline](assets/adacode_pipeline.svg)

每 8 个值组成一个字节对齐的 Lane（占 $k$ 个 byte），每个 Block（本仓库默认 1,024 元素）保存异常值包含前缀和 `block_base`，使解码阶段可无锁并行定位 `exception stream`。同时，本仓库的 `ADAC v1` 格式增加 **`nbits = 0` Raw Fallback** 机制和 Header 中的 **`codebook_version` 字段**，分别解决高熵不可压缩张量体积膨胀与异步预取版本错配问题。

![Exponent window](assets/adacode_exponent_window.svg)

### 3.1 8 元素编码算例与三个统计洞察

取 `offset=119`、`k=3`（覆盖连续窗口 `[120, 126]`），输入 exponent 为 `[123, 125, 119, 120, 126, 124, 130, 122]`：

| index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exponent | 123 | 125 | 119 | 120 | 126 | 124 | 130 | 122 |
| code | `100` | `110` | `000` | `001` | `111` | `101` | `000` | `011` |
| outlier rank | — | — | 0 | — | — | — | 1 | — |

主体指数流占 3 byte，异常流保存 `[119, 130]` 共 2 byte，`sign_mass` 流占 8 byte，合计 13 byte（原始 16 byte，不计 header 为 81.25%）。异常值的全局索引由 block 基址与块内前缀和计算：

$$Rank_i=\sum_{j=0}^{i-1}\mathbf{1}(c_j=0)$$

AdaCode 成立依赖三个统计特性：**（1）指数低熵**（sign 与 mantissa 接近均匀，而指数高度集中）；**（2）指数连续性**（可用算术减法取代 256 项 LUT）；**（3）尺度稳定性**（对称连续分布的指数桶概率近似 $P(E=e)\approx 2[F(2^{e-126})-F(2^{e-127})]$，缩放 $X'=2X$ 仅整体平移直方图）。离线校准提供初始窗口，在线调整器周期检查漂移并在块头携带版本号：

![Calibration and adaptation](assets/adacode_adaptation.svg)

### 3.2 固定短码比特预算、12.5% 切换阈值与信息熵上限

忽略 header、block metadata 与对齐时，设连续短码位宽为 $k$、窗口外异常比例为 $q=(n-m)/n$，则平均 bits/value 为 $B(k,q)=8+k+8q$，压缩比为：

$$CR_{ideal}(k)=\frac{16}{8+k},\qquad CR(k,q)=\frac{16}{8+k+8q},\qquad CR_{entropy}=\frac{16}{8+H(E)}$$

当将短码从 $L$ 增至 $L+1$ 时，只有异常率下降超过 **12.5 个百分点**（$q_L - q_{L+1} > 1/8 = 12.5\%$）才划算。这一解析阈值直接解释了为何 3-bit 在正常密集分布中占主导，而在 ReLU 96% 零值分布中会切换至 $k=1$（或 `zero_aware` $k=3$）。

| `k` | 连续 exponent 数 | 理想 bits/value | 理想压缩比 (`q=0%`) | `q=6%` 压缩比 |
|---:|---:|---:|---:|---:|
| 1 | 1 | 9.0 | 1.778× | 1.688× |
| 2 | 3 | 10.0 | 1.600× | 1.527× |
| 3 | 7 | 11.0 | 1.455× | 1.394× |
| 4 | 15 | 12.0 | 1.333× | 1.282× |

![AdaCode theoretical ceiling](assets/adacode_theory.svg)

---

## 4. 实验设计与 RTX 5070 Ti 真机训练平台

| 实验维度 | 硬件 / 软件 / 采样设计 |
|---|---|
| **GPU 计算节点** | 本地 1× NVIDIA GeForce RTX 5070 Ti（16,303 MiB VRAM），PyTorch `2.13.0+cu130`，Transformers `5.16.1` |
| **CPU 编译平台** | AMD Ryzen 7 9800X3D（8 核心，AVX-512 BF16），22 GiB RAM，GCC 13.3.0 (`-DCMAKE_BUILD_TYPE=Release`) |
| **训练方式** | 全参数 `torch.bfloat16`，`model.train()`，`SGD(lr=1e-5)`（避免额外优化器显存干扰激活测量），真实 16 段多域语料因果语言建模 (`labels=input_ids`, `use_cache=False`) |
| **真机 Offload 与去重** | 通过 `torch.autograd.graph.saved_tensors_hooks` 在前向期间将**所有非参数 GPU 激活真实 D2H 卸载至 CPU**、反向时 H2D 还原；使用 `weakref.finalize` 追踪 `UntypedStorage` 生命周期以防止 CUDA Caching Allocator 地址复用造成的假去重 |
| **5 模型 / 4 架构矩阵** | ① `Qwen3-0.6B`（CPU 前向基线，28L H=1024） ② `Qwen3-1.7B`（Dense SwiGLU+GQA+QK-Norm，28L H=2048，8 步 bs=2 seq=256） ③ `OPT-1.3B`（ReLU+LN+MHA，24L H=2048，8 步 bs=2 seq=256） ④ `Granite-3.1-1B-A400M`（Sparse MoE 32 专家 Top-8，24L H=1024，8 步 bs=2 seq=256） ⑤ `Mamba-1.4B`（Selective SSM，48L d_model=2048，6 步 bs=2 seq=64） |
| **评价指标与验证** | 全部前向采样（每组合上限 32,768）与 `saved_tensors` 池化样本（16,384）均执行 AdaCode 三选择器（`adacode_topk` / `contiguous_opt` / `zero_aware`）、`HuffmanExpCodec` 与 `BitPlaneCodec` 的严格 **uint16 bit-exact round-trip 校验** |

> **注（关于测试语料与步间 Loss）**：多步训练每步从连续多域技术语料库顺序抽取不同 batch（而非重复单条文本），因此各模型步间 Loss 随语料文本难度波动属正常现象（如 `Qwen3-1.7B` `4.5215→3.9153`、`OPT-1.3B` `4.6125→3.7487`、`Mamba-1.4B` `4.5805→3.7147`、`Granite-MoE` `5.2119→5.8238`），所有 Loss 与梯度均严格有限且真实更新参数。

---

## 5. 同族扩尺与前向采样 vs 真机训练对比（`Qwen3-0.6B` → `Qwen3-1.7B`）

### 5.1 `Qwen3-0.6B` CPU BF16 前向基线（完整保留）

原始 `Qwen3-0.6B` 实验覆盖 **28 层、16 类 Operator、448 个 `(layer, operator)` 组合**（总采样 28.00 MiB，压缩后 20.39 MiB，占 **72.83%**），三选择器结果分别为 `adacode_topk` **1.3728×**、`contiguous_opt` **1.3731×**、`zero_aware` **1.3731×**（448/448 bit-exact，0 Raw Fallback，其中 3-bit 占 400 个、4-bit 占 48 个）。

![Qwen3-0.6B operator compression](assets/qwen3_operator_compression.svg)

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

![Qwen3-0.6B layer trends](assets/qwen3_layer_trends.svg)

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

### 5.2 扩尺到 `Qwen3-1.7B` 真机训练：前向节点一致性与字节加权落差

将模型从 `0.6B`（$H=1024, I=3072$）扩展至 `1.7B`（$H=2048, I=6144$）并在 RTX 5070 Ti 上运行真实 BF16 训练（Peak VRAM **7.78 GiB**）：

| Operator | 0.6B H(exp) | 0.6B CR | 1.7B H(exp) | 1.7B Adj. cos | 1.7B CR | 1.7B Mean nbits |
|---|---:|---:|---:|---:|---:|---:|
| attention_out | 2.703 | 1.410× | 2.670 | 0.635 | 1.414× | 3.000 |
| down_proj | 2.868 | 1.370× | 2.671 | 0.344 | 1.412× | 3.000 |
| gate_proj | 2.696 | 1.408× | 2.450 | 0.824 | 1.427× | 2.929 |
| input_layernorm | 2.982 | 1.351× | 2.761 | 0.590 | 1.398× | 3.000 |
| k_norm | 3.405 | 1.315× | 3.259 | 0.856 | 1.331× | 3.214 |
| k_proj | 3.044 | 1.352× | 2.801 | 0.714 | 1.403× | 3.000 |
| mlp_act | 3.271 | 1.326× | 3.245 | 0.300 | 1.344× | 3.321 |
| mlp_out | 2.868 | 1.370× | 2.671 | 0.344 | 1.412× | 3.000 |
| post_attention_layernorm | 2.933 | 1.362× | 2.692 | 0.573 | 1.407× | 3.000 |
| q_norm | 2.956 | 1.376× | 2.947 | 0.774 | 1.377× | 3.036 |
| q_proj | 2.920 | 1.380× | 2.845 | 0.806 | 1.391× | 3.000 |
| resid_mid | 2.802 | 1.397× | 2.722 | 0.616 | 1.406× | 3.000 |
| resid_post | 2.806 | 1.396× | 2.724 | 0.597 | 1.406× | 3.000 |
| resid_pre | 2.795 | 1.397× | 2.716 | 0.571 | 1.407× | 3.000 |
| up_proj | 2.806 | 1.389× | 2.655 | 0.540 | 1.414× | 3.000 |
| v_proj | 2.874 | 1.378× | 2.686 | 0.324 | 1.411× | 3.000 |

- **前向视角的一致性**：`Qwen3-1.7B` 在前向 448 个节点上的总压缩比为 **1.3970×**（略高于 0.6B 的 **1.3731×**），且算子相对排序保持高度稳定——`k_norm`（`1.331×`）与 `mlp_act`（`1.344×`）依然是最难压缩的算子，而 `attention_out`（`1.414×`）与残差流保持在 `~1.40×` 以上；局部相邻余弦仍无法单独预测压缩比（`k_norm` 在 0.6B/1.7B 上均具有高局部余弦但偏低的可压缩性）。
- **为什么真实 `saved_tensors_hooks` 压缩比从 `1.3970×` 降至 `1.3489×`？** 前向等权均值中，4 个小张量/残差规范节点与 MLP 节点权重相同；但在真实 `saved_tensors_hooks` 中，**SwiGLU MLP 家族占据去重 BF16 总字节的 63.2%**（其中 `mlp_gate_mul` 单项占 29.2% / `H=3.150 bit` / `1.323×`，`mlp_down` 占 14.6% / `H=3.444 bit` / `1.314×`），加上 `attn_core`（14.6% / `H=3.370 bit` / `1.326×`），直接把真实物理卸载流量加权压缩比拉低至 **1.3489×**（16K 池化口径，32K 全量策略口径为 **1.3500×**）。此外，未融合的 `Qwen3RMSNorm` 产生大量 FP32 中间张量（`3,333.8 MB` FP32 vs `1,660.9 MB` BF16）。

---

## 6. 跨架构激活特征与 AdaCode 压缩效果对比

![Cross-architecture comparison](assets/cross_arch_adacode_comparison.svg)

### 6.1 跨架构核心 Operator 数据特征对照

| 模型 | Operator | H(exp) | Zero | Range-7 | Adj. cos | Top-K CR | Contig CR | Zero-Aware CR | Top-K Fallback |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | resid_pre | 2.716 | 0.08% | 0.958 | 0.571 | 1.407× | 1.407× | 1.407× | 0 |
| Qwen3-1.7B | attention_out | 2.670 | 0.00% | 0.965 | 0.635 | 1.414× | 1.414× | 1.414× | 0 |
| Qwen3-1.7B | k_norm | 3.259 | 0.00% | 0.868 | 0.856 | 1.331× | 1.331× | 1.331× | 0 |
| Qwen3-1.7B | mlp_act | 3.245 | 0.00% | 0.867 | 0.300 | 1.344× | 1.344× | 1.344× | 0 |
| Qwen3-1.7B | down_proj | 2.671 | 0.00% | 0.963 | 0.344 | 1.412× | 1.412× | 1.412× | 0 |
| OPT-1.3B | resid_pre | 2.686 | 0.05% | 0.964 | 0.643 | 1.413× | 1.413× | 1.413× | 0 |
| OPT-1.3B | fc1 | 1.949 | 0.00% | 0.992 | 0.920 | 1.477× | 1.477× | 1.477× | 0 |
| OPT-1.3B | relu_act | 0.319 | 96.28% | 0.963 | 0.406 | 1.000× | 1.714× | 1.714× | 24 |
| OPT-1.3B | fc2 | 2.691 | 0.00% | 0.964 | 0.292 | 1.411× | 1.411× | 1.411× | 0 |
| Granite-MoE-1B | resid_pre | 2.807 | 0.08% | 0.946 | 0.451 | 1.396× | 1.396× | 1.396× | 0 |
| Granite-MoE-1B | moe_router_weights | 1.455 | 0.00% | 1.000 | 0.972 | 1.543× | 1.543× | 1.543× | 0 |
| Granite-MoE-1B | moe_gate_pre_act | 2.553 | 0.00% | 0.973 | 0.660 | 1.422× | 1.422× | 1.422× | 0 |
| Granite-MoE-1B | moe_act | 2.772 | 0.00% | 0.927 | 0.517 | 1.385× | 1.385× | 1.385× | 0 |
| Granite-MoE-1B | moe_experts_out | 2.694 | 0.01% | 0.962 | 0.210 | 1.411× | 1.411× | 1.411× | 0 |
| Mamba-1.4B | resid_pre | 2.731 | 0.01% | 0.961 | 0.334 | 1.412× | 1.412× | 1.412× | 0 |
| Mamba-1.4B | norm | 2.576 | 0.01% | 0.972 | 0.293 | 1.421× | 1.421× | 1.421× | 0 |
| Mamba-1.4B | in_proj | 2.610 | 0.00% | 0.969 | 0.399 | 1.418× | 1.418× | 1.418× | 0 |
| Mamba-1.4B | x_proj | 2.885 | 0.00% | 0.932 | 0.795 | 1.382× | 1.382× | 1.382× | 0 |
| Mamba-1.4B | out_proj | 2.813 | 0.00% | 0.953 | 0.284 | 1.406× | 1.406× | 1.406× | 0 |

### 6.2 `OPT-1.3B` ReLU 双峰分布与 `adacode_topk` 失效消融

![OPT-1.3B ReLU ablation](assets/relu_zero_aware_ablation.svg)

1. **96.32% 零值峰与逾百个稀疏/空指数桶断崖**：`OPT-1.3B` 在全连接层使用经典 **ReLU**，前向 `relu_act` 零值率高达 **96.28%**（`saved_tensors` `mlp_act_fn` 达 **96.32%**），且精确零值位于 `exp=0`，非零激活集中在 `exp=120..127`，中间 `exp=1..101` 严格为空（`102..119` 仅有极少尾值）。
2. **原版 `adacode_topk` 的结构性缺陷暴露无遗**：`adacode_topk` 按全局频次取 Top-$K$ 并以 `max(topk)` 作为连续窗口右边界（例如 126），导致实际编码窗口落在 `[120, 126]`，**完全遗漏了占比 96.32% 的 `exp=0` 主峰**！结果 `OPT-1.3B` 在 **`relu_act` 的全部 24 层 100% 触发 Raw Fallback（1.000×）**，拖累全模型 `saved_tensors` 有效压缩比跌至 **1.2143×**（32K 策略口径 **1.2144×**）。
3. **`contiguous_opt` 与 `zero_aware` 的双重优势**：
   - 在 `OPT-1.3B`（96.3% 极端稀疏）上，`contiguous_opt` 通过滑动搜索发现 `k=1` 窗口 `[0, 0]` 即可覆盖 96.3% 元素（仅 3.7% 异常值），达到 **1.714×**（`saved_tensors` 16K 池化 **1.702×**），将全局 BF16 压缩比从 `1.2143×` 提升 **+0.242×** 至 **1.4559×**（32K 策略口径 **1.4561×**，容量降幅扩大 **13.67 个百分点**）。
   - 在零值率处于中等区间（如 C++ 基准 `relu_sparse` 的 **52.0% 零值 + 48.0% 正态非零主峰**）时，仅靠单一连续窗口 `contiguous_opt`（1b=1.243×）会丢失整片非零峰，唯有 **`zero_aware`（`code=1` 保留给 `exp=0`，剩余码字覆盖非零主峰）能够同时覆盖双峰，达到 1.429×**（`adacode_topk` 在该场景同样崩溃至 `RAW 0.999×`）。

### 6.3 稀疏 MoE（`Granite-3.1-1B-A400M`）与 Selective SSM（`Mamba-1.4B`）独特规律

- **Sparse MoE（32 Experts, Top-8）的极化结构**：Router 权重输出（`moe_router_weights`）因 Softmax 高度集中，指数熵仅 **1.455 bit**（Range-7 覆盖率 **1.000**，AdaCode 高达 **1.543×**）；但 Router 张量字节微不足道。相反，经过 Token Permutation 与 Top-8 路由复制后的 **`moe_experts` 占据全模型去重 BF16 激活的 79.3%**（连同 `mlp_act_fn` 共 **89.6%**），其指数熵升至 **3.252 bit**，压缩比降至 **1.335×**——这从真实数据层面解释了为何 Megatron-Core 专门针对 `expert_fc1` / `moe_act` 提供细粒度卸载开关。
- **Selective SSM（Mamba-1.4B）的循环状态与混合精度挑战**：前向节点上看，Mamba 的 `norm`（`1.421×`）、`in_proj`（`1.418×`）、`out_proj`（`1.406×`）均可获得高压缩比；但在未安装融合 CUDA Scan 内核的纯 PyTorch 训练实现中，`MambaMixer` 沿时间步循环展开并把每步状态保存在 `ssm_scan_proj` 中，导致 **83.5% 的唯一保存字节是 FP32（40,185.5 MB）**，且混合在 `ssm_scan_proj` 中的 BF16 张量（`x_proj`/`dt_proj`/输出等跨越极宽尺度）全量直方图指数熵高达 **4.081 bit**（对应理论固定窗上限 **1.273×**、熵上限 **1.324×**，池化采样 AdaCode 实测 `1.320×`）。

### 6.4 跨架构层深演化特征

![Layer depth and drift](assets/training_drift_and_layers.svg)

所有 4 类架构均呈现**“浅层/首层更易压缩、中深层熵略升后趋稳”**的一致趋势：`Qwen3-0.6B` 第 0–2 层为 `1.393×–1.406×`、中段 L3–26 落于 `1.365×–1.377×`，`Qwen3-1.7B` 第 0–2 层为 `1.401×–1.403×`、后续层稳定在 `1.390×–1.401×`；`OPT-1.3B` 因每层都有 ReLU 96% 零值，整条层曲线抬升至 `~1.43×–1.45×`；`Granite-MoE` 24 层全程平稳在 `1.40×–1.41×`；`Mamba-1.4B` 48 层在 `1.40×–1.42×` 间保持窄带波动。总体上，**算子间差异（`1.31×–1.71×`）依然远大于层间差异（约 `0.01×–0.04×`）**。

---

## 7. 真实 `saved_tensors_hooks` 卸载字节分布与框架策略级有效压缩率

### 7.1 逻辑引用 vs 物理存储去重、精度分布与算子字节明细

通过对比 `logical_bytes` 与经 `weakref.finalize` 追踪真实物理存储的 `unique_bytes`：
- **`Qwen3-1.7B`**：逻辑保存 `23,255.2 MB`，物理去重后 **`15,495.3 MB`（1.50× 去重）**；其中 BF16 占 **`9,664.7 MB`（62.4%）**，FP32 占 `5,830.5 MB`（37.6%，主要来自 CrossEntropy `loss_logits` `2,489.4 MB` 与 eager RMSNorm `3,333.8 MB`）。
- **`OPT-1.3B`**：逻辑保存 `9,748.2 MB`，物理去重后 **`6,106.0 MB`（1.60× 去重）**；其中 BF16 占 **`4,865.4 MB`（79.7%）**，FP32 占 `837.8 MB`（主要为 `loss_logits`），**Dropout `bool` Mask 占 `402.7 MB`（6.6%，精确印证 Korthikanti 公式中的 1-byte Mask 项）**。
- **`Granite-MoE-1B`**：逻辑保存 `11,791.9 MB`，物理去重后 **`9,534.3 MB`（1.24× 去重）**；BF16 占比高达 **`82.6%`（7,870.6 MB）**，其中 `moe_experts` 独占 **6,243.2 MB（79.3%）**。
- **`Mamba-1.4B`**：逻辑保存 `48,889.6 MB`，去重后 **`48,126.5 MB`（1.02× 去重）**；因纯 PyTorch 循环保存每步 SSM 状态，FP32 占 `40,185.5 MB`（83.5%），BF16 占 **`7,941.0 MB`（16.5%）**。

| 模型 | Saved 算子类 | 逻辑引用(全精度) | 去重占用(全精度) | 去重 BF16 | BF16 占比 | H(exp) | Zero | Top-K CR | Contig/ZA CR | Huffman | BitPlane |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | attn_core | 1,475.4 MB | 1,417.7 MB | 1,410.3 MB | 14.6% | 3.370 | 0.01% | 1.325× | 1.325× | 1.397× | 1.213× |
| Qwen3-1.7B | attn_qkv_proj | 1,409.3 MB | 469.8 MB | 469.8 MB | 4.9% | 3.533 | 0.08% | 1.324× | 1.324× | 1.392× | 1.206× |
| Qwen3-1.7B | embed_lm_head | 16.8 MB | 16.8 MB | 16.8 MB | 0.2% | 2.752 | 0.08% | 1.400× | 1.400× | 1.479× | 1.221× |
| Qwen3-1.7B | mlp_act_fn | 1,409.3 MB | 1,409.3 MB | 1,409.3 MB | 14.6% | 2.803 | 0.00% | 1.406× | 1.406× | 1.477× | 1.248× |
| Qwen3-1.7B | mlp_down | 1,409.3 MB | 1,409.3 MB | 1,409.3 MB | 14.6% | 3.444 | 0.00% | 1.313× | 1.313× | 1.379× | 1.159× |
| Qwen3-1.7B | mlp_gate_mul | 2,818.6 MB | 2,818.6 MB | 2,818.6 MB | 29.2% | 3.150 | 0.00% | 1.322× | 1.322× | 1.390× | 1.160× |
| Qwen3-1.7B | mlp_gate_up | 939.5 MB | 469.8 MB | 469.8 MB | 4.9% | 2.906 | 0.05% | 1.395× | 1.395× | 1.462× | 1.203× |
| Qwen3-1.7B | norm | 8,328.6 MB | 4,994.8 MB | 1,660.9 MB | 17.2% | 2.781 | 0.04% | 1.396× | 1.396× | 1.475× | 1.212× |
| OPT-1.3B | attn_core | 1,623.2 MB | 1,623.2 MB | 1,610.6 MB | 33.1% | 3.539 | 0.00% | 1.326× | 1.326× | 1.383× | 1.168× |
| OPT-1.3B | attn_qkv_proj | 1,208.0 MB | 402.7 MB | 402.7 MB | 8.3% | 2.819 | 0.00% | 1.402× | 1.402× | 1.479× | 1.226× |
| OPT-1.3B | embed_lm_head | 16.8 MB | 16.8 MB | 16.8 MB | 0.3% | 2.620 | 0.00% | 1.416× | 1.416× | 1.476× | 1.231× |
| OPT-1.3B | mlp_act_fn | 1,610.6 MB | 1,610.6 MB | 1,610.6 MB | 33.1% | 0.333 | 96.32% | 0.999× | 1.701× | 1.746× | 2.017× |
| OPT-1.3B | mlp_gate_up | 402.7 MB | 402.7 MB | 402.7 MB | 8.3% | 2.773 | 0.00% | 1.406× | 1.406× | 1.480× | 1.228× |
| OPT-1.3B | norm | 823.7 MB | 823.7 MB | 822.1 MB | 16.9% | 3.196 | 0.04% | 1.382× | 1.382× | 1.445× | 1.205× |
| Granite-3.1-1B-A400M | attn_qkv_proj | 604.0 MB | 201.3 MB | 201.3 MB | 2.6% | 2.827 | 0.08% | 1.391× | 1.391× | 1.468× | 1.244× |
| Granite-3.1-1B-A400M | embed_lm_head | 8.4 MB | 8.4 MB | 8.4 MB | 0.1% | 2.675 | 0.09% | 1.408× | 1.408× | 1.491× | 1.247× |
| Granite-3.1-1B-A400M | mlp_act_fn | 805.3 MB | 805.3 MB | 805.3 MB | 10.2% | 2.642 | 0.00% | 1.413× | 1.413× | 1.489× | 1.238× |
| Granite-3.1-1B-A400M | moe_experts | 6,294.7 MB | 6,269.2 MB | 6,243.2 MB | 79.3% | 3.252 | 0.02% | 1.334× | 1.334× | 1.404× | 1.193× |
| Granite-3.1-1B-A400M | moe_router | 210.8 MB | 210.8 MB | 201.3 MB | 2.6% | 2.716 | 0.07% | 1.402× | 1.402× | 1.478× | 1.243× |
| Granite-3.1-1B-A400M | norm | 2,056.8 MB | 1,233.9 MB | 411.0 MB | 5.2% | 2.756 | 0.07% | 1.400× | 1.400× | 1.482× | 1.221× |
| Mamba-1.4B | embed_lm_head | 3.2 MB | 3.2 MB | 3.1 MB | 0.0% | 2.710 | 0.00% | 1.408× | 1.408× | 1.485× | 1.240× |
| Mamba-1.4B | norm | 774.2 MB | 465.7 MB | 151.0 MB | 1.9% | 2.585 | 0.01% | 1.414× | 1.414× | 1.500× | 1.232× |
| Mamba-1.4B | ssm_in_proj | 151.0 MB | 151.0 MB | 151.0 MB | 1.9% | 2.648 | 0.01% | 1.408× | 1.408× | 1.488× | 1.229× |
| Mamba-1.4B | ssm_scan_proj | 47,657.2 MB | 47,354.6 MB | 7,635.9 MB | 96.2% | 4.081 | 0.99% | 1.320× | 1.320× | 1.380× | 1.198× |

### 7.2 映射到四种真实框架卸载策略后的有效压缩率

![Saved tensors offload policies](assets/saved_tensors_offload_policies.svg)

| 模型 | 框架卸载策略 | 目标 BF16 字节 | 占全量 BF16 | Top-K CR | Contig CR | Zero-Aware CR | 有效容量缩减 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | All Saved BF16 (`save_on_cpu`) | 9,664.7 MB | 100.0% | 1.3500× | 1.3500× | 1.3500× | 25.93% |
| Qwen3-1.7B | Layer Boundary (`cpu_checkpointing`) | 469.8 MB | 4.9% | 1.4068× | 1.4068× | 1.4068× | 28.92% |
| Qwen3-1.7B | Megatron Fine-Grained Submodules | 9,647.9 MB | 99.8% | 1.3499× | 1.3499× | 1.3499× | 25.92% |
| Qwen3-1.7B | SAC + Heavy Offload | 5,167.4 MB | 53.5% | 1.3270× | 1.3270× | 1.3270× | 24.64% |
| OPT-1.3B | All Saved BF16 (`save_on_cpu`) | 4,865.4 MB | 100.0% | 1.2144× | 1.4561× | 1.4561× | 31.33% |
| OPT-1.3B | Layer Boundary (`cpu_checkpointing`) | 402.7 MB | 8.3% | 1.4126× | 1.4126× | 1.4126× | 29.21% |
| OPT-1.3B | Megatron Fine-Grained Submodules | 4,848.6 MB | 99.7% | 1.2138× | 1.4563× | 1.4563× | 31.33% |
| OPT-1.3B | SAC + Heavy Offload | 805.3 MB | 16.6% | 1.4035× | 1.4035× | 1.4035× | 28.75% |
| Granite-3.1-1B-A400M | All Saved BF16 (`save_on_cpu`) | 7,870.6 MB | 100.0% | 1.3494× | 1.3494× | 1.3494× | 25.89% |
| Granite-3.1-1B-A400M | Layer Boundary (`cpu_checkpointing`) | 201.3 MB | 2.6% | 1.3956× | 1.3956× | 1.3956× | 28.35% |
| Granite-3.1-1B-A400M | Megatron Fine-Grained Submodules | 7,862.2 MB | 99.9% | 1.3494× | 1.3494× | 1.3494× | 25.89% |
| Granite-3.1-1B-A400M | SAC + Heavy Offload | 6,444.5 MB | 81.9% | 1.3370× | 1.3370× | 1.3370× | 25.20% |
| Mamba-1.4B | All Saved BF16 (`save_on_cpu`) | 7,941.0 MB | 100.0% | 1.3237× | 1.3237× | 1.3237× | 24.45% |
| Mamba-1.4B | Layer Boundary (`cpu_checkpointing`) | 151.0 MB | 1.9% | 1.4118× | 1.4118× | 1.4118× | 29.17% |
| Mamba-1.4B | Megatron Fine-Grained Submodules | 7,937.9 MB | 100.0% | 1.3237× | 1.3237× | 1.3237× | 24.45% |
| Mamba-1.4B | SAC + Heavy Offload | 7,786.9 MB | 98.1% | 1.3220× | 1.3220× | 1.3220× | 24.36% |

从策略表可以看出两个关键工程规律：
1. **“重计算简单算子 + 卸载重算子”策略（`SAC + Heavy Offload`）会温和拉低剩余卸载流的压缩比**：在 `Qwen3-1.7B` 上，选择性重计算丢弃了较易压缩的 `norm`（`1.397×`）和 `mlp_act_fn`（`1.409×`），使留给 CPU Offload 的 53.5% 字节压缩比从 `1.3500×` 降至 **`1.3270×`**；在 `Granite-MoE` 上，留下 81.9% 专家/GEMM 字节压缩比为 **`1.3370×`**。
2. **`OPT-1.3B` 中 `ReluBackward0` 与 `fc2` 输入共享的特殊红利**：在 `OPT-1.3B` 中，`ReluBackward0` 已经把 `relu_out`（1,610.6 MB，`1.702×`）保存下来，因此 `fc2` 无需额外空间即可直接复用。如果采用“重计算 `ReLU`、只保 `attn_qkv + fc1` 输入”的策略，卸载量仅剩 16.6%（805.3 MB，`1.4035×`）；而若直接卸载 `fc2` 输入 `relu_out` 以避免重计算 `fc1 + ReLU`，则目标卸载字节为 2,415.9 MB（占 BF16 49.7%），有效压缩比高达 **`1.590×`**（32K 样本精确值为 `1.5896×`）！

---

## 8. 多 Codec 横向对比、多步训练漂移与本地 CPU 吞吐实测

### 8.1 AdaCode vs `HuffmanExpCodec` vs `BitPlaneCodec` vs 信息熵上限

基于第 1 节汇总表与第 7 节明细表的横向对照（全部 100% Bit-Exact）：
- **`BitPlaneCodec`（1.193×–1.378×）**：在稠密平滑激活上明显落后于 AdaCode 与 Huffman（Qwen3 `1.193×`、Granite `1.201×`、Mamba `1.199×`），仅在 96.3% 全零的 OPT 上因大量 `ALL_0` 位平面升至 `1.378×`（仍低于 AdaCode `1.456×`）。
- **`AdaCode (contiguous_opt/zero_aware)`（1.323×–1.456×）vs `HuffmanExpCodec`（1.384×–1.515×）**：AdaCode 仅需固定长度算术偏移减法与字节对齐 Lane 打包，在 Qwen3 / Granite / OPT 上以 **约 4–6 个百分点的理论熵隙代价**（例如 Qwen3 `1.349×` vs Huffman `1.419×` vs 理想熵上限 `1.439×`），换取了彻底消除变长位流串行依赖与 256 项 Huffman 建表开销的硬件/SIMD 并行性。

### 8.2 多步训练分布漂移与 `AdaCodeOnlineAdjuster` 跟踪

| 模型 | 训练步数 | Loss 变化 | 最大 KL 漂移 | Step-0 CR | 末步 Frozen | 末步 Online | 末步 Oracle | 在线更新次数 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 8 步 | 4.5215 → 3.9153 | 0.00069 bit | 1.3527× | 1.3525× | 1.3525× | 1.3525× | 11 |
| OPT-1.3B | 8 步 | 4.6125 → 3.7487 | 0.00222 bit | 1.4242× | 1.4258× | 1.4258× | 1.4258× | 8 |
| Granite-3.1-1B-A400M | 8 步 | 5.2119 → 5.8238 | 0.00255 bit | 1.3906× | 1.3915× | 1.3915× | 1.3915× | 8 |
| Mamba-1.4B | 6 步 | 4.5805 → 3.7147 | 0.00445 bit | 1.3828× | 1.3833× | 1.3837× | 1.3837× | 5 |

在 6–8 步真实全参 `SGD` 训练中，各模型相对于 Step-0 指数分布的加权 KL 散度 $D_{\text{KL}}(Q_t \| P_0)$ 均保持在 **0.00006 – 0.00445 bit** 的极低水平：全过程所有中间步的 Step-0 冻结码本与 Oracle 最大差值仅 **0.00204×**，且训练末步差距收敛至 **0.00041× 以内**。这意味着在常规小步长微调窗口内，**按 Operator 离线/首步校准的码本可直接跨多步复用**；同时保留 `AdaCodeOnlineAdjuster`（每 $K$ 步周期检查 + 异常率超阈值触发）与块头 `codebook_version` 仍可在长训学习率爬坡或分布突变时提供兜底保护。

### 8.3 本地 Ryzen 7 9800X3D C++17 吞吐实测与 $(4 + 2/r)D$ DRAM 带宽分析

在本地 **AMD Ryzen 7 9800X3D 8-Core Processor** 上运行 `native/bench/bench_adacode`（8 MiB 缓冲，10 次迭代，全 `PASS`）：

| Workload (8 MiB) | Selector | Mode | CR | Enc 1T (GB/s) | Dec 1T (GB/s) | Dec 4T (GB/s) | CPU DRAM 流量 `(4+2/r)D` | BitExact |
|---|---|---|---:|---:|---:|---:|---:|---|
| rmsnorm | adacode_topk | 2b | 1.455× | 1.10 | 1.53 | 5.48 | 5.37D (2.69×) | PASS |
| rmsnorm | contiguous_opt | 2b | 1.455× | 1.11 | 1.54 | 5.25 | 5.37D (2.69×) | PASS |
| rmsnorm | zero_aware | 2b | 1.455× | 1.11 | 1.55 | 5.24 | 5.37D (2.69×) | PASS |
| swiglu | adacode_topk | 3b | 1.352× | 1.21 | 1.65 | 5.72 | 5.48D (2.74×) | PASS |
| swiglu | contiguous_opt | 3b | 1.394× | 1.51 | 1.97 | 7.08 | 5.43D (2.72×) | PASS |
| swiglu | zero_aware | 3b | 1.394× | 1.51 | 2.00 | 7.06 | 5.43D (2.72×) | PASS |
| relu_sparse | adacode_topk | RAW | 0.999× | 0.49 | 53.09 | 61.22 | 6.00D (3.00×) | PASS |
| relu_sparse | contiguous_opt | 1b | 1.243× | 0.43 | 0.63 | 2.32 | 5.61D (2.80×) | PASS |
| relu_sparse | zero_aware | 3b+Z | 1.429× | 1.92 | 2.56 | 8.48 | 5.40D (2.70×) | PASS |
| moe_expert | adacode_topk | RAW | 0.999× | 1.16 | 56.06 | 61.34 | 6.00D (3.00×) | PASS |
| moe_expert | contiguous_opt | 3b | 1.375× | 1.36 | 1.84 | 6.39 | 5.45D (2.73×) | PASS |
| moe_expert | zero_aware | 3b | 1.375× | 1.19 | 1.75 | 6.61 | 5.45D (2.73×) | PASS |
| random_noise | adacode_topk | RAW | 0.999× | 1.55 | 54.08 | 59.58 | 6.00D (3.00×) | PASS |
| random_noise | contiguous_opt | RAW | 0.999× | 1.56 | 53.98 | 60.92 | 6.00D (3.00×) | PASS |
| random_noise | zero_aware | RAW | 0.999× | 1.59 | 33.54 | 50.36 | 6.00D (3.00×) | PASS |

将本地实测数据代入本仓库 WP0 流量放大模型（[architecture_comparison.md](architecture_comparison.md)）：CPU 侧软件压缩每个大小为 $D$ 的张量会产生 **$(4 + 2/r)D$** 的总主机 DRAM 访问流量（D2H 写 $D$ + CPU 编码读 $D$ 写 $D/r$ + CPU 解码读 $D/r$ 写 $D$ + H2D 读 $D$）。
- 以 `swiglu`（`contiguous_opt`, $r=1.394\times$）为例：单核编码 **1.51 GB/s**、单核解码 **1.97 GB/s**、4 线程并行解码 **7.08 GB/s**；主机 DRAM 总流量放大为 **$5.43D$**（为原始 Offload $2D$ 的 **2.72×**）。
- 以 `relu_sparse`（`zero_aware`, $r=1.429\times$）为例：4 线程并行解码达 **8.48 GB/s**，对比 `adacode_topk` 回退至 Raw（$r=0.999\times$）实现了真正的容量缩减与高吞吐。
- **系统启示**：对于单卡 PCIe 异步卸载流（若平均卸载速率在几 GB/s 到十几 GB/s 量级），8 核 Ryzen 7 9800X3D 配合 SIMD 向量化完全可以跟上编解码吞吐；但在多卡高并发或 NVLink-C2C（数百 GB/s）平台上，必须采用 **“仅对长生命周期重算子选择性压缩 + 动态 Raw Fallback + Decode 严格抢占 Encode”**，防止 $(4+2/r)D$ 击穿主机内存通道带宽上限。

---

## 9. 对 Activation Offload 系统与硬件实现的启示

1. **用 `contiguous_opt` + `zero_aware` 全面替代原版 `adacode_topk`**：ReLU 等零值双峰算子在真实模型中广泛存在，原版 Top-K 选窗会直接引发 Raw Fallback 崩溃；精确 $O(256)$ 滑动窗口配合 `zero_aware` 在仅增加 1 bit flag 的前提下彻底消除该盲区。
2. **按 Operator 与框架卸载策略联合配置，而非整模型一刀切**：优先对 `mlp_gate_mul`、`mlp_down`、`moe_experts`、`attn_qkv_proj` 与 `attn_core` 等大字节高重算成本算子分配独立码本；对于短生命周期或高熵张量（如未融合的 `ssm_scan_proj`）保留异常率监控与 `nbits=0` Raw Fallback。
3. **先算子融合与低精度状态化，再做无损压缩**：`Qwen3RMSNorm` 与纯 PyTorch `Mamba` Scan 暴露出未融合实现会产生 **37%–83%** 的 FP32 隐形激活流量。生产系统应优先启用融合 RMSNorm/Triton Scan 内核把激活收束至 BF16，再叠加 AdaCode 压缩。
4. **硬件/DMA 压缩路径的天然优势**：若将 AdaCode 从 CPU 软件侧前移至 DMA 引擎或内存控制器（HHA-MC），主机 DRAM 流量从 **$(4+2/r)D$** 骤降至 **$(2/r)D$**（甚至同步压缩 PCIe 流量），不再消耗 CPU 核数；块头 `codebook_version`、`offset`、`nbits` 与 `block_base` 前缀和设计可直接复用。

---

## 10. 结论、可复现实验与参考资料

### 10.1 总结论
1. **场景与卸载对象**：GPU→CPU Activation Offload 在长上下文、流水线早期 Stage、MoE、NVLink-C2C 超节点及显存受限微调场景具有清晰工程价值；卸载目标正从粗粒度整层向 `core_attn`、`attn_proj`、`mlp_fc1/gate/up/down`、`expert_fc1/moe_act` 与 Checkpoint 层边界聚焦。
2. **真实工作点**：在 RTX 5070 Ti 真机全参训练下，物理存储去重后的 BF16 真实激活 AdaCode 压缩比工作在 **1.32×–1.46×**（`Qwen3-1.7B` **1.349×**、`Granite-MoE-1B` **1.349×**、`Mamba-1.4B` **1.323×**、`OPT-1.3B` **`1.456×`**），且 100% 样本通过 uint16 bit-exact 校验。
3. **关键方法论修正**：`saved_tensors_hooks` 字节加权与存储去重修正了前向等权采样的高估偏差；`contiguous_opt` / `zero_aware` 修复了官方 `adacode_topk` 在 ReLU 双峰分布上的崩溃问题。

### 10.2 可复现实验命令

```bash
# 1. 运行 Python 单元测试（含真实训练 Profiler 测试）
PYTHONPATH=src /home/leyang/.venvs/vllm/bin/python -m unittest discover -s tests -v

# 2. 编译并运行 C++17 原生测试与 Ryzen 7 9800X3D 吞吐基准
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench_adacode

# 3. 在 RTX 5070 Ti 上顺序运行 4 架构真机 BF16 全参训练评测
PYTHONPATH=src /home/leyang/.venvs/vllm/bin/python scripts/run_training_activation_adacode.py \
  --arch qwen3 --model-id Qwen/Qwen3-1.7B --steps 8 --batch-size 2 --seq-len 256 \
  --output results/exp_qwen3_1p7b.json

PYTHONPATH=src /home/leyang/.venvs/vllm/bin/python scripts/run_training_activation_adacode.py \
  --arch opt --model-id facebook/opt-1.3b --steps 8 --batch-size 2 --seq-len 256 \
  --output results/exp_opt_1p3b.json

PYTHONPATH=src /home/leyang/.venvs/vllm/bin/python scripts/run_training_activation_adacode.py \
  --arch granite_moe --model-id ibm-granite/granite-3.1-1b-a400m-base --steps 8 --batch-size 2 --seq-len 256 \
  --output results/exp_granite_moe_1b.json

PYTHONPATH=src /home/leyang/.venvs/vllm/bin/python scripts/run_training_activation_adacode.py \
  --arch mamba --model-id state-spaces/mamba-1.4b-hf --steps 6 --batch-size 2 --seq-len 64 \
  --output results/exp_mamba_1p4b.json

# 4. 生成全部 SVG 图表与统一报告
PYTHONPATH=src python3 scripts/generate_adacode_report_assets.py
```

### 10.3 参考资料与仓库产物
- [AdaCode: Adaptive Lossless Compression for BFloat16 KV Cache (EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.269/) · [GitHub `lichangshiwhu/Adacode`](https://github.com/lichangshiwhu/Adacode)
- Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models* ([arXiv:2205.05198](https://arxiv.org/abs/2205.05198))
- Dao et al., *FlashAttention* ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135)) & *FlashAttention-2* ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691))
- Narayanan et al., *Interleaved 1F1B* ([arXiv:2104.04473](https://arxiv.org/abs/2104.04473)) · Qi et al., *Zero Bubble PP* ([arXiv:2401.10241](https://arxiv.org/abs/2401.10241)) · Wan et al., *PipeOffload* ([arXiv:2503.01328](https://arxiv.org/abs/2503.01328)) · DeepSeek-AI, *DeepSeek-V3 / DualPipe* ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437))
- Jacobs et al., *DeepSpeed-Ulysses* ([arXiv:2309.14509](https://arxiv.org/abs/2309.14509)) · Liu et al., *Ring Attention* ([arXiv:2310.01889](https://arxiv.org/abs/2310.01889)) · Lian et al., *SuperOffload* ([arXiv:2509.21271](https://arxiv.org/abs/2509.21271))
- Poolside, *Tools of the Trade: C2C Activation Offloading on Grace Blackwell* ([poolside.ai](https://poolside.ai/blog/tools-of-the-trade-c2c-activation-offloading-on-grace-blackwell)) · NVIDIA Blog, *Host Offloading in JAX/MaxText* ([developer.nvidia.com](https://developer.nvidia.com/blog/reducing-high-bandwidth-memory-bottlenecks-in-jax-based-llm-training-with-host-offloading/))
- NVIDIA [Megatron-Core Fine-Grained Activation Offloading](https://docs.nvidia.com/megatron-core/developer-guide/latest/api/core.pipeline_parallel.fine_grained_activation_offload.html) ([`fine_grained_activation_offload.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/pipeline_parallel/fine_grained_activation_offload.py)) · [Transformer Engine `get_cpu_offload_context`](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/api/py.html#transformer_engine.pytorch.get_cpu_offload_context)
- PyTorch [`saved_tensors_hooks`](https://pytorch.org/docs/stable/generated/torch.autograd.graph.saved_tensors_hooks.html) · [`checkpoint.html`](https://pytorch.org/docs/stable/checkpoint.html) · [`torchtune` `_activation_offloading.py`](https://github.com/meta-pytorch/torchtune/blob/main/torchtune/training/_activation_offloading.py) · [TorchTitan `graph_trainer`](https://github.com/pytorch/torchtitan/tree/main/torchtitan/experiments/graph_trainer/README.md) · [DeepSpeed Activation Checkpointing](https://deepspeed.readthedocs.io/en/latest/activation-checkpointing.html)
- 仓库内部资料：[AdaCode 机制深度拆解](adacode_analysis.md) · [系统架构与 DRAM 带宽模型](architecture_comparison.md) · [研究规划 WP0–WP5](research_plan.md)
- 仓库跟踪汇总数据：[`qwen3_0p6b_baseline_summary.json`](../data/qwen3_0p6b_baseline_summary.json) · [`cross_arch_summary.json`](../data/cross_arch_summary.json) · [`native_bench_9800x3d.json`](../data/native_bench_9800x3d.json)（完整逐层逐组合原始明细保存在本地 `results/exp_*.json`，已按 `.gitignore` 规则不入库）
