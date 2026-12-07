# CUDA 异步 AdaCode 激活卸载与反向预取实验报告（Colab Tesla T4）

> **实验结论速览**：在 Google Colab **Tesla T4**（2 vCPU / Intel Xeon 2.00 GHz / `x86-AVX2` / CUDA 13.0 / PyTorch 2.14.1）上完成五模式真机训练对比及无旁路消融：
> 1. **纯异步传输流水（`async_raw`）几乎抹平卸载时间代价**：单步耗时从同步 `raw` 的 `109.1 ms` 降至 **`90.8 ms`**（相对 `resident` `85.7 ms` 仅多 `5.9%`，预取命中率 `85.0%`，`deadline_wait = 0.12 ms`）。
> 2. **异步 + zero-copy 使 AdaCode 提速 `2.32×–2.44×`**：开启默认队列旁路时，单步耗时从同步 `adacode` 的 `423.5 ms` 降至 **`173.9 ms`**（加速 `2.44×`，主机压缩比 `1.147×`）；强制关闭旁路（`--no-encode-bypass`）时保持 **`1.305×`** 满压缩比，步时为 **`182.5 ms`**（加速 `2.32×`）。
> 3. **数值等价性 100% 保持**：5 步后所有模式末端 loss 完全相等（`loss_end = 9.525171279907227`，绝对差 `0.0`），8 类合成算子全部 bit-exact（`8/8`）。
> 4. **关键诊断结论**：GPU 显存降幅仅 `47.0 MiB`（`247.6 → 200.5 MiB`）是因为模型参数+梯度占 `172.54 MiB` 底座、`saved_tensors_hooks` 存在 `43.00 MiB/step` 同存储重复计数且正反向峰值天然错峰；异步 AdaCode 锁页峰值升高（`32.1 → 104.1 / 125.1 MiB`）及压缩比下降（`1.305× → 1.147×`）源于 **2 vCPU 编码队列积压**与**默认编码旁路机制**的共同作用。

---

## 1. 实验环境与测试验证

### 1.1 软硬件环境（可归因元数据）

| 维度 | 实测配置（Colab `adacode-t4`） | 说明 |
|---|---|---|
| 代码提交 | `6867728`（分支 `feat/cuda-adacode-offload`） | 含 Linux GCC 13 `<cmath>` 修复 |
| GPU | NVIDIA `Tesla T4`（15,360 MiB，Driver `580.82.07`） | Turing `sm_75` |
| CUDA / PyTorch | `PyTorch 2.14.1+cu130` / `CUDA 13.0` | `bf16_compute_mode = native` |
| 主机 CPU | Intel Xeon @ 2.00 GHz，**2 逻辑核**（1 core × 2 threads） | 决定后台编码并发上限 |
| C++ 编解码器 | `libact_codec.so`（GCC 13.3.0，`SIMD = x86-AVX2`） | `max_workers=2`，`codec_threads=auto`（每 worker 1 线程） |
| 训练模型与载荷 | `ToyTransformer(vocab=4096, hidden=768, layers=6, batch=4, seq=256, bf16)` | `warmup=2`，测量 `steps=5`，`selector=contiguous_opt`，`min_elements=256` |

### 1.2 真机正确性验证

- **C++17 原生测试**：`./native/build/test_adacode` 在 Colab 上全部通过（`SIMD=x86-AVX2, byte-for-byte baseline equivalence`，含新增的 4 线程并发 `encode_parallel`/`decode_parallel` 压力测试）。
- **Python + 真机 CUDA 单元测试**：`PYTHONPATH=src python3 -m unittest discover -s tests -v` **55/55 全部通过**（耗时 `13.993 s`，无跳过），其中 `TestCudaOffloadRoundtrip` 与 `TestAsyncCudaOffload` 在真实 Tesla T4 GPU 上执行并通过。
- **不变量核查**：7 组实验每组 5 步均满足 `packed_tensors == unpacked_tensors == 300`，`gpu_to_cpu_bytes == cpu_to_gpu_bytes == 789,381,140 B`（`150.56 MiB/step`），各模式与 `resident` 的 `loss_end` 绝对差均为 `0.0`。

---

## 2. 异步预取架构与工程实现要点

本轮实现保留原同步基线 [cuda_adacode.py](../src/act_cpu_offload/offload/cuda_adacode.py) 不变，在 [async_pipeline.py](../src/act_cpu_offload/offload/async_pipeline.py) 与 [async_cuda_adacode.py](../src/act_cpu_offload/offload/async_cuda_adacode.py) 中构建了独立的可回退异步执行链路：

```text
Forward (计算流)                                后台 CPU / 专用传输流
  ├─ _pack() 等待计算流 -> D2H 流异步拷入 pinned ─▶ d2h_stream (source.record_stream)
  └─ 立即返回句柄，继续后续层前向计算              └─ PriorityWorkerPool (PRIORITY_ENCODE=2)
                                                     └─ 等待 d2h_end_event -> 零拷贝 C++ AVX2 编码

Backward (计算流)
  └─ _unpack(i) 触发 PrefetchScheduler(depth=2)
       ├─ i 若已完成就绪 -> 直接命中 (prefetch_hit)
       ├─ i 若仍在编码队列(queued)且允许旁路 -> 原子旁路，直接 H2D 已有 pinned 原张量
       └─ 提前提交 i-1, i-2 到解码高优队列 (PRIORITY_PREFETCH_DECODE=1)
            └─ 零拷贝 decode_into_ptr -> pinned staging -> h2d_stream 异步 H2D
            └─ 计算流 wait_event(h2d_end_event) + gpu_tensor.record_stream(compute_stream)
```

针对代码评审与跨平台验证暴露的关键隐患，本次同步修复了以下 5 项问题：

1. **C++ `encode_parallel` 并发数据竞争**（[adacode.cpp:140-149](../native/src/adacode.cpp#L140-L149)、[adacode.cpp:1804-1875](../native/src/adacode.cpp#L1804-L1875)）：原实现释放 `call_mtx_` 后才从共享线程池的 `scratch` 指针 `memcpy` 异常区；现改用 `std::recursive_mutex` + `acquire_session()` 保护整个异常拷贝期，保证多线程并发调用安全。
2. **零拷贝 ctypes 接口与真实 pinned H2D**（[native_adacode.py:124-180](../src/act_cpu_offload/codecs/native_adacode.py#L124-L180)）：新增 `encode_from_ptr()` 与 `decode_into_ptr()` 直接读写 PyTorch pinned tensor 地址，调用 C++ 库期间自动释放 GIL，消除同步路径中 Python `array("H")` / `bytearray` 拷贝及非锁页 H2D 开销。
3. **优先级工作池与无死锁状态机**：用 `PriorityWorkerPool` 确保 `demand decode (0) > prefetch decode (1) > encode (2)`；当反序访问在编码开始前抵达时支持受控旁路或内联执行，避免有限 worker 因等待队列互相阻塞。
4. **D2H / H2D 双侧生命周期保护**：除 D2H 侧 `source.record_stream(d2h_stream)` 外，H2D 侧为恢复张量补充 `gpu_tensor.record_stream(compute_stream)`，并将 H2D pinned staging buffer 保存在 `_inflight_h2d_releases` 队列中，直到 `h2d_end_event.query()` 完成才释放并扣减 `_live_pinned`。
5. **跨平台兼容性**：修复 [adacode_baseline.hpp:8](../native/bench/adacode_baseline.hpp#L8) 在 GCC 13 缺少 `#include <cmath>` 的编译错误，并为 `ToyTransformer` 增加 `--bf16-fallback auto` 探测机制（本次 PyTorch 2.14.1 在 T4 上可直接走 `native` BF16 路径）。

---

## 3. Colab Tesla T4 实验结果总表

交互式可视化页面见 [async_adacode_colab_t4.html](async_adacode_colab_t4.html)，原始数据归档于 [async_adacode_colab_t4.json](async_adacode_colab_t4.json)、[async_adacode_colab_t4_strict.json](async_adacode_colab_t4_strict.json) 与 [async_adacode_colab_t4_strict_d0.json](async_adacode_colab_t4_strict_d0.json)。

| 模式 | 编码旁路 | 预取窗口 | 平均步时 (ms) | p50 / p95 (ms) | 相对同步加速 | GPU 峰值 (MiB) | 主机峰值 (MiB) | 锁页峰值 (MiB) | 压缩块峰值 (MiB) | 压缩比 | 预取命中率 | Deadline 等待 (ms) | 编码 / 原样 (旁路) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `resident` | — | 0 | 85.7 | 86.2 / 86.7 | — | 247.6 | 0.0 | 0.0 | 0.0 | 1.000× | — | — | 0 / 0 (0) |
| `raw`（同步） | — | 0 | 109.1 | 108.8 / 110.2 | 1.00× | 200.5 | 150.6 | 150.6 | 0.0 | 1.000× | — | — | 0 / 300 (0) |
| `async_raw` | — | 2 | **90.8** | 90.8 / 91.5 | **1.20×** | 207.0 | 150.6 | 150.6 | 0.0 | 1.000× | 85.0% | 0.12 | 0 / 300 (0) |
| `adacode`（同步） | — | 0 | 423.5 | 429.9 / 514.5 | 1.00× | 200.3 | **115.4** | **32.1** | 83.3 | **1.305×** | — | — | 215 / 85 (0) |
| `async_adacode`（默认） | 开 | 2 | **173.9** | 177.0 / 186.8 | **2.44×** | 202.8 | 143.0 | 125.1 | 54.8 | 1.147× | 58.0% | 403.10 | 120 / 180 (95) |
| `async_adacode`（严格） | 关 | 2 | 182.5 | 178.3 / 196.4 | **2.32×** | 206.0 | 136.7 | 104.1 | 64.3 | **1.305×** | 57.7% | 415.48 | 215 / 85 (0) |
| `async_adacode`（严格无预取） | 关 | 0 | 198.7 | 193.4 / 213.8 | **2.13×** | 204.0 | 137.6 | 107.1 | 78.0 | **1.305×** | 0.0% | 579.67 | 215 / 85 (0) |

- **8 算子合成回放**（262,144 BF16 元素 / 512 KiB）：`rmsnorm` `1.456×`、`qkv_proj` `1.435×`、`mlp_up` `1.430×`、`swiglu` `1.395×`、`moe_expert` `1.376×`、`residual_add` `1.330×`、`relu_sparse` `1.244×`、`incompressible_noise` 自动 raw fallback `1.000×`，全部 `bit_exact=true`。
- **预取窗口消融收益**：对比严格全压缩下 `depth=2` 与 `depth=0`，开启 2 层反序预取后预取命中率从 `0.0%` 升至 `57.7%`，5 步累计 `deadline_wait_s` 从 `579.67 ms` 降至 `415.48 ms`（减少 `28.3%`），单步平均耗时从 `198.7 ms` 降至 `182.5 ms`。

---

## 4. 关键现象深层归因分析

### 4.1 为何 GPU 显存只下降了 47.0 MiB（247.6 → 200.5 MiB），且 AdaCode 与 Raw 相近？

实测中 `resident` 为 `247.6 MiB`，`raw` 为 `200.5 MiB`（降幅 `19.0%`），`adacode` 为 `200.3 MiB`，异步版在 `202.8–207.0 MiB`。原因有四层，逐字节核对如下：

1. **AdaCode 压缩发生在主机侧（D2H 之后），只省主机 DRAM、不省 GPU VRAM**  
   `raw` 与 `adacode` 从 GPU 卸载并释放引用的张量集合完全一致（仅 `saved_tensors_hooks` 捕获的非权重激活），因此两者 GPU 显存峰值几乎相同（`200.5` vs `200.3 MiB`）。异步模式下因存在在途 D2H（`record_stream` 延迟释放）和 `prefetch_depth=2` 提前 H2D 驻留，显存峰值比同步略高 `2.5–6.5 MiB`。

2. **模型权重与梯度构成 `172.54 MiB` 不可卸载的显存底座**  
   对 `ToyTransformer(vocab=4096, hidden=768, layers=6)` 参数统计得到：总参数量 `45,229,056`（BF16 下 **权重占 `86.27 MiB`**）；开启梯度后，反向结束到 `zero_grad()` 前 **梯度 `p.grad` 另占 `86.27 MiB`**。仅权重 + 梯度就占 **`172.54 MiB`**（占 `raw` 峰值 `200.5 MiB` 的 **86.0%**），再加上约 `28 MiB` 的前/反向工作区临时张量（如 `logits.float()` `16 MiB` 及单层计算缓冲），构成了约 `200 MiB` 的显存下限——这部分不是 saved activations，卸载框架不会也不应搬运它们。

3. **单步 `150.56 MiB` 卸载流量中有 `43.00 MiB` 是同一 GPU 存储的重复引用**  
   对单步 `saved_tensors_hooks` 捕获的 60 个张量按底层存储指针 `untyped_storage().data_ptr()` 去重后：
   - **账面打包总量**：60 个张量共 `150.56 MiB/step`（5 步累计 `752.8 MiB`）。
   - **重复引用**：每层 `normed` 张量 `(1024, 768)` BF16（`1.50 MiB`）被 `q_proj`、`k_proj`、`v_proj`、`up` **共保存 4 次**，6 层额外重复 `6 × 3 × 1.50 = 27.00 MiB`；末层 `logits.float()` `(1024, 4096)` FP32（`16.00 MiB`）被 `cross_entropy` 内部 **保存 2 次**，额外重复 `16.00 MiB`。合计重复 **`43.00 MiB/step`**（占总卸载流量的 **28.6%**）。
   - **真实物理 GPU 激活驻留**：去重后单步唯一物理存储仅 **`107.56 MiB`**（其中 BF16 `91.50 MiB`，非 BF16 `16.06 MiB`）。在 `resident` 模式下 PyTorch 对同一指针共享同一块显存，所以 `raw` 在主机侧按无去重复制了 `150.56 MiB`，但在 GPU 侧最多只能腾出 `107.56 MiB` 的物理激活。

4. **前向激活与反向梯度的生命周期天然错峰**  
   在 `resident` 模式中，前向结束时显存为 `权重 (86.3) + 唯一激活 (107.6) + 工作区 ≈ 220–247.6 MiB`（此时梯度尚未分配）；进入反向传播后，激活**逐层消费释放**，梯度**逐层分配累加**，整个训练步中「全部激活」与「全部梯度」从未同时驻留显存。因此，卸载全部激活在当前小 batch/seq（`4 × 256`）下只能削掉超出 `权重+梯度+工作区` 底座的 `47.0 MiB` 凸起。  
   **推论**：在激活远大于参数与梯度的场景（如增大 `batch_size` / `seq_len` 或长上下文训练），`resident` 显存才会由激活主导，此时卸载才能体现 `50%–80%` 以上的 GPU 显存降幅。

---

### 4.2 为何异步 AdaCode 锁页占用显著高于同步 AdaCode，且默认模式压缩比下降？

把同步 `adacode`、严格无旁路 `async_adacode (strict)` 与默认 `async_adacode (default)` 放在一起对比即可把两个现象彻底拆解：

| 指标（5 步累计 / 峰值） | `adacode`（同步） | `async_adacode`（严格 `--no-encode-bypass`） | `async_adacode`（默认旁路开启） |
|---|---:|---:|---:|
| `peak_pinned_bytes`（锁页峰值） | **32.1 MiB** (`33,619,972 B`) | **104.1 MiB** (`109,117,440 B`) | **125.1 MiB** (`131,137,540 B`) |
| `peak_compressed_bytes`（压缩块峰值） | **83.3 MiB** | **64.3 MiB** | **54.8 MiB** |
| `peak_host_bytes`（主机总峰值） | **115.4 MiB** | **136.7 MiB** | **143.0 MiB** |
| `compression_ratio`（压缩比） | **1.305×** | **1.305×** | **1.147×** |
| `adacode_tensors` / `raw_tensors`（旁路数） | `215 / 85 (0)` | `215 / 85 (0)` | `120 / 180 (95)` |
| `encode_queue_wait_s`（编码队列累计等待） | `0` | `9.72 s` | `12.14 s` |

#### 原因一：2 vCPU 下的前向编码积压推高了锁页驻留（`32.1 MiB → 104.1 MiB`，即使关闭旁路也发生）

- **同步 `adacode` 的主机驻留机制**：在 `_pack()` 内部同步拷入 pinned → 立刻编码 → 立刻 `del cpu` 释放锁页，同时只留 1 个正在编码的 BF16 锁页块，其余 43 个 BF16 张量只以压缩块形式常驻（`83.3 MiB`）。它的 `32.1 MiB`（`33,619,972 B`）锁页峰值**几乎全部来自不可压缩的非 BF16 张量**：`2 × 16 MiB` FP32 `logits` + `12 × 4 KiB` LayerNorm FP32 统计量 + `2 × 8 KiB` `int64` 索引 + `4 B` 标量 = 精确 `33,619,972 B`（`32.06 MiB`）。
- **异步 `async_adacode` 在 Colab 2 vCPU 下的队列堆积**：异步模式在前向期间只提交 D2H 并立即返回，前向全部计算只需约 `35–40 ms`，而 5 步纯编码 CPU 工作量合计 `1.061 s`（每步约 `212 ms` 单核计算量）。在只有 2 个逻辑核（`max_workers=2`、每 worker 1 线程）的 T4 VM 上，CPU 编码速度远慢于 GPU 前向发射速度，导致大量 BF16 张量以**未压缩的 D2H pinned buffer** 形态堆积在编码队列中（`encode_queue_wait_s = 9.72 s`），直到后台逐个编码完才释放。同时反向预取窗口 `depth=2` 还会在 H2D 事件完成前额外持有解码 staging pinned buffer。因此即使关闭旁路，锁页峰值仍会从 `32.1 MiB` 升至 `104.1 MiB`。

#### 原因二：默认编码旁路（`bypass_unstarted_encode=True`）导致压缩比从 `1.305×` 降至 `1.147×`，并进一步抬高锁页峰值至 `125.1 MiB`

- 设计初衷：当反向请求某张量时，若它仍在编码队列 `"queued"` 中尚未开始编码，直接用已有的 D2H 锁页缓冲区发起 H2D，比「先编码再立刻解码」省去两次 CPU 开销。
- 在 Colab 2 vCPU 严重算力受限下，编码队列积压很深：5 步共 215 个 BF16 张量中，有 **95 个（44.2%）** 在反向需要时仍处于 `"queued"` 未开始编码状态，被旁路为原样存放（`adacode_tensors` 从 `215` 降到 `120`，`raw_tensors` 从 `85` 升到 `180`）。
- 这带来一升一降两个直接后果：
  1. **压缩比下降（`1.305× → 1.147×`）**：95 个未压缩 BF16 张量占用的主机存储从压缩态回退为原始大小，5 步总存储字节由 `576.8 MiB` 增至 `656.6 MiB`。
  2. **锁页占用进一步增加（`104.1 MiB → 125.1 MiB`）**：被旁路的张量始终以 pinned raw buffer 形态保留直到 H2D 完成才释放，与正在排队的其他编码缓冲区叠加，形成 `125.1 MiB` 锁页峰值（接近 `raw` 模式的 `150.6 MiB` 全部锁页状态），换取了额外的 `8.6 ms` 步时收益（`173.9 ms` vs `182.5 ms`）。
- 当需要优先保主机内存与压缩比时，只需传入 `--no-encode-bypass`（`bypass_unstarted_encode=False`），即可在保留 **`2.32×`** 步时加速（`182.5 ms` vs `423.5 ms`）的同时完整恢复 **`1.305×`** 压缩比。

---

## 5. 后续优化方向

1. **按存储指针（`data_ptr`）去重卸载**：对每步重复保存的 `normed`（6×3 份 = `27 MiB`）与 `logits.float()`（额外 1 份 = `16 MiB`）建立存储级引用计数，可直接减少 **`28.6%`（`43 MiB/step`）的 D2H/H2D 流量与 CPU 编解码量**，并将非 BF16 锁页底座从 `32.1 MiB` 直接腰斩至 `16.1 MiB`。
2. **有界锁页配额（In-flight Pinned Backpressure）**：限制前向未完成编码的在途 pinned buffer 上限，避免 CPU 较弱时锁页峰值回弹到接近 raw 模式。
3. **多核 CPU 工作站与大激活 Workload 复测**：在 `8–16` 核主机上运行本分支 [async_adacode_colab_t4.ipynb](../notebooks/async_adacode_colab_t4.ipynb) 对应基准，并扩大 `batch_size` / `seq_len` 使激活占比显著高于权重与梯度底座，验证高核数下 `async_adacode` 步时逼近 `async_raw` 与高显存节省比例的区间。

### 5.1 9800X3D + RTX 5070 Ti 复测与大激活对照实验设计

#### 一、硬件特性变化与核心验证假设

与 Colab T4（2 vCPU / PCIe Gen3 / Turing 计算受限）不同，**Ryzen 7 9800X3D（8 核 16 线程 Zen 5 / 96 MB L3 / AVX2）+ RTX 5070 Ti（16 GB GDDR7 / PCIe 5.0 x16 / Blackwell 原生 BF16）** 具有更强的 CPU 编解码吞吐与极快的前反向 GPU 计算窗口，因此需重点检验三项假设：

- **H1（大激活下显存收益放大）**：随着 `batch_size`、`seq_len`、`hidden_size`、`layers` 增大，唯一激活远超 `params + grads` 底座后，卸载带来的 GPU 峰值降幅应从当前小模型的 `19%` 扩大到 **`65%–75%+`**，并能在 `resident` OOM 规模下继续训练。
- **H2（BF16 占比提升与多核消化编码积压）**：层数与隐藏维放大后，可压缩 BF16 张量在总打包字节中的占比从 `78.7%` 升至 **`95%+`**；9800X3D 8 核可显著缓解前向队列堆积，用于验证 `peak_pinned_bytes` 是否从接近 `raw` 的高水位回落、以及 `encode_bypassed_tensors` 是否大幅下降。
- **H3（并发拓扑对步时的影响）**：当前 C++ `encode_parallel` / `decode_parallel`（见 [adacode.cpp](../native/src/adacode.cpp)）当 `threads >= 2` 时会经过全局 `WorkerPool::call_mtx_` 互斥锁；而当 `--codec-threads 1` 时直接走无锁单线程路径 `encode()`/`decode()`，多个 Python worker 可完全无锁并行编码不同激活张量。因此有必要在 9800X3D 上对比「多 worker × 单线程无锁（如 `4×1` / `8×1`）」与「少 worker × 多线程（如 `2×4`）」的端到端步时上限。

#### 二、四档激活规模矩阵（`ToyTransformer` 精确字节测算，`vocab_size=4096`）

| 规模档位 | 模型与批量 (`B, S, H, L`) | 参数+梯度底座 | 唯一激活驻留 | 打包传输量 / step (BF16 占比) | 预估 `resident` VRAM | 预估卸载后 VRAM（降幅） | 预估主机峰值 `raw` → `adacode` | 实验目的 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S0（基线对齐）** | `4, 256, 768, 6` | `173 MiB` | `0.11 GiB` | `0.15 GiB` (`78.7%`) | `~0.25 GiB` | `~0.20 GiB` (`~19%`) | `0.15 → 0.11 GiB` | 复现并对齐 T4 与原 5070 Ti 同期数据 |
| **S1（中等激活）** | `8, 1024, 768, 12` | `321 MiB` | `1.54 GiB` | `2.09 GiB` (`88.0%`) | `~1.9–2.1 GiB` | `~0.66 GiB` (`~65%`) | `2.09 → ~1.56 GiB` | 激活首次主导显存，观察吞吐与显存拐点 |
| **S2（主力五模式对照）** | `16, 1024, 1536, 16` | `1.59 GiB` | `7.80 GiB` | `10.30 GiB` (`95.1%`) | `~9.0–9.5 GiB` | `~2.5 GiB` (`~72%`) | `10.30 → ~7.50 GiB` | **核心实验**：16 GB 卡可跑全五模式，省 `6.5–7 GiB` VRAM 与 `~2.8 GiB` 主存 |
| **S3（16 GB OOM 越界）** | `24, 1024, 1536, 24` | `2.37 GiB` | `17.32 GiB` | `22.76 GiB` (`96.7%`) | `~19 GiB` (**OOM**) | `~3.7–4.2 GiB` (可运行) | `22.76 → ~16.5 GiB` | 验证卸载使 `resident` OOM 规模变为可训练（若受 WDDM/32 GB 锁页上限影响，可用 `16, 1024, 2048, 20` 替代） |

#### 三、四组可直接执行的对比实验（全部加 `--no-archive` 避免覆盖旧归档）

> 运行前确保已编译 Native C++ 库：`cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release && cmake --build native/build -j --target act_codec_shared test_adacode`。

1. **实验 A：S0 / S1 / S2 常规 vs 同步卸载 vs 异步卸载五模式对比**

   在 S0、S1、S2 三个尺度上分别运行五模式对比（含默认旁路与 `--no-encode-bypass` 严格压缩），检验激活放大后的显存降幅与步时演化：

   ```bash
   # S2 主力五模式对照（默认旁路开启）
   PYTHONPATH=src python3 scripts/run_cuda_adacode_offload.py \
     --mode all --steps 5 --warmup 2 \
     --batch-size 16 --seq-len 1024 --hidden-size 1536 --layers 16 \
     --prefetch-depth 2 --max-workers 4 --codec-threads 1 \
     --no-archive \
     --output results/5070ti_s2_all.json \
     --html results/5070ti_s2_all.html

   # S2 严格全压缩对照（关闭旁路，测满压缩比与锁页回落）
   PYTHONPATH=src python3 scripts/run_cuda_adacode_offload.py \
     --mode async_adacode --steps 5 --warmup 2 \
     --batch-size 16 --seq-len 1024 --hidden-size 1536 --layers 16 \
     --prefetch-depth 2 --max-workers 4 --codec-threads 1 --no-encode-bypass \
     --skip-operators --no-archive \
     --output results/5070ti_s2_async_ada_strict.json \
     --html results/5070ti_s2_async_ada_strict.html
   ```

   （将 `--batch-size / --seq-len / --hidden-size / --layers` 依次替换为 S0 `4 / 256 / 768 / 6` 与 S1 `8 / 1024 / 768 / 12` 即可构成完整规模梯度。）

2. **实验 B：9800X3D 并发拓扑消融（无锁多 worker vs 共享池多线程，基于 S2）**

   固定 S2 规模与 `--mode async_adacode --no-encode-bypass --prefetch-depth 2 --skip-operators --no-archive`，扫描四组 `(max_workers, codec_threads)` 组合：

   ```bash
   for cfg in "2 0" "2 4" "4 1" "8 1"; do
     set -- $cfg
     PYTHONPATH=src python3 scripts/run_cuda_adacode_offload.py \
       --mode async_adacode --steps 5 --warmup 2 \
       --batch-size 16 --seq-len 1024 --hidden-size 1536 --layers 16 \
       --prefetch-depth 2 --max-workers "$1" --codec-threads "$2" --no-encode-bypass \
       --skip-operators --no-archive \
       --output "results/5070ti_s2_w${1}_t${2}.json" \
       --html "results/5070ti_s2_w${1}_t${2}.html"
   done
   ```

   - `(2, 0)`（默认：每 worker 8 线程，经过全局 `WorkerPool::call_mtx_`）与 `(2, 4)` 对比 `(4, 1)` / `(8, 1)`（无锁单线程编码，多 tensor 并行），可直接定位全局 `WorkerPool` 锁是否为多核吞吐瓶颈。

3. **实验 C：预取窗口与旁路策略 Pareto 消融（基于 S2）**

   选定实验 B 中步时最优的 `(max_workers, codec_threads)`，扫描 `--prefetch-depth` ∈ `{0, 1, 2, 4}` × `{默认旁路, --no-encode-bypass}`：

   ```bash
   for d in 0 1 2 4; do
     PYTHONPATH=src python3 scripts/run_cuda_adacode_offload.py \
       --mode async_adacode --steps 5 --warmup 2 \
       --batch-size 16 --seq-len 1024 --hidden-size 1536 --layers 16 \
       --prefetch-depth "$d" --max-workers 4 --codec-threads 1 --no-encode-bypass \
       --skip-operators --no-archive \
       --output "results/5070ti_s2_d${d}_strict.json" \
       --html "results/5070ti_s2_d${d}_strict.html"
   done
   ```

   用于量化 `prefetch_depth` 对 `prefetch_hit_rate`、`deadline_wait_s`、以及提前 H2D 导致的 `peak_gpu_allocated_gib` 抬升幅度的折中关系。

4. **实验 D：16 GB 显存 OOM 越界可训练性验证（S3：`24, 1024, 1536, 24`）**

   ```bash
   # 1. 先单独跑 resident 确认 16 GB VRAM OOM 边界
   PYTHONPATH=src python3 scripts/run_cuda_adacode_offload.py \
     --mode resident --steps 3 --warmup 1 \
     --batch-size 24 --seq-len 1024 --hidden-size 1536 --layers 24 \
     --skip-operators --no-archive \
     --output results/5070ti_s3_resident.json --html results/5070ti_s3_resident.html

   # 2. 分别验证 sync/async raw 与 adacode 在相同规模下可稳定训练并对比步时与主机峰值
   for m in raw async_raw adacode async_adacode; do
     PYTHONPATH=src python3 scripts/run_cuda_adacode_offload.py \
       --mode "$m" --steps 3 --warmup 1 \
       --batch-size 24 --seq-len 1024 --hidden-size 1536 --layers 24 \
       --prefetch-depth 2 --max-workers 4 --codec-threads 1 --no-encode-bypass \
       --skip-operators --no-archive \
       --output "results/5070ti_s3_${m}.json" --html "results/5070ti_s3_${m}.html"
   done
   ```

#### 四、核心验收与判读指标

- **显存与主存空间收益**：`peak_gpu_allocated_gib`（对比 `resident` 降幅百分比、异步预取相对 `raw` 的额外显存增量）、`peak_host_bytes`、`peak_pinned_bytes`、`peak_compressed_bytes`、`compression_ratio`（S2 下 BF16 占比 `95.1%` 应明显提升整体 CR）。
- **吞吐与重叠效率**：`step_time_mean_s` / `p50` / `p95`，重点对比 `async_raw` vs `resident`、`async_adacode` vs `adacode` 加速比、以及 `async_adacode` 相对 `raw` / `async_raw` 的差距是否随 8 核与无锁配置收敛。
- **流水线健康度与正确性**：`prefetch_hit_rate`、`deadline_wait_s`、`encode_queue_wait_s`、`decode_queue_wait_s`、`encode_bypassed_tensors`，以及所有模式下 `loss_end` 绝对差为 `0`、`packed_tensors == unpacked_tensors`。
