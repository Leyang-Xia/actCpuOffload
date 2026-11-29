# WP0：系统架构对比、DRAM 带宽模型与服务器收益分析

## 1. 四条压缩技术路径对比

| 维度 | 方案 A：GPU 软件压缩 | 方案 B：DMA 硬件压缩 | 方案 C：CPU 软件压缩（本研究） | 方案 D：内存控制器 (MC) 压缩 |
|---|---|---|---|---|
| CPU DRAM 容量收益 | 有 | 有 | 有 | 有 |
| GPU–CPU PCIe 流量缩减 | 有 | 有 | **无** | 通常无 |
| 占用 GPU SM 算力 | **是** | 否 | 否 | 否 |
| CPU 编解码与访存开销 | 无 | 无 | **有** | 无 |
| 无需改动硬件 | 是 | 否 | **是** | 否 |
| 软件语义/生命周期感知 | 高 | 低 | **高** | 极低（透明块粒度） |

### CPU 侧压缩成立的四个前提
1. CPU DRAM 容量确实是训练系统瓶颈或主要 BOM 成本来源；
2. GPU SM 算力紧张，不宜承担额外压缩/解压 Kernel；
3. CPU 拥有足够剩余核心与 DRAM 带宽；
4. 编解码延迟可以被前向/反向计算与 PCIe 流水隐藏。

---

## 2. CPU DRAM 访问流量放大模型

设单个被卸载 Activation 原始大小为 $D$，Codec 压缩比为 $r = D/C$（忽略 Cache 命中与 Write-Allocate 细微修正）：

| 阶段 | 原始 Offload | CPU 压缩 Offload | GPU 压缩 Offload |
|---|---|---|---|
| D2H 写入 DRAM | $D$ | $D$ | $D/r$ |
| CPU 编码读 + 写 | $0$ | $D + D/r$ | $0$ |
| CPU 解码读 + 写 | $0$ | $D/r + D$ | $0$ |
| H2D 读取 DRAM | $D$ | $D$ | $D/r$ |
| **DRAM 总流量** | **$2D$** | **$(4 + 2/r)D$** | **$(2/r)D$** |

- 当 $r = 1.4\times$ 时，CPU 压缩的 DRAM 流量为 $5.43D$，相比原始 Offload ($2D$) **放大至 $2.71\times$**；而 GPU 压缩仅为 $1.43D$。
- 这决定了：**不可无差别压缩所有 Activation**，必须同时关注 DRAM 通道带宽预算（注意：减少服务器内存条数量以节省容量时，不能同步牺牲过多 DRAM 通道导致带宽不足）。

---

## 3. 多卡吞吐可行性约束

设单 Socket 服务 $N$ 张加速卡，每卡平均卸载速率为 $\lambda$ (GB/s)：
- 稳态 CPU 编码总吞吐需求：$B_{\text{enc}} \ge N \cdot \lambda$
- 稳态 CPU 解码总吞吐需求：$B_{\text{dec}} \ge N \cdot \lambda$
- 稳态 DRAM 带宽需求：$BW_{\text{dram}} \ge (4 + 2/r) \cdot N \cdot \lambda$
- 核心数约束：$\frac{N\lambda}{b_{\text{enc}}} + \frac{N\lambda}{b_{\text{dec}}} \le C_{\text{avail}}$

可通过 `python3 scripts/run_wp0_feasibility.py` 对上述公式进行参数扫描验证。
