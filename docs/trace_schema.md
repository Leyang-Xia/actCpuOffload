# WP1：Activation 统计与生命周期 Trace 规范

## 1. 为什么不能只抓 Module Forward Hook？

训练框架（PyTorch Autograd、Megatron Core、TorchTitan）在启用重计算（Activation Checkpointing）或选择性 Offload 时，**并不会保存或卸载每一个算子的输出**。
- 第一阶段探测应使用 `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)`（见 `src/act_cpu_offload/traces/pytorch_hook.py`）；
- 第二阶段应直接接入实际 Offload 管理器，仅统计真正进入 D2H 卸载队列的 Tensor。

## 2. JSONL Trace 记录字段 (`ActivationRecord`)

Trace 文件以 JSON Lines 存储，第一行为全局 Metadata，后续每行对应一个被卸载 Tensor 实例：

| 类别 | 字段 | 说明 |
|---|---|---|
| 身份与拓扑 | `tensor_id`, `step`, `layer_idx`, `op_type`, `microbatch_id`, `rank`, `numa_node` | 定位算子来源、Pipeline Micro-batch 与 NUMA 归属 |
| 形状与容量 | `shape`, `dtype`, `raw_bytes`, `compressed_bytes`, `allocated_bytes` | 区分原始大小、压缩载荷与内存池实际占用 |
| 分布与可压缩性 | `exp_entropy`, `range7_coverage`, `zero_ratio`, `codebook_version` | 衡量理论压缩上限 $16/(8+H(E))$ 与码本版本 |
| 生命周期时间戳 | `t_produce_ms`, `t_offload_ms`, `t_prefetch_ms`, `t_need_ms`, `t_free_ms` | 评估实际驻留时间 `t_need_ms - t_offload_ms` 与释放顺序（LIFO vs 1F1B） |
