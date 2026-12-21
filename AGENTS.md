# 仓库硬性限制：压缩率唯一口径

- **唯一公式**：`压缩率 = (1 - 压后大小 / 压前大小) × 100%`（LaTeX：$\left(1 - \frac{\text{压后大小}}{\text{压前大小}}\right)\times 100\%$）。
- **严禁**：在文档、报告、图表或终端摘要中使用 `压前/压后` 倍率（`1.35×`、`CR`、`压缩比`），或未标注地将 `压后/压前` 剩余占比称作压缩率；引用论文原值须同步换算。
- **有效口径与边界**：无压缩 `0.00%`，膨胀记负值；压后须含 `allocated_bytes + metadata_bytes + raw_fallback_bytes`；勿误改加速比、去重/DRAM 放大/Roofline 倍率与卡数。
- **兼容与门禁**：内部 JSON/Python 可保留旧 `*_ratio` 字段，对外主口径统一用 `effective_compression_rate_pct`（由 `tests/test_doc_compression_metric_rule.py` 门禁检查）。
