# FP8 AdaCode 内网数据验证交接

> **使用说明**：本文件用于把 FP8 AdaCode 压缩率测量交给内网，在内网自己的激活数据集上验证。
> 1. **执行任务**：按第 1 部分的目标与执行步骤运行；
> 2. **回传结果**：按第 3 部分的回传模板填写，连同结果 JSON 一起回传。
>
> 本文只涉及 FP8 AdaCode 的离线压缩率测量，不涉及训练接入、步时或显存/内存测量。

---

## 第 1 部分：任务指令与操作红线

### 一、目标

在内网自己的激活数据上，测量 **FP8 AdaCode 简单改造** 的压缩率，并与同一份数据上的对照比较。回答的问题是：把 FP8 激活按“符号和尾数原样保存、只对指数做 AdaCode 窗口编码”的方式存储，压缩率是多少；与把整个 FP8 字节当作符号的字节窗口相比如何；与转 FP8 之前的 BF16 AdaCode 相比如何。

本地目前只有 **合成 BF16 转 FP8** 的结果，不是真实激活。内网结果以你们自己的数据集为准。

### 二、方法说明：FP8 简单改造

- FP8 每个元素 1 字节。E4M3（`float8_e4m3fn`）= 1 位符号 + 4 位指数 + 3 位尾数；E5M2（`float8_e5m2`）= 1 位符号 + 5 位指数 + 2 位尾数。
- **符号和尾数原样保存**：E4M3 的 4 位符号+尾数、E5M2 的 3 位符号+尾数，作为 payload 按原位宽打包，不参与窗口编码。
- **连续窗口只压 FP8 指数**：AdaCode 的短码窗口、code 0 异常哨兵、8 元素 lane、block 异常前缀和以及 raw fallback 都保留，只是被编码的符号换成 FP8 指数（E4M3 为 4 位，E5M2 为 5 位）。窗口外的异常指数按该指数位宽保存。
- 编码器输出带 20 字节头（magic `ADF8`）。

**保留的对照组（只保留以下四项）：**

| 对照组 | 配置说明 |
|---|---|
| FP8 指数窗口最优 | `mode=exponent, selector=both`：在 contiguous 和 zero_aware 候选中选编码字节更短者 |
| FP8 指数窗口 contiguous | `mode=exponent, selector=contiguous`：只用 contiguous 候选 |
| FP8 字节窗口 | `mode=byte, selector=both`：把整个 FP8 字节当作被编码的符号 |
| BF16 contiguous / zero_aware | 同一份数据在**转 FP8 之前**的 BF16 AdaCode，`selector=contiguous_opt` 与 `selector=zero_aware`；只有输入是 BF16 时才有这两列，原始 FP8 输入时显示 `N/A` |

### 三、压缩率口径

- 唯一公式：`压缩率 = (1 - 压后大小 / 压前大小) × 100%`。
- 无压缩为 `0.00%`，压后比压前大为膨胀，记负值。
- FP8：压前按每元素 1 字节；压后为编码器输出的完整字节数，**包含 20 字节头**，raw fallback 时为 20 字节头 + 原始字节。
- BF16：压前按每元素 2 字节；压后为 BF16 AdaCode 输出的完整字节数。
- 不要使用压前/压后倍率，也不要把压后/压前的剩余占比称作压缩率。

### 四、输入约定

入口脚本：`experiments/fp8_adacode/run_fp8_intranet.py`。`--input` 可以给一个或多个文件或目录；目录默认只读当前层，加 `--recursive` 递归子目录。目录中会跳过隐藏文件，以及 `.json .md .txt .log .py .pyc .csv .yaml .yml .png .svg .html` 后缀；如果数据文件正好是这些后缀，用 `--suffix` 指定，例如 `--suffix .txt`。

`--input-format` 必填，取值如下：

| `--input-format` | 文件内容约定 | 处理方式 |
|---|---|---|
| `bf16` | 无文件头的原始 BF16 字节，小端，每元素 2 字节，按 C 顺序展平 | 先跑 BF16 contiguous / zero_aware，再分别转 E4M3 和 E5M2 |
| `fp8-e4m3` | 无文件头的原始 E4M3（`float8_e4m3fn`）字节，每元素 1 字节 | 直接按 E4M3 编码；BF16 两列为 `N/A` |
| `fp8-e5m2` | 无文件头的原始 E5M2（`float8_e5m2`）字节，每元素 1 字节 | 直接按 E5M2 编码；BF16 两列为 `N/A` |
| `npy` | `numpy.save` 保存的单个数组 | dtype 为 BF16 位模式的 `uint16` 时需加 `--np-dtype bf16`；FP8 以字节形式保存时用 `--np-dtype fp8-e4m3` 或 `--np-dtype fp8-e5m2` |
| `pt` | `torch.save` 保存的 tensor，或 tensor 的 dict / list | BF16 tensor 按 BF16 处理；`float8_e4m3fn` / `float8_e5m2` tensor 按其格式处理；dict / list 中其他 dtype 的 tensor 会跳过并打印说明，可用 `--pt-key` 只取一个 key 或下标 |

补充约定：

- 不论 `--input-format` 是什么，后缀为 `.pt` / `.pth` 的文件按 `pt` 读取，后缀为 `.npy` 的文件按 `npy` 读取。**只有这三种后缀**会根据后缀改变读取方式；其他后缀（如 `.bf16`、`.e4m3`、`.e5m2`、`.bin`）一律按 `--input-format` 指定的原始格式读取。
- **同一目录中的原始文件必须全部是同一种格式。** 用 `--input-format bf16`、`fp8-e4m3` 或 `fp8-e5m2` 读取目录时，目录里不能混入其他格式的原始文件，例如读取 E4M3 目录时不能混入 BF16 原始文件或 E5M2 文件。不同格式请分目录存放，或者逐个文件指定路径运行。
- **已知问题：混放目录会被静默按错误格式读取。** 本地复现：把 `sample.bf16`、`sample.e4m3`、`sample.e5m2` 放在同一目录，运行 `--input <目录> --input-format fp8-e4m3`，三个文件都会被当作 E4M3 读取。其中 `sample.bf16` 被当作 E4M3 后元素数变成实际 BF16 元素数的 2 倍；`sample.e5m2` 被按 E4M3 拆分指数。此时 roundtrip 仍可能是 `PASS`，`errors=0`，退出码为 0，脚本不会给出任何警告。因此不能靠 roundtrip 或退出码发现格式混放，必须在运行前人工确认目录内容。
- `--suffix` 只按文件后缀过滤要读取的文件，不能区分后缀相同但格式不同的文件。例如两个都叫 `.bin` 的文件，一个是 BF16、一个是 E4M3，`--suffix .bin` 仍会把两者都读进来，并都按 `--input-format` 解释。
- BF16 转 FP8 使用 PyTorch 的 `bf16 -> float32 -> float8` 转换，与本地合成实验相同。原始 FP8 输入不需要 torch。
- BF16 原始文件字节数必须是 2 的倍数；空文件、不支持的 dtype 会记为错误，其他文件继续处理，最后以非 0 退出码结束。
- 依赖：Python 3.11+（与 `pyproject.toml` 的 `requires-python = ">=3.11"` 一致）、numpy；BF16 输入、`pt` 输入和 `--synthetic` 需要 PyTorch。编码器是纯 Python + numpy 实现。
- 每个 tensor 都会做 encode/decode roundtrip 校验，结果在 `roundtrip` 列。

### 五、执行步骤

所有命令都在仓库根目录执行。

**Step 0：确认代码版本与依赖**

```bash
git rev-parse --short HEAD
git status --porcelain
python3 -c "import numpy, torch; print(numpy.__version__, torch.__version__)"
```

如果只测量原始 FP8 字节（`--input-format fp8-e4m3` 或 `fp8-e5m2`，且目录中没有 `.pt` / `.pth`），不需要 torch，可以只检查 `python3 -c "import numpy; print(numpy.__version__)"`。BF16 输入、`pt` 输入和 `--synthetic` 需要 torch。

**Step 1：合成数据自检（可选，用于确认环境与本地结果一致）**

```bash
python3 experiments/fp8_adacode/run_fp8_intranet.py --synthetic --output-json <输出目录>/fp8_synth_check.json
```

预期：14 行，`roundtrip=PASS`，数值与下文第 2 部分的本地合成表一致。`run_fp8_ratio.py` 现在等价于这条 `--synthetic` 命令。

**Step 2：在内网数据上测量**

按实际文件格式选择一条：

```bash
# 原始 BF16 字节，目录
python3 experiments/fp8_adacode/run_fp8_intranet.py --input <激活目录> --input-format bf16 --recursive --output-json <输出目录>/fp8_intranet_bf16.json

# 原始 E4M3 字节，目录或单个文件
python3 experiments/fp8_adacode/run_fp8_intranet.py --input <激活目录或文件> --input-format fp8-e4m3 --output-json <输出目录>/fp8_intranet_e4m3.json

# 原始 E5M2 字节，目录或单个文件
python3 experiments/fp8_adacode/run_fp8_intranet.py --input <激活目录或文件> --input-format fp8-e5m2 --output-json <输出目录>/fp8_intranet_e5m2.json

# torch.save 的 .pt / .pth
python3 experiments/fp8_adacode/run_fp8_intranet.py --input <文件或目录> --input-format pt --output-json <输出目录>/fp8_intranet_pt.json

# numpy .npy，内容是 BF16 位模式的 uint16
python3 experiments/fp8_adacode/run_fp8_intranet.py --input <文件或目录> --input-format npy --np-dtype bf16 --output-json <输出目录>/fp8_intranet_npy.json
```

BF16 输入默认同时转 E4M3 和 E5M2；只看一种格式时加 `--formats e4m3` 或 `--formats e5m2`。

**Step 3：检查输出**

- 终端表格每行是一个实验组（一个 tensor × 一种 FP8 格式），列为：实验组、FP8 格式、元素数、FP8 指数窗口最优、最优选中配置、FP8 指数窗口 contiguous、FP8 字节窗口、字节窗口配置、BF16 contiguous、BF16 zero_aware、roundtrip。
- 所有压缩率都带 `%`。
- 最后一行为 `rows=<行数> roundtrip=PASS errors=0 ...`。如果 `roundtrip=FAIL` 或 `errors` 不为 0，保留完整输出并回传，不要修改编码器绕过。

### 六、操作红线

1. 不要修改 `experiments/fp8_adacode/fp8_adacode.py` 的编码/解码逻辑；roundtrip 失败时保留原始文件信息和输出并回传。
2. 压缩率一律按 `压缩率 = (1 - 压后大小 / 压前大小) × 100%` 报告，不要换算成倍率。
3. 不要把本地合成结果当作真实激活的结论；内网结论只基于内网数据集。
4. 回传时写明每个文件的数据来源、dtype、shape、元素数；缺少这些信息的结果不能与本地结果对照。
5. 不要为了得到更好的压缩率而丢弃文件、截断 tensor 或只挑部分 tensor；如需抽样，写明抽样规则。
6. 原始 FP8 输入必须确认是 E4M3 还是 E5M2；格式填错不会报错，但指数拆分位置不同，结果无效。按目录读取原始文件时，必须先确认目录中（使用 `--recursive` 时包括子目录）所有原始文件都是 `--input-format` 指定的同一种格式，不能混入 BF16 原始文件或另一种 FP8 格式；混放时脚本会静默按错误格式读取，roundtrip 仍可能 PASS、退出码仍可能为 0。`--suffix` 不能用来区分同后缀的不同格式。发现混放时，把结果作废，分目录后重新运行。

---

## 第 2 部分：本地合成结果（仅供环境自检对照）

数据：`src/act_cpu_offload/traces/synthetic.py` 生成的合成 BF16，每个算子 262144 个元素，seed 7，再转成 E4M3 / E5M2。**这是合成数据，不是真实激活。** 下表只给压缩率，不代表编码耗时或实际节省字节。

| 实验组 | 配置说明 | FP8 指数窗口最优 | FP8 指数窗口 contiguous | FP8 字节窗口 | BF16 contiguous | BF16 zero_aware |
|---|---|---|---|---|---|---|
| rmsnorm E4M3 | 合成 BF16 转 E4M3；最优选中 contiguous/nbits=2 | 18.00% | 18.00% | -0.01%（raw fallback） | 31.35% | 31.35% |
| rmsnorm E5M2 | 合成 BF16 转 E5M2；最优选中 contiguous/nbits=2 | 28.10% | 28.10% | -0.01%（raw fallback） | 31.35% | 31.35% |
| qkv_proj E4M3 | 合成 BF16 转 E4M3；最优选中 contiguous/nbits=2 | 13.81% | 13.81% | -0.01%（raw fallback） | 30.30% | 30.30% |
| qkv_proj E5M2 | 合成 BF16 转 E5M2；最优选中 contiguous/nbits=3 | 23.67% | 23.67% | -0.01%（raw fallback） | 30.30% | 30.30% |
| mlp_up E4M3 | 合成 BF16 转 E4M3；最优选中 contiguous/nbits=3 | 10.96% | 10.96% | -0.01%（raw fallback） | 30.04% | 30.04% |
| mlp_up E5M2 | 合成 BF16 转 E5M2；最优选中 contiguous/nbits=3 | 23.00% | 23.00% | -0.01%（raw fallback） | 30.04% | 30.04% |
| swiglu E4M3 | 合成 BF16 转 E4M3；最优选中 zero_aware/nbits=3 | 10.20% | 9.34% | -0.01%（raw fallback） | 28.29% | 28.29% |
| swiglu E5M2 | 合成 BF16 转 E5M2；最优选中 contiguous/nbits=3 | 21.15% | 21.15% | -0.01%（raw fallback） | 28.29% | 28.29% |
| residual_add E4M3 | 合成 BF16 转 E4M3；最优选中 contiguous/nbits=3 | 4.07% | 4.07% | -0.01%（raw fallback） | 24.80% | 24.80% |
| residual_add E5M2 | 合成 BF16 转 E5M2；最优选中 contiguous/nbits=3 | 14.45% | 14.45% | -0.01%（raw fallback） | 24.80% | 24.80% |
| relu_sparse E4M3 | 合成 BF16 转 E4M3；最优选中 zero_aware/nbits=2 | 15.04% | 13.08% | 32.53%（contiguous/nbits=1） | 19.53% | 30.04% |
| relu_sparse E5M2 | 合成 BF16 转 E5M2；最优选中 zero_aware/nbits=2 | 25.11% | 19.58% | 32.53%（contiguous/nbits=1） | 19.53% | 30.04% |
| moe_expert E4M3 | 合成 BF16 转 E4M3；最优选中 contiguous/nbits=2 | 10.63% | 10.63% | -0.01%（raw fallback） | 27.34% | 27.34% |
| moe_expert E5M2 | 合成 BF16 转 E5M2；最优选中 contiguous/nbits=3 | 19.16% | 19.16% | -0.01%（raw fallback） | 27.34% | 27.34% |

读表说明：

- 除 relu_sparse 外，字节窗口都因为候选编码不比原样存储更短而走 raw fallback，压后为 20 字节头 + 原始字节，所以是 -0.01%。
- relu_sparse 中字节窗口高于指数窗口，因为精确零字节可以用 nbits=1、base=0 的字节窗口编码，而指数模式仍要为这些零保存符号+尾数 payload。
- 只有 swiglu E4M3 和 relu_sparse 的指数窗口最优选中了 zero_aware，其余组最优与 contiguous 相同。

分布观察（同样来自合成数据）：

- 普通算子（rmsnorm、qkv_proj、mlp_up、swiglu、residual_add）上看到的“双峰”，是 FP8 **字节**因为符号位是最高位而分成正数、负数两簇，**不是指数双峰**。这些算子的指数分布是单峰的。
- relu_sparse 的**指数本身**因零值呈双峰：指数 0 一峰，非零值的指数一峰。
- moe_expert 的指数分布除主峰外还有一个较小的第二峰。
- 以上分布是合成 BF16 转 FP8 的结果。内网需要在自己的数据集上重新统计，确认这些现象是否成立。

---

## 第 3 部分：回传模板

请逐项填写；未执行或无法获取的项填 `N/A`，不要删减栏目。

````markdown
# FP8 AdaCode 内网数据验证回传

## 1. 状态
- 当前状态：SUCCESS | BLOCKED | FAILED | PARTIAL
- 执行时间与节点：<YYYY-MM-DD HH:MM> / <hostname>

## 2. 代码与环境
- git HEAD：<git rev-parse --short HEAD>
- git status --porcelain 输出：<原文>
- Python / numpy / torch 版本：<...>

## 3. 实际执行命令
```bash
<原样粘贴实际执行的命令>
```

## 4. 数据说明（每个输入文件一行）
| 文件 | 数据来源（模型、层、算子、step 等） | 输入格式 / dtype | shape | 元素数 |
|---|---|---|---|---|
| <...> | <...> | <bf16 / fp8-e4m3 / fp8-e5m2 / pt / npy> | <...> | <...> |

是否抽样：<否 / 是，写明规则>

## 5. 结果
- 终端完整输出：<粘贴或作为附件>
- 结果 JSON：<附件路径>
- roundtrip：PASS | FAIL
- errors：<数量及原文>

| 实验组 | 配置说明 | 元素数 | FP8 指数窗口最优 | FP8 指数窗口 contiguous | FP8 字节窗口 | BF16 contiguous | BF16 zero_aware |
|---|---|---|---|---|---|---|---|
| <...> | <...> | <...> | <..%> | <..%> | <..%> | <..% 或 N/A> | <..% 或 N/A> |

## 6. 分布观察（可选）
- FP8 字节是否因符号位分成正负两簇：<...>
- 指数分布是否有零值峰或第二峰：<...>

## 7. 异常与问题
- <没有则填 无>
````
