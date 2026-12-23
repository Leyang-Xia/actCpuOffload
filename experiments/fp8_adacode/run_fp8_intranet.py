"""FP8 AdaCode compression-rate runner for intranet activation files.

External output uses the repository compression-rate definition only:

    压缩率 = (1 - 压后大小 / 压前大小) x 100%

No compression is 0.00%; expansion is negative. FP8 original size is 1 byte per
element and the compressed size includes the 20-byte FP8 AdaCode header. BF16
controls use 2 bytes per element before conversion to FP8.

Controls reported (and only these):
  - FP8 exponent window best: mode=exponent, selector=both
  - FP8 exponent window contiguous: mode=exponent, selector=contiguous
  - FP8 byte window: mode=byte, selector=both (whole FP8 byte as symbol)
  - BF16 contiguous / zero_aware on the same data before conversion to FP8
    (only when the input is BF16)

Inputs:
  --synthetic                 regenerate the local synthetic BF16 set (seed 7)
  --input PATH [PATH ...]     activation file(s) or directory(ies)
  --input-format              bf16 | fp8-e4m3 | fp8-e5m2 | npy | pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fp8_adacode import HEADER_SIZE, decode_fp8, encode_fp8  # noqa: E402

OPS = ["rmsnorm", "qkv_proj", "mlp_up", "swiglu", "residual_add", "relu_sparse", "moe_expert"]
RAW_FORMATS = ("bf16", "fp8-e4m3", "fp8-e5m2")
INPUT_FORMATS = RAW_FORMATS + ("npy", "pt")
SKIP_NAMES = {".DS_Store"}
PT_SUFFIXES = {".pt", ".pth"}
SKIP_SUFFIXES = {".json", ".md", ".txt", ".log", ".py", ".pyc", ".csv", ".yaml", ".yml", ".png", ".svg", ".html"}

FORMULA = "压缩率 = (1 - 压后大小 / 压前大小) × 100%"


def pct(original: int, compressed: int) -> float:
    if original <= 0:
        raise ValueError("original size must be positive")
    return (1.0 - compressed / original) * 100.0


def fmt_pct(v: float | None) -> str:
    return "N/A" if v is None else f"{v:.2f}%"


# ---------------------------------------------------------------- inputs

def collect_paths(inputs: list[str], recursive: bool, suffixes: list[str] | None) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    notes: list[str] = []
    for item in inputs:
        p = Path(item).expanduser()
        if not p.exists():
            raise SystemExit(f"输入路径不存在: {p}")
        if p.is_file():
            files.append(p)
            continue
        if p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            found = []
            for f in sorted(it):
                if not f.is_file():
                    continue
                if f.name in SKIP_NAMES or f.name.startswith("."):
                    notes.append(f"跳过隐藏文件 {f}")
                    continue
                if suffixes is not None:
                    if f.suffix.lower() not in suffixes:
                        notes.append(f"跳过后缀不匹配文件 {f}")
                        continue
                elif f.suffix.lower() in SKIP_SUFFIXES:
                    notes.append(f"跳过非数据后缀文件 {f}（如需读取请用 --suffix 指定）")
                    continue
                found.append(f)
            if not found:
                notes.append(f"目录中没有可读取的数据文件: {p}")
            files.extend(found)
            continue
        raise SystemExit(f"输入路径既不是文件也不是目录: {p}")
    # de-duplicate, keep order
    seen = set()
    uniq = []
    for f in files:
        rp = f.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(f)
    return uniq, notes


def _torch():
    try:
        import torch  # noqa: WPS433
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("该输入格式需要 PyTorch（torch）；原始 FP8 字节输入不需要 torch") from exc
    return torch


def _np():
    import numpy as np
    return np


def bf16_bits_to_fp8_bytes(u16: array, fmt: str) -> bytes:
    """BF16 bit patterns -> FP8 bytes, same cast as the local synthetic experiment."""
    torch = _torch()
    t = torch.frombuffer(bytearray(u16.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16)
    dtype = torch.float8_e4m3fn if fmt == "e4m3" else torch.float8_e5m2
    return t.float().to(dtype).view(torch.uint8).contiguous().numpy().tobytes()


def tensor_to_bf16_bits(t, where: str) -> array:
    torch = _torch()
    if t.dtype != torch.bfloat16:
        raise ValueError(f"{where}: 期望 BF16 tensor，实际 dtype={t.dtype}（其他 dtype 暂不支持，请先导出为 BF16 或 FP8 原始字节）")
    t = t.detach().to("cpu").contiguous().reshape(-1)
    u16 = array("H")
    u16.frombytes(t.view(torch.uint16).numpy().tobytes())
    if sys.byteorder != "little":
        u16.byteswap()
    return u16


def tensor_to_fp8_bytes(t, where: str) -> tuple[bytes, str]:
    torch = _torch()
    if t.dtype == torch.float8_e4m3fn:
        fmt = "e4m3"
    elif t.dtype == torch.float8_e5m2:
        fmt = "e5m2"
    else:
        raise ValueError(f"{where}: 期望 float8_e4m3fn 或 float8_e5m2 tensor，实际 dtype={t.dtype}")
    t = t.detach().to("cpu").contiguous().reshape(-1)
    return t.view(torch.uint8).numpy().tobytes(), fmt


def load_npy(path: Path, np_dtype: str | None):
    np = _np()
    arr = np.load(path, allow_pickle=False)
    if isinstance(arr, np.lib.npyio.NpzFile):
        raise ValueError(f"{path}: .npz 暂不支持，请拆成单个 .npy")
    kind = arr.dtype.kind
    if kind == "V" and arr.dtype.itemsize == 1:
        # ml_dtypes float8 is stored as void1 in some versions; fall through to raw bytes with np_dtype
        if np_dtype is None:
            raise ValueError(f"{path}: dtype={arr.dtype} 无法自动识别，请用 --np-dtype 指定 bf16 / fp8-e4m3 / fp8-e5m2")
    return arr


def load_input(path: Path, input_format: str, np_dtype: str | None, pt_key: str | None) -> list[dict]:
    """Return (tensors, skipped). tensors: {name, kind: 'bf16'|'fp8', fmt, bf16_bits|fp8_bytes}."""
    out: list[dict] = []
    skipped: list[str] = []
    if input_format in RAW_FORMATS:
        data = path.read_bytes()
        if input_format == "bf16":
            if len(data) % 2:
                raise ValueError(f"{path}: BF16 原始文件字节数 {len(data)} 不是 2 的倍数")
            u16 = array("H")
            u16.frombytes(data)
            if sys.byteorder != "little":
                u16.byteswap()
            out.append({"name": path.name, "kind": "bf16", "bf16_bits": u16})
        else:
            out.append({"name": path.name, "kind": "fp8", "fmt": input_format.split("-")[1], "fp8_bytes": data})
        return out, skipped

    if input_format == "npy":
        np = _np()
        arr = load_npy(path, np_dtype)
        dt = str(arr.dtype)
        if np_dtype is not None:
            raw = np.ascontiguousarray(arr).tobytes()
            if np_dtype == "bf16":
                if len(raw) % 2:
                    raise ValueError(f"{path}: 字节数不是 2 的倍数")
                u16 = array("H")
                u16.frombytes(raw)
                out.append({"name": path.name, "kind": "bf16", "bf16_bits": u16})
            else:
                out.append({"name": path.name, "kind": "fp8", "fmt": np_dtype.split("-")[1], "fp8_bytes": raw})
            return out, skipped
        if dt == "bfloat16":  # numpy 2.x ?
            raw = np.ascontiguousarray(arr).tobytes()
            u16 = array("H")
            u16.frombytes(raw)
            out.append({"name": path.name, "kind": "bf16", "bf16_bits": u16})
            return out, skipped
        if dt == "uint16":
            raise ValueError(f"{path}: dtype=uint16 有歧义（可能是 BF16 位模式），请用 --np-dtype bf16 明确指定")
        raise ValueError(f"{path}: npy dtype={dt} 不能自动识别，请用 --np-dtype bf16 / fp8-e4m3 / fp8-e5m2 指定")

    if input_format == "pt":
        torch = _torch()
        obj = torch.load(path, map_location="cpu", weights_only=True)
        cands: list[tuple[str, object]] = []
        if torch.is_tensor(obj):
            cands.append((path.name, obj))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if pt_key is not None and str(k) != pt_key:
                    continue
                if torch.is_tensor(v):
                    cands.append((f"{path.name}:{k}", v))
                else:
                    skipped.append(f"{path.name}:{k} 不是 tensor（{type(v).__name__}），跳过")
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                if pt_key is not None and str(i) != pt_key:
                    continue
                if torch.is_tensor(v):
                    cands.append((f"{path.name}:{i}", v))
                else:
                    skipped.append(f"{path.name}:{i} 不是 tensor（{type(v).__name__}），跳过")
        else:
            raise ValueError(f"{path}: 不支持的 pt 内容类型 {type(obj).__name__}；只支持 tensor、dict 或 list/tuple")
        if not cands:
            raise ValueError(f"{path}: 没有找到 tensor" + (f"（--pt-key {pt_key}）" if pt_key else ""))
        supported = (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)
        for name, t in cands:
            if t.dtype not in supported:
                # A container holding several tensors: skip the unsupported one and keep the rest.
                # A file holding a single tensor of unsupported dtype is an error.
                if len(cands) == 1:
                    raise ValueError(f"{name}: dtype={t.dtype} 不支持；只支持 bfloat16 / float8_e4m3fn / float8_e5m2")
                skipped.append(f"{name}: dtype={t.dtype} 不支持，跳过（只处理 bfloat16 / float8_e4m3fn / float8_e5m2）")
                continue
            if t.dtype == torch.bfloat16:
                out.append({"name": name, "kind": "bf16", "bf16_bits": tensor_to_bf16_bits(t, name)})
            else:
                b, fmt = tensor_to_fp8_bytes(t, name)
                out.append({"name": name, "kind": "fp8", "fmt": fmt, "fp8_bytes": b})
        if not out:
            raise ValueError(f"{path}: 没有 bfloat16 / float8_e4m3fn / float8_e5m2 tensor；" + "；".join(skipped))
        return out, skipped

    raise ValueError(input_format)


# ---------------------------------------------------------------- evaluation

def _meta_desc(meta: dict) -> str:
    if meta.get("fallback"):
        rej = meta.get("rejected_mode") or {}
        return f"raw fallback（候选 {rej.get('selector', '?')}/nbits={rej.get('nbits', '?')} 不划算）"
    sel = meta.get("selector", "?")
    return f"{sel}/nbits={meta.get('nbits')}"


def eval_fp8(data: bytes, fmt: str) -> dict:
    n = len(data)
    best = encode_fp8(data, fmt, mode="exponent", selector="both")
    contig = encode_fp8(data, fmt, mode="exponent", selector="contiguous")
    byte = encode_fp8(data, fmt, mode="byte", selector="both")
    ok = True
    for enc in (best, contig, byte):
        dec, dec_fmt = decode_fp8(enc.payload)
        ok = ok and dec == data and dec_fmt == fmt
    return {
        "fp8_elements": n,
        "fp8_original_bytes": n,
        "fp8_exponent_best_bytes": len(best.payload),
        "fp8_exponent_best_pct": pct(n, len(best.payload)),
        "fp8_exponent_best_config": _meta_desc(best.metadata),
        "fp8_exponent_contiguous_bytes": len(contig.payload),
        "fp8_exponent_contiguous_pct": pct(n, len(contig.payload)),
        "fp8_exponent_contiguous_config": _meta_desc(contig.metadata),
        "fp8_byte_window_bytes": len(byte.payload),
        "fp8_byte_window_pct": pct(n, len(byte.payload)),
        "fp8_byte_window_config": _meta_desc(byte.metadata),
        "fp8_roundtrip": ok,
    }


def eval_bf16(u16: array) -> dict:
    from act_cpu_offload.codecs.adacode import AdaCodeCodec

    c = AdaCodeCodec(selector="contiguous_opt").encode(u16)
    z = AdaCodeCodec(selector="zero_aware").encode(u16)
    codec = AdaCodeCodec(selector="contiguous_opt")
    ok = codec.decode(c) == u16 and AdaCodeCodec(selector="zero_aware").decode(z) == u16
    raw = len(u16) * 2
    return {
        "bf16_original_bytes": raw,
        "bf16_contiguous_bytes": len(c.payload),
        "bf16_contiguous_pct": pct(raw, len(c.payload)),
        "bf16_zero_aware_bytes": len(z.payload),
        "bf16_zero_aware_pct": pct(raw, len(z.payload)),
        "bf16_roundtrip": ok,
    }


def evaluate_tensor(t: dict, source: str, formats: list[str]) -> list[dict]:
    rows = []
    if t["kind"] == "bf16":
        u16 = t["bf16_bits"]
        if len(u16) == 0:
            raise ValueError(f"{t['name']}: 空 tensor（0 个元素）")
        bf = eval_bf16(u16)
        for fmt in formats:
            data = bf16_bits_to_fp8_bytes(u16, fmt)
            row = {
                "group": t["name"],
                "source": source,
                "input_kind": "bf16",
                "fp8_format": fmt,
                "config": f"BF16 输入，转 {fmt.upper()}；指数窗口只压指数，符号+尾数原样保存",
            }
            row.update(eval_fp8(data, fmt))
            row.update(bf)
            rows.append(row)
    else:
        data = t["fp8_bytes"]
        fmt = t["fmt"]
        if len(data) == 0:
            raise ValueError(f"{t['name']}: 空 tensor（0 个元素）")
        row = {
            "group": t["name"],
            "source": source,
            "input_kind": f"fp8-{fmt}",
            "fp8_format": fmt,
            "config": f"原始 {fmt.upper()} 字节输入；指数窗口只压指数，符号+尾数原样保存；无转 FP8 前的 BF16",
        }
        row.update(eval_fp8(data, fmt))
        row.update({
            "bf16_original_bytes": None,
            "bf16_contiguous_bytes": None,
            "bf16_contiguous_pct": None,
            "bf16_zero_aware_bytes": None,
            "bf16_zero_aware_pct": None,
            "bf16_roundtrip": None,
        })
        rows.append(row)
    for r in rows:
        r["roundtrip_all"] = bool(r["fp8_roundtrip"] and (r["bf16_roundtrip"] is not False))
    return rows


def synthetic_tensors(n: int, seed: int) -> list[tuple[dict, str]]:
    from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

    out = []
    for op in OPS:
        u16 = generate_synthetic_bf16_tensor(op, n, seed=seed)
        out.append(({"name": op, "kind": "bf16", "bf16_bits": u16}, "synthetic_bf16_to_fp8"))
    return out


# ---------------------------------------------------------------- output

COLS = [
    ("实验组", lambda r: r["group"]),
    ("FP8 格式", lambda r: r["fp8_format"].upper()),
    ("元素数", lambda r: str(r["fp8_elements"])),
    ("FP8 指数窗口最优", lambda r: fmt_pct(r["fp8_exponent_best_pct"])),
    ("最优选中配置", lambda r: r["fp8_exponent_best_config"]),
    ("FP8 指数窗口 contiguous", lambda r: fmt_pct(r["fp8_exponent_contiguous_pct"])),
    ("FP8 字节窗口", lambda r: fmt_pct(r["fp8_byte_window_pct"])),
    ("字节窗口配置", lambda r: r["fp8_byte_window_config"]),
    ("BF16 contiguous", lambda r: fmt_pct(r["bf16_contiguous_pct"])),
    ("BF16 zero_aware", lambda r: fmt_pct(r["bf16_zero_aware_pct"])),
    ("roundtrip", lambda r: "PASS" if r["roundtrip_all"] else "FAIL"),
]


def print_table(rows: list[dict]) -> None:
    table = [[h for h, _ in COLS]] + [[f(r) for _, f in COLS] for r in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(COLS))]
    for j, row in enumerate(table):
        print(" | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
        if j == 0:
            print("-+-".join("-" * w for w in widths))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FP8 AdaCode 压缩率（百分比口径）测量：合成数据或内网激活文件")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true", help="生成本地合成 BF16 数据并转 FP8")
    src.add_argument("--input", nargs="+", help="激活文件或目录，可给多个")
    ap.add_argument("--input-format", choices=INPUT_FORMATS, help="输入格式；--input 时必填")
    ap.add_argument("--np-dtype", choices=RAW_FORMATS, help="npy 的 dtype 不能自动识别时指定")
    ap.add_argument("--pt-key", help="pt 文件是 dict/list 时只取这个 key / 下标")
    ap.add_argument("--formats", default="e4m3,e5m2", help="BF16 输入要转换的 FP8 格式，默认 e4m3,e5m2")
    ap.add_argument("--recursive", action="store_true", help="目录输入时递归子目录")
    ap.add_argument("--suffix", action="append", help="目录输入时只读取这些后缀，例如 --suffix .bin；可重复")
    ap.add_argument("--n", type=int, default=1 << 18, help="合成数据每个算子的元素数")
    ap.add_argument("--seed", type=int, default=7, help="合成数据 seed")
    ap.add_argument("--output-json", type=Path, help="把百分比结果写成 JSON")
    args = ap.parse_args(argv)

    formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    bad = [f for f in formats if f not in ("e4m3", "e5m2")]
    if bad or not formats:
        raise SystemExit(f"--formats 只能是 e4m3,e5m2，收到 {args.formats!r}")

    t0 = time.perf_counter()
    rows: list[dict] = []
    errors: list[str] = []
    notes: list[str] = []

    if args.synthetic:
        if args.n <= 0:
            raise SystemExit("--n 必须为正")
        for t, source in synthetic_tensors(args.n, args.seed):
            rows.extend(evaluate_tensor(t, source, formats))
        source_desc = f"synthetic BF16 (traces/synthetic.py, n={args.n}, seed={args.seed}) 转 FP8，不是真实激活"
    else:
        if not args.input_format:
            raise SystemExit("--input 需要同时指定 --input-format bf16 | fp8-e4m3 | fp8-e5m2 | npy | pt")
        suffixes = None
        if args.suffix:
            suffixes = [s.lower() if s.startswith(".") else "." + s.lower() for s in args.suffix]
        files, notes = collect_paths(args.input, args.recursive, suffixes)
        if not files:
            for x in notes:
                print(x)
            raise SystemExit("没有可读取的输入文件")
        for f in files:
            fmt_for_file = args.input_format
            suf = f.suffix.lower()
            if suf in PT_SUFFIXES:
                fmt_for_file = "pt"
            elif suf == ".npy":
                fmt_for_file = "npy"
            try:
                tensors, skipped = load_input(f, fmt_for_file, args.np_dtype, args.pt_key)
                notes.extend(skipped)
                for t in tensors:
                    rows.extend(evaluate_tensor(t, str(f), formats))
            except Exception as exc:  # keep going, report at the end
                errors.append(f"{f}: {exc}")
        source_desc = f"文件输入 input_format={args.input_format}，共 {len(files)} 个文件"

    for x in notes:
        print(f"[note] {x}")

    print(f"口径：{FORMULA}；无压缩 0.00%，膨胀为负。FP8 压前按每元素 1 字节，压后包含 {HEADER_SIZE} 字节头；BF16 压前按每元素 2 字节。")
    print(f"数据：{source_desc}")
    if rows:
        print_table(rows)
    else:
        print("没有成功处理的 tensor")

    failed_rt = [r["group"] + "/" + r["fp8_format"] for r in rows if not r["roundtrip_all"]]
    print(f"rows={len(rows)} roundtrip={'PASS' if rows and not failed_rt else 'FAIL'} errors={len(errors)} elapsed={time.perf_counter() - t0:.2f}s")
    for e in errors:
        print(f"[error] {e}")
    for x in failed_rt:
        print(f"[roundtrip-fail] {x}")

    if args.output_json:
        payload = {
            "metric": "compression_rate_pct",
            "formula": FORMULA,
            "fp8_original_size": "1 byte per element",
            "fp8_compressed_size_includes_header_bytes": HEADER_SIZE,
            "source": source_desc,
            "rows": rows,
            "errors": errors,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"Wrote {args.output_json}")

    return 0 if rows and not errors and not failed_rt else 1


if __name__ == "__main__":
    raise SystemExit(main())
