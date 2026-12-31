#!/usr/bin/env bash
# profile_kunpeng_microarch.sh
# Kunpeng-920 (ARMv8.2, 192 cores / 8 NUMA, Ubuntu 22.04, g++ 11.4.0) one-shot microarch profile.
# Zero intrusion: only runs an existing codec_bench_cli build. On macOS it degrades to
# timing-only + objdump/otool disassembly, which is useful for flow validation.
#
# Usage:
#   bash scripts/profile_kunpeng_microarch.sh [options]
#   bash scripts/profile_kunpeng_microarch.sh --build-dir native/build-kunpeng --fp8-input /path/to/fp8_or_dir
#
# Options (same-name environment variables also work):
#   --build-dir DIR      build dir (BUILD_DIR, default native/build-kunpeng)
#   --out-dir DIR        output dir (OUT_DIR, default benchmarks/kunpeng_microarch_out)
#   --warmup N           codec_bench_cli --warmup (WARMUP, default 2)
#   --repeats N          codec_bench_cli --repeats (REPEATS, default 50)
#   --quick              warmup=1 repeats=5, Part A only 1 MiB, skip perf record
#   --skip-record        skip perf record in Part C
#   --bf16-input FILE    existing BF16 raw binary; otherwise one fixed 8 MiB BF16 gaussian
#                        file is generated offline into $OUT_DIR/inputs before any perf run
#   --fp8-input FILE|DIR existing FP8 E4M3 raw binary, or a directory of *.fp8 files that is
#                        concatenated/truncated offline into $OUT_DIR/inputs (8 MiB target)
#   --include-e5m2       also profile E5M2 (offline-generated E5M2 input)
#   --include-4t         also profile 4 threads
#   --include-numa       also run Part B NUMA / pinning comparison (4T, 8 MiB)
#   --include-fse        also profile standalone FSE baseline (INCLUDE_FSE=1)
#   --bin FILE           explicit codec_bench_cli path (BIN); overrides --build-dir lookup
#   --include-decode     keep the default run and append Part D: decode-only perf record
#                        Top-5 codec hotspots + perf annotate hot loops (static disassembly
#                        fallback of the decode symbols when perf record is unavailable)
#   --decode-only        run ONLY Part D (skips Part A / B / C); compact decode collection
#                        Decode Part D scope: 8 MiB, 1T, online, phase=decode, AdaCode/PivCo x
#                        BF16, E4M3 per-tensor, E4M3 per-token. Per-tensor / per-token inputs:
#                        pass --fp8-input twice (file or dir each), or once with a directory
#                        that holds tensor/ and token/ subdirectories (or *.fp8 names containing
#                        tensor or token); a single unlabelled input is profiled once as E4M3.
#                        Examples (outer node0 binding is preserved):
#   numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh --decode-only --fp8-input TENSOR_DIR --fp8-input TOKEN_DIR
#   numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh --include-decode --fp8-input PARENT_DIR_WITH_tensor_AND_token
#   --parse-perf F       parse one perf stat -x, file and print JSON (self test)
#   -h | --help
#
# Default scope: 1T x BF16/E4M3 x AdaCode/PivCo x online/reuse x phase=encode and phase=decode,
# fed from offline input files via codec_bench_cli --input, with --no-verify, so perf sees
# neither online RNG nor the other codec phase.
# Byte accounting:
#   phase=encode|decode: bytes_processed = (warmup+repeats)*raw_bytes
#   phase=decode also runs one pre-encode outside the timed loop; it is excluded from the
#   denominator (about 1/(warmup+repeats), <2% at repeats=50).
#   phase=both: bytes_processed = 2*(warmup+repeats)*raw_bytes
# elapsed s is the script wall clock around each invocation (python3 time.perf_counter).

set -u
LC_ALL=C
export LC_ALL

BUILD_DIR="${BUILD_DIR:-native/build-kunpeng}"
OUT_DIR="${OUT_DIR:-benchmarks/kunpeng_microarch_out}"
WARMUP="${WARMUP:-2}"
REPEATS="${REPEATS:-50}"
QUICK=0
SKIP_RECORD=0
PARSE_ONLY=""
BF16_INPUT="${BF16_INPUT:-}"
FP8_INPUT="${FP8_INPUT:-}"
INCLUDE_E5M2=0
INCLUDE_4T=0
INCLUDE_NUMA=0
INCLUDE_FSE="${INCLUDE_FSE:-0}"
INCLUDE_DECODE=0
DECODE_ONLY=0
BIN_OVERRIDE=""
FP8_INPUTS=()
FP8_INPUT_COUNT=0

usage() { sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --build-dir=*) BUILD_DIR="${1#*=}"; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --out-dir=*) OUT_DIR="${1#*=}"; shift ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --warmup=*) WARMUP="${1#*=}"; shift ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --repeats=*) REPEATS="${1#*=}"; shift ;;
    --quick) QUICK=1; shift ;;
    --skip-record) SKIP_RECORD=1; shift ;;
    --parse-perf) PARSE_ONLY="$2"; shift 2 ;;
    --bf16-input) BF16_INPUT="$2"; shift 2 ;;
    --bf16-input=*) BF16_INPUT="${1#*=}"; shift ;;
    --fp8-input) [ $# -ge 2 ] || { echo "--fp8-input needs a value" >&2; exit 2; }
                 FP8_INPUT="$2"; FP8_INPUTS+=("$2"); FP8_INPUT_COUNT=$((FP8_INPUT_COUNT + 1)); shift 2 ;;
    --fp8-input=*) FP8_INPUT="${1#*=}"; FP8_INPUTS+=("$FP8_INPUT"); FP8_INPUT_COUNT=$((FP8_INPUT_COUNT + 1)); shift ;;
    --bin) [ $# -ge 2 ] || { echo "--bin needs a value" >&2; exit 2; }; BIN_OVERRIDE="$2"; shift 2 ;;
    --bin=*) BIN_OVERRIDE="${1#*=}"; shift ;;
    --include-decode) INCLUDE_DECODE=1; shift ;;
    --decode-only) DECODE_ONLY=1; shift ;;
    --include-e5m2) INCLUDE_E5M2=1; shift ;;
    --include-4t) INCLUDE_4T=1; shift ;;
    --include-numa) INCLUDE_NUMA=1; shift ;;
    --include-fse) INCLUDE_FSE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$QUICK" = 1 ]; then WARMUP=1; REPEATS=5; fi
case "$WARMUP" in ''|*[!0-9]*) echo "--warmup must be a non-negative integer" >&2; exit 2 ;; esac
case "$REPEATS" in ''|*[!0-9]*|0) echo "--repeats must be a positive integer" >&2; exit 2 ;; esac

have() { command -v "$1" >/dev/null 2>&1; }

PY=""
for c in python3 python; do if have "$c"; then PY="$c"; break; fi; done

PYHELPER="$(mktemp "${TMPDIR:-/tmp}/kp_microarch_py.XXXXXX")" || { echo "cannot create temp file" >&2; exit 1; }
trap 'rm -f "$PYHELPER"' EXIT
cat > "$PYHELPER" <<'PYEOF'
import csv, json, os, re, sys

def num(s):
    s = (s or "").strip()
    if not s or s.startswith("<"):
        return None
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None

def canon(ev):
    ev = ev.strip().split(":")[0]
    if "/" in ev:
        parts = [p for p in ev.split("/") if p]
        if parts:
            ev = parts[0] if parts[0] not in ("u", "k") else parts[-1]
    return ev.strip().lower()

ALIASES = {
    "cycles": ["cycles", "cpu-cycles"],
    "instructions": ["instructions"],
    "l1d_loads": ["l1-dcache-loads"],
    "l1d_misses": ["l1-dcache-load-misses"],
    "llc_loads": ["llc-loads"],
    "llc_misses": ["llc-load-misses"],
    "branches": ["branches", "branch-instructions", "br_retired"],
    "branch_misses": ["branch-misses", "br_mis_pred"],
    "ctx": ["context-switches", "cs"],
    "migrations": ["cpu-migrations", "migrations"],
    "task_clock": ["task-clock"],
}

def parse_perf(path):
    res = dict((k, None) for k in ALIASES)
    res["elapsed_s"] = None
    res["status"] = {}
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError:
        return res
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        unit = ""
        if "," in line:
            f = [x.strip() for x in line.split(",")]
            val = f[0]
            unit = f[1] if len(f) > 1 else ""
            ev = f[2] if len(f) > 2 else ""
            # perf -x, may print thousands separators when locale is not C: "1,234,,cycles"
            if len(f) > 3 and not ev and f[3]:
                pass
        else:
            m = re.match(r"\s*(<[^>]+>|[\d.,]+)\s+(\S.*?)(?:\s+#.*)?$", line)
            if not m:
                continue
            val, ev = m.group(1), m.group(2).strip()
        evl = ev.lower()
        if "seconds time elapsed" in evl or evl.strip() == "time elapsed":
            v = num(val)
            if v is not None:
                res["elapsed_s"] = v
            continue
        c = canon(ev)
        for key, names in ALIASES.items():
            if c in names:
                v = num(val)
                if v is not None or res[key] is None:
                    res[key] = v
                res["status"][key] = "ok" if v is not None else (val.strip() or "missing")
    return res

def read_cli_csv(path):
    try:
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        return rows[0] if rows else {}
    except OSError:
        return {}

def fmt(v, nd=2):
    if v is None:
        return "N/A"
    return ("%." + str(nd) + "f") % v

def ratio(a, b, scale=1.0):
    if a is None or b is None or b == 0:
        return None
    return a / b * scale

def size_label(n):
    n = int(n)
    if n % 1048576 == 0:
        return "%d MiB" % (n // 1048576)
    return "%d KiB" % (n // 1024)

def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)

def part_a(manifest, out_dir, meta):
    rows_md, rows_csv = [], []
    for line in open(manifest):
        f = line.rstrip("\n").split("	")
        if len(f) < 8:
            continue
        tag, dtype, algo, mode, threads, size, perf_file, cli_file = f[:8]
        phase = f[8] if len(f) > 8 and f[8] else "both"
        elapsed_file = f[9] if len(f) > 9 else ""
        p = parse_perf(perf_file) if perf_file and os.path.exists(perf_file) else dict((k, None) for k in ALIASES)
        p.setdefault("elapsed_s", None)
        # Wall clock measured by this script around the invocation; perf -x, has no elapsed row on Kunpeng.
        if elapsed_file and os.path.exists(elapsed_file):
            try:
                p["elapsed_s"] = float(open(elapsed_file).read().strip())
            except ValueError:
                pass
        c = read_cli_csv(cli_file)
        raw = int(float(c.get("raw_bytes") or size))
        # encode/decode: (warmup+repeats) codec calls of that phase.
        # decode additionally pre-encodes once outside the loop; excluded from the denominator
        # (about 1/(warmup+repeats) of the calls, <2% at repeats=50).
        # both: warmup*(encode+decode) + repeats encodes + repeats decodes = 2*(warmup+repeats).
        passes = (meta["warmup"] + meta["repeats"]) if phase in ("encode", "decode") else 2 * (meta["warmup"] + meta["repeats"])
        byts = passes * raw
        ipc = ratio(p.get("instructions"), p.get("cycles"))
        cpb = ratio(p.get("cycles"), byts)
        ipb = ratio(p.get("instructions"), byts)
        l1 = ratio(p.get("l1d_misses"), p.get("l1d_loads"), 100.0)
        llc = ratio(p.get("llc_misses"), p.get("llc_loads"), 100.0)
        br = ratio(p.get("branch_misses"), p.get("branches"), 100.0)
        enc = num(c.get("enc_mb_s"))
        dec = num(c.get("dec_mb_s"))
        ok = c.get("roundtrip_ok", "N/A")
        grp = "%s %s %s %s %sT %s" % ("BF16" if dtype == "bf16" else dtype.upper(),
                                   {"adacode": "AdaCode", "pivco": "PivCo", "fse": "FSE"}.get(algo, algo),
                                   size_label(size), mode, threads, phase)
        cfg = "offline input, warmup=%d repeats=%d, bytes=%dx%d" % (meta["warmup"], meta["repeats"], passes, raw)
        enc_s = "-" if phase == "decode" else fmt(enc, 1)
        dec_s = "-" if phase == "encode" else fmt(dec, 1)
        row = [grp, cfg, enc_s, dec_s, fmt(p.get("elapsed_s"), 3), fmt(ipc),
               fmt(cpb, 3), fmt(ipb, 3), fmt(l1), fmt(llc), fmt(br),
               fmt(p.get("ctx"), 0), fmt(p.get("migrations"), 0), ok]
        rows_md.append(row)
        rows_csv.append([tag] + row + [byts])
    header = ["实验组", "配置说明", "enc MB/s", "dec MB/s", "elapsed s", "IPC", "cycles/byte",
              "instr/byte", "L1d miss %", "LLC miss %", "branch miss %", "ctx-switch", "cpu-migr", "roundtrip"]
    md = md_table(header, rows_md)
    with open(os.path.join(out_dir, "part_a_summary.md"), "w") as fh:
        nl = chr(10)
        fh.write("# Part A: perf stat microarch metrics" + nl + nl + "bytes_processed: phase=encode|decode -> (warmup+repeats)*raw_bytes; phase=both -> 2*(warmup+repeats)*raw_bytes. decode phase has one untimed pre-encode, excluded (<2% at repeats=50)." + nl + "elapsed s is script wall clock around the invocation. Throughput is codec_bench_cli median. N/A = event unavailable; '-' = phase not measured. roundtrip=true under --no-verify means decode returned success, comparison skipped." + nl + nl + md + nl)
    with open(os.path.join(out_dir, "part_a_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tag"] + header + ["bytes_processed"])
        w.writerows(rows_csv)
    return md

def part_b(manifest, out_dir):
    data, order, binds = {}, [], []
    for line in open(manifest):
        f = line.rstrip("\n").split("	")
        if len(f) < 5:
            continue
        dtype, algo, mode, bind, cli_file = f[:5]
        key = (dtype, algo, mode)
        if key not in data:
            data[key] = {}
            order.append(key)
        if bind not in binds:
            binds.append(bind)
        c = read_cli_csv(cli_file)
        data[key][bind] = (num(c.get("enc_mb_s")), num(c.get("dec_mb_s")))
    pinned = [b for b in binds if b != "default"]
    rows = []
    for key in order:
        dtype, algo, mode = key
        d = data[key]
        base = d.get("default", (None, None))
        grp = "%s %s 8 MiB %s 4T" % ("BF16" if dtype == "bf16" else dtype.upper(),
                                     {"adacode": "AdaCode", "pivco": "PivCo", "fse": "FSE"}.get(algo, algo), mode)
        row = [grp, "gaussian, 8 MiB, 4T", fmt(base[0], 1), fmt(base[1], 1)]
        for b in pinned:
            v = d.get(b, (None, None))
            re_, rd = ratio(v[0], base[0]), ratio(v[1], base[1])
            row += [fmt(v[0], 1), fmt(v[1], 1),
                    (fmt(re_, 3) + "x") if re_ is not None else "N/A",
                    (fmt(rd, 3) + "x") if rd is not None else "N/A"]
        rows.append(row)
    header = ["实验组", "配置说明", "默认 enc MB/s", "默认 dec MB/s"]
    for b in pinned:
        header += ["%s enc MB/s" % b, "%s dec MB/s" % b, "%s/默认 enc" % b, "%s/默认 dec" % b]
    md = md_table(header, rows) if rows else "(no data)"
    with open(os.path.join(out_dir, "part_b_summary.md"), "w") as fh:
        fh.write("# Part B: NUMA / pinning" + chr(10) + chr(10) + md + chr(10))

    return md

# ---------------- Part C: disassembly spill scan ----------------
SYM_RE = re.compile(r"^\s*[0-9a-fA-F]+\s+<(.+)>:\s*$")
OTOOL_SYM_RE = re.compile(r"^([^\s].*):\s*$")
PCT_RE = re.compile(r"^\s*(?:[0-9.]+)?\s*:\s+([0-9a-fA-F]+):\s+(.*)$")  # perf annotate asm lines
INSN_RE = re.compile(r"^\s*(?:[0-9a-fA-F]+:)?\s*(?:(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{2}(?: [0-9a-fA-F]{2}){3})\s+)?([a-zA-Z][a-zA-Z0-9.]*)\s*(.*)$")
STACK_RE = re.compile(r"\[\s*(sp|x29|fp)\b", re.I)
MEM_MN = re.compile(r"^(ldr|str|ldp|stp|ldur|stur|ldnp|stnp|ldrb|strb|ldrh|strh|ldrsb|ldrsh|ldrsw|ld1|st1)", re.I)
BRANCH_ADDR_RE = re.compile(r"\b(?:b|b\.[a-z]{2}|cbz|cbnz|tbz|tbnz)\s+(?:[wx]\d+,\s+(?:#\d+,\s+)?)?(0x)?([0-9a-fA-F]+)\b")

def is_neon(mn, ops):
    m = mn.lower()
    first = ops.split(",")[0].strip().lower()
    vec = bool(re.match(r"^(v\d+\.|[qdsbh]\d+)", first)) or first[:1] == "v"
    if m in ("ldr", "str", "ldur", "stur", "ldp", "stp"):
        return first[:1] in ("q", "d", "s", "h", "b") or first.startswith("v")
    if m.startswith(("ld1", "st1", "ld2", "st2", "ld3", "st3", "ld4", "st4")):
        return True
    return vec

def parse_insns(text):
    """Return list of (symbol, addr, mnemonic, operands)."""
    out = []
    sym = "?"
    for line in text.splitlines():
        s = line.rstrip()
        if not s.strip():
            continue
        m = SYM_RE.match(s)
        if m:
            sym = m.group(1)
            continue
        m = OTOOL_SYM_RE.match(s)
        if m and not s[0].isspace():
            sym = m.group(1)
            continue
        pm = PCT_RE.match(s)
        if pm:
            s = pm.group(2)
            addr = int(pm.group(1), 16)
        else:
            addr = None
            am = re.match(r"^\s*([0-9a-fA-F]+):?\s", s) or re.match(r"^\s*([0-9a-fA-F]+):", s)
            if am and not s.strip().startswith((".", ";")):
                try:
                    addr = int(am.group(1), 16)
                except ValueError:
                    addr = None
        if s.strip().startswith((";", ".", "#", "/")):
            continue
        m = INSN_RE.match(s)
        if not m:
            continue
        mn = m.group(1).lower()
        if mn in ("disassembly", "of", "section"):
            continue
        out.append((sym, addr, mn, m.group(2)))
    return out

def scan_range(body):
    st = dict(insns=0, mem=0, stack_refs=0, stack_pair_refs=0, neon=0, branches=0)
    for addr, mn, ops in body:
        st["insns"] += 1
        if MEM_MN.match(mn):
            st["mem"] += 1
            if STACK_RE.search(ops):
                st["stack_refs"] += 1
                if mn in ("ldp", "stp", "ldnp", "stnp"):
                    st["stack_pair_refs"] += 1
        if is_neon(mn, ops):
            st["neon"] += 1
        if mn == "b" or mn.startswith("b.") or mn in ("cbz", "cbnz", "tbz", "tbnz"):
            st["branches"] += 1
    st["scalar"] = st["insns"] - st["neon"]
    return st

def inner_loops(body):
    """Backward branches inside the symbol delimit loops [target, branch]."""
    idx_of = {}
    for i, (addr, mn, ops) in enumerate(body):
        if addr is not None:
            idx_of[addr] = i
    loops = []
    for i, (addr, mn, ops) in enumerate(body):
        if not (mn == "b" or mn.startswith("b.") or mn in ("cbz", "cbnz", "tbz", "tbnz")):
            continue
        m = BRANCH_ADDR_RE.search(mn + " " + ops)
        if not m:
            continue
        tgt = int(m.group(2), 16)
        j = idx_of.get(tgt)
        if j is not None and j <= i:
            loops.append((j, i))
    # keep innermost loops: drop a loop that strictly contains another
    inner = []
    for a in loops:
        if any((b[0] >= a[0] and b[1] <= a[1] and b != a) for b in loops):
            continue
        inner.append(a)
    return inner

ANN_PCT_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*:\s+([0-9a-fA-F]+):\s+(.*)$")
ANN_ANY_RE = re.compile(r"^\s*(?:([0-9]+(?:\.[0-9]+)?)\s*)?:\s+([0-9a-fA-F]+):\s+(.*)$")

def parse_annotate(text):
    """perf annotate --stdio lines -> list of (pct or None, addr, mnemonic, operands)."""
    out = []
    saw_pct = False
    for line in text.splitlines():
        m = ANN_ANY_RE.match(line.rstrip())
        if not m:
            continue
        pct = float(m.group(1)) if m.group(1) is not None else None
        if pct is not None:
            saw_pct = True
        body = m.group(3).strip()
        im = INSN_RE.match(body)
        if not im:
            continue
        mn = im.group(1).lower()
        out.append((pct, int(m.group(2), 16), mn, im.group(2), body))
    return out, saw_pct

def scan_annotate(path, label, top_insns=8, top_loops=3):
    """Rank hottest instructions and loop blocks by actual perf annotate sample %."""
    try:
        text = open(path, errors="replace").read()
    except OSError:
        return "%s: cannot read %s" % (label, path)
    insns, saw_pct = parse_annotate(text)
    if not insns:
        return "%s: no annotate instructions parsed (%s)" % (label, path)
    if not saw_pct:
        return scan_file(path, label + " (no sample % in annotate; static view)")
    total = sum((p or 0.0) for p, _, _, _, _ in insns)
    stack = 0
    mem = 0
    neon = 0
    for p, addr, mn, ops, body in insns:
        if MEM_MN.match(mn):
            mem += 1
            if STACK_RE.search(ops):
                stack += 1
        if is_neon(mn, ops):
            neon += 1
    lines = ["%s | insns=%d sample_sum=%.2f%% neon=%d mem=%d stack([sp]/[x29])=%d" % (
        label, len(insns), total, neon, mem, stack)]
    ranked = sorted([x for x in insns if (x[0] or 0.0) > 0.0], key=lambda x: -(x[0] or 0.0))
    for p, addr, mn, ops, body in ranked[:top_insns]:
        lines.append("%s | hot insn %6.2f%%  %x: %s" % (label, p, addr, body[:110]))
    if not ranked:
        lines.append("%s | no instruction has a nonzero sample %%" % label)
    body = [(addr, mn, ops) for _, addr, mn, ops, _ in insns]
    pct_of = {}
    for p, addr, mn, ops, _ in insns:
        pct_of[addr] = pct_of.get(addr, 0.0) + (p or 0.0)
    loops = inner_loops(body)
    scored = []
    for j, i in loops:
        sm = 0.0
        for k in range(j, i + 1):
            a = body[k][0]
            if a is not None:
                sm += pct_of.get(a, 0.0)
        scored.append((sm, j, i))
    scored.sort(key=lambda x: -x[0])
    for sm, j, i in scored[:top_loops]:
        if sm <= 0.0:
            continue
        ls = scan_range(body[j:i + 1])
        a0 = body[j][0]
        a1 = body[i][0]
        lines.append("%s | hot loop %6.2f%%  %s..%s: insns=%d neon=%d scalar=%d mem=%d stack([sp]/[x29])=%d" % (
            label, sm, ("%x" % a0) if a0 is not None else "?", ("%x" % a1) if a1 is not None else "?",
            ls["insns"], ls["neon"], ls["scalar"], ls["mem"], ls["stack_refs"]))
    return "\n".join(lines)

def scan_file(path, label):
    try:
        text = open(path, errors="replace").read()
    except OSError:
        return "%s: cannot read %s" % (label, path)
    insns = parse_insns(text)
    if not insns:
        return "%s: no instructions parsed (%s)" % (label, path)
    groups, order = {}, []
    for sym, addr, mn, ops in insns:
        if sym not in groups:
            groups[sym] = []
            order.append(sym)
        groups[sym].append((addr, mn, ops))
    lines = []
    for sym in order:
        body = groups[sym]
        st = scan_range(body)
        lines.append("%s | %s | whole: insns=%d neon=%d scalar=%d mem=%d stack([sp]/[x29])=%d (ldp/stp=%d)" % (
            label, sym[:120], st["insns"], st["neon"], st["scalar"], st["mem"], st["stack_refs"], st["stack_pair_refs"]))
        loops = inner_loops(body)
        # report the largest innermost loops first (hot loops tend to be the long vector bodies)
        loops = sorted(loops, key=lambda ab: ab[1] - ab[0], reverse=True)[:3]
        for (j, i) in sorted(loops):
            ls = scan_range(body[j:i + 1])
            a0 = body[j][0]
            a1 = body[i][0]
            lines.append("%s | %s | loop %s..%s: insns=%d neon=%d scalar=%d mem=%d stack([sp]/[x29])=%d (ldp/stp=%d) branches=%d" % (
                label, sym[:120],
                ("%x" % a0) if a0 is not None else "?", ("%x" % a1) if a1 is not None else "?",
                ls["insns"], ls["neon"], ls["scalar"], ls["mem"], ls["stack_refs"], ls["stack_pair_refs"], ls["branches"]))
    return "\n".join(lines)

CODEC_RE = re.compile(r"(act_codec::|act_FSE_|slot_enc_|part_full_|merge_vec_|pivco|huff)", re.I)
NON_CODEC_RE = re.compile(
    r"(^main$|mersenne|mt19937|normal_distribution|generate_canonical|\blibm\b|libc\.|libc-|libstdc\+\+|"
    r"\[kernel|__kernel|__libc|memcpy|memmove|memset|malloc|\bfree\b|operator new|operator delete|"
    r"^std::|__gnu_cxx|pthread|start$|_start$|dyld)",
    re.I,
)

def top_syms(path, n):
    """Top-N codec symbols by self sample %, skipping runtime / RNG / kernel symbols.
    Output lines: pct<TAB>symbol"""
    found = []
    for line in open(path, errors="replace"):
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"\s*([\d.]+)%\s+(.*)$", line)
        if not m:
            continue
        pct = float(m.group(1))
        cols = re.split(r"\s{2,}", m.group(2).strip())
        dso = cols[-2] if len(cols) >= 2 else ""
        sym = re.sub(r"^\[[.kguH]\]\s*", "", cols[-1]).strip()
        if not sym or NON_CODEC_RE.search(sym) or NON_CODEC_RE.search(dso):
            continue
        if not CODEC_RE.search(sym):
            continue
        if any(sym == s for _, s in found):
            continue
        found.append((pct, sym))
    found.sort(key=lambda x: -x[0])
    return ["%.2f\t%s" % (pct, sym) for pct, sym in found[:n]]


# ---------------- Part D: decode-only hotspots (opt-in) ----------------
DECODE_CODEC_RE = re.compile(
    r"(act_codec::|act_FSE_|pivco|huff|codec_decode_subtree|slot_enc_|part_full_|"
    r"merge_[a-z0-9_]*neon|merge_[a-z0-9_]*scalar|vert[0-9]*_merge_|lane_unpack|unpack_bits_msb|"
    r"join_e[45]m[23]|dispatch_decode)",
    re.I,
)

def top_syms_decode(path, n):
    found = []
    for line in open(path, errors="replace"):
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"\s*([\d.]+)%\s+(.*)$", line)
        if not m:
            continue
        pct = float(m.group(1))
        cols = re.split(r"\s{2,}", m.group(2).strip())
        dso = cols[-2] if len(cols) >= 2 else ""
        sym = re.sub(r"^\[[.kguH]\]\s*", "", cols[-1]).strip()
        if not sym or NON_CODEC_RE.search(sym) or NON_CODEC_RE.search(dso):
            continue
        if not DECODE_CODEC_RE.search(sym):
            continue
        if any(sym == s for _, s in found):
            continue
        found.append((pct, sym))
    found.sort(key=lambda x: -x[0])
    return ["%.2f	%s" % (pct, sym) for pct, sym in found[:n]]


def main():
    cmd = sys.argv[1]
    if cmd == "parse-perf":
        print(json.dumps(parse_perf(sys.argv[2]), indent=1, sort_keys=True))
    elif cmd == "part-a":
        meta = dict(warmup=int(sys.argv[4]), repeats=int(sys.argv[5]))
        print(part_a(sys.argv[2], sys.argv[3], meta))
    elif cmd == "part-b":
        print(part_b(sys.argv[2], sys.argv[3]))
    elif cmd == "scan":
        print(scan_file(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.basename(sys.argv[2])))
    elif cmd == "scan-annotate":
        print(scan_annotate(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.basename(sys.argv[2])))
    elif cmd == "top-syms-decode":
        print("\n".join(top_syms_decode(sys.argv[2], int(sys.argv[3]))))
    elif cmd == "top-syms":
        print("\n".join(top_syms(sys.argv[2], int(sys.argv[3]))))
    else:
        sys.exit("unknown cmd " + cmd)

main()
PYEOF

if [ -n "$PARSE_ONLY" ]; then
  [ -n "$PY" ] || { echo "python3 required" >&2; exit 1; }
  "$PY" "$PYHELPER" parse-perf "$PARSE_ONLY"
  exit $?
fi

BIN=""
if [ -n "$BIN_OVERRIDE" ]; then
  [ -x "$BIN_OVERRIDE" ] || { echo "ERROR: --bin is not an executable file: $BIN_OVERRIDE" >&2; exit 1; }
  BIN="$BIN_OVERRIDE"
  BUILD_DIR="$(dirname "$BIN_OVERRIDE")"
fi
if [ -z "$BIN" ]; then
for cand in "$BUILD_DIR/codec_bench_cli" "$BUILD_DIR/tools/codec_bench_cli" "$BUILD_DIR/bench/codec_bench_cli" "$BUILD_DIR/Release/codec_bench_cli"; do
  if [ -x "$cand" ]; then BIN="$cand"; break; fi
done
fi
if [ -n "$BIN" ]; then
  :
elif [ -z "$BIN" ]; then
  {
    echo "ERROR: no executable codec_bench_cli under build dir '$BUILD_DIR'."
    echo "Tried: $BUILD_DIR/codec_bench_cli, $BUILD_DIR/tools/codec_bench_cli, $BUILD_DIR/bench/codec_bench_cli"
    echo "Build it first, or pass an existing build dir with --build-dir:"
    echo "  cmake -S native -B native/build-kunpeng -DCMAKE_BUILD_TYPE=Release"
    echo '  cmake --build native/build-kunpeng -j"$(nproc)"' 
    echo "  bash scripts/profile_kunpeng_microarch.sh --build-dir native/build-kunpeng"
  } >&2
  exit 1
fi
if ! "$BIN" --help >/dev/null 2>&1; then
  echo "ERROR: $BIN failed to run (--help)." >&2
  exit 1
fi
if ! "$BIN" --help 2>&1 | grep -q -- '--phase'; then
  echo "ERROR: $BIN does not support --phase/--input offline profiling. Rebuild codec_bench_cli from this tree." >&2
  exit 1
fi
if [ "$INCLUDE_FSE" = 1 ] && ! "$BIN" --help 2>&1 | grep -q -- 'fse'; then
  echo "ERROR: $BIN does not support --algo fse. Rebuild codec_bench_cli with FSE enabled." >&2
  exit 1
fi
if [ -z "$PY" ]; then
  echo "ERROR: python3 is required to prepare offline inputs and measure wall-clock elapsed time." >&2
  exit 1
fi

mkdir -p "$OUT_DIR/part_a" "$OUT_DIR/part_b" "$OUT_DIR/part_c" "$OUT_DIR/inputs" || { echo "cannot create output dir $OUT_DIR" >&2; exit 1; }
LOG="$OUT_DIR/run.log"
: > "$LOG"
note() { echo "$*" | tee -a "$LOG"; }

START_TS=$(date +%s)
note "== Kunpeng microarch profile =="
note "binary=$BIN build_dir=$BUILD_DIR out_dir=$OUT_DIR warmup=$WARMUP repeats=$REPEATS quick=$QUICK"
note "uname: $(uname -srm 2>/dev/null)"

ENVF="$OUT_DIR/environment.txt"
{
  echo "date: $(date)"
  echo "uname: $(uname -a 2>/dev/null)"
  echo "git HEAD: $(git rev-parse HEAD 2>/dev/null || echo N/A)"
  if have lscpu; then echo "--- lscpu ---"; lscpu 2>/dev/null; fi
  if have sysctl; then echo "--- sysctl ---"; sysctl -n machdep.cpu.brand_string hw.ncpu 2>/dev/null; fi
  if have nproc; then echo "nproc: $(nproc 2>/dev/null)"; fi
  if have numactl; then echo "--- numactl -H ---"; numactl -H 2>/dev/null; fi
  for cc in g++ c++; do if have "$cc"; then echo "$cc: $("$cc" --version 2>/dev/null | head -1)"; break; fi; done
} > "$ENVF" 2>&1

HAS_PERF=0; have perf && HAS_PERF=1
HAS_NUMACTL=0; have numactl && HAS_NUMACTL=1
HAS_TASKSET=0; have taskset && HAS_TASKSET=1
PARANOID="N/A"
if [ -r /proc/sys/kernel/perf_event_paranoid ]; then PARANOID="$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null)"; fi

PERF_MODE="none"
PERF_SUFFIX=""
probe_ok() {
  # $1 event list
  perf stat -x, -e "$1" -o "$OUT_DIR/.probe" -- true >/dev/null 2>&1 || return 1
  grep -q '<not supported>\|<not counted>' "$OUT_DIR/.probe" 2>/dev/null && return 1
  grep -q '[0-9]' "$OUT_DIR/.probe" 2>/dev/null || return 1
  return 0
}
if [ "$HAS_PERF" = 1 ]; then
  if probe_ok cycles,instructions; then
    PERF_MODE="full"; PERF_SUFFIX=""
  elif probe_ok cycles:u,instructions:u; then
    PERF_MODE="user"; PERF_SUFFIX=":u"
  fi
fi

EVENTS=""
EVENT_REPORT=""
if [ "$PERF_MODE" != "none" ]; then
  for ev in cycles instructions L1-dcache-loads L1-dcache-load-misses LLC-loads LLC-load-misses; do
    e="${ev}${PERF_SUFFIX}"
    if probe_ok "$e"; then
      EVENTS="${EVENTS:+$EVENTS,}$e"; EVENT_REPORT="$EVENT_REPORT $e=ok"
    else
      EVENT_REPORT="$EVENT_REPORT $e=unavailable"
    fi
  done
  # Generic branch events first; ARM PMU on Kunpeng-920 may only expose br_retired / br_mis_pred.
  br_ok=0; brm_ok=0
  e="branches${PERF_SUFFIX}"
  if probe_ok "$e"; then EVENTS="${EVENTS:+$EVENTS,}$e"; EVENT_REPORT="$EVENT_REPORT $e=ok"; br_ok=1
  else EVENT_REPORT="$EVENT_REPORT $e=unavailable"; fi
  e="branch-misses${PERF_SUFFIX}"
  if probe_ok "$e"; then EVENTS="${EVENTS:+$EVENTS,}$e"; EVENT_REPORT="$EVENT_REPORT $e=ok"; brm_ok=1
  else EVENT_REPORT="$EVENT_REPORT $e=unavailable"; fi
  if [ "$br_ok" = 0 ]; then
    e="br_retired${PERF_SUFFIX}"
    if probe_ok "$e"; then EVENTS="${EVENTS:+$EVENTS,}$e"; EVENT_REPORT="$EVENT_REPORT $e=ok(fallback)"; br_ok=1
    else EVENT_REPORT="$EVENT_REPORT $e=unavailable"; fi
  fi
  if [ "$brm_ok" = 0 ]; then
    e="br_mis_pred${PERF_SUFFIX}"
    if probe_ok "$e"; then EVENTS="${EVENTS:+$EVENTS,}$e"; EVENT_REPORT="$EVENT_REPORT $e=ok(fallback)"; brm_ok=1
    else EVENT_REPORT="$EVENT_REPORT $e=unavailable"; fi
  fi
  for ev in context-switches cpu-migrations; do
    if probe_ok "$ev"; then
      EVENTS="${EVENTS:+$EVENTS,}$ev"; EVENT_REPORT="$EVENT_REPORT $ev=ok"
    else
      EVENT_REPORT="$EVENT_REPORT $ev=unavailable"
    fi
  done
fi
rm -f "$OUT_DIR/.probe"

DISASM=""
for c in objdump llvm-objdump gobjdump; do if have "$c"; then DISASM="$c"; break; fi; done
if [ -z "$DISASM" ] && have otool; then DISASM="otool"; fi

note "perf: present=$HAS_PERF paranoid=$PARANOID mode=$PERF_MODE"
note "perf events:$EVENT_REPORT"
note "numactl=$HAS_NUMACTL taskset=$HAS_TASKSET disasm=${DISASM:-none} python=${PY:-none}"
{
  echo "perf present=$HAS_PERF paranoid=$PARANOID mode=$PERF_MODE events:$EVENT_REPORT"
  echo "numactl=$HAS_NUMACTL taskset=$HAS_TASKSET disasm=${DISASM:-none} python=${PY:-none}"
} >> "$ENVF"

# Offline inputs, prepared before any perf invocation. Target cache size: 8 MiB.
INPUT_TARGET=8388608
BF16_FILE=""
FP8_FILE=""
E5M2_FILE=""
BF16_PROV=""
FP8_PROV=""
E5M2_PROV=""

file_size() { wc -c < "$1" | tr -d ' '; }

cache_copy() {
  # cache_copy <src> <dst> <even|any> : copy up to INPUT_TARGET bytes
  "$PY" - "$1" "$2" "$3" "$INPUT_TARGET" <<'PYIN'
import sys
src, dst, mode, limit = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
data = open(src, "rb").read(limit)
if mode == "even" and len(data) % 2:
    data = data[:-1]
if not data:
    sys.exit("empty input: " + src)
open(dst, "wb").write(data)
PYIN
}

cache_dir_fp8() {
  # concatenate sorted *.fp8 files (recursive) up to INPUT_TARGET bytes
  "$PY" - "$1" "$2" "$INPUT_TARGET" <<'PYIN'
import os, sys
root, dst, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
files = []
for dp, dn, fn in os.walk(root):
    dn.sort()
    for name in sorted(fn):
        if name.endswith(".fp8"):
            files.append(os.path.join(dp, name))
files.sort()
if not files:
    sys.exit("no .fp8 files under " + root)
out = bytearray()
for f in files:
    if len(out) >= limit:
        break
    with open(f, "rb") as fh:
        out += fh.read(limit - len(out))
if not out:
    sys.exit("fp8 files are empty under " + root)
open(dst, "wb").write(bytes(out))
print("concatenated %d .fp8 files" % len(files))
PYIN
}

gen_offline() {
  # gen_offline <bf16|e4m3|e5m2> <dst> <bytes> : fixed-seed gaussian, generated outside perf
  "$PY" - "$1" "$2" "$3" <<'PYIN'
import math, random, struct, sys
kind, dst, nbytes = sys.argv[1], sys.argv[2], int(sys.argv[3])
rng = random.Random({"bf16": 42, "e4m3": 43, "e5m2": 44}[kind])
out = bytearray()
if kind == "bf16":
    for _ in range(nbytes // 2):
        v = rng.gauss(0.0, 0.5)
        bits = struct.unpack("<I", struct.pack("<f", v))[0]
        out += struct.pack("<H", bits >> 16)
else:
    is_e4 = kind == "e4m3"
    bias = 7 if is_e4 else 15
    max_exp = 15 if is_e4 else 30
    for _ in range(nbytes):
        v = rng.gauss(0.0, 0.5)
        sign = 1 if v < 0 else 0
        av = abs(v)
        exp = 0
        mant = 0
        if av > 0.0:
            frac, e2 = math.frexp(av)
            be = (e2 - 1) + bias
            if be <= 0:
                exp = 0
                mant = rng.getrandbits(3 if is_e4 else 2)
            elif be >= max_exp:
                exp = max_exp
                mant = 6 if is_e4 else 3
            else:
                exp = be
                mant = min(7 if is_e4 else 3, int((frac * 2.0 - 1.0) * (8.0 if is_e4 else 4.0)))
        if is_e4:
            out.append((sign << 7) | ((exp & 0x0F) << 3) | (mant & 0x07))
        else:
            out.append((sign << 7) | ((exp & 0x1F) << 2) | (mant & 0x03))
open(dst, "wb").write(bytes(out))
PYIN
}

if [ -n "$BF16_INPUT" ]; then
  [ -f "$BF16_INPUT" ] || { echo "ERROR: --bf16-input is not a file: $BF16_INPUT" >&2; exit 2; }
  BF16_FILE="$OUT_DIR/inputs/bf16_from_file.bin"
  cache_copy "$BF16_INPUT" "$BF16_FILE" even || exit 2
  BF16_PROV="real_file:$BF16_INPUT -> $BF16_FILE ($(file_size "$BF16_FILE") bytes cached)"
else
  BF16_FILE="$OUT_DIR/inputs/bf16_offline_gaussian_8mib.bin"
  gen_offline bf16 "$BF16_FILE" "$INPUT_TARGET" || exit 2
  BF16_PROV="offline_gen:$BF16_FILE ($(file_size "$BF16_FILE") bytes, fixed seed)"
fi

if [ "$FP8_INPUT_COUNT" -gt 1 ] && [ "$DECODE_ONLY" != 1 ] && [ "$INCLUDE_DECODE" != 1 ]; then
  echo "ERROR: multiple --fp8-input values are only supported with --include-decode or --decode-only" >&2
  exit 2
fi
if [ -n "$FP8_INPUT" ]; then
  if [ -d "$FP8_INPUT" ]; then
    FP8_FILE="$OUT_DIR/inputs/e4m3_from_dir.bin"
    cache_dir_fp8 "$FP8_INPUT" "$FP8_FILE" || exit 2
    FP8_PROV="real_file:$FP8_INPUT/ (*.fp8 concatenated) -> $FP8_FILE ($(file_size "$FP8_FILE") bytes cached)"
  elif [ -f "$FP8_INPUT" ]; then
    FP8_FILE="$OUT_DIR/inputs/e4m3_from_file.bin"
    cache_copy "$FP8_INPUT" "$FP8_FILE" any || exit 2
    FP8_PROV="real_file:$FP8_INPUT -> $FP8_FILE ($(file_size "$FP8_FILE") bytes cached)"
  else
    echo "ERROR: --fp8-input is neither a file nor a directory: $FP8_INPUT" >&2
    exit 2
  fi
else
  FP8_FILE="$OUT_DIR/inputs/e4m3_offline_gaussian_8mib.bin"
  gen_offline e4m3 "$FP8_FILE" "$INPUT_TARGET" || exit 2
  FP8_PROV="offline_gen:$FP8_FILE ($(file_size "$FP8_FILE") bytes, fixed seed; smoke/fallback, not real activations)"
fi
if [ "$INCLUDE_E5M2" = 1 ]; then
  E5M2_FILE="$OUT_DIR/inputs/e5m2_offline_gaussian_8mib.bin"
  gen_offline e5m2 "$E5M2_FILE" "$INPUT_TARGET" || exit 2
  E5M2_PROV="offline_gen:$E5M2_FILE ($(file_size "$E5M2_FILE") bytes, fixed seed)"
fi

input_for() {
  case "$1" in
    bf16) echo "$BF16_FILE" ;;
    e4m3) echo "$FP8_FILE" ;;
    e5m2) echo "$E5M2_FILE" ;;
  esac
}

note "bf16_input=$BF16_PROV"
note "fp8_input=$FP8_PROV"
[ "$INCLUDE_E5M2" = 1 ] && note "e5m2_input=$E5M2_PROV"

CLI_ARGV=()
run_cli() {
  # run_cli <stdout_file> <perf_file> <elapsed_file>; command args in CLI_ARGV
  local out="$1"; local pf="$2"; local ef="$3"
  local t0 t1 rc
  t0="$("$PY" -c 'import time; print("%.9f" % time.perf_counter())')"
  if [ "$PERF_MODE" != "none" ]; then
    # shellcheck disable=SC2086
    perf stat -x, -e "$EVENTS" -o "$pf" -- "$BIN" "${CLI_ARGV[@]}" > "$out" 2> "$out.stderr"
    rc=$?
  else
    # shellcheck disable=SC2086
    "$BIN" "${CLI_ARGV[@]}" > "$out" 2> "$out.stderr"
    rc=$?
  fi
  t1="$("$PY" -c 'import time; print("%.9f" % time.perf_counter())')"
  "$PY" -c 'import sys; print("%.6f" % (float(sys.argv[2]) - float(sys.argv[1])))' "$t0" "$t1" > "$ef"
  return $rc
}

extract_symbol() {
  awk -v pat="$2" '
    /^[[:space:]]*[0-9a-fA-F]+[[:space:]]+<.*>:[[:space:]]*$/ {
      hdr = $0
      sub(/^[^<]*</, "", hdr); sub(/>:[[:space:]]*$/, "", hdr)
      inside = (hdr ~ pat && hdr !~ /^std::/ && hdr !~ /WorkerPool::/ && hdr !~ /__function/) ? 1 : 0
      if (inside) print
      next
    }
    /^[^[:space:]].*:[[:space:]]*$/ {
      hdr = $0
      inside = (hdr ~ pat && hdr !~ /^std::/ && hdr !~ /WorkerPool::/ && hdr !~ /__function/) ? 1 : 0
      if (inside) print
      next
    }
    inside { print }
  ' "$1" > "$3"
}

note ""
note "== Part A: perf stat / timing =="
THREADS="1"
[ "$INCLUDE_4T" = 1 ] && THREADS="1 4"
DTYPES="${DTYPES:-bf16 e4m3}"
PART_A_MD="(skipped)"
PART_B_MD="(skipped)"
if [ "$DECODE_ONLY" != 1 ]; then
MAN_A="$OUT_DIR/part_a/manifest.tsv"
: > "$MAN_A"
if [ "$QUICK" = 1 ]; then SIZES="1048576"; else SIZES="1048576 8388608"; fi
DTYPES="bf16 e4m3"
[ "$INCLUDE_E5M2" = 1 ] && DTYPES="$DTYPES e5m2"
ALGOS="adacode pivco"
[ "$INCLUDE_FSE" = 1 ] && ALGOS="$ALGOS fse"
A_FAIL=0
for size in $SIZES; do
  for dtype in $DTYPES; do
    inp="$(input_for "$dtype")"
    for algo in $ALGOS; do
      for mode in online reuse; do
        for th in $THREADS; do
          for phase in encode decode; do
            tag="${dtype}_${algo}_${mode}_${th}T_${size}_${phase}"
            cli_out="$OUT_DIR/part_a/${tag}.cli.csv"
            perf_out="$OUT_DIR/part_a/${tag}.perf.csv"
            elapsed_out="$OUT_DIR/part_a/${tag}.elapsed"
            CLI_ARGV=(--dtype "$dtype" --algo "$algo" --mode "$mode" --threads "$th" --size "$size" --input "$inp" --phase "$phase" --no-verify --warmup "$WARMUP" --repeats "$REPEATS" --format csv)
            if ! run_cli "$cli_out" "$perf_out" "$elapsed_out"; then
              note "  [warn] $tag failed, see $cli_out.stderr"
              A_FAIL=$((A_FAIL + 1))
            fi
            pf="$perf_out"; [ -f "$perf_out" ] || pf=""
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$dtype" "$algo" "$mode" "$th" "$size" "$pf" "$cli_out" "$phase" "$elapsed_out" >> "$MAN_A"
          done
        done
      done
    done
  done
done
PART_A_MD="(python3 unavailable; raw files in $OUT_DIR/part_a/)"
if [ -n "$PY" ]; then
  PART_A_MD="$("$PY" "$PYHELPER" part-a "$MAN_A" "$OUT_DIR" "$WARMUP" "$REPEATS" 2>"$OUT_DIR/part_a/parser.stderr")" || PART_A_MD="(Part A parse failed, see $OUT_DIR/part_a/parser.stderr)"
fi
note "Part A done, failures=$A_FAIL"
else
  PART_A_MD="skipped: --decode-only runs only Part D (decode hotspots)."
  note "$PART_A_MD"
fi

note ""
note "== Part B: NUMA / pinning =="
if [ "$DECODE_ONLY" != 1 ]; then
MAN_B="$OUT_DIR/part_b/manifest.tsv"
: > "$MAN_B"
PART_B_MD="skipped: pass --include-numa to run the 4T NUMA / pinning comparison."
if [ "$INCLUDE_NUMA" = 1 ]; then
BIND_NAME=""
BIND_CMD=""
if [ "$HAS_NUMACTL" = 1 ] && numactl --cpunodebind=0 --membind=0 true >/dev/null 2>&1; then
  BIND_NAME="numactl-node0"; BIND_CMD="numactl --cpunodebind=0 --membind=0"
elif [ "$HAS_TASKSET" = 1 ] && taskset -c 0-3 true >/dev/null 2>&1; then
  BIND_NAME="taskset-0-3"; BIND_CMD="taskset -c 0-3"
fi
if [ -z "$BIND_NAME" ]; then
  PART_B_MD="skipped: neither numactl nor taskset is usable (e.g. macOS); no same-NUMA pinning comparison."
  note "$PART_B_MD"
else
  note "pinning: $BIND_CMD"
  for dtype in bf16 e4m3; do
    for algo in $ALGOS; do
      for mode in online reuse; do
        for bind in default "$BIND_NAME"; do
          tag="${dtype}_${algo}_${mode}_4T_8388608_${bind}"
          cli_out="$OUT_DIR/part_b/${tag}.cli.csv"
          inp="$(input_for "$dtype")"
          CLI_ARGV=(--dtype "$dtype" --algo "$algo" --mode "$mode" --threads 4 --size 8388608 --input "$inp" --phase both --warmup "$WARMUP" --repeats "$REPEATS" --format csv)
          if [ "$bind" = default ]; then
            "$BIN" "${CLI_ARGV[@]}" > "$cli_out" 2> "$cli_out.stderr" || note "  [warn] $tag failed"
          else
            # shellcheck disable=SC2086
            $BIND_CMD "$BIN" "${CLI_ARGV[@]}" > "$cli_out" 2> "$cli_out.stderr" || note "  [warn] $tag failed"
          fi
          printf '%s\t%s\t%s\t%s\t%s\n' "$dtype" "$algo" "$mode" "$bind" "$cli_out" >> "$MAN_B"
        done
      done
    done
  done
  if [ -n "$PY" ]; then
    PART_B_MD="$("$PY" "$PYHELPER" part-b "$MAN_B" "$OUT_DIR" 2>"$OUT_DIR/part_b/parser.stderr")" || PART_B_MD="(Part B parse failed)"
  fi
fi

else
  note "$PART_B_MD"
fi

else
  PART_B_MD="skipped: --decode-only."
fi

note ""
note "== Part C: hotspots and disassembly =="
PART_C_TXT=""
if [ "$DECODE_ONLY" != 1 ]; then
rm -f "$OUT_DIR/part_c/spill_scan.txt"
FULL_DISASM="$OUT_DIR/part_c/binary_disasm.txt"
HAVE_FULL_DISASM=0
DISASM_INPUT="$BIN"
LIB=""
for cand in "$BUILD_DIR/libact_codec.a" "$BUILD_DIR/lib/libact_codec.a"; do
  [ -f "$cand" ] && LIB="$cand" && break
done
if [ "$DISASM" = "otool" ]; then
  otool -tV "$BIN" > "$FULL_DISASM" 2>/dev/null && HAVE_FULL_DISASM=1
  if [ -n "$LIB" ] && ! grep -q '<act_codec::' "$FULL_DISASM" 2>/dev/null; then otool -tV "$LIB" >> "$FULL_DISASM" 2>/dev/null && HAVE_FULL_DISASM=1; fi
elif [ -n "$DISASM" ]; then
  "$DISASM" -d -C "$BIN" > "$FULL_DISASM" 2>/dev/null && HAVE_FULL_DISASM=1
  # Only add the static archive when the linked binary has no act_codec symbols (e.g. stripped);
  # otherwise every codec symbol would be disassembled twice.
  if [ -n "$LIB" ] && ! grep -q '<act_codec::' "$FULL_DISASM" 2>/dev/null; then "$DISASM" -d -C "$LIB" >> "$FULL_DISASM" 2>/dev/null && HAVE_FULL_DISASM=1; fi
fi
if [ "$HAVE_FULL_DISASM" = 1 ] && [ ! -s "$FULL_DISASM" ]; then HAVE_FULL_DISASM=0; fi

# Extract every symbol whose header matches the awk regex $2. Only symbol header lines
# switch the match on/off, so branch targets that mention a symbol name cannot split it.
# std::__function / WorkerPool lambda wrappers that merely mention the name are skipped.

# spec: dtype algo mode base_label phases(comma-separated). reuse targets run encode only,
# so online vs reuse isolates the PivCo encode hotspots without the histogram.
PART_C_SPECS=(
  "bf16 adacode online BF16_AdaCode_online encode,decode"
  "e4m3 adacode online E4M3FN_AdaCode_online encode,decode"
  "e4m3 pivco online E4M3FN_PivCo_online encode,decode"
  "bf16 pivco online BF16_PivCo_online encode,decode"
  "bf16 pivco reuse BF16_PivCo_reuse encode"
  "e4m3 pivco reuse E4M3FN_PivCo_reuse encode"
)
if [ "$INCLUDE_FSE" = 1 ]; then
  PART_C_SPECS+=(
    "bf16 fse online BF16_FSE_online encode,decode"
    "bf16 fse reuse BF16_FSE_reuse encode,decode"
    "e4m3 fse online E4M3FN_FSE_online encode,decode"
    "e4m3 fse reuse E4M3FN_FSE_reuse encode,decode"
  )
fi
for spec in "${PART_C_SPECS[@]}"; do
  # shellcheck disable=SC2086
  set -- $spec
  dtype="$1"; algo="$2"; mode="$3"; base_label="$4"
  phase_list="$(printf '%s' "$5" | tr ',' ' ')"
  inp="$(input_for "$dtype")"
  for phase in $phase_list; do
  label="${base_label}_${phase}"
  CLI_ARGV=(--dtype "$dtype" --algo "$algo" --mode "$mode" --threads 1 --size 8388608 --input "$inp" --phase "$phase" --no-verify --warmup "$WARMUP" --repeats "$REPEATS" --format csv)
  cli_out="$OUT_DIR/part_c/${label}.cli.csv"
  rec="$OUT_DIR/part_c/${label}.perf.data"
  done_record=0
  if [ "$PERF_MODE" != "none" ] && [ "$QUICK" != 1 ] && [ "$SKIP_RECORD" != 1 ]; then
    ev_arg=""
    [ "$PERF_MODE" = "user" ] && ev_arg="-e cycles:u"
    # shellcheck disable=SC2086
    if perf record -q $ev_arg -o "$rec" -- "$BIN" "${CLI_ARGV[@]}" > "$cli_out" 2> "$OUT_DIR/part_c/${label}.record.stderr"; then
      rep="$OUT_DIR/part_c/${label}.report.txt"
      if perf report --stdio --no-children --percent-limit 0.5 -i "$rec" > "$rep" 2>/dev/null; then
        done_record=1
        PART_C_TXT="$PART_C_TXT
--- $label: perf report (self %, >=0.5%) ---
$(grep -v '^#' "$rep" | grep -v '^[[:space:]]*$' | head -14)
"
        if [ -n "$PY" ]; then
          "$PY" "$PYHELPER" top-syms "$rep" 3 > "$OUT_DIR/part_c/${label}.topsyms.txt" 2>/dev/null || true
          if [ ! -s "$OUT_DIR/part_c/${label}.topsyms.txt" ]; then
            echo "$label: no codec symbol above the report threshold" >> "$OUT_DIR/part_c/spill_scan.txt"
          fi
          idx=0
          while IFS="$(printf '\t')" read -r pct sym; do
            [ -n "$sym" ] || continue
            idx=$((idx + 1))
            ann="$OUT_DIR/part_c/${label}.annotate_${idx}.txt"
            perf annotate --stdio -i "$rec" -s "$sym" > "$ann" 2>/dev/null || true
            "$PY" "$PYHELPER" scan-annotate "$ann" "$label annotate#$idx ${pct}% $sym" >> "$OUT_DIR/part_c/spill_scan.txt" 2>/dev/null || true
          done < "$OUT_DIR/part_c/${label}.topsyms.txt"
        fi
      fi
    fi
  fi
  if [ "$done_record" = 0 ]; then
    "$BIN" "${CLI_ARGV[@]}" > "$cli_out" 2> "$cli_out.stderr" || note "  [warn] $label failed"
    PART_C_TXT="$PART_C_TXT
--- $label: perf record unavailable or skipped; static disassembly fallback ---"
    if [ "$HAVE_FULL_DISASM" = 1 ] && [ -n "$PY" ]; then
      if [ "$algo" = fse ]; then
        if [ "$phase" = decode ]; then pats="fse_codec::.*decode_impl act_FSE_decompress_usingDTable"; else pats="fse_codec::.*encode_impl act_FSE_compress_usingCTable"; fi
      elif [ "$algo" = adacode ] && [ "$dtype" = bf16 ]; then
        if [ "$phase" = decode ]; then pats="act_codec::decode_parallel[(] dispatch_decode_block_range"; else pats="act_codec::compute_exponent_histogram act_codec::encode[(]"; fi
      elif [ "$algo" = adacode ]; then
        if [ "$phase" = decode ]; then pats="adacode_fp8::.*decode_impl"; else pats="encode_block_fused"; fi
      elif [ "$dtype" = bf16 ]; then
        if [ "$phase" = decode ]; then pats="pivco_bf16::.*decode_impl"; else pats="pivco_bf16::compute_exponent_histogram pivco_bf16::.*encode_impl"; fi
        # reuse skips the histogram; keep the wrapper encode_impl and add the PivCo NEON prims.
        if [ "$phase" = encode ] && [ "$mode" = reuse ]; then pats="pivco_bf16::.*encode_impl slot_enc_init_neon part_full_neon merge_vec_vec_neon"; fi
      else
        if [ "$phase" = decode ]; then pats="pivco_fp8::.*decode_impl"; else pats="pivco_fp8::.*encode_impl"; fi
        if [ "$phase" = encode ] && [ "$mode" = reuse ]; then pats="pivco_fp8::.*encode_impl slot_enc_init_neon part_full_neon merge_vec_vec_neon"; fi
      fi
      for pp in $pats; do
        symf="$OUT_DIR/part_c/${label}.static.disasm.txt"
        extract_symbol "$FULL_DISASM" "$pp" "$symf"
        if [ -s "$symf" ]; then
          "$PY" "$PYHELPER" scan "$symf" "$label $pp" >> "$OUT_DIR/part_c/spill_scan.txt" 2>/dev/null || true
        else
          echo "$label $pp: no matching symbol in disassembly" >> "$OUT_DIR/part_c/spill_scan.txt"
        fi
      done
    else
      echo "$label: no disassembler (objdump/otool) or python3" >> "$OUT_DIR/part_c/spill_scan.txt"
    fi
  fi
  done
done
if [ -f "$OUT_DIR/part_c/spill_scan.txt" ]; then
  PART_C_TXT="$PART_C_TXT
--- stack-relative memory ops ([sp / [x29]); histogram stack counter tables are intentional stack traffic, not necessarily register spills ---
$(cat "$OUT_DIR/part_c/spill_scan.txt")
"
fi

else
  PART_C_TXT="skipped: --decode-only runs only Part D (decode hotspots)."
  note "$PART_C_TXT"
fi
PART_D_TXT=""

if [ "$DECODE_ONLY" = 1 ] || [ "$INCLUDE_DECODE" = 1 ]; then
note ""
note "== Part D: decode hotspots (8 MiB, 1T, online, phase=decode) =="
mkdir -p "$OUT_DIR/part_d" || { echo "cannot create $OUT_DIR/part_d" >&2; exit 1; }
rm -f "$OUT_DIR/part_d/decode_scan.txt"
if [ "$DECODE_ONLY" = 1 ]; then
  FULL_DISASM="$OUT_DIR/part_d/binary_disasm.txt"
  HAVE_FULL_DISASM=0
  LIB=""
  for cand in "$BUILD_DIR/libact_codec.a" "$BUILD_DIR/lib/libact_codec.a"; do
    [ -f "$cand" ] && LIB="$cand" && break
  done
  if [ "$DISASM" = "otool" ]; then
    otool -tV "$BIN" > "$FULL_DISASM" 2>/dev/null && HAVE_FULL_DISASM=1
    if [ -n "$LIB" ] && ! grep -q '<act_codec::' "$FULL_DISASM" 2>/dev/null; then otool -tV "$LIB" >> "$FULL_DISASM" 2>/dev/null && HAVE_FULL_DISASM=1; fi
  elif [ -n "$DISASM" ]; then
    "$DISASM" -d -C "$BIN" > "$FULL_DISASM" 2>/dev/null && HAVE_FULL_DISASM=1
    if [ -n "$LIB" ] && ! grep -q '<act_codec::' "$FULL_DISASM" 2>/dev/null; then "$DISASM" -d -C "$LIB" >> "$FULL_DISASM" 2>/dev/null && HAVE_FULL_DISASM=1; fi
  fi
  if [ "$HAVE_FULL_DISASM" = 1 ] && [ ! -s "$FULL_DISASM" ]; then HAVE_FULL_DISASM=0; fi
fi

DEC_FP8_LABELS=()
DEC_FP8_FILES=()
fp8_domain_of() {
  local low
  low="$(printf '%s' "$1" | tr 'A-Z' 'a-z')"
  case "$low" in
    *tensor*) echo tensor ;;
    *token*) echo token ;;
    *) echo "" ;;
  esac
}
cache_dir_fp8_subset() {
  # cache_dir_fp8_subset <root> <dst> <tensor|token> : concatenate *.fp8 whose path relative to root names that domain
  "$PY" - "$1" "$2" "$3" "$INPUT_TARGET" <<'PYIN'
import os, sys
root, dst, want, limit = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
def dom(path):
    low = path.lower()
    if "tensor" in low:
        return "tensor"
    if "token" in low:
        return "token"
    return "other"
files = []
for dp, dn, fn in os.walk(root):
    dn.sort()
    for name in sorted(fn):
        if name.endswith(".fp8"):
            f = os.path.join(dp, name)
            if dom(os.path.relpath(f, root)) == want:
                files.append(f)
files.sort()
out = bytearray()
for f in files:
    if len(out) >= limit:
        break
    with open(f, "rb") as fh:
        out += fh.read(limit - len(out))
if not out:
    sys.exit("no %s .fp8 files under %s" % (want, root))
open(dst, "wb").write(bytes(out))
PYIN
}
dir_domains() {
  "$PY" - "$1" <<'PYIN'
import os, sys
root = sys.argv[1]
doms = set()
for dp, dn, fn in os.walk(root):
    for name in fn:
        if name.endswith(".fp8"):
            low = os.path.relpath(os.path.join(dp, name), root).lower()
            if "tensor" in low:
                doms.add("tensor")
            elif "token" in low:
                doms.add("token")
            else:
                doms.add("other")
print(" ".join(sorted(doms)))
PYIN
}
add_fp8_domain() {
  DEC_FP8_LABELS+=("$1")
  DEC_FP8_FILES+=("$2")
}
if [ "$FP8_INPUT_COUNT" -eq 0 ]; then
  add_fp8_domain "E4M3" "$FP8_FILE"
elif [ "$FP8_INPUT_COUNT" -eq 1 ] && [ -d "${FP8_INPUTS[0]}" ]; then
  doms="$(dir_domains "${FP8_INPUTS[0]}")"
  has_tensor=0; has_token=0
  case " $doms " in *" tensor "*) has_tensor=1 ;; esac
  case " $doms " in *" token "*) has_token=1 ;; esac
  if [ "$has_tensor" = 1 ] && [ "$has_token" = 1 ]; then
      for dm in tensor token; do
        dst="$OUT_DIR/inputs/e4m3_decode_${dm}.bin"
        cache_dir_fp8_subset "${FP8_INPUTS[0]}" "$dst" "$dm" || exit 2
        add_fp8_domain "E4M3_per_${dm}" "$dst"
      done
      case " $doms " in
        *" other "*) note "  [note] ${FP8_INPUTS[0]} also has *.fp8 files without tensor/token in the path; they are not in the per-tensor/per-token decode inputs" ;;
      esac
  else
      dm="$(fp8_domain_of "${FP8_INPUTS[0]}")"
      if [ -z "$dm" ]; then dm="$(printf '%s' "$doms" | tr -d ' ')"; fi
      case "$dm" in
        tensor|token) add_fp8_domain "E4M3_per_${dm}" "$FP8_FILE" ;;
        *) add_fp8_domain "E4M3" "$FP8_FILE" ;;
      esac
  fi
else
  di=0
  for src in "${FP8_INPUTS[@]}"; do
    di=$((di + 1))
    dm="$(fp8_domain_of "$src")"
    if [ -n "$dm" ]; then lbl="E4M3_per_${dm}"; else lbl="E4M3_input${di}"; fi
    if [ "$FP8_INPUT_COUNT" -eq 1 ]; then
      add_fp8_domain "$lbl" "$FP8_FILE"
    else
      dst="$OUT_DIR/inputs/e4m3_decode_input${di}.bin"
      if [ -d "$src" ]; then
        cache_dir_fp8 "$src" "$dst" >/dev/null || exit 2
      elif [ -f "$src" ]; then
        cache_copy "$src" "$dst" any || exit 2
      else
        echo "ERROR: --fp8-input is neither a file nor a directory: $src" >&2
        exit 2
      fi
      add_fp8_domain "$lbl" "$dst"
    fi
  done
fi
PART_D_SPECS=("bf16 adacode BF16_AdaCode|$BF16_FILE")
di=0
while [ "$di" -lt "${#DEC_FP8_LABELS[@]}" ]; do
  PART_D_SPECS+=("e4m3 adacode ${DEC_FP8_LABELS[$di]}_AdaCode|${DEC_FP8_FILES[$di]}")
  di=$((di + 1))
done
PART_D_SPECS+=("bf16 pivco BF16_PivCo|$BF16_FILE")
di=0
while [ "$di" -lt "${#DEC_FP8_LABELS[@]}" ]; do
  PART_D_SPECS+=("e4m3 pivco ${DEC_FP8_LABELS[$di]}_PivCo|${DEC_FP8_FILES[$di]}")
  di=$((di + 1))
done

D_SIZE=8388608
[ "$QUICK" = 1 ] && D_SIZE=1048576
for spec in "${PART_D_SPECS[@]}"; do
  dtype="${spec%% *}"; rest="${spec#* }"
  algo="${rest%% *}"; rest="${rest#* }"
  base_label="${rest%%|*}"; inp="${rest#*|}"
  label="${base_label}_online_decode"
  CLI_ARGV=(--dtype "$dtype" --algo "$algo" --mode online --threads 1 --size "$D_SIZE" --input "$inp" --phase decode --no-verify --warmup "$WARMUP" --repeats "$REPEATS" --format csv)
  cli_out="$OUT_DIR/part_d/${label}.cli.csv"
  rec="$OUT_DIR/part_d/${label}.perf.data"
  done_record=0
  if [ "$PERF_MODE" != "none" ] && [ "$QUICK" != 1 ] && [ "$SKIP_RECORD" != 1 ]; then
    ev_arg=""
    [ "$PERF_MODE" = "user" ] && ev_arg="-e cycles:u"
    # shellcheck disable=SC2086
    if perf record -q $ev_arg -o "$rec" -- "$BIN" "${CLI_ARGV[@]}" > "$cli_out" 2> "$OUT_DIR/part_d/${label}.record.stderr"; then
      rep="$OUT_DIR/part_d/${label}.report.txt"
      if perf report --stdio --no-children --percent-limit 0.3 -i "$rec" > "$rep" 2>/dev/null; then
        done_record=1
        PART_D_TXT="$PART_D_TXT
--- $label: perf report (self %, >=0.3%) ---
$(grep -v '^#' "$rep" | grep -v '^[[:space:]]*$' | head -12)
"
        if [ -n "$PY" ]; then
          "$PY" "$PYHELPER" top-syms-decode "$rep" 5 > "$OUT_DIR/part_d/${label}.topsyms.txt" 2>/dev/null || true
          if [ ! -s "$OUT_DIR/part_d/${label}.topsyms.txt" ]; then
            echo "$label: no codec symbol above the report threshold" >> "$OUT_DIR/part_d/decode_scan.txt"
          fi
          idx=0
          while IFS="$(printf '\t')" read -r pct sym; do
            [ -n "$sym" ] || continue
            idx=$((idx + 1))
            ann="$OUT_DIR/part_d/${label}.annotate_${idx}.txt"
            perf annotate --stdio -i "$rec" -s "$sym" > "$ann" 2>/dev/null || true
            "$PY" "$PYHELPER" scan-annotate "$ann" "$label annotate#$idx ${pct}% $sym" >> "$OUT_DIR/part_d/decode_scan.txt" 2>/dev/null || true
          done < "$OUT_DIR/part_d/${label}.topsyms.txt"
        fi
      fi
    fi
  fi
  if [ "$done_record" = 0 ]; then
    "$BIN" "${CLI_ARGV[@]}" > "$cli_out" 2> "$cli_out.stderr" || note "  [warn] $label failed"
    PART_D_TXT="$PART_D_TXT
--- $label: perf record unavailable or skipped; static disassembly fallback ---"
    if [ "$HAVE_FULL_DISASM" = 1 ] && [ -n "$PY" ]; then
      if [ "$algo" = adacode ] && [ "$dtype" = bf16 ]; then
        pats="act_codec::decode_parallel[(] dispatch_decode_block_range"
      elif [ "$algo" = adacode ]; then
        pats='adacode_fp8::.*decode_impl[(] adacode_fp8::.*decode_impl.*operator lane_unpack_range unpack_bits_msb_range'
      elif [ "$dtype" = bf16 ]; then
        pats='pivco_bf16::.*decode_impl[(] pivco_bf16::.*decode_impl.*operator'
      else
        pats='pivco_fp8::.*decode_impl[(] pivco_fp8::.*decode_impl.*operator'
      fi
      if [ "$algo" = pivco ]; then
        pats="$pats (^|_)pivco_decode$ pivco_codec_decode codec_decode_subtree merge_vec_vec_neon merge_cst_vec_neon merge_cst_cst_neon merge_flat_neon vert_merge_neon"
        if [ "$dtype" = bf16 ]; then pats="$pats merge_bf16_const_exp"; else pats="$pats join_e4m3_const_exp"; fi
      fi
      for pp in $pats; do
        symf="$OUT_DIR/part_d/${label}.static.disasm.txt"
        extract_symbol "$FULL_DISASM" "$pp" "$symf"
        if [ -s "$symf" ]; then
          "$PY" "$PYHELPER" scan "$symf" "$label $pp" >> "$OUT_DIR/part_d/decode_scan.txt" 2>/dev/null || true
        else
          echo "$label $pp: no matching symbol in disassembly" >> "$OUT_DIR/part_d/decode_scan.txt"
        fi
      done
    else
      echo "$label: no disassembler (objdump/otool) or python3" >> "$OUT_DIR/part_d/decode_scan.txt"
    fi
  fi
done
if [ -f "$OUT_DIR/part_d/decode_scan.txt" ]; then
  PART_D_TXT="$PART_D_TXT
--- decode hot loops / hot instructions (annotate ranked by sample %; static fallback has no sample %) ---
$(cat "$OUT_DIR/part_d/decode_scan.txt")
"
fi
note "Part D done: ${#PART_D_SPECS[@]} decode labels"
fi

END_TS=$(date +%s)
SUMMARY="$OUT_DIR/SUMMARY.txt"
{
  echo "==================== KUNPENG MICROARCH SUMMARY (copy below) ===================="
  echo "binary=$BIN  git=$(git rev-parse --short HEAD 2>/dev/null || echo N/A)  uname=$(uname -srm 2>/dev/null)"
  echo "warmup=$WARMUP repeats=$REPEATS quick=$QUICK  elapsed=$((END_TS - START_TS))s"
  echo "perf: present=$HAS_PERF paranoid=$PARANOID mode=$PERF_MODE events:$EVENT_REPORT"
  echo "numactl=$HAS_NUMACTL taskset=$HAS_TASKSET disasm=${DISASM:-none}"
  echo "bf16_input=$BF16_PROV"
  echo "fp8_input=$FP8_PROV"
  [ "$INCLUDE_E5M2" = 1 ] && echo "e5m2_input=$E5M2_PROV"
  echo "scope: threads=$THREADS dtypes=$DTYPES phases=encode,decode include_e5m2=$INCLUDE_E5M2 include_4t=$INCLUDE_4T include_numa=$INCLUDE_NUMA; perf runs use --input offline file and --no-verify"
  echo "byte accounting: encode|decode bytes_processed=(warmup+repeats)*raw_bytes (decode pre-encode excluded, <2% at repeats=50); both=2*(warmup+repeats)*raw_bytes"
  echo "elapsed s = script wall clock around each invocation; throughput = codec_bench_cli median (MB/s, 10^6 B/s)"
  echo ""
  echo "[Part A] offline input, AdaCode/PivCo x online/reuse x encode/decode"
  echo "$PART_A_MD"
  echo ""
  echo "[Part B] 8 MiB gaussian 4T: default vs same-NUMA pinning ${BIND_NAME:+($BIND_CMD)}"
  echo "$PART_B_MD"
  echo ""
  echo "[Part C] 8 MiB 1T: AdaCode/PivCo online encode+decode, plus BF16/E4M3 PivCo reuse encode; annotate ranked by sample %"
  echo "$PART_C_TXT"
  if [ "$DECODE_ONLY" = 1 ] || [ "$INCLUDE_DECODE" = 1 ]; then
    echo ""
    echo "[Part D] decode hotspots: 1T online phase=decode; AdaCode/PivCo x BF16 / E4M3 per-tensor / E4M3 per-token; perf record Top-5 + annotate (static disassembly fallback)"
    echo "decode_fp8_domains: ${DEC_FP8_LABELS[*]:-none}  decode_only=$DECODE_ONLY include_decode=$INCLUDE_DECODE"
    echo "$PART_D_TXT"
  fi
  echo "==================== END SUMMARY ===================="
} > "$SUMMARY" 2>&1
cat "$SUMMARY"
note "results: $OUT_DIR"
exit 0
