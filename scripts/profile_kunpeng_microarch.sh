#!/usr/bin/env bash
# profile_kunpeng_microarch.sh
# Kunpeng-920 (ARMv8.2, 192 cores / 8 NUMA, Ubuntu 22.04, g++ 11.4.0) one-shot microarch profile.
# Zero intrusion: only runs an existing codec_bench_cli build. On macOS it degrades to
# timing-only + objdump/otool disassembly, which is useful for flow validation.
#
# Usage:
#   bash scripts/profile_kunpeng_microarch.sh [options]
#   bash scripts/profile_kunpeng_microarch.sh --build-dir native/build-arm64 --out-dir /tmp/kp_out --quick
#
# Options (same-name environment variables also work):
#   --build-dir DIR   build dir (BUILD_DIR, default native/build-kunpeng)
#   --out-dir DIR     output dir (OUT_DIR, default benchmarks/kunpeng_microarch_out)
#   --warmup N        codec_bench_cli --warmup (WARMUP, default 2)
#   --repeats N       codec_bench_cli --repeats (REPEATS, default 8)
#   --quick           warmup=1 repeats=2, Part A only 1 MiB, skip perf record
#   --skip-record     skip perf record in Part C
#   --parse-perf F    parse one perf stat -x, file and print JSON (self test)
#   -h | --help
#
# Byte accounting: codec_bench_cli has no encode-only / decode-only switch. One invocation
# (single dtype/algo/mode/threads) runs warmup x (encode+decode), then repeats encodes,
# then repeats decodes. Codec calls covered by perf = 2*(warmup+repeats), so
# bytes_processed = 2*(warmup+repeats)*raw_bytes.
# cycles/byte and instructions/byte use bytes_processed as denominator. perf counters also
# include process startup, synthetic data generation and reuse fit_prior; larger repeats
# shrink that fixed share. Throughput columns are codec_bench_cli's own enc_MB/s and
# dec_MB/s (raw bytes / median time, 10^6 B/s).

set -u
LC_ALL=C
export LC_ALL

BUILD_DIR="${BUILD_DIR:-native/build-kunpeng}"
OUT_DIR="${OUT_DIR:-benchmarks/kunpeng_microarch_out}"
WARMUP="${WARMUP:-2}"
REPEATS="${REPEATS:-8}"
QUICK=0
SKIP_RECORD=0
PARSE_ONLY=""

usage() { sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; }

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
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$QUICK" = 1 ]; then WARMUP=1; REPEATS=2; fi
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
    "branches": ["branches", "branch-instructions"],
    "branch_misses": ["branch-misses"],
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
        p = parse_perf(perf_file) if perf_file and os.path.exists(perf_file) else dict((k, None) for k in ALIASES)
        p.setdefault("elapsed_s", None)
        c = read_cli_csv(cli_file)
        raw = int(float(c.get("raw_bytes") or size))
        passes = 2 * (meta["warmup"] + meta["repeats"])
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
        grp = "%s %s %s %s %sT" % ("BF16" if dtype == "bf16" else dtype.upper(),
                                   "AdaCode" if algo == "adacode" else "PivCo",
                                   size_label(size), mode, threads)
        cfg = "gaussian, warmup=%d repeats=%d, bytes=%dx%d" % (meta["warmup"], meta["repeats"], passes, raw)
        row = [grp, cfg, fmt(enc, 1), fmt(dec, 1), fmt(p.get("elapsed_s"), 3), fmt(ipc),
               fmt(cpb, 3), fmt(ipb, 3), fmt(l1), fmt(llc), fmt(br),
               fmt(p.get("ctx"), 0), fmt(p.get("migrations"), 0), ok]
        rows_md.append(row)
        rows_csv.append([tag] + row + [byts])
    header = ["实验组", "配置说明", "enc MB/s", "dec MB/s", "perf elapsed s", "IPC", "cycles/byte",
              "instr/byte", "L1d miss %", "LLC miss %", "branch miss %", "ctx-switch", "cpu-migr", "roundtrip"]
    md = md_table(header, rows_md)
    with open(os.path.join(out_dir, "part_a_summary.md"), "w") as fh:
        nl = chr(10)
        fh.write("# Part A: perf stat microarch metrics" + nl + nl + "bytes_processed = 2*(warmup+repeats)*raw_bytes (each warmup does encode+decode, then repeats encodes + repeats decodes)." + nl + "Throughput is codec_bench_cli median; IPC / cycles/byte come from perf stat over the whole process. N/A = event unavailable." + nl + nl + md + nl)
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
                                     "AdaCode" if algo == "adacode" else "PivCo", mode)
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

def top_syms(path, n):
    syms = []
    for line in open(path, errors="replace"):
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"\s*([\d.]+)%\s+(.*)$", line)
        if not m:
            continue
        cols = re.split(r"\s{2,}", m.group(2).strip())
        sym = re.sub(r"^\[[.kguH]\]\s*", "", cols[-1]).strip()
        if sym and sym not in syms:
            syms.append(sym)
        if len(syms) >= n:
            break
    return syms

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
for cand in "$BUILD_DIR/codec_bench_cli" "$BUILD_DIR/tools/codec_bench_cli" "$BUILD_DIR/bench/codec_bench_cli" "$BUILD_DIR/Release/codec_bench_cli"; do
  if [ -x "$cand" ]; then BIN="$cand"; break; fi
done
if [ -z "$BIN" ]; then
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

mkdir -p "$OUT_DIR/part_a" "$OUT_DIR/part_b" "$OUT_DIR/part_c" || { echo "cannot create output dir $OUT_DIR" >&2; exit 1; }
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
  for ev in cycles instructions L1-dcache-loads L1-dcache-load-misses LLC-loads LLC-load-misses branches branch-misses; do
    e="${ev}${PERF_SUFFIX}"
    if probe_ok "$e"; then
      EVENTS="${EVENTS:+$EVENTS,}$e"; EVENT_REPORT="$EVENT_REPORT $e=ok"
    else
      EVENT_REPORT="$EVENT_REPORT $e=unavailable"
    fi
  done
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

CLI_ARGS=""
run_cli() {
  # run_cli <stdout_file> <perf_file>
  local out="$1"; local pf="$2"
  if [ "$PERF_MODE" != "none" ]; then
    # shellcheck disable=SC2086
    perf stat -x, -e "$EVENTS" -o "$pf" -- "$BIN" $CLI_ARGS > "$out" 2> "$out.stderr"
  else
    # shellcheck disable=SC2086
    "$BIN" $CLI_ARGS > "$out" 2> "$out.stderr"
  fi
}

note ""
note "== Part A: perf stat / timing =="
MAN_A="$OUT_DIR/part_a/manifest.tsv"
: > "$MAN_A"
if [ "$QUICK" = 1 ]; then SIZES="1048576"; else SIZES="1048576 8388608"; fi
A_FAIL=0
for size in $SIZES; do
  for dtype in bf16 e4m3 e5m2; do
    for algo in adacode pivco; do
      for mode in online reuse; do
        for th in 1 4; do
          tag="${dtype}_${algo}_${mode}_${th}T_${size}"
          cli_out="$OUT_DIR/part_a/${tag}.cli.csv"
          perf_out="$OUT_DIR/part_a/${tag}.perf.csv"
          CLI_ARGS="--dtype $dtype --algo $algo --mode $mode --threads $th --size $size --dist gaussian --warmup $WARMUP --repeats $REPEATS --format csv"
          if ! run_cli "$cli_out" "$perf_out"; then
            note "  [warn] $tag failed, see $cli_out.stderr"
            A_FAIL=$((A_FAIL + 1))
          fi
          pf="$perf_out"; [ -f "$perf_out" ] || pf=""
          printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$dtype" "$algo" "$mode" "$th" "$size" "$pf" "$cli_out" >> "$MAN_A"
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

note ""
note "== Part B: NUMA / pinning =="
MAN_B="$OUT_DIR/part_b/manifest.tsv"
: > "$MAN_B"
BIND_NAME=""
BIND_CMD=""
if [ "$HAS_NUMACTL" = 1 ] && numactl --cpunodebind=0 --membind=0 true >/dev/null 2>&1; then
  BIND_NAME="numactl-node0"; BIND_CMD="numactl --cpunodebind=0 --membind=0"
elif [ "$HAS_TASKSET" = 1 ] && taskset -c 0-3 true >/dev/null 2>&1; then
  BIND_NAME="taskset-0-3"; BIND_CMD="taskset -c 0-3"
fi
PART_B_MD=""
if [ -z "$BIND_NAME" ]; then
  PART_B_MD="skipped: neither numactl nor taskset is usable (e.g. macOS); no same-NUMA pinning comparison."
  note "$PART_B_MD"
else
  note "pinning: $BIND_CMD"
  for dtype in bf16 e4m3; do
    for algo in adacode pivco; do
      for mode in online reuse; do
        for bind in default "$BIND_NAME"; do
          tag="${dtype}_${algo}_${mode}_4T_8388608_${bind}"
          cli_out="$OUT_DIR/part_b/${tag}.cli.csv"
          CLI_ARGS="--dtype $dtype --algo $algo --mode $mode --threads 4 --size 8388608 --dist gaussian --warmup $WARMUP --repeats $REPEATS --format csv"
          if [ "$bind" = default ]; then
            # shellcheck disable=SC2086
            "$BIN" $CLI_ARGS > "$cli_out" 2> "$cli_out.stderr" || note "  [warn] $tag failed"
          else
            # shellcheck disable=SC2086
            $BIND_CMD "$BIN" $CLI_ARGS > "$cli_out" 2> "$cli_out.stderr" || note "  [warn] $tag failed"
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

note ""
note "== Part C: hotspots and disassembly =="
PART_C_TXT=""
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

for spec in "bf16 adacode BF16_AdaCode_online" "e4m3 adacode E4M3FN_AdaCode_online" "e4m3 pivco E4M3FN_PivCo_online"; do
  # shellcheck disable=SC2086
  set -- $spec
  dtype="$1"; algo="$2"; label="$3"
  CLI_ARGS="--dtype $dtype --algo $algo --mode online --threads 1 --size 8388608 --dist gaussian --warmup $WARMUP --repeats $REPEATS --format csv"
  cli_out="$OUT_DIR/part_c/${label}.cli.csv"
  rec="$OUT_DIR/part_c/${label}.perf.data"
  done_record=0
  if [ "$PERF_MODE" != "none" ] && [ "$QUICK" != 1 ] && [ "$SKIP_RECORD" != 1 ]; then
    ev_arg=""
    [ "$PERF_MODE" = "user" ] && ev_arg="-e cycles:u"
    # shellcheck disable=SC2086
    if perf record -q $ev_arg -o "$rec" -- "$BIN" $CLI_ARGS > "$cli_out" 2> "$OUT_DIR/part_c/${label}.record.stderr"; then
      rep="$OUT_DIR/part_c/${label}.report.txt"
      if perf report --stdio --no-children --percent-limit 2 -i "$rec" > "$rep" 2>/dev/null; then
        done_record=1
        PART_C_TXT="$PART_C_TXT
--- $label: perf report (top, >=2%) ---
$(grep -v '^#' "$rep" | grep -v '^[[:space:]]*$' | head -12)
"
        if [ -n "$PY" ]; then
          "$PY" "$PYHELPER" top-syms "$rep" 2 > "$OUT_DIR/part_c/${label}.topsyms.txt" 2>/dev/null || true
          idx=0
          while IFS= read -r sym; do
            [ -n "$sym" ] || continue
            idx=$((idx + 1))
            ann="$OUT_DIR/part_c/${label}.annotate_${idx}.txt"
            perf annotate --stdio -i "$rec" -s "$sym" > "$ann" 2>/dev/null || true
            "$PY" "$PYHELPER" scan "$ann" "$label annotate#$idx" >> "$OUT_DIR/part_c/spill_scan.txt" 2>/dev/null || true
          done < "$OUT_DIR/part_c/${label}.topsyms.txt"
        fi
      fi
    fi
  fi
  if [ "$done_record" = 0 ]; then
    # shellcheck disable=SC2086
    "$BIN" $CLI_ARGS > "$cli_out" 2> "$cli_out.stderr" || note "  [warn] $label failed"
    PART_C_TXT="$PART_C_TXT
--- $label: perf record unavailable or skipped; static disassembly fallback ---"
    if [ "$HAVE_FULL_DISASM" = 1 ] && [ -n "$PY" ]; then
      if [ "$algo" = adacode ] && [ "$dtype" = bf16 ]; then
        pats="^act_codec::compute_exponent_histogram"
      elif [ "$algo" = adacode ]; then
        # *_neon templates are usually inlined into (encode|decode)_block_fused / decode_impl.
        pats="encode_block_fused adacode_fp8::.*decode_impl"
      else
        pats="pivco_fp8::.*encode_impl pivco_fp8::.*decode_impl"
      fi
      for p in $pats; do
        symf="$OUT_DIR/part_c/${label}.${p}.disasm.txt"
        extract_symbol "$FULL_DISASM" "$p" "$symf"
        if [ -s "$symf" ]; then
          "$PY" "$PYHELPER" scan "$symf" "$label $p" >> "$OUT_DIR/part_c/spill_scan.txt" 2>/dev/null || true
        else
          echo "$label $p: no matching symbol in disassembly" >> "$OUT_DIR/part_c/spill_scan.txt"
        fi
      done
    else
      echo "$label: no disassembler (objdump/otool) or python3" >> "$OUT_DIR/part_c/spill_scan.txt"
    fi
  fi
done
if [ -f "$OUT_DIR/part_c/spill_scan.txt" ]; then
  PART_C_TXT="$PART_C_TXT
--- stack-relative memory ops ([sp / [x29]); histogram stack counter tables are intentional stack traffic, not necessarily register spills ---
$(cat "$OUT_DIR/part_c/spill_scan.txt")
"
fi

END_TS=$(date +%s)
SUMMARY="$OUT_DIR/SUMMARY.txt"
{
  echo "==================== KUNPENG MICROARCH SUMMARY (copy below) ===================="
  echo "binary=$BIN  git=$(git rev-parse --short HEAD 2>/dev/null || echo N/A)  uname=$(uname -srm 2>/dev/null)"
  echo "warmup=$WARMUP repeats=$REPEATS quick=$QUICK  elapsed=$((END_TS - START_TS))s"
  echo "perf: present=$HAS_PERF paranoid=$PARANOID mode=$PERF_MODE events:$EVENT_REPORT"
  echo "numactl=$HAS_NUMACTL taskset=$HAS_TASKSET disasm=${DISASM:-none}"
  echo "byte accounting: bytes_processed = 2*(warmup+repeats)*raw_bytes; throughput = codec_bench_cli median (MB/s, 10^6 B/s)"
  echo ""
  echo "[Part A] gaussian, BF16/E4M3FN/E5M2 x AdaCode/PivCo x online/reuse x 1T/4T"
  echo "$PART_A_MD"
  echo ""
  echo "[Part B] 8 MiB gaussian 4T: default vs same-NUMA pinning ${BIND_NAME:+($BIND_CMD)}"
  echo "$PART_B_MD"
  echo ""
  echo "[Part C] 8 MiB gaussian 1T online hotspots / disassembly"
  echo "$PART_C_TXT"
  echo "==================== END SUMMARY ===================="
} > "$SUMMARY" 2>&1
cat "$SUMMARY"
note "results: $OUT_DIR"
exit 0
