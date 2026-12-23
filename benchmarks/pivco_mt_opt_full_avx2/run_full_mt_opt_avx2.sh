#!/bin/bash
# XP: full 7824-tensor measurement, optimized PivCo, PivCo prims fixed to x86_avx2.
# Usage: bash run_full_mt_opt_avx2.sh
set -u
W=/home/leyang/projects/actCpuOffload-pivco
R=$W/benchmarks/pivco_mt_opt_full_avx2
RAW=/home/leyang/projects/actCpuOffload/data/raw/gpu_activation_datasets
EXP_CPP=ae10c903c3411489661884afbecf2f29c8c9a718520c8bccc349784657cdfcb4
EXP_HPP=7ff4a57d8fa8c4879b7f3ea889985ecd207727e2061cf260160e246a4644a1ac
BIN=$R/build/compare_saved_tensors_mt_opt_full_avx2
LOG=$R/logs/run_full.log
cd "$W" || exit 9

check_hashes() {
  local tag=$1
  local c h
  c=$(sha256sum native/src/pivco_bf16.cpp | cut -d' ' -f1)
  h=$(sha256sum native/include/act_codec/pivco_bf16.hpp | cut -d' ' -f1)
  echo "hash_check[$tag] $(date '+%F %T %Z') cpp=$c hpp=$h" | tee -a "$LOG"
  sha256sum native/src/pivco_bf16.cpp native/include/act_codec/pivco_bf16.hpp native/src/adacode.cpp native/include/act_codec/adacode.hpp "$BIN" > "$R/meta/hashes_$tag.txt"
  if [ "$c" != "$EXP_CPP" ] || [ "$h" != "$EXP_HPP" ]; then
    echo "STOP: source hash changed at $tag; not mixing versions" | tee -a "$LOG"
    return 1
  fi
  return 0
}

echo "start $(date '+%F %T %Z')" >> "$LOG"
uptime >> "$LOG"
git rev-parse --abbrev-ref HEAD >> "$LOG"; git rev-parse --short HEAD >> "$LOG"
lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core' >> "$LOG"
check_hashes before || exit 10
for m in Qwen3-1.7B opt-1.3b granite-3.1-1b-a400m-base; do
  if [ -e "$R/raw/$m.mt_opt_avx2.jsonl" ]; then echo "STOP: raw/$m.mt_opt_avx2.jsonl exists" | tee -a "$LOG"; exit 11; fi
done

rc_all=0
for m in Qwen3-1.7B opt-1.3b granite-3.1-1b-a400m-base; do
  check_hashes "before_$m" || exit 10
  echo "=== $m ===" >> "$LOG"; uptime >> "$LOG"
  "$BIN" "$m" "$RAW/$m/saved" "$R/raw/$m.mt_opt_avx2.jsonl" x86_avx2 - 1 5 >> "$LOG" 2>&1
  rc=$?
  echo "exit=$rc end $(date '+%F %T %Z') lines=$(wc -l < "$R/raw/$m.mt_opt_avx2.jsonl")" >> "$LOG"
  [ $rc -ne 0 ] && rc_all=$rc
done
check_hashes after || exit 10
uptime >> "$LOG"
echo "FULL_DONE rc_all=$rc_all $(date '+%F %T %Z')" >> "$LOG"
exit $rc_all
