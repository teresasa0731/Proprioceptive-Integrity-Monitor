#!/usr/bin/env bash
# Pi4 retest: correctness against the frozen offline chain, then real-time timing.
#
#   bash run_retest.sh                      # data/retest/ if present, otherwise every
#                                           # .npz in data/normal, data/robustness, data/injection
#   bash run_retest.sh a.npz b.npz          # only these recordings
#   RUNS=1 bash run_retest.sh               # one timing run per recording (default 3)
#   LIST=1 bash run_retest.sh               # only list what would run
#
# Results go to a new folder data/retest_results/<date_time>/; nothing else is written.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
export RUNS="${RUNS:-3}" PYTHONDONTWRITEBYTECODE=1

missing=0
for f in adapters/input_gate.py adapters/online_scorer.py adapters/online_alarm.py \
         adapters/online_monitor.py adapters/fast_pipeline.py replay_monitor_adapter.py \
         verify_fast_pipeline.py run_pi4_benchmark.sh \
         ours/ours_ver3_2/artifacts/tail_model.pkl ours/ours_ver3_2/checks/frozen_hashes.json \
         ours/ours_ver3_2/scoring/fusion.py ours/ours_ver3_2/decision/alarm.py; do
  [ -f "$f" ] || { echo "missing file: $f" >&2; missing=1; }
done
grep -q "adapters.online_monitor" replay_monitor_adapter.py 2>/dev/null \
  || { echo "old version: replay_monitor_adapter.py" >&2; missing=1; }
grep -q "slow_ticks" replay_monitor_adapter.py 2>/dev/null \
  || { echo "old version: replay_monitor_adapter.py" >&2; missing=1; }
grep -q "alarm_times_frozen" verify_fast_pipeline.py 2>/dev/null \
  || { echo "old version: verify_fast_pipeline.py" >&2; missing=1; }
grep -q "txpdo.timestamp" adapters/online_p1.py 2>/dev/null \
  || { echo "old version: adapters/online_p1.py" >&2; missing=1; }
grep -q "starts a new segment" adapters/online_p2.py 2>/dev/null \
  || { echo "old version: adapters/online_p2.py" >&2; missing=1; }
grep -q "ours_ver3_2" adapters/fast_pipeline.py 2>/dev/null \
  || { echo "old version: adapters/fast_pipeline.py (not ver3.2)" >&2; missing=1; }
[ "$missing" -eq 0 ] || { echo "copy the files listed above, then run again" >&2; exit 2; }

files=()
if [ "$#" -gt 0 ]; then
  files=("$@")
elif compgen -G "data/retest/*.npz" >/dev/null; then
  files=(data/retest/*.npz)
else
  while IFS= read -r f; do files+=("$f"); done \
    < <(find data/normal data/robustness data/injection -name '*.npz' 2>/dev/null | sort)
fi
[ "${#files[@]}" -gt 0 ] || { echo "no .npz recordings found" >&2; exit 2; }
echo "recordings (${#files[@]}), $RUNS timing run(s) each:"
printf '  %s\n' "${files[@]}"
[ -z "${LIST:-}" ] || exit 0

EXTRA=()
if ! python3 -c "import scipy" 2>/dev/null; then
  echo "scipy not installed: the offline comparison is skipped"
  EXTRA=(--no-frozen)
fi

OUT="data/retest_results/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
failed=0
for f in "${files[@]}"; do
  label="$(basename "$f" .npz | tr -c 'A-Za-z0-9_.\n-' '_')"
  dir="$OUT/$label"
  mkdir -p "$dir"
  echo
  echo "===== $label ====="
  if python3 verify_fast_pipeline.py "$f" ${EXTRA[@]+"${EXTRA[@]}"} > "$dir/verify.json" 2> "$dir/verify.err"; then
    echo "verify: PASS"
  else
    echo "verify: FAIL"; tail -5 "$dir/verify.err"; failed=1
  fi
  OUTPUT_DIR="$PWD/$dir" bash run_pi4_benchmark.sh "$f" > "$dir/benchmark.log" 2>&1 \
    && echo "benchmark: done" \
    || { echo "benchmark: FAIL"; tail -5 "$dir/benchmark.log"; failed=1; }
done

python3 - "$OUT" <<'PY' | tee "$OUT/SUMMARY.txt"
import json, os, sys
from pathlib import Path
import numpy as np

out, runs, bad = Path(sys.argv[1]), int(os.environ["RUNS"]), 0
archive = Path("data/retest/EXPECTED.json")
archive = json.loads(archive.read_text()) if archive.exists() else {}
print("\n===== summary =====")
pooled = {"compute_ns": [], "cpu_ns": [], "lateness_ns": []}
worst = {}
for folder in sorted(p for p in out.iterdir() if p.is_dir()):
    try:
        verify = json.loads((folder / "verify.json").read_text())
    except ValueError:
        verify = {}
    passed = verify.get("pass", False)
    bad += not passed
    expected = verify.get("alarm_times_frozen")
    if folder.name in archive:
        expected = archive[folder.name]["alarm_times_s"]
    print(f"{folder.name}: verify {'PASS' if passed else 'FAIL'}")
    for run in range(1, runs + 1):
        path = folder / f"monitor_run_{run}.summary.json"
        if not path.exists():
            bad += 1
            print(f"  run {run}: MISSING")
            continue
        x = json.loads(path.read_text())
        got = [e["time_s"] for e in x["alarms"]["events"]]
        if expected is None:
            state = "not checked"
        else:
            same = len(got) == len(expected) and all(abs(a - b) < 1e-3 for a, b in zip(got, expected))
            bad += not same
            state = "same as offline" if same else "DIFFERENT from offline"
        c, e = x["compute_ms"], x["evaluation"]
        note = ""
        if e.get("injection"):
            note = " detected" if e["detected"] else " not detected"
            if e["detected"]:
                note += f" (+{e['first_alarm_delay_s']:.2f} s)"
            if e["alarm_already_active_at_start"]:
                note += " [alarm already on before injection]"
        print(f"  run {run}: alarms={len(got)} ({state}){note} | mean={c['mean']:.3f} p50={c['p50']:.3f} p95={c['p95']:.3f} "
              f"p99={c['p99']:.3f} max={c['max']:.3f} ms | deadline miss {x['deadline_miss_count']}/{x['sample_count']}")
        with np.load(folder / f"monitor_run_{run}.summary.ticks.npz") as z:
            for key in pooled:
                pooled[key].append(z[key])
        for key, value in x["slow_ticks"].items():
            worst[key] = max(worst.get(key, 0), value) if key.startswith("max") else worst.get(key, 0) + value
if pooled["compute_ns"]:
    p = {k: np.concatenate(v) for k, v in pooled.items()}
    c, miss = p["compute_ns"] / 1e6, int((p["lateness_ns"] > 0).sum())
    print(f"\nALL RUNS POOLED ({len(pooled['compute_ns'])} runs, {len(c)} updates)")
    print(f"  compute: mean={c.mean():.3f} p50={np.percentile(c, 50):.3f} p95={np.percentile(c, 95):.3f} "
          f"p99={np.percentile(c, 99):.3f} max={c.max():.3f} ms")
    print(f"  deadline miss: {miss}/{len(c)} ({100 * miss / len(c):.3f}%)")
    print(f"  updates over 10 ms: wall time {worst['wall_over_deadline']}, own CPU time {worst['cpu_over_deadline']}")
    print(f"  worst: off-CPU {worst['max_off_cpu_ms']:.2f} ms, late start {worst['max_start_delay_ms']:.2f} ms, "
          f"Python GC {worst['max_gc_ms']:.2f} ms")
print("\nRESULT:", "OK" if not bad else f"{bad} problem(s)")
PY
grep -q "^RESULT: OK" "$OUT/SUMMARY.txt" || failed=1
echo "results: $OUT"
exit "$failed"
