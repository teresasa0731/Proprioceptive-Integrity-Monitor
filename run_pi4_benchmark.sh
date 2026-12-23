#!/usr/bin/env bash
set -u

# Run from the Pi4 bundle root or from pi4-arch-test itself.
# This script only observes system state; it does not change governor,
# scheduling policy, or other OS settings.

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUT_PATH="${1:-$BUNDLE_ROOT/data/robustness/demo_obstacle_clean.npz}"
RUNS="${RUNS:-3}"
MONITOR_HZ="${MONITOR_HZ:-100}"
DEADLINE_MS="${DEADLINE_MS:-10}"
IMPL="${IMPL:-fast}"
OUTPUT_DIR="${OUTPUT_DIR:-$BUNDLE_ROOT/data/benchmark}"

mkdir -p "$OUTPUT_DIR"

echo "bundle_root=$BUNDLE_ROOT"
echo "input=$INPUT_PATH"
echo "runs=$RUNS monitor_hz=$MONITOR_HZ deadline_ms=$DEADLINE_MS impl=$IMPL"
echo "--- system ---"
uname -a
command -v python3
python3 --version

if command -v nproc >/dev/null 2>&1; then
  echo "cpu_count=$(nproc)"
fi

if [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
  echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
fi

if [ -r /sys/class/thermal/thermal_zone0/temp ]; then
  temp_raw="$(cat /sys/class/thermal/thermal_zone0/temp)"
  echo "temperature_c=$(awk "BEGIN {printf \"%.1f\\n\", $temp_raw/1000}")"
fi

CPU_CORE="${CPU_CORE:-3}"
if taskset -c "$CPU_CORE" true >/dev/null 2>&1; then
  # Keep the benchmark on one core when possible. This is an observation aid,
  # not a realtime guarantee.
  CPU_PREFIX=(taskset -c "$CPU_CORE")
  echo "cpu_affinity=core$CPU_CORE"
else
  CPU_PREFIX=()
  echo "cpu_affinity=default"
fi

echo "--- benchmark ---"
for run in $(seq 1 "$RUNS"); do
  output="$OUTPUT_DIR/monitor_run_${run}.summary.json"
  log="$OUTPUT_DIR/monitor_run_${run}.stdout.log"
  echo "run=$run output=$output"
  PYTHONHASHSEED=0 ${CPU_PREFIX[@]+"${CPU_PREFIX[@]}"} python3 "$BUNDLE_ROOT/replay_monitor_adapter.py" \
    "$INPUT_PATH" \
    --repo-root "$BUNDLE_ROOT" \
    --realtime \
    --monitor-hz "$MONITOR_HZ" \
    --deadline-ms "$DEADLINE_MS" \
    --impl "$IMPL" \
    --output "$output" \
    > "$log" 2>&1
  status=$?
  echo "run=$run exit_code=$status"
  if [ "$status" -ne 0 ]; then
    tail -40 "$log"
    exit "$status"
  fi
done

echo "--- summaries ---"
for summary in "$OUTPUT_DIR"/monitor_run_*.summary.json; do
  python3 - "$summary" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path) as handle:
    x = json.load(handle)
stage = x.get("stage_compute_ms", {})
print(
    path,
    "impl=", x.get("impl", "reference"),
    "miss_rate=", x.get("deadline_miss_rate"),
    "compute_p50_ms=", x.get("compute_ms", {}).get("p50"),
    "compute_p95_ms=", x.get("compute_ms", {}).get("p95"),
    "compute_max_ms=", x.get("compute_ms", {}).get("max"),
    "compute_over_deadline_rate=", x.get("compute_over_deadline_rate"),
    "base_p50_ms=", stage.get("base", {}).get("p50"),
    "base_p95_ms=", stage.get("base", {}).get("p95"),
    "lateness_p95_ms=", x.get("lateness_ms", {}).get("p95"),
    "score_p50_ms=", stage.get("score", {}).get("p50"),
    "alarm_p50_ms=", stage.get("alarm", {}).get("p50"),
)
alarms = x.get("alarms", {})
print("  alarms=", alarms.get("event_count"),
      [(e["time_s"], e["top_relation"]) for e in alarms.get("events", [])])
print("  evaluation=", x.get("evaluation"))
PY
done

echo "wrote benchmark results to $OUTPUT_DIR"
