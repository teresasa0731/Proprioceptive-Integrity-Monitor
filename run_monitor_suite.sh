#!/usr/bin/env bash
set -u

# Run the frozen Pi4 monitor benchmark on multiple recordings.
# Usage:
#   bash run_monitor_suite.sh \
#     normal=data/normal/normal_v3__test__seed4500.npz \
#     clean=data/robustness/demo_obstacle_clean.npz \
#     injection=data/injection/example.npz
#
# The script does not change governor, affinity, or other OS settings.

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK_SCRIPT="$BUNDLE_ROOT/run_pi4_benchmark.sh"
OUTPUT_ROOT="${OUTPUT_ROOT:-$BUNDLE_ROOT/data/benchmark_suite}"

if [ "$#" -eq 0 ]; then
  echo "usage: $0 label=recording.npz [label=recording.npz ...]" >&2
  echo "example:" >&2
  echo "  $0 normal=data/normal/normal_v3__test__seed4500.npz clean=data/robustness/demo_obstacle_clean.npz" >&2
  exit 2
fi

mkdir -p "$OUTPUT_ROOT"
echo "bundle_root=$BUNDLE_ROOT"
echo "output_root=$OUTPUT_ROOT"
echo "runs=${RUNS:-3} monitor_hz=${MONITOR_HZ:-100} deadline_ms=${DEADLINE_MS:-10}"

for spec in "$@"; do
  label="${spec%%=*}"
  input="${spec#*=}"
  if [ -z "$label" ] || [ "$input" = "$spec" ]; then
    echo "invalid dataset specification: $spec" >&2
    echo "expected label=path/to/file.npz" >&2
    exit 2
  fi

  case "$label" in
    *[!A-Za-z0-9_.-]*)
      echo "invalid label '$label'; use letters, numbers, ., _, -" >&2
      exit 2
      ;;
  esac

  if [ ! -f "$input" ]; then
    echo "missing input for $label: $input" >&2
    exit 1
  fi

  output_dir="$OUTPUT_ROOT/$label"
  mkdir -p "$output_dir"
  echo
  echo "===== dataset=$label input=$input ====="
  OUTPUT_DIR="$output_dir" bash "$BENCHMARK_SCRIPT" "$input" || {
    echo "benchmark failed for $label" >&2
    exit 1
  }
done

echo
echo "===== suite complete ====="
find "$OUTPUT_ROOT" -mindepth 2 -maxdepth 2 \
  -name 'monitor_run_*.summary.json' -print | sort
echo "results=$OUTPUT_ROOT"
