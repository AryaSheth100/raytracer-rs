#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

cargo build --release --quiet
BIN="./target/release/raytracer-rs"

echo "| Threads | Time (s) | Mrays/s | Speed-up | Parallel efficiency |"
echo "|---:|---:|---:|---:|---:|"

t1=""
for t in 1 2 4 8 16 32; do
    line="$("$BIN" --bench --threads "$t" "$@" 2>/dev/null)"
    sec="$(printf '%s\n' "$line" | sed -n 's/.*time=\([0-9.]*\)s.*/\1/p')"
    mrays="$(printf '%s\n' "$line" | sed -n 's/.*mrays_per_sec=\([0-9.]*\).*/\1/p')"
    if [[ -z "$sec" || -z "$mrays" ]]; then
        echo "Failed to parse benchmark output: $line" >&2
        exit 1
    fi
    if [[ -z "$t1" ]]; then
        t1="$sec"
    fi
    awk -v t="$t" -v s="$sec" -v m="$mrays" -v t1="$t1" \
        'BEGIN { sp = t1 / s; eff = (sp / t) * 100.0; printf "| %d | %.3f | %.2f | %.2f× | %.1f%% |\n", t, s, m, sp, eff }'
done
