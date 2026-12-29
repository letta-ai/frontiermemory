#!/bin/bash
# Store -> memory folder: export f's exporter, the open line, link_lessons, build_fg, build_h, split_topics.
# CONTAINER FORK of the scout's tools/export_h.sh (12-01): same steps in the same order; paths are arguments, the
# tools are this script's neighbours, and the benchmark's check-memory (vendor code, not installed here) is replaced by
# check_memory_lite.py. The task's own verifier runs the real format check.
# Usage: export_h.sh STORE OUTDIR [BUILD_LOG]   (BUILD_LOG: the run's build.log; without it, no checklist blocks)
set -eu
T="$(cd "$(dirname "$0")" && pwd)"
ST=$1; OUT=$2; W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT  # never leave the work dir behind, on success or failure
python3 -I "$T/export_memory_f.py" "$ST" "$W/f/memory" >/dev/null
python3 -I - "$W/f/memory/MEMORY.md" <<'PY'
import sys
p=sys.argv[1]; L=open(p).read().split('\n')
i=next((k for k,l in enumerate(L) if l.startswith('Where a lesson says propose or ask')),None)
if i is None: print('WARN export_h: open-line anchor missing, line not added',file=sys.stderr)
else: L.insert(i+1,'Before you act, find your task kind under "By kind of task" below and open its file.')
open(p,'w').write('\n'.join(L))
PY
python3 -I "$T/link_lessons.py" "$W/f/memory" "$W/fl/memory" >/dev/null
python3 -I "$T/build_fg.py" "$W/fl/memory" "$W/fg/memory" >/dev/null
rm -rf "$W/h"
python3 -I "$T/build_h.py" "$W/fg/memory" "$W/h/memory" --store "$ST" ${3:+--build-log "$3"}
python3 -I "$T/split_topics.py" "$W/h/memory"
if python3 -I "$T/check_memory_lite.py" "$W/h/memory"; then echo "check ok"; else echo "CHECK FAILED: $W/h/memory" >&2; exit 1; fi
mkdir -p "$OUT"
find "$OUT" -mindepth 1 -delete
cp -R "$W/h/memory/." "$OUT/"
rm -rf "$W"
