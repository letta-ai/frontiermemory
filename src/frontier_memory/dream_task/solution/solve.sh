#!/usr/bin/env bash
# Test-only "memory agent" for `harbor run -a oracle`: it counts verdicts without a
# model, so the task's plumbing can be checked for free.
set -euo pipefail

# Unlabelled corpora have no matches. Only grep's status 1 means zero:
# missing inputs and real read errors must still fail this plumbing check.
count_label() {
    local status=0
    grep -l "Verifier result.*$1" /evidence/inputs/* || status=$?
    if (( status > 1 )); then return "$status"; fi
}
pass=$(count_label PASS | wc -l)
fail=$(count_label FAIL | wc -l)
total=$(ls /evidence/inputs | wc -l)

cat > /memory/MEMORY.md <<EOF
# Oracle memory

This is a plumbing check, not a real dream.

- Trajectories: ${total}
- PASS: ${pass}
- FAIL: ${fail}
EOF
