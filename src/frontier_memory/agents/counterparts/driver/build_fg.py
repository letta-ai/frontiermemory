#!/usr/bin/env python3
"""Export fg-linked (11-27, the f+g combine), as built by hand at 17:40, now reproducible.
Input: an f-open-linked export (export_memory.py + the open line + link_lessons.py). Output: the same page with by-kind lines
without their counts (as many as fit) and an "Every other topic file" name block, so every topic file is named on MEMORY.md.
Usage: build_fg.py SRC_MEMORY_DIR DST_MEMORY_DIR"""
import os, re, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
if os.path.exists(dst): shutil.rmtree(dst)
shutil.copytree(src, dst)
p = f"{dst}/MEMORY.md"
L = open(p).read().split('\n')
s = next((k for k, l in enumerate(L) if l.startswith('## By kind of task')), None)
if s is None or not os.path.isdir(f"{dst}/topics"):   # no topics: nothing to name, page kept (12-01: never raise)
    print('WARN build_fg: no "By kind of task" section or no topics/: page kept', file=sys.stderr); sys.exit(0)
end = next((k for k, l in enumerate(L) if k > s and (l.startswith('## ') or not l.strip())), len(L))
e = next((k for k in range(s + 1, end) if L[k].startswith('- …and')), None)   # the overflow line, if any
kinds = [re.sub(r' \(\d+ lessons, \d+ procedures\)', '', l) for l in L[s+1:(e if e is not None else end)]]
if e is None: e = end - 1                              # no overflow line: L[e+1:] starts right after the list
allt = sorted(f[:-3] for f in os.listdir(f"{dst}/topics") if f.endswith('.md'))
def build(keep):
    named = {m.group(1) for k in keep if (m := re.search(r'topics/(.+?)\.md', k))}
    rest = [t for t in allt if t not in named]
    blk = ['## Every other topic file (topics/<name>.md), by name: open the ones whose words match your task', ', '.join(rest)]
    return L[:s+1] + keep + [''] + blk + L[e+1:]
keep = list(kinds)
while True:
    out = build(keep); txt = '\n'.join(out)
    if len(txt.encode()) <= 24800 and len(out) <= 200: break
    if not keep: break   # even no kind lines don't fit: write what there is (check-memory will say)
    keep.pop()
open(p, 'w').write(txt)
print('topics', len(allt), 'kinds kept', len(keep), 'of', len(kinds), 'bytes', len(txt.encode()), 'lines', len(out))
