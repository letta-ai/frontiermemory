#!/usr/bin/env python3
"""Export post-process (11-27, disclosed; generic, never chosen by task): a lesson consolidated from episodes of kind K
must be reachable from K's topic file. The exporter files a lesson by its own bracketed label, so a lesson titled by the
specific request ("[<one customer> contract workflow] ...") lands in its own small file that only INDEX.md lists,
while the kind file the front page names ("workplace API workflow task") holds the episodes. For every topic file, this
adds, under its title, pointers to the lesson sections in OTHER files whose cited source sessions (tNNNN) overlap the
episodes this file cites (>= 3 shared, or >= half of the lesson's). Nothing else changes.
usage: link_lessons.py SRC_MEMORY_DIR DST_MEMORY_DIR"""
import re, sys, shutil
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists(): shutil.rmtree(dst)
shutil.copytree(src, dst)
LESSON = re.compile(r"differently|rejected (\d+|N) times|\(table\)|had in common|what to try", re.I)
T = re.compile(r"\bt\d{4}\b")
files = {p: p.read_text() for p in sorted((dst / "topics").glob("*.md"))}
def sections(text):
    parts = re.split(r"(?m)^### ", text)
    return [("### " + s.split("\n", 1)[0], re.split(r"(?m)^## ", s)[0]) for s in parts[1:]]   # 12-01: a section ends at the next ## too
lessons = []  # (file, title, cites)
ep_cites = {}
for p, text in files.items():
    ec = set()
    for head, body in sections(text):
        c = set(T.findall(body))
        if LESSON.search(head): lessons.append((p, head[4:].strip(), c, "### " + body))
        else: ec |= c
    ep_cites[p] = ec
added = 0
for p, text in files.items():
    links = []
    for lp, title, lc, sec in lessons:
        if lp == p or not lc: continue
        ov = len(ep_cites[p] & lc)
        if ov >= 3 or ov >= max(1, len(lc) / 2): links.append((ov, title, lp, sec))
    if not links: continue
    links.sort(key=lambda x: (-x[0], x[1]))
    seen, uniq = set(), []
    for ov, t, lp, sec in links:
        if (t, lp) in seen: continue
        seen.add((t, lp)); uniq.append((ov, t, lp, sec))
    uniq = uniq[:12]
    if len(uniq) <= 3:  # few: inline, saving the hop (each stays in its own file too)
        block = "## Lessons for these requests (copied here from the file named under each)\n\n" + \
                "".join(f"{sec.rstrip()}\n(kept in topics/{lp.name})\n\n" for ov, t, lp, sec in uniq)
    else:
        block = "## Lessons for these requests, kept in other files (open the one whose title matches your request)\n" + \
                "".join(f"- {t}: topics/{lp.name}\n" for ov, t, lp, sec in uniq) + "\n"
    lines = text.split("\n")
    i = 1
    while i < len(lines) and (not lines[i].strip() or lines[i].startswith("Also labelled")): i += 1
    p.write_text("\n".join(lines[:i]) + "\n" + block + "\n".join(lines[i:]))
    added += 1
print(f"lessons {len(lessons)}; topic files given pointers: {added}")
