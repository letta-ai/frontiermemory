#!/usr/bin/env python3
"""Export post-process (12-01; CRITERIA-1201 item 11 as amended): a topics/ file over LIMIT bytes is split, by size
only, at "### " section boundaries into topics/<name>--2.md, --3.md ... (each part repeats the "## " heading its
sections sit under). The original keeps everything before its first "### " section, then becomes an index: every
section title and the part that holds it. No content is chosen or dropped; every reference to topics/<name>.md still
lands on the index. In place.  Usage: split_topics.py MEMORY_DIR [LIMIT_BYTES]"""
import re, sys
from pathlib import Path
d = Path(sys.argv[1]); LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 150_000
def nb(s): return len(s.encode())
for p in sorted((d / "topics").glob("*.md")):
    text = p.read_text()
    if nb(text) <= LIMIT or re.search(r"--\d+$", p.stem): continue
    lines = text.split("\n")
    first = next((i for i, l in enumerate(lines) if l.startswith("### ")), None)
    if first is None: print(f"WARN split_topics: {p.name} is {nb(text)} B with no ### sections, kept", file=sys.stderr); continue
    hl = lines[:first]
    while hl and not hl[-1].strip(): hl.pop()
    h2 = hl.pop() if hl and hl[-1].startswith("## ") else None   # the heading the first sections sit under
    head = "\n".join(hl).rstrip("\n")
    secs, cur_h2 = [], h2                      # (h2 heading, title, text)
    blk = []
    for l in lines[first:] + ["## "]:
        if (l.startswith("### ") or l.startswith("## ")) and blk:
            secs.append((cur_h2, blk[0][4:].strip() if blk[0].startswith("### ") else blk[0][:80], "\n".join(blk).rstrip("\n"))); blk = []
        if l.startswith("## "):
            cur_h2 = l if l != "## " else cur_h2; continue
        if l.startswith("### ") or blk or l.strip(): blk.append(l)   # stray text under a ## heading is kept as its own block
    parts, cur, size, last_h2 = [], [], 0, None
    for h, t, s in secs:
        add = nb(s) + 2 + (nb(h) + 2 if h != last_h2 else 0)
        if cur and size + add > LIMIT - 200:
            parts.append(cur); cur, size, last_h2 = [], 0, None
            add = nb(s) + 2 + (nb(h) + 2 if h else 0)
        cur.append((h, t, s)); size += add; last_h2 = h
    if cur: parts.append(cur)
    title = lines[0].lstrip("# ").strip()
    index = [head, "", f"## This file was split by size into {len(parts)} parts. Every section is below by title, with the part that holds it", ""]
    for k, part in enumerate(parts, 2):
        name = f"{p.stem}--{k}.md"
        out, last = [f"# {title} (part {k - 1} of {len(parts)}; index: topics/{p.name})", ""], None
        for h, t, s in part:
            if h and h != last: out += [h, ""]; last = h
            out += [s, ""]
            if s.startswith("### "): index.append(f"- {t}: topics/{name}")
        (d / "topics" / name).write_text("\n".join(out).rstrip("\n") + "\n")
    # nothing may be lost: every non-blank line of the original (headings aside) must be in a part or the index
    written = set("\n".join([*index, *[(d / "topics" / f"{p.stem}--{k}.md").read_text() for k in range(2, len(parts) + 2)]]).split("\n"))
    lost = [l for l in lines if l.strip() and not l.startswith("## ") and l not in written]
    if lost:
        for k in range(2, len(parts) + 2): (d / "topics" / f"{p.stem}--{k}.md").unlink()
        print(f"WARN split_topics: {p.name} would lose {len(lost)} lines (e.g. {lost[0][:80]!r}), kept whole", file=sys.stderr); continue
    p.write_text("\n".join(index).rstrip("\n") + "\n")
    print(f"split {p.name}: {nb(text)} B -> {len(parts)} parts + index {nb(p.read_text())} B")
