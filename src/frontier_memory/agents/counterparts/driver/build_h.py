"""Export h, generic (12-01; its criteria were written before any run).
For every person section on MEMORY.md ("## <name>: how they want work done"): a checklist of the person's per-area
standing rules (the lead sentence of each sub-rule, deterministic, deduped), then those rules' bodies without case
lists while the page has room, and one pointer to the person's file for everything else.
A per-area rule = a live preference tagged "standing" in the person's file whose memory was written by a person-group
consolidation session (read from the run's build.log). No names, titles or keywords in code. Never raises on a
missing anchor: a person with no such rule, or a page with no room, keeps the exporter's section (WARN to stderr).
Usage: build_h.py SRC_MEMORY_DIR DST_MEMORY_DIR [--store STORE_DIR] [--build-log BUILD_LOG]"""
import argparse, os, re, shutil, sqlite3, sys

MAX_BYTES, MAX_LINES = 24_800, 200          # the page cap build_fg.py fills to
ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--store"); ap.add_argument("--build-log")
a = ap.parse_args()
if os.path.exists(a.dst): shutil.rmtree(a.dst)
shutil.copytree(a.src, a.dst)
def warn(m): print(f"WARN build_h: {m}", file=sys.stderr)
page = open(f"{a.dst}/MEMORY.md").read().split('\n')

# --- which sessions were person-group consolidation sessions, and which memory came from which session
person_sessions = set()
if a.build_log and os.path.exists(a.build_log):
    person_sessions = set(re.findall(r"\b(c\d{3}) person '", open(a.build_log).read()))
origin = {}
if a.store and person_sessions and not os.path.exists(f"{a.store}/counterparts.sqlite"):
    warn(f"no counterparts.sqlite in {a.store}: no checklist blocks"); person_sessions = set()
if a.store and person_sessions:
    con = sqlite3.connect(f"file:{a.store}/counterparts.sqlite?mode=ro", uri=True)
    origin = dict(con.execute("select id, origin_session from memories"))
    con.close()
if not person_sessions: warn("no build log or no person sessions in it: no checklist blocks")

# --- people on the page, their files, and name variants merged by a leading-word-prefix rule
PSEC = re.compile(r'^## (.+): how they want work done')
secs_at = [(i, PSEC.match(l).group(1)) for i, l in enumerate(page) if PSEC.match(l)]
pfile = {}
idx = open(f"{a.dst}/INDEX.md").read().split('\n') if os.path.exists(f"{a.dst}/INDEX.md") else []
for l in page + idx:
    m = re.match(r'- \*\*(.+?)\*\*: .*\[\d+ preferences: (people/[^\]]+\.md)\]', l)
    if m: pfile[m.group(1)] = m.group(2)
def words(n): return re.sub(r'[^\w\s-]', '', n.lower()).split()
names = [n for _, n in secs_at]
into = {}
for n in names:
    longer = [o for o in names if o != n and len(words(o)) > len(words(n)) and words(o)[:len(words(n))] == words(n)]
    if len(longer) == 1: into[n] = longer[0]
groups = {}
for n in names:
    groups.setdefault(into.get(n, n), []).append(n)

# --- a person file's live preferences: (title, mem id, standing?, body)
def live_prefs(path):
    if not os.path.exists(path): warn(f"missing {path}"); return []
    t = open(path).read()
    t = re.split(r'\n## Earlier ', t)[0]             # live part only: never a replaced body or profile
    out = []
    for s in re.split(r'\n(?=### )', t):
        if not s.startswith('### '): continue
        head, _, rest = s.partition('\n')
        meta, _, body = rest.partition('\n')
        mid = re.search(r'\b(mem_[0-9a-f]+)\)', meta)
        if not mid: continue
        out.append((head[4:].strip(), mid.group(1), 'standing rule' in meta, body.strip('\n')))
    return out

CASE = re.compile(r"^\s*- (\d{4}-\d\d-\d\d|[\w.-]+( [\w.-]+)? \d{4}-\d\d-\d\d)\b|\bt\d{4}\b|^\s*(- )?(Cases|Sources|Related|Earlier)\b|^\s*\(\d{4}-\d\d-\d\d;|^\s*- [^:\"]{0,40}\((\d{4}-)?\d\d-\d\d")
def sentences(x):
    out, depth, start, q = [], 0, 0, 0
    for i, ch in enumerate(x):
        if ch == '(': depth += 1
        elif ch == ')': depth = max(0, depth - 1)
        elif ch == '"': q ^= 1
        elif ch in '.!?' and depth == 0 and not q and (i + 1 == len(x) or x[i+1] == ' '):
            if re.search(r'\b(e\.g|i\.e|etc|vs)$', x[start:i]): continue
            out.append(x[start:i+1].strip()); start = i + 1
    if x[start:].strip(): out.append(x[start:].strip())
    return out
HOW = re.compile(r'(?i)\b(put|place|use|run|make|keep|give|include|update|write|add)\b')
def lead(line):
    x = re.sub(r'^\s*(\d+\.|-)\s*', '', line).strip()
    x = re.sub(r'\s*\((?:table:? )?mem_[0-9a-f]+[^)]*\)', '', x)
    ss = sentences(x)
    if not ss: return x
    out, i = ss[0], 1
    if len(out.split()) <= 6 and len(ss) > i: out += ' ' + ss[i]; i += 1          # a bare label: take its sentence
    if '"' in out and len(ss) > i and HOW.search(ss[i]): out += ' ' + ss[i]      # the person's words + how
    return out if len(out) <= 320 else out[:317].rsplit(' ', 1)[0] + '…'
STOP = set('that this with when from them they your what only have does every each into must just than then there their'.split())
def keyset(s): return {w[:5] for w in re.findall(r'[a-z]{4,}', s.lower()) if w not in STOP}
def bare(title): return re.sub(r'^\[[^\]]*\]\s*|\s*\[[^\]]*\]$', '', title).strip()
def label(title):
    t = re.sub(r'(?i)^standing rules?:?\s*|:?\s*standing rules?\b.*$', '', bare(title)).strip() or bare(title)
    t = re.split(r' vs |,| and | → |:', t)[0].strip()
    return ' '.join(t.split()[:2]).lower()

def block_for(display, files, rules, n_other):
    items, bodies, title_only = [], [], []          # items: [keyset, text]
    for title, mid, body in rules:
        keep, lab, before = [], label(title), len(items)
        for bl in body.split('\n'):
            if '|' in bl: keep.append(bl); continue      # tables are the rule, keep whole
            if CASE.search(bl): continue
            keep.append(bl)
            if re.match(r'^\s*(\d+\.|-)\s+\S', bl) and not bl.startswith('  '):
                ld = lead(bl); w = keyset(ld[:90])
                if not w: continue
                hit = next((it for it in items if it[0] and len(w & it[0]) / min(len(w), len(it[0])) >= 0.5), None)
                if hit is None: items.append([w, f"[{lab}] {ld}"])
                elif '"' in ld and '"' not in hit[1]: hit[1] = f"[{lab}] {ld}"   # keep the variant with the person's words
        title_only.append(len(items) == before)
        if len(items) == before:                         # a rule with no sub-rules: its title is the item, deduped
            ld = bare(title); w = keyset(ld[:90])
            if not any(it[0] and w and len(w & it[0]) / min(len(w), len(it[0])) >= 0.5 for it in items):
                items.append([w, f"[{lab}] {ld}"])
        used = [it[1].split('] ', 1)[1] for it in items]
        def adds(b):   # a body line the checklist already carries whole adds nothing
            x = re.sub(r'^\s*(\d+\.|-)\s*', '', b).strip(); x = re.sub(r'\s*\((?:table:? )?mem_[0-9a-f]+[^)]*\)', '', x)
            return not any(len(x) <= len(u) + 3 and x[:40] == u[:40] for u in used)
        bodies.append([f"**{bare(title)}** ({mid})"] + [b for b in keep if b.strip() and adds(b)])
    # criterion 13: a title-only rule's body goes first, so its content reaches the page before the room runs out
    bodies = [b for b, t in zip(bodies, title_only) if t] + [b for b, t in zip(bodies, title_only) if not t]
    fl = ', '.join(files)
    head = [f"## {display}: what to do on every task (checklist first, then each rule in full)",
            f"These are {display}'s standing rules, one per area. Check each one before you finish:"]
    head += [f"{i+1}. {it[1]}" for i, it in enumerate(items)]
    tail = ["", f"- {display}'s other preferences and rulings ({n_other}, many for one project or feature): {fl} (grep your project or feature name).", ""]
    return head, bodies, tail, len(items)

# --- build each group's block, replacing its sections; checklists always, bodies while the page has room
spans = {}
for i, n in secs_at:
    e = next((j for j in range(i + 1, len(page)) if page[j].startswith('## ')), len(page))
    spans[n] = (i, e)
built, stats = {}, []
for main, members in groups.items():
    files = [pfile[n] for n in members if n in pfile]
    rules, n_other = [], 0
    for f in files:
        for title, mid, standing, body in live_prefs(f"{a.dst}/{f}"):
            if standing and origin.get(mid) in person_sessions: rules.append((title, mid, body))
            else: n_other += 1
    if not rules:
        if person_sessions: stats.append(f"{main}: 0 per-area rules, section kept")
        continue
    built[main] = (block_for(main, files, rules, n_other), members)

def assemble(choice):   # choice: {main: number of bodies kept}
    starts = {spans[n][0]: (n, main) for main, (_, ms) in built.items() for n in ms}
    out, i = [], 0
    while i < len(page):
        if i in starts:
            n, main = starts[i]
            if n == main:
                (head, bodies, tail, _), members = built[main]
                k = choice[main]
                out += head
                if k: out += ["", f"Each rule in full (case lists and sources: {', '.join(pfile[m] for m in members if m in pfile)}):", ""]
                out += [l for b in bodies[:k] for l in b + [""]]
                if k < len(bodies):
                    n_left = len(bodies) - k
                    out += [f"- {'The other ' if k else ''}{n_left} rule{'s' if n_left > 1 else ''} in full in {', '.join(pfile[m] for m in members if m in pfile)}: " + '; '.join(b[0].split('** (')[0].strip('*') for b in bodies[k:])]
                out += tail
            i = spans[n][1]; continue
        out.append(page[i]); i += 1
    return out
def fits(ls): t = '\n'.join(ls); return len(t.encode()) <= MAX_BYTES and len(ls) <= MAX_LINES
choice = {m: 0 for m in built}
while built and not fits(assemble(choice)):
    last = list(built)[-1]; warn(f"checklists overflow the page: {last}'s section kept as exported")
    del built[last]; del choice[last]
for m in built:                                      # bodies, in page order of the people, while they fit
    while choice[m] < len(built[m][0][1]):
        choice[m] += 1
        if not fits(assemble(choice)): choice[m] -= 1; break
out = assemble(choice) if built else page
done_files = {pfile[n] for _, ms in built.values() for n in ms if n in pfile}
if person_sessions and os.path.isdir(f"{a.dst}/people"):
    for f in sorted(os.listdir(f"{a.dst}/people")):
        n_c = sum(1 for _, mid, st, _ in live_prefs(f"{a.dst}/people/{f}") if st and origin.get(mid) in person_sessions)
        if n_c and f"people/{f}" not in done_files:
            warn(f"people/{f} has {n_c} per-area rules but no checklist block on MEMORY.md (no section there)")
open(f"{a.dst}/MEMORY.md", 'w').write('\n'.join(out))
for m, ((_, bodies, _, n), ms) in built.items():
    stats.append(f"{m} (from {', '.join(ms)}): rules {len(bodies)} checklist {n} bodies {choice[m]}")
print('; '.join(stats) or 'no checklist blocks', '| bytes', len('\n'.join(out).encode()), 'lines', len(out))
