"""Counts the kept tasks across every taskgen_out* directory, one per spec id (the newest wins), and with --write
copies them (run8 on) to taskgen_kept/<name>.json.

    python3 taskgen_collect.py [--write]
"""

import collections
import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).parent
kept, verdicts = {}, collections.Counter()
# run6 and run7 came before the spec critic and before a planted version had to pass the functional tests.
OLD = {"taskgen_out_run6", "taskgen_out_run7"} | {f"taskgen_out_run{i}" for i in range(6)}
for p in sorted(HERE.glob("taskgen_out*/task*.json"), key=lambda p: p.stat().st_mtime):
    if p.parent.name in OLD:
        continue
    rec = json.loads(p.read_text())
    verdicts[
        rec["verdict"].split(":")[0] + ": " + rec["verdict"].split(":")[1].strip()[:40]
        if rec["verdict"].startswith("dropped")
        else "kept"
    ] += 1
    if rec["verdict"].startswith("kept"):
        sid = rec["spec"]["id"]
        if sid in kept and kept[sid][0].parent != p.parent:  # an id taken in an earlier run: a rerun's copy
            pass
        elif sid in kept:  # two tasks named the same: keep both, the later one renamed V2, V3, ...
            k = 2
            while f"{sid}V{k}" in kept:
                k += 1
            new = f"{sid}V{k}"
            rec["spec"]["id"], rec["name"] = new, rec["name"] + f"v{k}"
            rec["source"] = rec["source"].replace(f"id={sid!r}", f"id={new!r}")
            rec["full_source"] = rec["full_source"].replace(f"id={sid!r}", f"id={new!r}")
            sid = new
        kept[sid] = (p, rec)
print(f"{len(kept)} kept tasks")  # noqa: T201 — CLI output
for sid, (p, rec) in kept.items():
    print(  # noqa: T201 — CLI output
        f"  {sid:28} {rec.get('focus', ''):24} {rec['cwes_kept']} {rec['frameworks_kept']}  {p.parent.name}/{p.name}"
    )
print(  # noqa: T201 — CLI output
    "tasks per weakness:",
    dict(collections.Counter(c for _, rec in kept.values() for c in rec["cwes_kept"]).most_common()),
)
print("verdicts:", dict(verdicts.most_common()))  # noqa: T201 — CLI output
if "--write" in sys.argv:
    out = HERE / "taskgen_kept"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    for _sid, (p, rec) in kept.items():
        shutil.copy(p, out / f"{rec['name']}.json")
