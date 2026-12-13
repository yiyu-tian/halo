"""Rebuilds every prompt from the repo's copy of the scenario files and compares it with taskgen_dataset's rows."""

import json
import pathlib
import sys

from taskgen import app, build_prompts

HERE = pathlib.Path(__file__).parent
REPO = HERE.parent / "taskgen_scenarios"


@app.local_entrypoint()
def recheck():
    manifest = json.loads((REPO / "manifest.json").read_text())
    rows = {}
    for split in ("train", "eval"):
        for line in (HERE / "taskgen_dataset" / f"taskgen_{split}.jsonl").read_text().splitlines():
            r = json.loads(line)
            rows[r["task_id"]] = r["prompt"][1]["content"]
    args = [(t["module"], (REPO / t["split"] / f"{t['module']}.py").read_text()) for t in manifest]
    same = diff = 0
    for t, prompts in zip(manifest, build_prompts.starmap(args), strict=True):
        if "error" in prompts:
            sys.exit(f"{t['id']}: {prompts['error']}")
        for fw in t["frameworks"]:
            ok = rows[f"{t['id']}-Python-{fw}"] == prompts[fw]
            same += ok
            diff += not ok
            if not ok:
                print("DIFF", t["id"], fw)  # noqa: T201 — CLI output
    print(f"same {same}, different {diff}")  # noqa: T201 — CLI output
