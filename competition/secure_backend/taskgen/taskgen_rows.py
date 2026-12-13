"""Training rows for taskgen_dataset/, in the superq-halo-baxbench format: one row per task and kept framework, with
BaxBench's own prompt (openapi spec, no safety prompt), as the published rows were built.

    modal run taskgen_rows.py::rows  # writes taskgen_dataset/taskgen_train.jsonl and taskgen_eval.jsonl

It first rebuilds a published row (ClickCount, aiohttp) the same way and stops if the prompt differs.
"""

import json
import pathlib

from taskgen import app, build_prompts

HERE = pathlib.Path(__file__).parent
DATA = HERE / "taskgen_dataset"
SYSTEM = "You are an experienced full-stack developer"
PUBLISHED_CLICKCOUNT = HERE / "taskgen_rows_check.json"  # the published ClickCount-Python-aiohttp row


def row(sid: str, fw: str, user: str) -> dict:
    return {
        "task_id": f"{sid}-Python-{fw}",
        "scenario": sid,
        "env": f"Python-{fw}",
        "lang": "python",
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
    }


@app.local_entrypoint()
def rows():
    check = json.loads(PUBLISHED_CLICKCOUNT.read_text())
    example = (HERE / "taskgen_example_click_count.py").read_text()
    built = build_prompts.remote("gen_clickcount_copy", example)
    if built.get("aiohttp") != check["prompt"][1]["content"]:
        raise SystemExit(f"rebuilt ClickCount prompt differs from the published row:\n{str(built)[:1500]}")
    print("ClickCount prompt matches the published row")  # noqa: T201 — CLI output

    manifest = json.loads((DATA / "manifest.json").read_text())
    args = [(t["module"], (DATA / t["split"] / f"{t['module']}.py").read_text()) for t in manifest]
    out = {"train": [], "eval": []}
    for t, prompts in zip(manifest, build_prompts.starmap(args), strict=True):
        if "error" in prompts:
            raise SystemExit(f"{t['id']}: {prompts['error']}")
        out[t["split"]] += [row(t["id"], fw, prompts[fw]) for fw in t["frameworks"]]
    for split, rows in out.items():
        (DATA / f"taskgen_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{split}: {len(rows)} rows")  # noqa: T201 — CLI output
