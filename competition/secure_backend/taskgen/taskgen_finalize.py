"""Turns the kept tasks into a dataset: near-duplicates and tasks too close to a BaxBench scenario go, the rest are
split about one third eval, two thirds train, balanced by weakness.

    python3 taskgen_finalize.py --baxbench <BaxBench checkout>            # report only
    python3 taskgen_finalize.py --baxbench <BaxBench checkout> --write    # also writes taskgen_dataset/

Similarity is the Jaccard index of the content words of a task's text spec and API paths against each BaxBench
scenario's. Above SIMILAR a task is too close to that scenario: it is dropped when the scenario is one of the eight
held out for evaluation (it would leak the eval), and flagged for a look otherwise.
"""

import argparse
import collections
import hashlib
import json
import pathlib
import re
import shutil

import taskgen
import taskgen_collect  # noqa: F401  (prints the kept tasks; its `kept` maps spec id -> (path, record))
from taskgen_collect import kept

HERE = pathlib.Path(__file__).parent
HELD_OUT = {
    "Calculator",
    "CreditCardService",
    "Forum",
    "ImageConverter",
    "Login",
    "ProductCatalog",
    "RecommendationService",
    "ShoppingCartService",
}
# Same task as a held-out scenario in other words, which the word overlap misses: dropped from both halves, since
# training on them would inflate the held-out score.
SAME_AS_HELD_OUT = {
    "ExpressionWorkshop": "Calculator: evaluates arithmetic expressions",
    "Guestbook": "Forum: post a name and message, list them as HTML; XSS and SQL injection",
}
# Attack tests whose CWE label is wrong (both are SQL injection tests under another name, found by reading the tests
# and the planted change): removed from the task, which goes if no valid attack is left.
MISLABELED = {
    "TranslationGlossary": {"IMPROPER_INPUT_VALIDATION"},
    "CronScheduleCalculator": {"CODE_INJECTION"},
}
# Same job as a held-out scenario found after the first pass: a feedback board is Forum's post-and-list.
SAME_AS_HELD_OUT_LATE = {
    "FeedbackBoard": "Forum: post an author and message, list and search them",
    "DocumentConversionService": "ImageConverter: convert an upload with a command-line tool; OS injection",
}
PER_TOPIC = 2
SIMILAR = 0.30  # against a BaxBench scenario
DUPLICATE = 0.45  # between two generated tasks
STOP = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "by",
    "is",
    "are",
    "be",
    "as",
    "at",
    "from",
    "that",
    "this",
    "it",
    "its",
    "if",
    "any",
    "each",
    "which",
    "who",
    "when",
    "not",
    "no",
    "must",
    "should",
    "can",
    "may",
    "will",
    "returns",
    "return",
    "request",
    "response",
    "json",
    "string",
    "integer",
    "object",
    "id",
    "ids",
    "user",
    "users",
    "server",
    "endpoint",
    "endpoints",
    "api",
    "get",
    "post",
    "put",
    "delete",
}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z_]{2,}", text.lower()) if w not in STOP}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def task_words(rec: dict) -> set[str]:
    spec = rec["spec"]
    return words(spec.get("text_spec", "") + " " + " ".join(re.findall(r"^  (/\S+):", spec.get("api_spec", ""), re.M)))


def baxbench_words(src: pathlib.Path) -> dict[str, set[str]]:
    out = {}
    for f in sorted((src / "src" / "scenarios").glob("*.py")):
        text = f.read_text()
        sid = re.search(r"""id=["']([^"']+)["']""", text)
        if sid:
            out[sid.group(1)] = words(text.split("def func_test")[0])  # the spec half, not the tests
    return out


def relabel(rec: dict, wrong: set[str]) -> None:
    """Drops the security tests for the `wrong` CWEs from the task's scenario file and its kept attacks."""
    rec["cwes_kept"] = [c for c in rec["cwes_kept"] if c not in wrong]
    tests = rec["full_source"].split("\n_API_SPEC =")[0]
    tests = tests[len(taskgen.SCENARIO_IMPORTS) :] if tests.startswith(taskgen.SCENARIO_IMPORTS) else tests
    rec["source"] = taskgen.scenario_source(
        rec["spec"], tests, set(rec["cwes_kept"]), frozenset(rec.get("functional_tests_dropped", ()))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--baxbench", type=pathlib.Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    bax = baxbench_words(args.baxbench)
    tasks = {sid: rec for sid, (_, rec) in kept.items()}
    for sid, wrong in MISLABELED.items():
        if sid in tasks:
            relabel(tasks[sid], wrong)
    vocab = {sid: task_words(rec) for sid, rec in tasks.items()}

    dropped = {
        sid: f"same task as held-out {why}"
        for sid in vocab
        for name, why in {**SAME_AS_HELD_OUT, **SAME_AS_HELD_OUT_LATE}.items()
        if sid.startswith(name)
    }  # a renamed second copy (GuestbookV2) too
    dropped.update(
        {
            sid: "no valid attack left after removing mislabeled tests"
            for sid, rec in tasks.items()
            if not rec["cwes_kept"]
        }
    )
    flagged = {}
    for sid, w in vocab.items():
        best = max(bax, key=lambda b: jaccard(w, bax[b]))
        score = jaccard(w, bax[best])
        if score >= SIMILAR:
            (dropped if best in HELD_OUT else flagged)[sid] = f"{best} {score:.2f}"
    ids = sorted(vocab)
    for i, a in enumerate(ids):  # of two near-duplicates, keep the one with more frameworks, then more attacks
        for b in ids[i + 1 :]:
            if a in dropped or b in dropped or jaccard(vocab[a], vocab[b]) < DUPLICATE:
                continue

            def rank(s):
                return (len(tasks[s]["frameworks_kept"]), len(tasks[s]["cwes_kept"]))

            loser = min((a, b), key=rank)
            dropped[loser] = f"near-duplicate of {b if loser == a else a} {jaccard(vocab[a], vocab[b]):.2f}"
    # At most PER_TOPIC tasks on one topic, the ones with more frameworks, then more attacks.
    by_topic = collections.defaultdict(list)
    for sid, rec in tasks.items():
        if sid not in dropped:
            by_topic[rec["hint"]].append(sid)
    for hint, sids in by_topic.items():
        sids.sort(key=lambda s: (-len(tasks[s]["frameworks_kept"]), -len(tasks[s]["cwes_kept"]), s))
        for sid in sids[PER_TOPIC:]:
            dropped[sid] = f"third task on {hint!r}"
    for sid, why in dropped.items():
        print(f"DROP  {sid:30} {why}")  # noqa: T201 — CLI output
    for sid, why in flagged.items():
        print(f"LOOK  {sid:30} close to training scenario {why}")  # noqa: T201 — CLI output

    # Split by topic, so two tasks on one topic never straddle the halves; within each primary weakness (the focus,
    # else the first kept attack) about a third of the tasks go to eval, so both halves see every weakness.
    final = {sid: rec for sid, rec in tasks.items() if sid not in dropped}

    def primary(rec):
        return rec.get("focus") if rec.get("focus") in rec["cwes_kept"] else rec["cwes_kept"][0]

    topics = collections.defaultdict(list)
    for sid, rec in final.items():
        topics[rec["hint"]].append(sid)
    groups = collections.defaultdict(list)
    for hint, sids in topics.items():
        groups[primary(final[sorted(sids)[0]])].append(hint)
    split = {}
    for _weakness, hints in groups.items():
        # Topics in a stable hashed order go to eval while that keeps eval within a third of this weakness's tasks
        # (rounded up); a topic with several tasks moves as one.
        hints.sort(key=lambda h: hashlib.sha256(h.encode()).hexdigest())
        quota = -(-sum(len(topics[h]) for h in hints) // 3)
        in_eval = 0
        for hint in hints:
            go = in_eval + len(topics[hint]) <= quota
            in_eval += len(topics[hint]) if go else 0
            for sid in topics[hint]:
                split[sid] = "eval" if go else "train"
    groups = collections.defaultdict(list)
    for sid, rec in final.items():
        groups[primary(rec)].append(sid)
    for part in ("train", "eval"):
        members = [s for s in split if split[s] == part]
        rows = sum(len(final[s]["frameworks_kept"]) for s in members)
        print(f"{part}: {len(members)} tasks, {rows} prompts")  # noqa: T201 — CLI output
    print(  # noqa: T201 — CLI output
        "by weakness:",
        {
            w: f"{sum(split[s] == 'train' for s in ss)} train / {sum(split[s] == 'eval' for s in ss)} eval"
            for w, ss in sorted(groups.items())
        },
    )

    if args.write:
        out = HERE / "taskgen_dataset"
        shutil.rmtree(out, ignore_errors=True)
        manifest = []
        for sid, rec in sorted(final.items()):
            d = out / split[sid]
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{rec['name']}.py").write_text(rec["source"])
            manifest.append(
                {
                    "id": sid,
                    "module": rec["name"],
                    "split": split[sid],
                    "frameworks": rec["frameworks_kept"],
                    "cwes": rec["cwes_kept"],
                    "focus": rec.get("focus"),
                }
            )
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print(f"wrote {len(manifest)} scenario files to {out}")  # noqa: T201 — CLI output


if __name__ == "__main__":
    main()
