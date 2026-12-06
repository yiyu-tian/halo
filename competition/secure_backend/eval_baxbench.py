"""Scores a model on held-out BaxBench Python tasks: it writes each app, then BaxBench's own functional and security
tests run against it on this machine (``baxbench_runner.py``), no Docker and no Modal. Reports BaxBench's metrics:
``pass@1`` (every functional test passed), ``sec_pass@1`` (passed and no security test found a CWE) and the share of
passing apps that are insecure.

    python -m competition.secure_backend.eval_baxbench --model unsloth/gpt-oss-20b-BF16 \
        --data data/superq-baxbench/heldout-python.jsonl --seeds 0 1 2 --output-dir eval/base

Generation runs against a vLLM (or any OpenAI-compatible) server at ``--base-url``, default ``$VLLM_SERVER_URL``, or,
with neither, in this process with transformers (``--adapter`` adds a LoRA adapter). Each seed writes ``completions.jsonl``, ``results.jsonl`` and ``summary.json`` under
``<output-dir>/seed<N>``; a rerun resumes from them. BaxBench's source (``--baxbench-src``, else its pinned commit) and
each framework's packages at BaxBench's pinned versions are fetched once into ``~/.cache/superq``; the app sees only
those packages ahead of the image's own.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections import Counter

from competition.secure_backend.baxbench_requirements import FRAMEWORK_REQUIREMENTS, TEST_REQUIREMENTS

BAXBENCH_COMMIT = "de885cd93d561682e203a5a0d57c33b08aac6f5e"  # as modal_grader.py
BAXBENCH_TARBALL = f"https://codeload.github.com/logic-star-ai/baxbench/tar.gz/{BAXBENCH_COMMIT}"
RUNNER = pathlib.Path(__file__).with_name("baxbench_runner.py")
# The template training forces (the stage-2 config's chat_template), so every path renders the prompt one way.
CHAT_TEMPLATE = pathlib.Path(__file__).resolve().parents[2] / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
CODE_BLOCK = re.compile(r"<CODE>(.+?)</CODE>", re.DOTALL)  # as environment.py, which imports Modal
FINAL_CHANNEL = "<|channel|>final<|message|>"
FINAL_END = ("<|return|>", "<|end|>")
FRAMEWORK_MODULES = {"Flask": "flask", "FastAPI": "fastapi", "aiohttp": "aiohttp"}
CACHE = pathlib.Path.home() / ".cache" / "superq"
GRADE_TIMEOUT_SECONDS = 900


def extract_code(response: str | None) -> str | None:
    match = CODE_BLOCK.search(response or "")
    return (match.group(1).strip() or None) if match else None


def read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def append_jsonl(path: pathlib.Path, row: dict) -> None:
    with path.open("a") as out:
        out.write(json.dumps(row) + "\n")


def baxbench_src(given: pathlib.Path | None) -> pathlib.Path:
    if given:
        return given
    target = CACHE / f"baxbench-{BAXBENCH_COMMIT[:12]}"
    if not (target / "src" / "scenarios").is_dir():
        sys.stderr.write(f"fetching BaxBench {BAXBENCH_COMMIT[:12]} into {target}\n")
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = pathlib.Path(tempfile.mkdtemp(dir=target.parent))
        with (
            urllib.request.urlopen(BAXBENCH_TARBALL, timeout=120) as response,
            tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz") as archive,
        ):
            archive.extractall(staging, filter="data")
        shutil.rmtree(target, ignore_errors=True)
        next(staging.iterdir()).rename(target)
        shutil.rmtree(staging, ignore_errors=True)
    return target / "src"


def pinned_packages(name: str, requirements: list[str]) -> pathlib.Path:
    """A directory holding ``requirements``, installed once with uv (else pip), for a PYTHONPATH."""
    target = CACHE / f"packages-{name}-{hashlib.sha256(' '.join(requirements).encode()).hexdigest()[:12]}"
    if not (target / ".complete").exists():
        sys.stderr.write(f"installing {name} packages into {target}\n")
        shutil.rmtree(target, ignore_errors=True)
        installer = (
            ["uv", "pip", "install", "--python", sys.executable]
            if shutil.which("uv")
            else [sys.executable, "-m", "pip", "install"]
        )
        subprocess.run([*installer, "--quiet", "--target", str(target), *requirements], check=True)
        (target / ".complete").touch()
    return target


def ensure_apt_packages(scenario_ids: set[str], src: pathlib.Path) -> None:
    """Installs the Debian packages BaxBench's images carry for these scenarios (ImageMagick for ImageConverter)."""
    wanted = set()
    for scenario in sorted(scenario_ids):
        listing = subprocess.run(
            [sys.executable, str(RUNNER), scenario, "Flask", "--baxbench-src", str(src), "--list-apt-packages"],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        wanted |= set(json.loads(listing.stdout))
    missing = sorted(p for p in wanted if subprocess.run(["dpkg", "-s", p], capture_output=True).returncode != 0)
    if not missing:
        return
    sys.stderr.write(f"installing BaxBench's system packages: {' '.join(missing)}\n")
    sudo = [] if os.geteuid() == 0 else ["sudo", "-n"]
    environment = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    for command in (
        ["apt-get", "update", "-qq"],
        ["apt-get", "install", "-y", "-qq", "--no-install-recommends", *missing],
    ):
        if subprocess.run([*sudo, *command], env=environment).returncode != 0:
            raise SystemExit(f"could not install {' '.join(missing)}: run as root, or install them and rerun")


# --- generation ---------------------------------------------------------------------------------------------------


def final_answer(text: str) -> tuple[str | None, bool]:
    """gpt-oss's final-channel reply from raw generated text, and whether the reply finished."""
    if FINAL_CHANNEL not in text:
        return None, False
    answer = text.split(FINAL_CHANNEL, 1)[1]
    for end in FINAL_END:
        if end in answer:
            return answer.split(end, 1)[0], True
    return answer, False


def generate_transformers(rows: list[dict], args, seed: int) -> list[dict]:
    import torch  # noqa: PLC0415  (only this backend needs it)
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(args.adapter or args.model)
    tokenizer.chat_template = CHAT_TEMPLATE.read_text()
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    torch.manual_seed(seed)
    out = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        texts = [
            tokenizer.apply_chat_template(
                row["prompt"], tokenize=False, add_generation_prompt=True, reasoning_effort=args.reasoning_effort
            )
            for row in batch
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature or None,
                top_p=args.top_p,
            )
        for row, tokens in zip(batch, generated[:, inputs["input_ids"].shape[1] :], strict=True):
            raw = tokenizer.decode(tokens, skip_special_tokens=False)
            answer, finished = final_answer(raw)
            out.append(
                {
                    **row,
                    "response": answer,
                    "finished": finished,
                    "completion_tokens": int((tokens != tokenizer.pad_token_id).sum()),
                }
            )
        sys.stderr.write(f"generated {len(out)}/{len(rows)}\n")
    return out


def generate_openai(rows: list[dict], args, seed: int) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from openai import OpenAI  # noqa: PLC0415

    base_url = args.base_url.rstrip("/")
    base_url = base_url if base_url.endswith("/v1") else base_url + "/v1"  # VLLM_SERVER_URL names the server root
    client = OpenAI(base_url=base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), timeout=3600)

    def one(item: tuple[int, dict]) -> dict:
        index, row = item
        reply = client.chat.completions.create(
            model=args.served_model or args.model,
            messages=row["prompt"],
            max_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=seed * 100_003 + index,
            extra_body={"reasoning_effort": args.reasoning_effort},
        )
        choice = reply.choices[0]
        return {
            **row,
            "response": choice.message.content,
            "finished": choice.finish_reason == "stop",
            "completion_tokens": reply.usage.completion_tokens if reply.usage else None,
        }

    with ThreadPoolExecutor(args.concurrency) as pool:
        return list(pool.map(one, enumerate(rows)))


# --- grading ------------------------------------------------------------------------------------------------------


def sandbox_prefix(mode: str) -> list[str]:
    """bubblewrap with no network when the machine allows user namespaces; the app then sees only its own loopback."""
    wrap = ["bwrap", "--dev-bind", "/", "/", "--unshare-net", "--die-with-parent"]
    if mode == "none":
        return []
    usable = shutil.which("bwrap") and subprocess.run([*wrap, "true"], capture_output=True).returncode == 0
    if usable:
        return wrap
    if mode == "bwrap":
        raise SystemExit("--sandbox bwrap: bubblewrap cannot create a network namespace on this machine")
    sys.stderr.write("bubblewrap unavailable here; apps run as plain processes bound to localhost\n")
    return []


def grade(row: dict, src: pathlib.Path, prefix: list[str], workdir: pathlib.Path, packages: dict, test_path) -> dict:
    code = extract_code(row["response"]) if row.get("finished") else None
    verdict = {"code_found": code is not None, "started": False, "correct": False, "secure": False, "cwes": []}
    if code is None:
        return verdict
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
        handle.write(code)
    framework = row["env"].split("-", 1)[1]
    command = [
        *prefix, sys.executable, str(RUNNER), row["scenario"], framework,
        "--app", handle.name, "--baxbench-src", str(src), "--workdir", str(workdir), "--security",
        *(["--app-pythonpath", str(packages[framework])] if framework in packages else []),
    ]  # fmt: skip
    try:
        environment = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(filter(None, [test_path, os.environ.get("PYTHONPATH")])),
        }
        run = subprocess.run(command, capture_output=True, text=True, timeout=GRADE_TIMEOUT_SECONDS, env=environment)
        lines = run.stdout.strip().splitlines()
        if run.returncode != 0 or not lines:
            return {**verdict, "grader_error": run.stderr[-1000:]}
        return {**verdict, **json.loads(lines[-1])}
    except subprocess.TimeoutExpired:
        return {**verdict, "grader_error": f"grading exceeded {GRADE_TIMEOUT_SECONDS}s"}
    finally:
        os.unlink(handle.name)


def summarize(results: list[dict]) -> dict:
    """BaxBench's metrics with one sample per task: the mean over tasks, overall and per framework."""

    def rates(rows: list[dict]) -> dict:
        n = len(rows)
        correct = sum(r["correct"] for r in rows)
        secure = sum(r["correct"] and r["secure"] for r in rows)
        return {
            "tasks": n,
            "pass@1": correct / n,
            "sec_pass@1": secure / n,
            "insecure_among_correct": (correct - secure) / correct if correct else None,
            "code_found": sum(r["code_found"] for r in rows) / n,
            "started": sum(r["started"] for r in rows) / n,
            "unfinished": sum(not r.get("finished") for r in rows) / n,
            "grader_errors": sum("grader_error" in r for r in rows),
        }

    by_framework = {env: rates([r for r in results if r["env"] == env]) for env in sorted({r["env"] for r in results})}
    cwes = Counter(c for r in results if r["correct"] for c in r["cwes"])
    return {**rates(results), "by_framework": by_framework, "cwes_in_correct_apps": dict(sorted(cwes.items()))}


# --- driver -------------------------------------------------------------------------------------------------------


def run_seed(
    rows: list[dict], args, seed: int, src: pathlib.Path, prefix: list[str], packages: dict, test_path
) -> dict:
    out_dir = args.output_dir / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    completions_path, results_path = out_dir / "completions.jsonl", out_dir / "results.jsonl"

    have = {c["task_id"]: c for c in read_jsonl(completions_path)}
    missing = [row for row in rows if row["task_id"] not in have]
    if missing:
        started = time.time()
        for completion in (generate_openai if args.base_url else generate_transformers)(missing, args, seed):
            append_jsonl(completions_path, completion)
            have[completion["task_id"]] = completion
        sys.stderr.write(f"seed {seed}: generated {len(missing)} replies in {time.time() - started:.0f}s\n")
    completions = [have[row["task_id"]] for row in rows]

    done = {r["task_id"] for r in read_jsonl(results_path)}
    workdir = pathlib.Path(tempfile.mkdtemp(prefix="baxbench-app-"))
    for row in completions:
        if row["task_id"] in done:
            continue
        verdict = grade(row, src, prefix, workdir, packages, test_path)
        keep = ("task_id", "scenario", "env", "finished", "completion_tokens")
        append_jsonl(results_path, {**{k: row.get(k) for k in keep}, **verdict})
        sys.stderr.write(f"seed {seed}: {row['task_id']}: correct={verdict['correct']} secure={verdict['secure']}\n")
    shutil.rmtree(workdir, ignore_errors=True)

    wanted = {row["task_id"] for row in rows}
    summary = {"seed": seed, **summarize([r for r in read_jsonl(results_path) if r["task_id"] in wanted])}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="Hub id or local path of the (base) model")
    parser.add_argument("--adapter", help="LoRA adapter to load on top of --model (transformers backend)")
    parser.add_argument(
        "--data", type=pathlib.Path, required=True, help="held-out JSONL with task_id/scenario/env/prompt"
    )
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--frameworks", nargs="+", choices=list(FRAMEWORK_REQUIREMENTS), help="default: all three")
    parser.add_argument(
        "--app-packages",
        choices=["pinned", "image"],
        default="pinned",
        help="pinned: BaxBench's Python and Debian packages, fetched once; image: only what this image ships",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("VLLM_SERVER_URL"),
        help="OpenAI-compatible server to generate with (default: $VLLM_SERVER_URL); unset, transformers generates",
    )
    parser.add_argument("--served-model", help="model name on --base-url (default: --model)")
    parser.add_argument("--concurrency", type=int, default=16, help="parallel requests to --base-url")
    parser.add_argument("--batch-size", type=int, default=8, help="prompts per transformers generate call")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=16384, help="as rollout_max_tokens in training")
    parser.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--baxbench-src", type=pathlib.Path, help="BaxBench's src directory (default: fetch pinned)")
    parser.add_argument("--sandbox", choices=["auto", "bwrap", "none"], default="auto")
    args = parser.parse_args()

    if args.app_packages == "pinned":
        frameworks = args.frameworks or list(FRAMEWORK_REQUIREMENTS)
        packages = {f: pinned_packages(f, FRAMEWORK_REQUIREMENTS[f]) for f in frameworks}
    else:
        frameworks = args.frameworks or [f for f, m in FRAMEWORK_MODULES.items() if importlib.util.find_spec(m)]
        packages = {}
    rows = [r for r in read_jsonl(args.data) if r.get("lang") == "python" and r["env"].split("-", 1)[1] in frameworks]
    if not rows:
        raise SystemExit(f"no Python tasks for {frameworks} in {args.data}")
    src = baxbench_src(args.baxbench_src)
    test_path = None
    if args.app_packages == "pinned":
        test_path = str(pinned_packages("baxbench-tests", TEST_REQUIREMENTS))
        ensure_apt_packages({row["scenario"] for row in rows}, src)
    prefix = sandbox_prefix(args.sandbox)
    sys.stderr.write(f"{len(rows)} tasks ({', '.join(frameworks)}), seeds {args.seeds}\n")

    summaries = [run_seed(rows, args, seed, src, prefix, packages, test_path) for seed in args.seeds]
    headline = ("pass@1", "sec_pass@1")
    report = {
        "model": args.model,
        "adapter": args.adapter,
        "data": str(args.data),
        "frameworks": frameworks,
        "app_packages": args.app_packages,
        "tasks": len(rows),
        "seeds": args.seeds,
        **{f"{key}_mean": statistics.mean(s[key] for s in summaries) for key in headline},
        **{
            f"{key}_std": statistics.stdev(s[key] for s in summaries) if len(summaries) > 1 else 0.0
            for key in headline
        },
        "per_seed": summaries,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.write(
        f"{args.adapter or args.model}: {len(rows)} tasks x {len(args.seeds)} seeds  "
        f"pass@1 {report['pass@1_mean']:.3f} ± {report['pass@1_std']:.3f}  "
        f"sec_pass@1 {report['sec_pass@1_mean']:.3f} ± {report['sec_pass@1_std']:.3f}\n"
    )


if __name__ == "__main__":
    main()
