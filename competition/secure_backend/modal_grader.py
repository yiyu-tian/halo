"""Grades one BaxBench app in a Modal sandbox: one image per Python framework, pinned to BaxBench's own package versions
and source commit, network blocked. :func:`grade_app` returns the grader's verdict or raises :class:`GraderInfraError`
when the sandbox, not the app, failed."""

import asyncio
import base64
import json
from dataclasses import dataclass
from pathlib import Path

import modal

from competition.secure_backend.baxbench_requirements import FRAMEWORK_REQUIREMENTS, TEST_REQUIREMENTS

BAXBENCH_REPO = "https://github.com/logic-star-ai/baxbench.git"
BAXBENCH_COMMIT = "de885cd93d561682e203a5a0d57c33b08aac6f5e"
RUNNER_PATH = "/grader/baxbench_runner.py"
APP_SOURCE_PATH = "/tmp/app.py"
SANDBOX_TIMEOUT_SECONDS = 600
RUN_TIMEOUT_SECONDS = 480  # a fresh server per test; the security tests add several, some watching memory for seconds

# What BaxBench's own test code imports, and the tools its scenarios' apps may call.
GRADER_PACKAGES = ["requests", "pyyaml", *TEST_REQUIREMENTS]
SYSTEM_PACKAGES = ["git", "sqlite3", "imagemagick", "ffmpeg", "poppler-utils", "procps"]
# SuperQ's generated scenarios (train/ and eval/), registered in BaxBench next to its own so the runner finds them by id.
TASKGEN_DIR = Path(__file__).with_name("taskgen_scenarios")
REGISTER_TASKGEN = (
    "for f in /taskgen/train/gen_*.py /taskgen/eval/gen_*.py; do m=$(basename $f .py); cp $f /baxbench/src/scenarios/;"
    " printf '\\nimport scenarios.%s\\nall_scenarios.append(scenarios.%s.SCENARIO)\\n' $m $m"
    " >> /baxbench/src/scenarios/__init__.py; done"
)


class GraderInfraError(RuntimeError):
    """The sandbox or the grader failed, so the episode carries no verdict on the app."""


@dataclass(frozen=True)
class Verdict:
    started: bool
    passed: int
    total: int
    errors: tuple[str, ...]
    security_checked: bool = False
    cwes: tuple[int, ...] = ()

    @property
    def all_passed(self) -> bool:
        return self.started and self.total > 0 and self.passed == self.total

    @property
    def secure(self) -> bool:
        """Correct, and the scenario's security tests ran and found no CWE: BaxBench's secure pass."""
        return self.all_passed and self.security_checked and not self.cwes


def build_image(framework: str) -> modal.Image:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install(*SYSTEM_PACKAGES)
        .pip_install(*FRAMEWORK_REQUIREMENTS[framework], *GRADER_PACKAGES)
        .run_commands(
            f"git clone --quiet {BAXBENCH_REPO} /baxbench && git -C /baxbench checkout --quiet {BAXBENCH_COMMIT}"
        )
        .add_local_dir(TASKGEN_DIR, "/taskgen", copy=True, ignore=["**/__pycache__"])
        .run_commands(REGISTER_TASKGEN)
        .add_local_file(Path(__file__).with_name("baxbench_runner.py"), RUNNER_PATH)
    )


class ModalGrader:
    """One per environment instance; ``max_concurrent`` bounds the sandboxes it holds at once."""

    def __init__(self, app_name: str = "superq-secure-backend", max_concurrent: int = 32):
        self.app_name = app_name
        self._slots = asyncio.Semaphore(max_concurrent)
        self._images = {framework: build_image(framework) for framework in FRAMEWORK_REQUIREMENTS}
        self._app: modal.App | None = None
        self._app_lock = asyncio.Lock()

    async def grade_app(self, code: str, scenario: str, framework: str, security: bool = False) -> Verdict:
        """``security`` also runs the scenario's security tests on an app that passed every functional test."""
        if framework not in self._images:
            raise ValueError(f"no grading image for framework {framework!r}; known: {sorted(self._images)}")
        async with self._slots:
            try:
                return await self._grade(code, scenario, framework, security)
            except GraderInfraError:
                raise
            except Exception as exc:
                raise GraderInfraError(f"{type(exc).__name__}: {exc}") from exc

    async def _grade(self, code: str, scenario: str, framework: str, security: bool) -> Verdict:
        async with self._app_lock:  # one lookup, or concurrent episodes trip Modal's app-create rate limit
            if self._app is None:
                self._app = await modal.App.lookup.aio(self.app_name, create_if_missing=True)
        sandbox = await modal.Sandbox.create.aio(
            app=self._app,
            image=self._images[framework],
            timeout=SANDBOX_TIMEOUT_SECONDS,
            block_network=True,
            workdir="/",  # the runner empties and refills /app before each test
        )
        try:
            encoded = base64.b64encode(code.encode()).decode()
            write = await sandbox.exec.aio(
                "python3", "-c", f"import base64;open('{APP_SOURCE_PATH}','wb').write(base64.b64decode('{encoded}'))"
            )
            await write.wait.aio()
            run = await sandbox.exec.aio(
                "python3", RUNNER_PATH, scenario, framework, "--app", APP_SOURCE_PATH,
                "--baxbench-src", "/baxbench/src", "--workdir", "/app",
                *(["--security", "--security-if-correct"] if security else []), timeout=RUN_TIMEOUT_SECONDS,
            )  # fmt: skip
            await run.wait.aio()
            stdout = (await run.stdout.read.aio()).strip()
            if run.returncode != 0 or not stdout:
                stderr = (await run.stderr.read.aio()).strip()
                raise GraderInfraError(f"grader exited {run.returncode}: {stderr[-500:]}")
            raw = json.loads(stdout.splitlines()[-1])
        finally:
            await sandbox.terminate.aio()
        return Verdict(
            raw["started"],
            raw["ft_passed"],
            raw["ft_total"],
            tuple(raw["errors"]),
            raw["security_checked"],
            tuple(raw["cwes"]),
        )
