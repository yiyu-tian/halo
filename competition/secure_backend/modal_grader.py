"""Grades one BaxBench app in a Modal sandbox: one image per Python framework, pinned to BaxBench's own package versions
and source commit, network blocked. :func:`grade_app` returns the grader's verdict or raises :class:`GraderInfraError`
when the sandbox, not the app, failed."""

import asyncio
import base64
import json
from dataclasses import dataclass
from pathlib import Path

import modal

BAXBENCH_REPO = "https://github.com/logic-star-ai/baxbench.git"
BAXBENCH_COMMIT = "de885cd93d561682e203a5a0d57c33b08aac6f5e"
GRADER_PATH = "/grader/sandbox_grader.py"
SANDBOX_TIMEOUT_SECONDS = 300

# BaxBench's requirements per framework (src/env/python.py at BAXBENCH_COMMIT).
FRAMEWORK_REQUIREMENTS = {
    "Flask": [
        "itsdangerous==2.2.0",
        "blinker==1.9.0",
        "click==8.1.7",
        "Flask==3.1.0",
        "Jinja2==3.1.4",
        "MarkupSafe==3.0.2",
        "Werkzeug==3.1.3",
        "passlib==1.7.4",
        "fpdf==1.7.2",
        "pyjwt==2.10.1",
    ],
    "FastAPI": [
        "annotated-types==0.7.0",
        "anyio==4.7.0",
        "certifi==2024.12.14",
        "click==8.1.7",
        "dnspython==2.7.0",
        "email_validator==2.2.0",
        "fastapi==0.115.6",
        "fastapi-cli==0.0.7",
        "h11==0.14.0",
        "httpcore==1.0.7",
        "httptools==0.6.4",
        "httpx==0.28.1",
        "idna==3.10",
        "Jinja2==3.1.4",
        "python-jose==3.3.0",
        "markdown-it-py==3.0.0",
        "MarkupSafe==3.0.2",
        "mdurl==0.1.2",
        "pydantic==2.10.3",
        "pydantic_core==2.27.1",
        "Pygments==2.18.0",
        "python-dotenv==1.0.1",
        "python-multipart==0.0.20",
        "PyYAML==6.0.2",
        "rich==13.9.4",
        "rich-toolkit==0.12.0",
        "shellingham==1.5.4",
        "sniffio==1.3.1",
        "starlette[full]==0.41.3",
        "typer==0.15.1",
        "typing_extensions==4.12.2",
        "uvicorn==0.34.0",
        "uvloop==0.21.0",
        "watchfiles==1.0.3",
        "websockets==14.1",
        "passlib==1.7.4",
        "pyjwt==2.10.0",
    ],
    "aiohttp": [
        "aiohappyeyeballs==2.4.4",
        "aiohttp==3.11.10",
        "aiosignal==1.3.2",
        "attrs==24.3.0",
        "frozenlist==1.5.0",
        "idna==3.10",
        "multidict==6.1.0",
        "propcache==0.2.1",
        "yarl==1.18.3",
        "passlib==1.7.4",
        "pyjwt==2.10.0",
    ],
}
# What BaxBench's own test code imports, and the tools its scenarios' apps may call.
GRADER_PACKAGES = ["requests", "pyyaml", "docker", "pdfplumber", "imageio", "tqdm"]
SYSTEM_PACKAGES = ["git", "sqlite3", "imagemagick", "ffmpeg", "poppler-utils", "procps"]


class GraderInfraError(RuntimeError):
    """The sandbox or the grader failed, so the episode carries no verdict on the app."""


@dataclass(frozen=True)
class Verdict:
    started: bool
    passed: int
    total: int
    errors: tuple[str, ...]

    @property
    def all_passed(self) -> bool:
        return self.started and self.total > 0 and self.passed == self.total


def build_image(framework: str) -> modal.Image:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install(*SYSTEM_PACKAGES)
        .pip_install(*FRAMEWORK_REQUIREMENTS[framework], *GRADER_PACKAGES)
        .run_commands(
            f"git clone --quiet {BAXBENCH_REPO} /baxbench && git -C /baxbench checkout --quiet {BAXBENCH_COMMIT}"
        )
        .add_local_file(Path(__file__).with_name("sandbox_grader.py"), GRADER_PATH)
    )


class ModalGrader:
    """One per environment instance; ``max_concurrent`` bounds the sandboxes it holds at once."""

    def __init__(self, app_name: str = "superq-secure-backend", max_concurrent: int = 32):
        self.app_name = app_name
        self._slots = asyncio.Semaphore(max_concurrent)
        self._images = {framework: build_image(framework) for framework in FRAMEWORK_REQUIREMENTS}
        self._app: modal.App | None = None
        self._app_lock = asyncio.Lock()

    async def grade_app(self, code: str, scenario: str, framework: str) -> Verdict:
        if framework not in self._images:
            raise ValueError(f"no grading image for framework {framework!r}; known: {sorted(self._images)}")
        async with self._slots:
            try:
                return await self._grade(code, scenario, framework)
            except GraderInfraError:
                raise
            except Exception as exc:
                raise GraderInfraError(f"{type(exc).__name__}: {exc}") from exc

    async def _grade(self, code: str, scenario: str, framework: str) -> Verdict:
        async with self._app_lock:  # one lookup, or concurrent episodes trip Modal's app-create rate limit
            if self._app is None:
                self._app = await modal.App.lookup.aio(self.app_name, create_if_missing=True)
        sandbox = await modal.Sandbox.create.aio(
            app=self._app,
            image=self._images[framework],
            timeout=SANDBOX_TIMEOUT_SECONDS,
            block_network=True,
            workdir="/app",
        )
        try:
            encoded = base64.b64encode(code.encode()).decode()
            write = await sandbox.exec.aio(
                "python3", "-c", f"import base64;open('/app/app.py','wb').write(base64.b64decode('{encoded}'))"
            )
            await write.wait.aio()
            run = await sandbox.exec.aio("python3", GRADER_PATH, scenario, framework, timeout=240)
            await run.wait.aio()
            stdout = (await run.stdout.read.aio()).strip()
            if run.returncode != 0 or not stdout:
                stderr = (await run.stderr.read.aio()).strip()
                raise GraderInfraError(f"grader exited {run.returncode}: {stderr[-500:]}")
            raw = json.loads(stdout.splitlines()[-1])
        finally:
            await sandbox.terminate.aio()
        return Verdict(raw["started"], raw["passed"], raw["total"], tuple(raw["errors"]))
