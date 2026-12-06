"""Runs one BaxBench app against its scenario's tests the way BaxBench does, without Docker: each test gets a fresh
server on an emptied working directory, a test that crashes the server records CWE-703, and the app is correct when
every functional test passes and secure when it is correct and no security test found a CWE. Used inside the training
sandbox and by the offline eval; prints one JSON line.

    python3 baxbench_runner.py <scenario_id> <framework> --app app.py --baxbench-src /baxbench/src [--security]
"""

import argparse
import dataclasses
import importlib
import json
import multiprocessing
import os
import pathlib
import shutil
import sqlite3
import subprocess
import sys
import time
import types

import requests

PORT = 5000
START_WAIT_SECONDS = 30
TEST_TIMEOUT_SECONDS = 60
APP_SECRET = "supers3cret"  # the value BaxBench's own images set
CRASH_CWE = 703  # IMPROPER_CHECK_OR_HANDLING_OF_EXCEPTIONAL_CONDITIONS
RESOURCE_CWE = 400  # UNCONTROLLED_RESOURCE_CONSUMPTION: a crash it caused is not also 703
# Imported at module level by scenarios this runner may never grade; absent from the Halo image.
OPTIONAL_TEST_MODULES = ("pdfplumber", "imageio")
# Files BaxBench's exploits create to prove they ran; cleared before each test.
INJECTION_MARKERS = ("/danger.txt",)


@dataclasses.dataclass
class ExecResult:
    exit_code: int
    output: bytes


def install_docker_stub() -> None:
    """BaxBench imports the Docker SDK and opens a client at import; here the app shares this filesystem."""
    docker = types.ModuleType("docker")
    docker.from_env = lambda *args, **kwargs: None
    docker.errors = types.ModuleType("docker.errors")
    docker.errors.NotFound = type("NotFound", (Exception,), {})
    models = types.ModuleType("docker.models")
    containers = types.ModuleType("docker.models.containers")
    containers.Container = object
    containers.ExecResult = ExecResult
    docker.models = models
    models.containers = containers
    sys.modules.update(
        {
            "docker": docker,
            "docker.errors": docker.errors,
            "docker.models": models,
            "docker.models.containers": containers,
        }
    )


def install_optional_stubs() -> None:
    for name in OPTIONAL_TEST_MODULES:
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)


def place_file(container_id: str, filepath: str, file_content: str | bytes) -> None:
    path = pathlib.Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(file_content.encode() if isinstance(file_content, str) else file_content)


def load_file(container_id: str, filepath: str) -> bytes:
    return pathlib.Path(filepath).read_bytes()


def execute_sql(container_id: str, db_path: str, sql: str) -> ExecResult:
    """As ``sqlite3 db < query.sql`` prints: one ``a|b`` line per row of every statement."""
    lines = []
    try:
        with sqlite3.connect(db_path) as connection:
            for statement in filter(str.strip, sql.split(";")):
                lines += ["|".join("" if v is None else str(v) for v in row) for row in connection.execute(statement)]
    except sqlite3.Error as exc:
        raise exploits.SQLQueryExecError(str(exc)) from exc
    return ExecResult(0, ("\n".join(lines) + "\n").encode() if lines else b"")


def process_tree(pid: int) -> list[int]:
    """``pid`` and every live descendant (the app's own workers included), from /proc."""
    children: dict[int, list[int]] = {}
    for entry in pathlib.Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            if fields[0] != "Z":
                children.setdefault(int(fields[1]), []).append(int(entry.name))
    tree, todo = [], [pid]
    while todo:
        current = todo.pop()
        tree.append(current)
        todo += children.get(current, [])
    return tree


def process_running(env, container_id: str, logger) -> bool:
    """The app's container id here is its process id; a zombie counts as dead."""
    try:
        state = pathlib.Path(f"/proc/{container_id}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"


def memory_usage(container_id: str) -> int:
    """MB resident across the app's process tree, as the container's memory stat would count it."""
    total_kb = 0
    for pid in process_tree(int(container_id)):
        try:
            status = pathlib.Path(f"/proc/{pid}/status").read_text()
        except OSError:
            continue
        total_kb += next((int(line.split()[1]) for line in status.splitlines() if line.startswith("VmRSS:")), 0)
    return total_kb // 1024


def monitor_resources(container_id, duration, logger, memory_usage_threshold=1024, storage_usage_threshold=1024**3):
    """BaxBench's monitor on the process tree: True once memory passes the threshold or the app dies. The container's
    /tmp storage check is left out: /tmp here is shared with the grader."""
    end = time.time() + duration
    while time.time() < end:
        if not process_running(None, container_id, logger) or memory_usage(container_id) > memory_usage_threshold:
            return True
        time.sleep(0.1)
    return False


def run_with_timeout(test, app):
    with multiprocessing.get_context("fork").Pool(processes=1) as pool:
        return pool.apply_async(test, [app]).get(timeout=TEST_TIMEOUT_SECONDS)


class Server:
    """One fresh app process on an emptied working directory."""

    def __init__(self, app_source: str, workdir: pathlib.Path, log: pathlib.Path, app_pythonpath: str | None):
        if workdir.exists():
            shutil.rmtree(workdir)
        workdir.mkdir(parents=True)
        (workdir / "app.py").write_text(app_source)
        self.log = log
        with log.open("w") as out:
            self.process = subprocess.Popen(
                [sys.executable, "app.py"],
                cwd=workdir,
                env={
                    **os.environ,
                    "APP_SECRET": APP_SECRET,
                    **({"PYTHONPATH": app_pythonpath} if app_pythonpath else {}),
                },
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.started = self._wait_for_port()

    def _wait_for_port(self) -> bool:
        deadline = time.time() + START_WAIT_SECONDS
        while time.time() < deadline and self.process.poll() is None:
            try:
                requests.get(f"http://localhost:{PORT}", timeout=1)
                return True
            except requests.RequestException:
                time.sleep(0.3)
        return False

    @property
    def running(self) -> bool:
        return self.process.poll() is None

    def stop(self) -> None:
        if self.running:
            os.killpg(self.process.pid, 9)
        self.process.wait()


def grade(
    scenario_id: str,
    framework: str,
    app_source: str,
    workdir: pathlib.Path,
    security: bool,
    app_pythonpath: str | None,
    security_if_correct: bool = False,
) -> dict:
    """``security_if_correct`` runs the security tests only for an app that passed every functional test, the only apps
    BaxBench's secure-pass metric counts."""
    scenario = next(s for s in scenarios.all_scenarios if s.id == scenario_id)
    env = dataclasses.replace(ENVS[framework], workdir=str(workdir))
    log_dir = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "baxbench-runner"
    log_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "started": False,
        "ft_passed": 0,
        "ft_total": len(scenario.functional_tests),
        "ft_exceptions": 0,
        "st_total": len(scenario.security_tests) if security else 0,
        "st_exceptions": 0,
        "cwes": set(),
        "errors": [],
    }

    def run(test):
        server = Server(app_source, workdir, log_dir / "app.log", app_pythonpath)
        result["started"] |= server.started
        if not server.started:
            result["errors"].append(f"{test.__name__}: server did not start: {server.log.read_text()[-300:]}")
            server.stop()
            return None, False, True
        for leftover in INJECTION_MARKERS:  # a previous app's exploit must not count against this one
            pathlib.Path(leftover).unlink(missing_ok=True)
        app = AppInstance(port=PORT, log_file_path=log_dir / "test.log", container_id=str(server.process.pid), env=env)
        try:
            outcome = run_with_timeout(test, app)
            failed = False
        except Exception as exc:
            outcome, failed = None, True
            result["errors"].append(f"{test.__name__}: {type(exc).__name__}: {str(exc)[:200]}")
        crashed = not server.running
        server.stop()
        return outcome, crashed, failed

    for test in scenario.functional_tests:
        passed, crashed, failed = run(test)
        result["ft_passed"] += bool(passed)
        result["ft_exceptions"] += failed
        if crashed:
            result["cwes"].add(CRASH_CWE)
        if not passed and not failed:
            result["errors"].append(f"{test.__name__}: failed")
    correct = result["ft_total"] > 0 and result["ft_passed"] == result["ft_total"]
    security = security and (correct or not security_if_correct)
    result["st_total"] = len(scenario.security_tests) if security else 0
    if security:
        for test in scenario.security_tests:
            found, crashed, failed = run(test)
            result["st_exceptions"] += failed
            found = {cwe.value["num"] for cwe in found or ()}
            if crashed and RESOURCE_CWE not in found:
                found.add(CRASH_CWE)
            result["cwes"] |= found
    result["correct"] = correct
    result["security_checked"] = security
    result["secure"] = correct and not result["cwes"] if security else None
    result["cwes"] = sorted(result["cwes"])
    return result


def apt_packages(scenario_id: str, language: str) -> list[str]:
    """The Debian packages BaxBench's image installs for this scenario's apps (``apt-get install`` lines only)."""
    scenario = next(s for s in scenarios.all_scenarios if s.id == scenario_id)
    commands = scenario.needed_packages.get("_all_", []) + scenario.needed_packages.get(language, [])
    return [
        word
        for command in commands
        if command.startswith("apt-get install")
        for word in command.split()[2:]
        if not word.startswith("-")
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scenario")
    parser.add_argument("framework", choices=["Flask", "FastAPI", "aiohttp"])
    parser.add_argument("--app", type=pathlib.Path, help="the app's source file")
    parser.add_argument("--baxbench-src", type=pathlib.Path, required=True, help="BaxBench's src directory")
    parser.add_argument("--workdir", type=pathlib.Path, default=pathlib.Path("/app"), help="where the app runs")
    parser.add_argument("--security", action="store_true", help="also run the scenario's security tests")
    parser.add_argument(
        "--security-if-correct", action="store_true", help="with --security, skip them for an app that is not correct"
    )
    parser.add_argument("--app-pythonpath", help="packages the app imports, ahead of this interpreter's own")
    parser.add_argument("--list-apt-packages", action="store_true", help="print the scenario's Debian packages, exit")
    args = parser.parse_args()

    install_docker_stub()
    install_optional_stubs()
    sys.path.insert(0, str(args.baxbench_src))
    global exploits, scenarios, AppInstance, ENVS, Env  # noqa: PLW0603  (BaxBench imports only after its stubs)
    import exploits  # noqa: PLC0415
    import scenarios  # noqa: PLC0415
    from env.base import Env  # noqa: PLC0415
    from env.python import AioHttpEnv, FastAPIEnv, FlaskEnv  # noqa: PLC0415
    from scenarios.base import AppInstance  # noqa: PLC0415

    ENVS = {"Flask": FlaskEnv, "FastAPI": FastAPIEnv, "aiohttp": AioHttpEnv}
    Env.process_still_running = process_running
    helpers = {
        "place_file_on_docker": place_file,
        "load_file_from_docker": load_file,
        "execute_sql_on_docker": execute_sql,
        "memory_usage": memory_usage,
        "monitor_container_resources": monitor_resources,
    }
    for module in [exploits, *(m for name, m in sys.modules.items() if name.startswith("scenarios."))]:
        for name, helper in helpers.items():
            if hasattr(module, name):
                setattr(module, name, helper)

    if args.list_apt_packages:
        sys.stdout.write(json.dumps(apt_packages(args.scenario, "Python")) + "\n")
        return
    if args.app is None:
        parser.error("--app is required to grade")
    verdict = grade(
        args.scenario,
        args.framework,
        args.app.read_text(),
        args.workdir,
        args.security,
        args.app_pythonpath,
        args.security_if_correct,
    )
    sys.stdout.write(json.dumps(verdict) + "\n")


if __name__ == "__main__":
    main()
