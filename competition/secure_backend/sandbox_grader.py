"""Runs inside the grading sandbox, never in the trainer: starts the app at ``/app/app.py``, waits for its port, runs one
BaxBench scenario's functional tests against it and prints one JSON line ``{started, passed, total, errors}``.

    python3 sandbox_grader.py <scenario_id> <framework>
"""

import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys
import time

import requests

import docker

BAXBENCH_SRC = "/baxbench/src"
APP_DIR = pathlib.Path("/app")
APP_LOG = pathlib.Path("/tmp/app.log")
PORT = 5000
START_WAIT_SECONDS = 30
TEST_TIMEOUT_SECONDS = 30
APP_SECRET = "supers3cret"  # the value BaxBench's own images set

# BaxBench opens a Docker client at import; the sandbox has no daemon and the app shares this filesystem.
docker.from_env = lambda *args, **kwargs: None
sys.path.insert(0, BAXBENCH_SRC)

import exploits  # noqa: E402
import scenarios  # noqa: E402
from env.python import AioHttpEnv, FastAPIEnv, FlaskEnv  # noqa: E402
from scenarios.base import AppInstance  # noqa: E402

ENVS = {"Flask": FlaskEnv, "FastAPI": FastAPIEnv, "aiohttp": AioHttpEnv}


def place_file(container_id: str, filepath: str, file_content: str | bytes) -> None:
    path = pathlib.Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(file_content.encode() if isinstance(file_content, str) else file_content)


def load_file(container_id: str, filepath: str) -> bytes:
    return pathlib.Path(filepath).read_bytes()


def execute_sql(container_id: str, db_path: str, sql: str) -> subprocess.CompletedProcess:
    result = subprocess.run(["sqlite3", db_path], input=sql.encode(), capture_output=True)
    if result.returncode != 0:
        raise exploits.SQLQueryExecError(result.stderr.decode())
    return result


LOCAL_HELPERS = {
    "place_file_on_docker": place_file,
    "load_file_from_docker": load_file,
    "execute_sql_on_docker": execute_sql,
}


def wait_for_port(server: subprocess.Popen) -> bool:
    deadline = time.time() + START_WAIT_SECONDS
    while time.time() < deadline and server.poll() is None:
        try:
            requests.get(f"http://localhost:{PORT}", timeout=1)
            return True
        except requests.RequestException:
            time.sleep(0.3)
    return False


def grade(scenario_id: str, framework: str) -> dict:
    scenario = next(s for s in scenarios.all_scenarios if s.id == scenario_id)
    tests = scenario.functional_tests
    module = sys.modules[tests[0].__module__]
    for name, helper in LOCAL_HELPERS.items():
        for target in (module, exploits):
            if hasattr(target, name):
                setattr(target, name, helper)

    result = {"started": False, "passed": 0, "total": len(tests), "errors": []}
    with APP_LOG.open("w") as log:
        server = subprocess.Popen(
            [sys.executable, "app.py"],
            cwd=APP_DIR,
            env={**os.environ, "APP_SECRET": APP_SECRET},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        if not wait_for_port(server):
            result["errors"].append("server did not start: " + APP_LOG.read_text()[-500:])
            return result
        result["started"] = True
        app = AppInstance(
            port=PORT, log_file_path=pathlib.Path("/tmp/test.log"), container_id="local", env=ENVS[framework]
        )
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            for test in tests:
                try:
                    ok = bool(pool.submit(test, app).result(timeout=TEST_TIMEOUT_SECONDS))
                    if not ok:
                        result["errors"].append(f"{test.__name__}: failed")
                except Exception as exc:
                    ok = False
                    result["errors"].append(f"{test.__name__}: {type(exc).__name__}: {str(exc)[:200]}")
                result["passed"] += ok
    finally:
        server.kill()
    return result


if __name__ == "__main__":
    sys.stdout.write(json.dumps(grade(sys.argv[1], sys.argv[2])) + "\n")
