#!/usr/bin/env python3
"""Reproducible, read-only verification harness for the three generated repos.

The harness intentionally records failures instead of hiding them.  It writes
only under this comparison directory (apart from pytest caches created by the
repositories' own test runners).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "evidence"
REPOS = {"kimi": ROOT / "kimi-k3", "glm": ROOT / "glm-5.2", "fable": ROOT / "fable-5"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(name: str, cmd: list[str], cwd: Path, timeout: int = 420) -> dict:
    started = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True,
                           timeout=timeout, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        status = "pass" if p.returncode == 0 else "fail"
        error = None
    except subprocess.TimeoutExpired as exc:
        p = None
        status, error = "timeout", f"timeout after {timeout}s"
        stdout, stderr = exc.stdout or "", exc.stderr or ""
    else:
        stdout, stderr = p.stdout, p.stderr
    log = OUT / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(stdout + ("\n--- stderr ---\n" + stderr if stderr else ""))
    return {"name": name, "command": cmd, "cwd": str(cwd), "status": status,
            "returncode": None if p is None else p.returncode,
            "seconds": round(time.time() - started, 2), "log": str(log.relative_to(OUT)),
            "error": error}


def inventory() -> dict:
    result = {}
    for key, repo in REPOS.items():
        def lines(folder: str, suffix: str) -> int:
            return sum(len(p.read_text(errors="replace").splitlines())
                       for p in (repo / folder).rglob(f"*{suffix}") if p.is_file())
        result[key] = {
            "path": str(repo.relative_to(ROOT)),
            "source_loc": lines("src", ".py"),
            "test_loc": lines("tests", ".py"),
            "docs_loc": lines("docs", ".md"),
            "titanic_sha256": sha256(repo / "datasets" / "titanic.csv"),
            "python": str(repo / "venv" / "bin" / "python"),
        }
    return result


def static_findings() -> dict:
    checks = {}
    gl = (REPOS["glm"] / "src").read_text(errors="ignore") if False else ""
    files = {k: "\n".join(p.read_text(errors="replace") for p in (repo / "src").rglob("*.py"))
             for k, repo in REPOS.items()}
    checks["glm_ngroups_method"] = "ngroups()" in files["glm"]
    checks["kimi_health_status_200_possible"] = "status_code=200" in files["kimi"] and "model_not_loaded" in files["kimi"]
    checks["fable_has_target_leakage_detector"] = "_check_leakage" in files["fable"]
    checks["fable_unsafe_joblib_load"] = "joblib.load" in files["fable"]
    checks["broad_exception_counts"] = {k: len(re.findall(r"except Exception", v)) for k, v in files.items()}
    return checks


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {"generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "inventory": inventory(), "static": static_findings(), "runs": []}
    commands = {
        "kimi_tests": (REPOS["kimi"], ["./venv/bin/python", "-m", "pytest", "tests", "-q"]),
        "glm_tests": (REPOS["glm"], ["./venv/bin/python", "-m", "pytest", "tests", "-q"]),
        "fable_tests": (REPOS["fable"], ["./venv/bin/python", "-m", "pytest", "tests", "-q"]),
        "glm_leakage_probe": (REPOS["glm"], ["./venv/bin/python", "-c", (
            "import pandas as pd; from mlforge.data.validator import DataValidator; "
            "d=pd.read_csv('datasets/titanic.csv'); "
            "print('alive_target_crosstab'); print(pd.crosstab(d.alive,d.survived)); "
            "r=DataValidator().validate(d,target='survived'); print(r.to_dict())")]),
        "fable_proxy_validation_probe": (REPOS["fable"], ["./venv/bin/python", "-c", (
            "import pandas as pd; from mlforge.data.validator import DataValidator; "
            "d=pd.read_csv('datasets/titanic.csv'); d['known_proxy']=d['survived']; "
            "r=DataValidator().validate(d,target='survived'); print(r.to_dict())")]),
        "kimi_health_probe": (REPOS["kimi"], ["./venv/bin/python", "-c", (
            "from fastapi.testclient import TestClient; "
            "from automl.api.server import create_app; c=TestClient(create_app(model_path='/nonexistent.joblib')); "
            "r=c.get('/health'); print(r.status_code, r.json())")]),
    }
    for name, (cwd, cmd) in commands.items():
        print(f"running {name} ...", flush=True)
        results["runs"].append(run(name, cmd, cwd))
    (OUT / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT / 'results.json'}")
    return 0 if all(x["status"] == "pass" for x in results["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
