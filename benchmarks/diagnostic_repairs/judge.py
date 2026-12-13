"""Run candidate interfaces in separate processes under the bench local verifier."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

WORKSPACE = Path(os.environ["MINDIE_BENCH_WORKSPACE"])


class Run:
    def __init__(self, root: Path):
        self.root = root
        self.results: dict[str, bool] = {}
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("MINDIE_")}
        self.env.update(
            HOME=str(root), MINDIE_OFFLINE="1", MINDIE_DISABLE_UPDATE_CHECK="1",
            MINDIE_DATA_HOME=str(root / "data"), MINDIE_CACHE_HOME=str(root / "cache"),
            MINDIE_CONFIG_HOME=str(root / "config"),
        )

    def call(self, argv, *, cwd=WORKSPACE, data=None):
        return subprocess.run(
            argv, input=data, cwd=cwd, env=self.env, capture_output=True, timeout=15,
        )

    def api(self, code, *args):
        # Only the child imports product code. Keep the judge out of its sys.path.
        bootstrap = "import os,sys,json; sys.path.insert(0,os.getcwd())\n"
        return self.call([sys.executable, "-I", "-B", "-c", bootstrap + code, *args])

    def check(self, label, ok):
        if label in self.results:
            raise ValueError("Duplicate diagnostic")
        self.results[label] = bool(ok)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from scenario import exercise

    with tempfile.TemporaryDirectory() as folder:
        run = Run(Path(folder))
        try:
            if not (WORKSPACE / "mindie_agent/__init__.py").is_file():
                raise FileNotFoundError("Expected product source in projected workspace")
            exercise(run)
        except (TimeoutError, subprocess.TimeoutExpired, OSError, subprocess.CalledProcessError) as exc:
            print(json.dumps(dict(
                reward=0.0, verification_status="unsupported", failure_reason=type(exc).__name__,
                validation_scope="cpu_behavior",
            )))
            return 2
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            run.check("invalid_response_" + type(exc).__name__, False)
        failed = [k for k, v in run.results.items() if not v]
        passed = bool(run.results) and not failed
        print(json.dumps(run.results, sort_keys=True))
        print(json.dumps(dict(
            reward=float(passed), correctness_verified=passed, validation_scope="cpu_behavior",
            verification_status="completed" if passed else "failed",
            failure_reason=None if passed else ", ".join(failed) or "no diagnostics",
        )))
        return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
