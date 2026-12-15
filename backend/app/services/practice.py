import ast
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# This runner is for code entered by the local desktop user.
HARNESS = Path(__file__).with_name("practice_worker.py")


def run(problem, code):
    cases = ast.literal_eval(problem["test_suite_py"].removeprefix("CASES = "))
    start = time.perf_counter()
    result = {
        "passed": False,
        "cases": [],
        "stdout": "",
        "stderr": "",
        "timed_out": False,
        "max_abs_err": None,
    }
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "submission.py").write_text(code, encoding="utf-8")
        (root / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-E", "-P", "-X", "utf8", str(HARNESS)],
                cwd=root,
                capture_output=True,
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            result.update(
                stdout=proc.stdout.decode("utf-8", "replace"),
                stderr=proc.stderr.decode("utf-8", "replace"),
            )
            output = root / "results.json"
            if proc.returncode == 0 and output.is_file():
                results = json.loads(output.read_text(encoding="utf-8"))
                errors = [
                    c["max_abs_err"] for c in results if c["max_abs_err"] is not None
                ]
                result.update(
                    cases=results,
                    passed=bool(results) and all(c["passed"] for c in results),
                    max_abs_err=max(errors, default=None),
                )
        except subprocess.TimeoutExpired as exc:
            result.update(
                timed_out=True,
                stdout=(exc.stdout or b"").decode("utf-8", "replace"),
                stderr=(exc.stderr or b"").decode("utf-8", "replace") + "\n超过 10 秒",
            )
    return dict(result, elapsed_ms=round((time.perf_counter() - start) * 1000, 3))
