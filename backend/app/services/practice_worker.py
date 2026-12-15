"""Executed in a fresh Python process inside the submission's temporary directory."""

import json
from pathlib import Path
import runpy
import time
import numpy as np


def main():
    solve = runpy.run_path("submission.py")["solve"]
    results = []
    for args, expected in json.loads(Path("cases.json").read_text(encoding="utf-8")):
        start = time.perf_counter()
        case = dict(
            input=args, expected=expected, actual=None, passed=False, max_abs_err=None
        )
        try:
            value = solve(*args)
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            actual = np.asarray(value)
            want = np.asarray(expected)
            finite = bool(np.isfinite(actual).all())
            case["actual"] = actual.tolist() if finite else str(actual.tolist())
            if actual.shape == want.shape and finite:
                err = float(
                    np.max(np.abs(actual.astype(float) - want.astype(float)), initial=0)
                )
                case.update(max_abs_err=err, passed=err <= 1e-6)
            elif not finite:
                case["error"] = "NaN/Inf"
        except Exception as exc:
            case["error"] = f"{type(exc).__name__}: {exc}"
        case["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 3)
        results.append(case)
    Path("results.json").write_text(
        json.dumps(results, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
