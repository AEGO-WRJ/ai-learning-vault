"""Read only rollout telemetry fields. Transcript text never leaves the reader."""

from datetime import datetime
from heapq import nlargest
import json
import math
import os
from pathlib import Path

from ..db import insert, many

COUNTERS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
)


def codex_home_dir():
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


def files(home, pattern):
    root = (home or codex_home_dir()) / "sessions"
    # Rollouts are partitioned by creation date, but resumed sessions change mtime.
    try:
        days = sorted(
            root.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]/[0-9][0-9]"), reverse=True
        )
        for directory in [root, *days[:730]]:
            for path in directory.glob(pattern):
                try:
                    yield path.stat().st_mtime, path
                except OSError:
                    continue
    except OSError:
        return


def quota_snapshot(raw, timestamp):
    if not isinstance(raw, dict):
        return None

    def window(w):
        if not isinstance(w, dict):
            return None
        used = w.get("used_percent")
        if not isinstance(used, (float, int)) or not math.isfinite(used):
            return None
        return dict(
            used_percent=used,
            remaining_percent=round(max(0, 100 - used), 1),
            window_minutes=w.get("window_minutes"),
            resets_at=w.get("resets_at"),
        )

    quota = dict(
        primary=window(raw.get("primary")),
        secondary=window(raw.get("secondary")),
        plan_type=raw.get("plan_type"),
        credits=raw.get("credits"),
        observed_at=timestamp,
    )
    return (
        quota
        if any(
            quota[k] is not None
            for k in ("primary", "secondary", "credits", "plan_type")
        )
        else None
    )


def read_rollout(path, start=0):
    result = {}
    try:
        with path.open("rb") as f:
            size = f.seek(0, 2)
            f.seek(max(start, size - 2**21))
            for line in f:
                if (
                    b'"token_usage_record"' not in line
                    and b'"turn_context"' not in line
                    and b'"token_count"' not in line
                ):
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(event, dict) or not isinstance(
                    p := event.get("payload"), dict
                ):
                    continue
                kind, stamp = event.get("type"), event.get("timestamp")
                if kind in ("token_usage_record", "turn_context"):
                    if kind == "turn_context":
                        result.pop("turn_token_usage", None)
                    if isinstance(p.get("model"), str):
                        result.update(model=p["model"], model_at=stamp)
                    if isinstance(p.get("turn_token_usage"), dict):
                        result["turn_token_usage"] = p["turn_token_usage"]
                if kind == "event_msg" and p.get("type") == "token_count":
                    info = p.get("info") or {}
                    if isinstance(info, dict) and info.get("model_context_window"):
                        result["model_context_window"] = info["model_context_window"]
                    if quota := quota_snapshot(p.get("rate_limits"), stamp):
                        result["quota"] = quota
    except OSError:
        pass
    return result


def thread_file(thread_id, home=None):
    if not thread_id or not all(c.isalnum() or c in "-_" for c in thread_id):
        return None
    return next((path for _, path in files(home, f"*{thread_id}.jsonl")), None)


def read_thread_telemetry(thread_id, codex_home=None, *, start=0):
    path = thread_file(thread_id, codex_home)
    return read_rollout(path, start) if path else {}


def read_latest_codex_state(codex_home=None):
    snapshots = []
    for modified, path in nlargest(5, files(codex_home, "rollout-*.jsonl")):
        item = read_rollout(path)
        snapshots.append((item, modified))

    def timestamp(value, fallback):
        try:
            return datetime.fromisoformat(value).timestamp()
        except (TypeError, ValueError, OverflowError, OSError):
            return fallback

    models = [
        (timestamp(x.get("model_at"), m), x["model"])
        for x, m in snapshots
        if x.get("model")
    ]
    quotas = [
        (timestamp(x["quota"]["observed_at"], m), x["quota"])
        for x, m in snapshots
        if x.get("quota")
    ]
    return dict(
        observed_model=max(models, default=(0, None))[1],
        quota=max(quotas, key=lambda pair: pair[0], default=(0, None))[1],
    )


def normalize(raw):
    usage = {
        k: raw.get(k) for k in ("model", "reasoning_effort", "duration_ms", *COUNTERS)
    }
    usage["reasoning_tokens"] = raw.get(
        "reasoning_output_tokens", usage["reasoning_tokens"]
    )
    for key in (*COUNTERS, "duration_ms"):
        if type(usage[key]) is not int or usage[key] < 0:
            usage[key] = None
    if usage["total_tokens"] is None and all(
        usage[k] is not None for k in ("input_tokens", "output_tokens")
    ):
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    return usage


def record_usage(db, feature, ref_id, usage):
    normalized = normalize(usage)
    receipt = dict(feature=feature, ref_id=ref_id, **normalized)
    key = insert(db, "ai_usage_events", **receipt)
    if hasattr(db, "usage_receipts"):
        db.usage_receipts.append(dict(receipt, id=key))
    return normalized


def usage_summary(db, settings, codex_home=None):
    sums = ", ".join(f"sum({k}) AS {k}" for k in COUNTERS)

    def bucket(where=""):
        row = dict(
            db.execute(
                f"SELECT count(*) AS calls, {sums} FROM ai_usage_events {where}"
            ).fetchone()
        )
        return row if row["calls"] else dict.fromkeys(row, 0)

    state = read_latest_codex_state(codex_home)
    recent = many(db, "SELECT * FROM ai_usage_events ORDER BY rowid DESC LIMIT 10")
    model = db.execute(
        "SELECT model FROM ai_usage_events WHERE model IS NOT NULL ORDER BY rowid DESC LIMIT 1"
    ).fetchone()
    configured = settings.get("default_model")
    return dict(
        **state,
        active_model=configured or (model and model[0]) or state["observed_model"],
        configured_model=configured,
        reasoning_effort=settings.get("reasoning_effort"),
        recent=recent,
        totals=dict(
            today=bucket("WHERE date(created_at,'localtime')=date('now','localtime')"),
            all_time=bucket(),
        ),
    )
