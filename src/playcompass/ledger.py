"""Append-only API attempt events and read-only accounting of new/legacy logs."""
import json
import math
import threading
from collections import defaultdict
import heapq
from pathlib import Path
from .util import now

LEDGER_PROTOCOL = "api-attempt-events-v4"
_WRITE_LOCK = threading.Lock()

def append_event(path, event):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"ledger_protocol": LEDGER_PROTOCOL, "time": now(), **event}, ensure_ascii=False) + "\n"
    with _WRITE_LOCK, path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            stream.write(line)
            stream.flush()
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)

def reported_usage(value):
    if not isinstance(value, dict):
        return {}
    out = {key: value[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
           if type(value.get(key)) is int and value[key] >= 0}

    details = value.get("prompt_tokens_details") or value.get("input_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if type(cached) is int and cached >= 0:
        out["cached_tokens"] = cached
    return out

def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else 0

def _rows(path, diagnostics):
    try:
        with Path(path).open("rb") as stream:
            while True:
                line = stream.readline(1024 * 1024 + 1)
                if not line:
                    break
                if len(line) > 1024 * 1024:
                    while line and not line.endswith(b"\n"):
                        line = stream.readline(1024 * 1024 + 1)
                    diagnostics["malformed_lines"] += 1
                    continue
                if not line.endswith(b"\n"):
                    diagnostics["incomplete_lines"] += 1
                    break
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict): raise ValueError()
                    yield value
                except (ValueError, UnicodeError):
                    diagnostics["malformed_lines"] += 1
    except OSError:
        diagnostics["unreadable_files"] += 1

def summarize(paths):
    diagnostics = dict(malformed_lines=0, incomplete_lines=0, unreadable_files=0,
                       conflicting_attempt_ids=0, orphan_completions=0)
    attempts, legacy, recent = {}, defaultdict(lambda: defaultdict(float)), []
    serial = 0
    def add_recent(row):
        nonlocal serial
        serial += 1
        heapq.heappush(recent, (str(row.get("time", "")), serial, row))
        if len(recent) > 150: heapq.heappop(recent)
    events = 0
    for path in sorted({Path(p).resolve() for p in paths}):
        for row in _rows(path, diagnostics):
            events += 1
            if not isinstance(row.get("role", "unknown"), str):
                diagnostics["malformed_lines"] += 1
                continue
            if "usage" in row:
                row = {**row, "usage": reported_usage(row["usage"])}
            if row.get("ledger_protocol") == LEDGER_PROTOCOL:
                key, request_id, event = row.get("attempt_id"), row.get("request_id"), row.get("event")
                if (not isinstance(key, str) or not key.strip()
                        or not isinstance(request_id, str) or not request_id.strip()
                        or event not in ("attempt_started", "attempt_finished")):
                    diagnostics["malformed_lines"] += 1
                    continue
                slot = attempts.setdefault(key, {})
                if event in slot and slot[event] != row:
                    diagnostics["conflicting_attempt_ids"] += 1
                    continue
                if slot and any(slot_event.get("request_id") != row.get("request_id") or
                                slot_event.get("role") != row.get("role") for slot_event in slot.values()):
                    diagnostics["conflicting_attempt_ids"] += 1
                    continue
                slot[event] = row
            else:
                role = row.get("role", "unknown")
                # Old logs cannot identify concurrent requests. Report a count interval.
                group = legacy[(str(path), role, str(row.get("attempt", "?")))]
                status = row.get("status")
                invalid = status == "invalid_response"
                group["rows"] += 1
                group["invalid"] += int(invalid)
                group["responses"] += int(status is None and any(k in row for k in ("request_hash","model","usage")))
                group["known_usage"] += int(not invalid and "total_tokens" in (row.get("usage") or {}))
                group["errors"] += int(bool(row.get("error")) or status in ("invalid_response","transport_error") or
                                       (type(status) is int and status >= 400))
                group["tokens"] += _number((row.get("usage") or {}).get("total_tokens"))
                count = _number(row.get("image_count"))
                group["images"] += count
                group["image_lower_bound"] += math.ceil(count/2)
                group["image_upper_bound"] += count
                group["seconds"] += _number(row.get("seconds"))
                add_recent({**row, "accounting": "legacy_unidentified"})
    roles = {}
    unknown_usage = in_flight = legacy_count = ambiguous_legacy = 0
    logical_requests = set()
    def stats(role):
        return roles.setdefault(role, dict(calls=0, calls_upper_bound=0, tokens=0, images=0,
            image_lower_bound=0, image_upper_bound=0, seconds=0, errors=0, in_flight=0, unknown_usage=0))
    for slot in attempts.values():
        started, finished = slot.get("attempt_started"), slot.get("attempt_finished")
        row = finished or started
        if row is None: continue
        if started is None: diagnostics["orphan_completions"] += 1
        v = stats(row.get("role", "unknown"))
        v["calls"] += 1; v["calls_upper_bound"] += 1
        logical_requests.add(row.get("request_id"))
        images = _number(row.get("image_count"))
        v["images"] += images; v["image_lower_bound"] += images; v["image_upper_bound"] += images
        v["tokens"] += _number((row.get("usage") or {}).get("total_tokens"))
        v["seconds"] += _number(row.get("seconds"))
        if finished is None:
            v["in_flight"] += 1; in_flight += 1
        else:
            v["errors"] += int(row.get("status") != "ok")
        if "total_tokens" not in (row.get("usage") or {}):
            v["unknown_usage"] += 1; unknown_usage += 1
        add_recent({**row, "accounting": "identified_attempt",
                       "status": row.get("status", "in_flight")})
    for (_, role, _), group in legacy.items():
        v = stats(role)
        overlap = min(group["invalid"], group["responses"])
        low, high = int(group["rows"] - overlap), int(group["rows"])
        v["calls"] += low; v["calls_upper_bound"] += high
        legacy_count += high; ambiguous_legacy += int(overlap)
        for key in ("errors","tokens","images","image_lower_bound","image_upper_bound","seconds"):
            v[key] += group[key]
        missing = max(0, low - int(group["known_usage"]))
        v["unknown_usage"] += missing; unknown_usage += missing
    out = {key: sum(v[key] for v in roles.values()) for key in
           ("calls", "calls_upper_bound", "tokens", "images", "image_lower_bound", "image_upper_bound",
            "seconds", "errors")}
    recent = [row for _, _, row in sorted(recent)]
    out.update(roles=roles, rows=recent, ledger_events=events, identified_attempts=len(attempts),
        logical_requests=len(logical_requests - {None}), in_flight=in_flight,
        unknown_usage_attempts=unknown_usage, legacy_rows=legacy_count,
        ambiguous_legacy_diagnostics=ambiguous_legacy, diagnostics=diagnostics,
        exact_calls=not legacy_count and not any(diagnostics.values()),
        token_usage_complete=not unknown_usage and not legacy_count and not any(diagnostics.values()),
        historical_limitations=bool(legacy_count),
        protocol=LEDGER_PROTOCOL)
    return out
