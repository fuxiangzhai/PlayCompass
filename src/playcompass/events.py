"""Event-level evidence windows.

An EventRecord marks a salient moment in one recorded episode and names the captured frames
immediately before and after it, so frame selection can keep the pair together. Records are
pointers for selection and diagnosis, never verdicts: game_state events come from self-reported
telemetry (the native Player's observed state or playcompass_observe), rendered_pixels events from the
screenshots themselves.
"""
import re
from PIL import Image, ImageChops, ImageStat
from .schema import EventRecord

EVENT_PROTOCOL = "event-window-v1"
MAX_EVENTS_PER_PROBE = 24
DISCONTINUITY = 40.0     # mean grey-level change (0..255) between consecutive captures
STATIC = 0.5             # below this, consecutive captures are visually identical
STATIC_MIN_FRAMES = 30   # held input with no visible change for at least this many frames
PRIORITY = {"death": 0, "win": 0, "no_visual_response": 1, "level_change": 1, "collision": 1, "damage": 1,
            "visual_discontinuity": 2, "restart": 2, "state_change": 3}
# Must match the salient-name pattern in harness/native_bridge.gd, which decides extra captures.
SALIENT = re.compile(r"alive|dead|death|die|lives|life|health|hp|level|stage|room|scene|state|phase|mode|over|"
                     r"win|won|lose|lost|victor|complete|clear|restart|reset|respawn|hit|collid|contact|goal|pause", re.I)
NON_INPUT = {"wait", "mouse_move"}

def signature(game):
    if not isinstance(game, dict):
        return {}
    return {k: v for k, v in game.items()
            if isinstance(v, bool) or (isinstance(v, (int, str)) and SALIENT.search(str(k)))}

def tokens(field):
    return set(re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(field)).lower().replace("-", "_").split("_"))

def classify(field, before, after):
    words = tokens(field)
    rising, falling = before is False and after is True, before is True and after is False
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (before, after))
    if "alive" in words and (rising or falling):
        return "restart" if rising else "death"
    if words & {"dead", "death", "died", "die", "over", "gameover", "lose", "lost", "fail", "failed"} and rising:
        return "death"
    if words & {"win", "won", "victory", "complete", "completed", "clear", "cleared", "goal", "finished"} and rising:
        return "win"
    if words & {"restart", "restarted", "reset", "respawn", "respawned"} and rising:
        return "restart"
    if words & {"lives", "life"} and numeric:
        return "death" if after < before else "restart"
    if words & {"health", "hp"} and numeric and after < before:
        return "damage"
    if words & {"level", "stage", "room", "scene"}:
        return "level_change"
    if words & {"hit", "collision", "collided", "colliding", "contact", "touching"} and (rising or (numeric and after > before)):
        return "collision"
    return "state_change"

def input_segments(probe):
    """[(start, end_exclusive, keys)] for every executed action."""
    segments = []
    player = probe.get("player")
    if player:
        for d in player.get("decisions", []):
            a = d.get("action")
            if a:
                keys = {str(k) for k in a.get("keys", []) + [a.get("key", "wait")]} - NON_INPUT
                segments.append((int(d["frame"]), int(d["frame"]) + int(a.get("frames", 1)), sorted(keys)))
    else:
        start = 0
        for a in probe.get("input_trace", {}).get("actions", []):
            keys = {str(k) for k in a.get("keys", []) + [a.get("key", "wait")]} - NON_INPUT
            segments.append((start, start + int(a["frames"]), sorted(keys)))
            start += int(a["frames"])
    return segments

def held_throughout(segments, start, end):
    covered = start
    for s, e, keys in segments:
        if e <= covered or s > covered:
            continue
        if not keys:
            return False
        covered = e
        if covered >= end:
            return True
    return covered >= end

def span(segments, start, end):
    return [{"start": s, "frames": e - s, "keys": k} for s, e, k in segments if s <= end and e > start][:20]

def nearest(frames, target, before):
    """Captured frame at `target`, else the closest one on the requested side."""
    exact = [f for f in frames if f["frame"] == target]
    if exact:
        return exact[0]
    side = [f for f in frames if (f["frame"] <= target if before else f["frame"] >= target)]
    return (side[-1] if before else side[0]) if side else None

def _thumb(path):
    with Image.open(path) as im:
        return im.convert("L").resize((160, 90))

def pixel_changes(frames):
    """Mean grey-level difference between each consecutive capture pair."""
    out, previous = [], None
    for f in frames:
        current = _thumb(f["image"])
        if previous is not None:
            out.append(ImageStat.Stat(ImageChops.difference(previous, current)).mean[0])
        previous = current
    return out

def extract_events(probe, fps):
    frames = sorted(probe.get("frames", []), key=lambda f: f["frame"])
    if len(frames) < 2:
        return []
    segments = input_segments(probe)
    identity = probe.get("player") or {}
    raw = []
    def add(kind, source, frame, pre, post, detail):
        if pre is None or post is None:
            pre_ids, post_ids = [pre["id"]] if pre else [], [post["id"]] if post else []
        else:
            pre_ids, post_ids = [pre["id"]], [post["id"]] if post["id"] != pre["id"] else []
        lo = pre["frame"] if pre else frame
        hi = post["frame"] if post else frame
        raw.append(dict(protocol=EVENT_PROTOCOL, kind=kind, priority=PRIORITY.get(kind, 3), trigger_source=source,
            trust="self_reported" if source == "game_state" else "observed_pixels", probe_id=probe["probe_id"],
            profile=identity.get("profile"), seed=identity.get("seed", probe.get("input_trace", {}).get("seed")),
            frame=frame, time_s=round(frame / fps, 3), pre_frame_ids=pre_ids, post_frame_ids=post_ids,
            window_complete=bool(pre_ids and post_ids), window_frames=max(0, hi - lo),
            input_span=span(segments, lo, hi), detail=detail))
    def state_event(frame, before, after, pre, post):
        a, b = signature(before), signature(after)
        clip = lambda v: v[:200] if isinstance(v, str) else v
        changed = [{"field": str(k)[:80], "before": clip(a.get(k)), "after": clip(b.get(k))}
                   for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        if changed:
            kinds = [classify(c["field"], c["before"], c["after"]) for c in changed]
            kind = min(kinds, key=lambda k: PRIORITY.get(k, 3))
            add(kind, "game_state", frame, pre, post, {"fields": changed[:8]})
    decisions = [d for d in (identity.get("decisions") or []) if isinstance(d.get("state"), dict)]
    if decisions:
        # Native bridge saves frame (decision - 1) before and after a salient change.
        for a, b in zip(decisions, decisions[1:]):
            pre = nearest(frames, max(0, int(a["frame"]) - 1), True)
            post = nearest(frames, max(0, int(b["frame"]) - 1), False)
            state_event(int(b["frame"]), a["state"].get("game"), b["state"].get("game"), pre, post)
    else:
        observed = [f for f in frames if isinstance(f.get("self_reported_state"), dict)]
        for a, b in zip(observed, observed[1:]):
            state_event(b["frame"], a["self_reported_state"], b["self_reported_state"], a, b)
    changes = pixel_changes(frames)
    run = None
    for (a, b), change in zip(zip(frames, frames[1:]), changes):
        if change > DISCONTINUITY:
            add("visual_discontinuity", "rendered_pixels", b["frame"], a, b, {"mean_grey_change": round(change, 2)})
        if change < STATIC and held_throughout(segments, a["frame"], b["frame"]):
            run = run or [a, b]
            run[1] = b
        else:
            if run and run[1]["frame"] - run[0]["frame"] >= STATIC_MIN_FRAMES:
                add("no_visual_response", "rendered_pixels", run[0]["frame"], run[0], run[1],
                    {"static_frames": run[1]["frame"] - run[0]["frame"]})
            run = None
    if run and run[1]["frame"] - run[0]["frame"] >= STATIC_MIN_FRAMES:
        add("no_visual_response", "rendered_pixels", run[0]["frame"], run[0], run[1],
            {"static_frames": run[1]["frame"] - run[0]["frame"]})
    kept = sorted(sorted(raw, key=lambda e: (e["priority"], e["frame"]))[:MAX_EVENTS_PER_PROBE], key=lambda e: e["frame"])
    return [EventRecord(event_id=f"{probe['probe_id']}:e{i:03d}", **e).model_dump() for i, e in enumerate(kept)]

def evidence_events(evidence):
    return [e for p in evidence.get("probes", []) for e in p.get("events", [])]
