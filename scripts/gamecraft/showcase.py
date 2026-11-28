"""Generate showcase input traces and verify them by replaying the game."""
import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/gamecraft")]
from PIL import Image, ImageChops, ImageStat  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from playcompass.agents import select_frames  # noqa: E402
from playcompass.integrity import load_evidence  # noqa: E402
from playcompass.runtime import project_files  # noqa: E402
from playcompass.util import config, read_json, write_json  # noqa: E402

PROTOCOL = "showcase-demos-v1"
MODEL = os.environ.get("PLAYCOMPASS_SHOWCASE_MODEL", "gpt-5.6-sol")
MAX_SHOWCASE = 5
ROUNDS = 2
MAX_FRAMES = 600
SCREENSHOTS = 8
SOURCE_CHARS = 300000
EVENTS = {"mouse_click", "mouse_down", "mouse_up", "mouse_move", "key_press", "key_down", "key_up", "wait"}
MOUSE = {"mouse_click", "mouse_down", "mouse_up", "mouse_move"}
KEYS = {"key_press", "key_down", "key_up"}

# Flag replay pairs with persistent visual divergence.
STABILITY_DIFF = 2.0      # mean grey levels
STABILITY_SHARE = 0.3     # share of same-index frames
FRAME_INTERVAL_S = 0.5    # the official verifier samples a frame every 0.5 s
UNSTABLE = ("replay unstable: two independent replays of this trace end differently (%s). The evaluator replays inputs "
            "in real time, so an action that depends on exact timing (a moving target, a timed window, physics, random "
            "spawns) can land differently on each run. Make it robust and keep what it shows: wait until the state an "
            "action needs is reached (leave slack), act on stable UI or turn-based elements, avoid frame-exact timing, "
            "or start from an implemented scenario.")

INSTRUCTIONS = """You prepare the official demo traces of a Godot 4 game submitted to GameCraft-Bench.
The evaluator launches a fresh game for each trace, replays its inputs in real time at 1280x720, records at most
20 s, and a judge scores the task's requirements ONLY from these recordings: anything no demo shows cannot earn
credit. Write up to %d demo traces that together showcase the task: the core gameplay loop from the title screen,
the main mechanics, progression/content depth, feedback and win/lose or result states, and the visual
presentation. Prefer content that the existing traces do not show well. Use a scenario (the game's
`--scenario <id>` launch option) to start in a later state only if that id is implemented in the source; omit it for
a normal launch. Derive click positions from the scene/layout code and the screenshots (screenshots may be smaller
than 1280x720; scale coordinates to the 1280x720 viewport). Leave enough frames after each action for its result to
be visible (30 frames = 1 s). Do not change the game. If feedback on earlier traces is given, fix or replace the
rejected ones and keep the accepted ones unchanged.""" % MAX_SHOWCASE
CARRIED = """
The kept_traces are the previous version's showcase demos; they are replayed unchanged on this version and kept if
they still play. Write at most max_new_traces new traces, showing what the kept traces do not (in particular what this
version adds or changes); do not repeat the kept traces."""
HIGHLIGHTS = """
implemented_highlights lists additions this version was developed to have. Make sure the demos show each one that the
source actually implements, in normal play (or an implemented scenario) and long enough to be seen; skip any the source
does not implement. They come in addition to the core gameplay loop, never instead of it."""

HIGHLIGHTS_CORE = """
implemented_highlights lists additions this version was developed to have. Additions often add screens or change the
flow, and the kept traces replay the previous version's inputs, so a kept trace that still plays may now stop short of
what it used to show. Therefore (core_demo_first) your FIRST new trace must be a fresh core-loop demo written against
this version's source: a normal launch (no scenario) from the title screen, through every screen now on that path
(menus, selection and any new screens), into actual play long enough to show the main mechanic working, and on to a
result or the next step of progression if the 20 s allow. Route it through highlights that lie on that path. If feedback
rejects it, its replacement is again the core-loop demo. Use the remaining new traces for the other highlights that the
source actually implements, in normal play (or an implemented scenario) and long enough to be seen; skip any the source
does not implement. Highlights come in addition to the core gameplay loop, never instead of it."""


HIGHLIGHTS_ENDS = """
implemented_highlights lists additions this version was developed to have. Additions often add screens or change the
flow, and the kept traces replay the previous version's inputs, so a kept trace that still plays may now stop short of
what it used to show. The judge scores each requirement by the best demo that shows it, so the new traces must show what
no kept trace shows (end_states_first): your FIRST new trace, written against this version's source, plays the core loop
through to an end state: a won or lost match or level, a completed level or reached exit, a boss fight, a finale, or a
results or progression screen. Start it from a normal launch when the 20 s allow, passing every screen now on that path
(including new ones); otherwise start from an implemented scenario close to that end state. Route it through highlights
that lie on the way. If feedback rejects it, its replacement again ends in an end state. Use the remaining new traces for
highlights that the source implements and that the kept traces and the first trace do not show, in normal play (or an
implemented scenario) and long enough to be seen; skip any the source does not implement. When no highlight remains,
show another end state or late-game situation (a defeat, a boss, the final level, an ending) the other traces do not
show. Highlights come in addition to the core loop and its end states, never instead of them."""


class ShowcaseDemo(BaseModel):
    name: str
    purpose: str
    scenario: str
    duration_frames: int
    events: list[dict]


class Showcase(BaseModel):
    demos: list[ShowcaseDemo]


def clean_trace(demo):
    """Official trace dict from a presenter demo, or raise ValueError with the reason."""
    duration = int(demo.duration_frames)
    if not 30 <= duration <= MAX_FRAMES:
        raise ValueError(f"duration_frames must be 30..{MAX_FRAMES}")
    events = []
    for event in sorted(demo.events, key=lambda e: int(e.get("frame", -1))):
        kind = event.get("type")
        frame = int(event.get("frame", -1))
        if kind not in EVENTS:
            raise ValueError(f"unsupported event type {kind!r}")
        if not 0 <= frame <= duration:
            raise ValueError(f"event frame {frame} outside 0..{duration}")
        out = {"frame": frame, "type": kind}
        if kind in MOUSE:
            x, y = int(event.get("x", -1)), int(event.get("y", -1))
            if not (0 <= x < 1280 and 0 <= y < 720):
                raise ValueError(f"mouse position ({x}, {y}) outside the 1280x720 viewport")
            out.update(x=x, y=y)
            if kind != "mouse_move":
                out["button"] = event.get("button", "left") if event.get("button") in ("left", "right") else "left"
        if kind in KEYS:
            key = str(event.get("keycode", "")).strip()
            if not key:
                raise ValueError("key event without keycode")
            out["keycode"] = key
        events.append(out)
    if not any(e["type"] != "wait" for e in events):
        raise ValueError("no input events")
    trace = {"duration_frames": duration, "events": events}
    scenario = (demo.scenario or "").strip()
    if scenario:
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,60}", scenario):
            raise ValueError(f"invalid scenario id {scenario!r}")
        trace = {"scenario": scenario, **trace}
    return trace


def slug(text):
    text = re.sub(r"^(show\d+_)+", "", text.lower())        # a revised trace keeps its own name, not the prefix
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")[:32] or "demo"


def motion(frames):
    """(changed frames, mean brightness) of a recording: consecutive frames differing by > 1.5 grey levels."""
    changed, last, bright = 0, None, []
    for path in frames:
        with Image.open(path) as image:
            grey = image.convert("L").resize((160, 90))
        bright.append(ImageStat.Stat(grey).mean[0])
        if last is not None and ImageStat.Stat(ImageChops.difference(grey, last)).mean[0] > 1.5:
            changed += 1
        last = grey
    return changed, (sum(bright) / len(bright) if bright else 0.0)


def divergence(frames_a, frames_b):
    """compare two recordings of one trace (same-index frames, mean absolute grey difference at full size)."""
    fa, fb = sorted(Path(frames_a).glob("*.png")), sorted(Path(frames_b).glob("*.png"))
    diffs = []
    for x, y in zip(fa, fb):
        with Image.open(x) as ia, Image.open(y) as ib:
            ga, gb = ia.convert("L"), ib.convert("L")
            if ga.size != gb.size:
                gb = gb.resize(ga.size)
            diffs.append(ImageStat.Stat(ImageChops.difference(ga, gb)).mean[0])
    bad = [i for i, v in enumerate(diffs) if v > STABILITY_DIFF]
    share = len(bad) / len(diffs) if diffs else 1.0
    last = bool(diffs) and diffs[-1] > STABILITY_DIFF
    return {"diverged": len(fa) != len(fb) or not diffs or last or share >= STABILITY_SHARE, "share": round(share, 3),
            "first_s": bad[0] * FRAME_INTERVAL_S if bad else None, "last_differs": last, "frames": [len(fa), len(fb)]}


def stability_check(game, traces, checks, task_id, work, stability, workers=1):
    """replay `traces` (which played once, `checks`) stability - 1 more times in fresh sandboxes; a trace is
    unstable when any later recording diverges from the first. Returns {name: {"diverged", ..., "other_last_frame"}}."""
    out = {name: {"diverged": False, "share": 0.0, "first_s": None, "last_differs": False, "replays": 1}
           for name in traces}
    for k in range(2, int(stability) + 1):
        again = replay_each(game, traces, task_id, work / f"replay{k}", workers)
        for name in traces:
            info, second = out[name], again[name]
            info["replays"] = k
            if not second["ok"]:
                info.update(diverged=True, failed=second["reason"], other_last_frame=second["last_frame"])
                continue
            d = divergence(checks[name]["frames"], second["frames"])
            if d["diverged"] and not info["diverged"]:
                info.update(d, other_last_frame=second["last_frame"])
    return out


def unstable_reason(info):
    if info.get("failed"):
        return UNSTABLE % f"the second replay failed: {info['failed']}"
    parts = [f"frames differ from about {info['first_s']:.1f} s" if info.get("first_s") is not None else "frame counts differ",
             f"{info.get('share', 0):.0%} of sampled frames differ"]
    if info.get("last_differs"):
        parts.append("the last frame differs")
    return UNSTABLE % ", ".join(parts)


def replay(game, traces, task_id, work, timeout=1800):
    """Replay `traces` ({name: trace}) on `game` with the official offline phase (stub judge). Returns
    {name: {"ok": bool, "reason": str, "last_frame": path or None, "changed": int}}."""
    import eval_official
    if work.exists():
        shutil.rmtree(work)
    export = work / "export"
    shutil.copytree(game, export / "workspace/game", ignore=shutil.ignore_patterns(".godot", "demo_outputs"))
    folder = export / "workspace/game/demo_outputs"
    folder.mkdir()
    for name, trace in traces.items():
        write_json(folder / f"{name}.json", trace)
    write_json(export / "export.json", {"task_id": task_id, "protocol": PROTOCOL + "-replay-check"})
    breakdown = eval_official.offline_phase(export, work / "out", eval_official.task_name(export), timeout, replay_only=True)
    failures = {}
    for error in breakdown.get("errors", []):
        match = re.match(r"replay failed for ([^:]+): (.*)", str(error))
        if match:
            failures[match.group(1)] = match.group(2)[:200]
    demos = {d["demo_id"]: d for d in breakdown.get("demos", [])}
    out = {}
    for name in traces:
        if not breakdown.get("build_ok", True):
            out[name] = {"ok": False, "reason": "build failed", "last_frame": None, "changed": 0}
            continue
        if name in failures or name not in demos:
            out[name] = {"ok": False, "reason": failures.get(name, "not replayed"), "last_frame": None, "changed": 0}
            continue
        frames = sorted((work / "out/offline/demos" / name / "frames").glob("*.png"))
        changed, bright = motion(frames)
        ok = changed >= 2 and bright > 3
        reason = "" if ok else ("black screen" if bright <= 3 else f"recording barely changes ({changed} changed frames)")
        out[name] = {"ok": ok, "reason": reason, "last_frame": str(frames[-1]) if frames else None, "changed": changed}
    return out


def gateway_config():
    cfg = config(ROOT / "configs/default.yaml")
    cfg["roles"]["presenter"] = "PLAYCOMPASS_SHOWCASE_MODEL"
    cfg["api"].update(max_calls=4 * ROUNDS, max_images=24, timeout_s=600, http_retries=6, http_backoff_s=15,
                      outage_wait_s=14400, extra_body={"reasoning_effort": "high"})
    cfg["api"].setdefault("role_extra_body", {})["presenter"] = {"reasoning_effort": "high"}
    return cfg


def replay_each(game, traces, task_id, work, workers=1):
    """replay() plus each trace's recording folder. workers > 1: one sandbox per trace, `workers` at a time;
    otherwise one sandbox for all traces (the original layout)."""
    if not traces:
        return {}
    if int(workers) <= 1:
        checks = replay(game, traces, task_id, work)
        return {n: {**checks[n], "frames": str(work / "out/offline/demos" / n / "frames")} for n in traces}

    def one(name):
        check = replay(game, {name: traces[name]}, task_id, work / name)[name]
        return name, {**check, "frames": str(work / name / "out/offline/demos" / name / "frames")}
    with ThreadPoolExecutor(max_workers=min(int(workers), len(traces))) as pool:
        return dict(pool.map(one, list(traces)))


def generate(game, task, evidence_path, inherited, work, gateway=None, carried=None, workers=1, stability=1,
             highlights=None, core_demo=False, end_state_demo=False):
    """Showcase traces for one checkpoint. Returns (accepted {name: trace}, inherited_ok {name: trace}, record).
    `carried` ({name: trace}, the incumbent's showcase demos) are replayed unchanged and kept if they play; the presenter
    writes the rest. Carried and inherited replays run while the presenter writes. `stability` > 1: replay check
    of the new traces (recordings per trace). `highlights`: additions this version was built for; the presenter
    is asked to show the implemented ones. `core_demo` (with highlights only): the first new trace is a fresh
    core-loop demo of this version, the highlights take the remaining slots. `end_state_demo` (with highlights
    only; wins over core_demo): the first new trace plays the core loop to an end state, the rest show highlights and
    then other end states the kept traces do not show."""
    ends = bool(end_state_demo and highlights)
    core = bool(core_demo and highlights) and not ends
    from playcompass.provider import Gateway
    os.environ.setdefault("PLAYCOMPASS_SHOWCASE_MODEL", MODEL)
    work.mkdir(parents=True, exist_ok=True)
    gateway = gateway or Gateway(gateway_config(), work / "api_usage.jsonl")
    carried = dict(list((carried or {}).items())[:MAX_SHOWCASE])
    evidence = load_evidence(evidence_path)
    shots = [f for f in select_frames(evidence, SCREENSHOTS) if f.get("image")]
    source = project_files(game, SOURCE_CHARS)
    existing = [{"name": n, "scenario": t.get("scenario"), "duration_frames": t.get("duration_frames"),
                 "events": t.get("events", [])[:40]} for n, t in inherited.items()]
    record = {"protocol": PROTOCOL, "model": os.environ["PLAYCOMPASS_SHOWCASE_MODEL"], "rounds": [], "inherited": {},
              "frames": {}}   # recording folder of every kept demo (evidence)
    if core:
        record["core_demo"] = True
    if ends:
        record["end_state_demo"] = True
    if int(stability) > 1:
        record.update(stability={"replays": int(stability)}, unstable={}, unstable_kept=[])
    fallback = {}   # unstable traces sent back for revision, kept if the revision does not take their place
    given, new_ok = [], set()   # the feedback of the latest presenter round and the traces it got accepted
    background = ThreadPoolExecutor(max_workers=2)
    pending = {"carried": background.submit(replay_each, game, carried, task["id"], work / "replay_carried", workers)
               if carried else None,
               "inherited": background.submit(replay_each, game, inherited, task["id"], work / "replay_inherited",
                                              workers) if inherited else None}
    try:
        accepted, feedback, kept = {}, [], dict(carried)
        for round_no in range(1, ROUNDS + 1):
            room = MAX_SHOWCASE - len(accepted) - len(kept)
            if room <= 0:
                break
            images = [f["image"] for f in shots]
            labels = [f"current version screenshot {f['id']} ({f.get('size')})" for f in shots]
            for item in feedback:
                if item.get("last_frame"):
                    images.append(item["last_frame"])
                    labels.append(f"last recorded frame of rejected trace {item['name']}")
                if item.get("other_last_frame"):
                    images.append(item["other_last_frame"])
                    labels.append(f"last frame of the second replay of rejected trace {item['name']}")
            payload = {"task_specification": task["specification"], "source_files": source,
                       "existing_traces": existing, "max_new_traces": room,
                       "accepted_traces": [{"name": n, **t} for n, t in accepted.items()], "feedback": feedback}
            if carried:
                payload["kept_traces"] = [{"name": n, **t} for n, t in kept.items()]
            if highlights:
                payload["implemented_highlights"] = list(highlights)
            if core:
                payload["core_demo_first"] = True
            if ends:
                payload["end_states_first"] = True
            instructions = (INSTRUCTIONS + (CARRIED if carried else "")
                            + (HIGHLIGHTS_ENDS if ends else HIGHLIGHTS_CORE if core else HIGHLIGHTS if highlights else ""))
            result = gateway.request("presenter", instructions, payload, Showcase, images=images, image_labels=labels)
            given = list(feedback)
            candidates, rejected = {}, []
            for index, demo in enumerate(result.demos[:room]):
                name = f"show{index + 1 + len(carried)}_{slug(demo.name)}"
                try:
                    trace = clean_trace(demo)
                except ValueError as exc:
                    rejected.append({"name": name, "reason": f"invalid trace: {exc}", "last_frame": None})
                    continue
                while name in carried or name in candidates or accepted.get(name, trace) != trace:
                    name += "_new"   # never overwrite a kept trace under the same name
                candidates[name] = trace
            todo = {n: t for n, t in candidates.items() if t not in accepted.values() and t not in carried.values()}
            checks = replay_each(game, todo, task["id"], work / f"replay_r{round_no}", workers)
            unstable = {}
            if int(stability) > 1:
                played = {n: todo[n] for n, c in checks.items() if c["ok"]}
                stable = stability_check(game, played, checks, task["id"], work / f"replay_r{round_no}_stability",
                                         stability, workers) if played else {}
                unstable = {n: i for n, i in stable.items() if i["diverged"]}
                record["unstable"].update({n: {k: v for k, v in i.items() if k != "other_last_frame"}
                                           for n, i in unstable.items()})
            for name, check in checks.items():
                if check["ok"] and name in unstable and round_no < ROUNDS:
                    fallback[name] = (todo[name], check["frames"])
                    rejected.append({"name": name, "reason": unstable_reason(unstable[name]),
                                     "last_frame": check["last_frame"],
                                     "other_last_frame": unstable[name].get("other_last_frame")})
                elif check["ok"]:
                    accepted[name] = todo[name]
                    record["frames"][name] = check["frames"]
                    if name in unstable:
                        record["unstable_kept"].append(name)   # last round: no revision left
                else:
                    rejected.append({"name": name, "reason": check["reason"], "last_frame": check["last_frame"]})
            new_ok = {n for n in checks if n in accepted}
            record["rounds"].append({"round": round_no, "proposed": len(result.demos), "checked": len(checks),
                                     "accepted": sorted(n for n in checks if n in accepted),
                                     "rejected": [{k: r[k] for k in ("name", "reason")} for r in rejected]})
            if pending["carried"] is not None:
                rejected += take_carried(pending, carried, accepted, record)
                kept = {}
            if not rejected or len(accepted) >= MAX_SHOWCASE:
                break
            feedback = rejected
        if pending["carried"] is not None:
            take_carried(pending, carried, accepted, record)
        # each rejected trace the last round did not replace leaves a slot; unstable originals fill those slots.
        slots = max(0, len(given) - len(new_ok))
        for name, (trace, frames) in fallback.items():
            if slots <= 0 or len(accepted) >= MAX_SHOWCASE:
                break
            if name not in accepted and trace not in accepted.values():
                accepted[name] = trace
                record["frames"][name] = frames
                record["unstable_kept"].append(name)
                slots -= 1
        accepted = dict(list(accepted.items())[:MAX_SHOWCASE])
        inherited_ok = {}
        if inherited:
            checks = pending["inherited"].result()
            inherited_ok = {n: inherited[n] for n in inherited if checks[n]["ok"]}
            record["frames"].update({n: checks[n]["frames"] for n in inherited_ok})
            record["inherited"] = {n: {k: checks[n][k] for k in ("ok", "reason", "changed")} for n in checks}
    finally:
        background.shutdown(wait=True)
    record["accepted"] = sorted(accepted)
    record["frames"] = {n: f for n, f in record["frames"].items() if n in accepted or n in inherited_ok}
    return accepted, inherited_ok, record


def take_carried(pending, carried, accepted, record):
    """Collect the carried replays once: playing traces join `accepted` first (in the incumbent's order); the others
    are returned as rejections, so the presenter may replace them."""
    checks, pending["carried"] = pending["carried"].result(), None
    ok = {n: carried[n] for n in carried if checks[n]["ok"]}
    for name in ok:
        record["frames"][name] = checks[name]["frames"]
    rest = dict(accepted)
    accepted.clear()
    accepted.update({**ok, **rest})
    record["carried"] = {n: {k: checks[n][k] for k in ("ok", "reason", "changed", "last_frame")} for n in checks}
    return [{"name": n, "reason": f"previous version's demo no longer plays: {checks[n]['reason']}",
             "last_frame": checks[n]["last_frame"]} for n in carried if not checks[n]["ok"]]
