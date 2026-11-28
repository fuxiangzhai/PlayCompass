"""Export a checkpoint and recorded interaction traces in GameCraft-Bench format.

The export contains game files, up to ten demo traces, and export metadata. Use --showcase to prioritize verified presenter demos."""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from playcompass.integrity import load_evidence, project_hash  # noqa: E402
from playcompass.util import read_json, write_json  # noqa: E402

EXPORT_PROTOCOL = "gamecraft-export-v2"
SCALE = 2                      # 640x360 logical viewport -> 1280x720 verifier viewport
MAX_FRAMES = 600               # official cap: 20 s at 30 fps
MAX_DEMOS = 10
REFERENCE_DEMOS = 3            # base showcase demos leading every later checkpoint's export
KEYS = {"left": "LEFT", "right": "RIGHT", "up": "UP", "down": "DOWN", "enter": "ENTER", "space": "SPACE",
        "escape": "ESCAPE", "shift": "SHIFT", "ctrl": "CTRL", "tab": "TAB",
        **{k: k.upper() for k in "rwasdqef"}, **{d: d for d in "12345"}}
NON_INPUT = {"wait", "mouse_move"}

def held(action):
    return {str(k) for k in action.get("keys", []) + [action.get("key", "wait")]} - NON_INPUT

def timeline_to_events(steps, total_frames):
    """steps: [(frame, action)] in the bridge's transition semantics: keys stay held until the next
    action no longer requests them; mouse actions move the pointer first. Returns GameCraft events."""
    events, active, pointer = [], set(), (640, 360)
    end = min(int(total_frames), MAX_FRAMES)
    for frame, action in steps:
        if frame >= end:
            break
        nxt = held(action)
        requested = {str(k) for k in action.get("keys", []) + [action.get("key", "wait")]}
        for key in sorted(active - nxt):
            events.append(_release(frame, key, pointer))
        if requested & {"mouse_move", "mouse_left"}:
            pointer = (int(action.get("x", 320)) * SCALE, int(action.get("y", 180)) * SCALE)
            events.append({"frame": frame, "type": "mouse_move", "x": pointer[0], "y": pointer[1]})
        for key in sorted(nxt - active):
            events.append(_press(frame, key, pointer))
        active = nxt
    for key in sorted(active):
        events.append(_release(end, key, pointer))
    events.append({"frame": end, "type": "wait"})
    return {"duration_frames": end, "events": events}

def _press(frame, key, pointer):
    if key == "mouse_left":
        return {"frame": frame, "type": "mouse_down", "button": "left", "x": pointer[0], "y": pointer[1]}
    return {"frame": frame, "type": "key_down", "keycode": KEYS[key]}

def _release(frame, key, pointer):
    if key == "mouse_left":
        return {"frame": frame, "type": "mouse_up", "button": "left", "x": pointer[0], "y": pointer[1]}
    return {"frame": frame, "type": "key_up", "keycode": KEYS[key]}

def probe_trace(probe):
    """Anchor/supplemental probe: sequential open-loop actions starting at frame 0."""
    steps, frame = [], 0
    for action in probe["input_trace"].get("actions", []):
        steps.append((frame, action))
        frame += int(action["frames"])
    steps.append((frame, {"key": "wait"}))
    trace = timeline_to_events(steps, frame)
    scenario = probe["input_trace"].get("scenario")
    # GameCraft replays launch the game with -- --scenario <id>, exactly as our harness did.
    return {"scenario": scenario, **trace} if scenario else trace

def native_trace(probe):
    player = probe["player"]
    steps = [(int(d["frame"]), d["action"]) for d in player.get("decisions", []) if "action" in d]
    return timeline_to_events(steps, int(player["total_frames"]))

def succeeded(probe):
    # Legacy (v1) evidence has no per-probe status; it recorded build_ok only.
    return probe.get("status", "ok" if probe.get("build_ok") else "failed") == "ok"

def task_anchor_ids(run):
    """IDs of the run's frozen task-level anchor probes, or None for a run without frozen_probes.json."""
    path = Path(run) / "frozen_probes.json"
    if not path.exists():
        return None
    return {p["id"] if isinstance(p, dict) else p for p in read_json(path)}


def is_task_anchor(probe, anchor_ids):
    if "player" in probe:
        return False
    if anchor_ids is not None:
        return probe["probe_id"] in anchor_ids
    return not probe["probe_id"].startswith(("pre-", "diag-"))


def inherited_demos(run):
    """(source run, [(name, trace)]) of the starting project's own demos: the native Codex submission's demo_outputs when
    the run's shared base is a native import, else (None, [])."""
    config = Path(run) / "config.json"
    shared = (read_json(config).get("shared_base") or {}) if config.exists() else {}
    if shared.get("arm") != "native":
        return None, []
    source = ROOT / shared["run"]
    folder = source / "codex_submission/game/demo_outputs"
    return str(source), [(p.stem, read_json(p)) for p in sorted(folder.glob("*.json"))]


def champion_checkpoint(manifest):
    champion = manifest.get("champion")
    matches = [c for c in manifest["checkpoints"] if c["project"] == champion]
    if not matches:
        raise ValueError("Run manifest names no champion checkpoint")
    return matches[-1]

def saved_showcase(run, entry):
    """(path, record) of the showcase written and replay-checked for this checkpoint in development: in the run's own
    showcase_<checkpoint> folder, else next to the checkpoint's evidence (<name>_evidence.json -> <name>/), e.g. the
    shared round 0 run's showcase_base for a base checkpoint. (None, {}) when there is none."""
    candidates = [Path(run) / f"showcase_{entry['name']}" / "showcase.json"]
    evidence = Path(entry.get("evidence") or "")
    if evidence.name.endswith("_evidence.json"):
        candidates.append(evidence.with_name(evidence.name.removesuffix("_evidence.json")) / "showcase.json")
    for path in candidates:
        if path.exists():
            saved = read_json(path)
            if saved.get("ok"):
                return path, saved
    return None, {}

def base_reference(run, manifest, entry):
    """(path, {name: trace}) of the base checkpoint's first REFERENCE_DEMOS saved showcase demos; empty for the
    base itself or when the base has no saved showcase."""
    base = next((c for c in manifest["checkpoints"] if c["name"] == "base"), None)
    if entry["name"] == "base" or base is None:
        return None, {}
    path, saved = saved_showcase(run, base)
    return path, dict(list((saved.get("accepted") or {}).items())[:REFERENCE_DEMOS])

def lead_with_reference(accepted, reference, playing, limit):
    """The version's showcase with the base reference demos first (in the base's order): a reference trace the version
    already has keeps the version's name; a missing one is added only if it plays on this version (`playing`)."""
    ordered = {}
    for name, trace in reference.items():
        own = next((n for n, t in accepted.items() if t == trace), None)
        if own is not None:
            ordered[own] = trace
        elif name in playing:
            ordered[name if name not in accepted else name + "_base"] = trace
    for name, trace in accepted.items():
        if name not in ordered and trace not in ordered.values():
            ordered[name] = trace
    return dict(list(ordered.items())[:limit])

def checkpoint_entry(manifest, checkpoint):
    return champion_checkpoint(manifest) if checkpoint in (None, "champion") else \
        next(c for c in manifest["checkpoints"] if c["name"] == checkpoint)

def export_run(run, out, checkpoint=None, demo_run=None, demo_checkpoint="base", showcase=False, showcase_file=None):
    """demo_run (analysis only, not the official protocol): take the demo traces from another run's checkpoint
    evidence (e.g. the shared native base), so every checkpoint of a task is replayed with the same inputs.
    showcase_file (analysis only, with showcase): use this showcase.json, e.g. one regenerated for the same
    checkpoint with another presenter setting, instead of the one saved in development (fixed-game presenter test)."""
    run, out = Path(run).resolve(), Path(out).resolve()
    manifest = read_json(run / "manifest.json")
    if manifest.get("status") != "completed":
        raise ValueError("Only completed runs are exported")
    entry = checkpoint_entry(manifest, checkpoint)
    project = Path(entry["project"])
    phash = project_hash(project)
    if entry.get("project_hash") and phash != entry["project_hash"]:
        raise ValueError("Checkpoint source changed after development")
    evidence = load_evidence(entry["evidence"])
    if evidence.get("project_hash") != phash:
        raise ValueError("Evidence does not belong to this source")
    demo_evidence, demo_source = evidence, None
    if demo_run:
        demo_manifest = read_json(Path(demo_run) / "manifest.json")
        demo_entry = checkpoint_entry(demo_manifest, demo_checkpoint)
        demo_evidence = load_evidence(demo_entry["evidence"])
        if demo_evidence.get("project_hash") != project_hash(Path(demo_entry["project"])):
            raise ValueError("Demo evidence does not belong to its source")
        demo_source = {"run": str(Path(demo_run).resolve()), "checkpoint": demo_entry["name"],
                       "evidence": demo_entry["evidence"], "evidence_digest": demo_evidence["integrity"]["digest"]}
    if out.exists():
        raise FileExistsError(out)
    final, out = out, out.with_name(out.name + ".partial")
    if out.exists():
        shutil.rmtree(out)
    game = out / "workspace" / "game"
    shutil.copytree(project, game, ignore=shutil.ignore_patterns(".godot", "*.uid", "demo_outputs"))
    demos = game / "demo_outputs"
    demos.mkdir()
    # R-B (v2): the starting project's own demos, then task-level anchors (no diagnostic probes), then native
    # episodes; the verifier evaluates the first 10 by filename.
    anchor_ids = task_anchor_ids(Path(demo_run) if demo_run else run)
    anchors = [p for p in demo_evidence["probes"] if is_task_anchor(p, anchor_ids) and succeeded(p)]
    natives = [p for p in demo_evidence["probes"] if "player" in p and succeeded(p)]
    inherited_from, inherited = inherited_demos(run)
    front, showcase_record = [("codex", stem, trace) for stem, trace in inherited], None
    if showcase:                       # v3 : demos written for this version, then still-playing Codex demos
        sys.path.insert(0, str(ROOT / "scripts/gamecraft"))
        import showcase as presenter
        saved_path, saved = (Path(showcase_file).resolve(), read_json(showcase_file)) if showcase_file \
            else saved_showcase(run, entry)
        if showcase_file and not saved.get("ok"):
            raise ValueError(f"{showcase_file}: not a successful showcase")
        if saved:   # the demos written and replay-checked for this version in development
            accepted, inherited_ok = saved["accepted"], saved["inherited_ok"]
            showcase_record = {**(saved.get("record") or {}), "reused_from": str(saved_path)}
        else:
            accepted, inherited_ok, showcase_record = presenter.generate(
                game, read_json(run / "task.json"), entry["evidence"], dict(inherited),
                ROOT / "data/tmp/showcase" / final.name)
        reference_path, reference = base_reference(run, manifest, entry)
        if reference:   # the base's first showcase demos lead, so base and final share the same scenes
            missing = {n: t for n, t in reference.items() if t not in accepted.values()}
            checks = presenter.replay_each(game, missing, manifest["task_id"],
                                           ROOT / "data/tmp/showcase" / (final.name + "-reference")) if missing else {}
            playing = {n for n, c in checks.items() if c["ok"]}
            accepted = lead_with_reference(accepted, reference, playing, presenter.MAX_SHOWCASE)
            showcase_record = {**showcase_record, "reference": {
                "from": str(reference_path), "names": list(reference),
                "replayed": {n: {"ok": c["ok"], "reason": c.get("reason", "")} for n, c in checks.items()}}}
        front = [("show", n, t) for n, t in accepted.items()] + [("codex", n, t) for n, t in inherited_ok.items()]
    written = []
    for kind, name_stem, trace in front:
        if len(written) >= MAX_DEMOS:
            break
        name = f"{len(written) + 1:02d}_{kind}_{name_stem}"[:60] + ".json"
        write_json(demos / name, trace)
        written.append({"file": name, "source": kind, "probe_id": name_stem,
                        "duration_frames": trace.get("duration_frames"), "events": len(trace.get("events", []))})
    for kind, probes, make in (("anchor", anchors, probe_trace), ("native", natives, native_trace)):
        for probe in probes:
            if len(written) >= MAX_DEMOS:
                break
            trace = make(probe)
            name = f"{len(written) + 1:02d}_{kind}_{probe['probe_id']}"[:60] + ".json"
            write_json(demos / name, trace)
            written.append({"file": name, "source": kind, "probe_id": probe["probe_id"],
                            "duration_frames": trace["duration_frames"], "events": len(trace["events"])})
    if not written:
        raise ValueError("No successful probe or native episode to convert into a demo trace")
    record = {"protocol": EXPORT_PROTOCOL, "run": str(run), "task_id": manifest["task_id"], "checkpoint": entry["name"],
              "project_hash": phash, "evidence": entry["evidence"], "evidence_digest": evidence["integrity"]["digest"],
              "rubric_version": entry.get("rubric_version"), "demos": written, "inherited_demos_from": inherited_from,
              "notes": "Traces replay recorded inputs open-loop in real time; coordinates scaled x2 to 1280x720."}
    if showcase:
        record.update(protocol="gamecraft-export-v3.1", showcase=showcase_record)
    if demo_source:
        record.update(protocol=record["protocol"] + "-fixed-demos", demo_source=demo_source)
    if showcase and showcase_file:
        record.update(protocol=record["protocol"] + "-regen-showcase", showcase_file=str(Path(showcase_file).resolve()))
    write_json(out / "export.json", record)
    out.rename(final)
    return record

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint", default="champion", help="champion (default), base, or round_NNN")
    parser.add_argument("--demo-run", help="analysis only: take demo traces from this run's --demo-checkpoint evidence")
    parser.add_argument("--demo-checkpoint", default="base")
    parser.add_argument("--showcase", action="store_true",
                        help="export v3: showcase demos written and replay-checked for this checkpoint")
    parser.add_argument("--showcase-file", help="analysis only (with --showcase): use this showcase.json instead of "
                                                 "the one saved in development")
    args = parser.parse_args()
    if args.showcase_file and not args.showcase:
        parser.error("--showcase-file needs --showcase")
    print(json.dumps(export_run(args.run, args.out, args.checkpoint, args.demo_run, args.demo_checkpoint, args.showcase,
                                args.showcase_file), indent=2))

if __name__ == "__main__":
    main()
