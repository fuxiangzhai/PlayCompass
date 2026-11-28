"""Record and replay showcase demos, then add their frames to development evidence."""
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

from .diagnostics import combine
from .integrity import project_hash, seal
from .util import ROOT, digest, read_json, write_json

PROTOCOL = "showcase-evidence-v1"


def showcase_policy(cfg):
    evaluation = cfg.get("evaluation", {})
    showcase = evaluation.get("showcase") or {}
    return {"enabled": bool(showcase.get("enabled")) and bool(evaluation.get("visual", True)),
            "frames_per_showcase": int(showcase.get("frames_per_showcase", 4)),
            "frames_per_codex": int(showcase.get("frames_per_codex", 2)),
            "max_frames": int(showcase.get("max_frames", 16)),
            "carry": int(showcase.get("carry", 0)),
            "replay_workers": int(showcase.get("replay_workers", 1)),
            "motion_strip": int(showcase.get("motion_strip", 0)),
            "stability_replays": stability_replays(showcase)}


def stability_replays(showcase):
    """recordings per new showcase trace (1 = no replay-robustness check)."""
    value = int(showcase.get("stability_replays", 1))
    if not 1 <= value <= 3:
        raise ValueError("evaluation.showcase.stability_replays must be 1..3")
    return value


def carried_traces(evidence, policy):
    """The first `carry` showcase demos of a version (its evidence's showcase record), in their order; {} without one."""
    record = (evidence or {}).get("showcase", {}).get("record")
    if policy["carry"] <= 0 or not record or not Path(record).exists():
        return {}
    saved = read_json(record)
    return dict(list((saved.get("accepted") or {}).items())[:policy["carry"]]) if saved.get("ok") else {}


def inherited_traces(cfg):
    """The starting project's own demos: the native Codex submission's demo_outputs when the shared base is a native import."""
    shared = cfg.get("shared_base") or {}
    if shared.get("arm") != "native":
        return {}
    folder = ROOT / shared["run"] / "codex_submission/game/demo_outputs"
    return {p.stem: read_json(p) for p in sorted(folder.glob("*.json"))}


def _presenter():
    path = str(ROOT / "scripts/gamecraft")
    if path not in sys.path:
        sys.path.insert(0, path)
    import showcase
    return showcase


def _sample(paths, k):
    if k <= 0 or not paths:
        return []
    if len(paths) <= k:
        return list(paths)
    if k == 1:
        return [paths[len(paths) // 2]]
    return [paths[round(i * (len(paths) - 1) / (k - 1))] for i in range(k)]


STRIP_WIDTH = 480


def motion_window(paths, k):
    """Start of the k consecutive frames with the most change (mean grey difference, 160x90); earliest on ties."""
    if len(paths) <= k:
        return 0
    greys = []
    for path in paths:
        with Image.open(path) as image:
            greys.append(image.convert("L").resize((160, 90)))
    diffs = [ImageStat.Stat(ImageChops.difference(a, b)).mean[0] for a, b in zip(greys, greys[1:])]
    return max(range(len(paths) - k + 1), key=lambda i: (round(sum(diffs[i:i + k - 1]), 6), -i))


def motion_strip(paths, k, out):
    """One image: the k consecutive frames of `paths` with the most change, scaled to STRIP_WIDTH and tiled left to
    right with a 6-pixel separator. Returns (strip path, [source frame paths])."""
    start = motion_window(paths, k)
    chosen = list(paths[start:start + k])
    tiles = []
    for path in chosen:
        with Image.open(path) as image:
            width, height = image.size
            tiles.append(image.convert("RGB").resize((STRIP_WIDTH, max(1, round(height * STRIP_WIDTH / width)))))
    gap = 6
    strip = Image.new("RGB", (len(tiles) * STRIP_WIDTH + gap * (len(tiles) - 1), max(t.size[1] for t in tiles)),
                      (255, 255, 255))
    for index, tile in enumerate(tiles):
        strip.paste(tile, (index * (STRIP_WIDTH + gap), 0))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    strip.save(out)
    return Path(out), chosen


def showcase_groups(result, policy, strips=None):
    """[(probe_id, purpose, [frame paths])]: showcase demos first, then inherited Codex demos that still play.
    strips: folder for motion strips (with policy motion_strip > 1, the first image of each showcase demo)."""
    groups, carried = [], {n for n, c in result.get("carried", {}).items() if c.get("ok")}
    for kind, names, per in (("showcase", result.get("accepted", []), policy["frames_per_showcase"]),
                             ("codex", result.get("inherited_ok", []), policy["frames_per_codex"])):
        for name in names:
            folder = result.get("frames", {}).get(name)
            recording = sorted(Path(folder).glob("*.png")) if folder else []
            k = policy.get("motion_strip", 0)
            strip = kind == "showcase" and strips is not None and k > 1 and len(recording) >= k
            pngs = _sample(recording, per - 1 if strip else per)
            if strip:
                path, _ = motion_strip(recording, k, Path(strips) / f"{name}.png")
                pngs = [path] + pngs
            if pngs:
                purpose = (f"{kind} demo '{name}' replayed by the official verifier (fresh launch, 1280x720, real time); "
                           + (f"its first image is a MOTION STRIP: {k} consecutive frames of the recording, left to right "
                              "(the part with the most change), then frames sampled evenly from the recording"
                              if strip else "frames sampled evenly from its recording"))
                if name in carried:
                    purpose += "; the same input script as the compared version's demo of this name (paired evidence)"
                groups.append((f"{kind}-{name}"[:60], purpose, pngs))
    return groups


def paired_failures(result):
    """[(probe_id, purpose, [last frame])] for every carried demo that did not play on this version."""
    groups = []
    for name, check in result.get("carried", {}).items():
        if check.get("ok"):
            continue
        purpose = (f"PAIRED CHECK: the compared version's showcase demo '{name}' (the same input script) played on the "
                   f"compared version, but its official replay on THIS version failed ({check.get('reason')}). This can "
                   "be a broken route or control, or an intended change of what that route reaches; judge it with the "
                   "other evidence" + ("; the image is the last recorded frame" if check.get("last_frame") else ""))
        last = check.get("last_frame")
        groups.append((f"paired-{name}"[:60], purpose, [Path(last)] if last and Path(last).is_file() else []))
    return groups


def showcase_document(evidence, groups):
    probes, frames = [], []
    for probe_id, purpose, pngs in groups:
        probes.append({"probe_id": probe_id, "purpose": purpose, "build_ok": True, "status": "ok",
                       "evaluation_valid": True, "logs": {}, "events": [],
                       "input_trace": {"official_demo_replay": True}})
        for index, png in enumerate(pngs):
            with Image.open(png) as image:
                size = list(image.size)
            frames.append({"id": f"{probe_id}:f{index:05d}", "frame": index, "image": str(png), "image_error": 0,
                           "self_reported_state": {}, "nonblank": True, "size": size})
    return {"protocol": PROTOCOL, "project_hash": evidence["project_hash"], "build_ok": True, "status": "ok",
            "evaluation_valid": True, "probes": probes, "frames": frames}


def round_robin(groups, limit):
    ids, index = [], 0
    while len(ids) < limit and any(index < len(g[2]) for g in groups):
        for probe_id, _, pngs in groups:
            if index < len(pngs) and len(ids) < limit:
                ids.append(f"{probe_id}:f{index:05d}")
        index += 1
    return ids


def observe_showcase(journal, gateway, cfg, task, name, project, evidence, evidence_path, run, incumbent=None,
                     highlights=None, core_demo=False, end_state_demo=False):
    """(evidence, path) of a version with its showcase frames; unchanged when disabled, the build failed, or the
    presenter produced nothing that plays. The presenter calls go through the run's gateway (same ledger and budget)
    and the step is a journal stage, so a resume reuses it without paying again. `incumbent`: the evidence of the
    version this one is compared with; its first `carry` showcase demos are replayed on this version.
    `highlights`: target-list entries this version was built for or already achieved; the presenter shows the
    ones the source implements. `core_demo` (targets.core_demo, only with highlights): the presenter's first new
    trace is a fresh core-loop demo of this version; it enters the stage inputs only when on. `end_state_demo` (
    targets.end_state_demo, only with highlights; wins over core_demo): the first new trace plays the core loop to an end
    state; it enters the stage inputs only when on."""
    ends = bool(end_state_demo and highlights)
    core = bool(core_demo and highlights) and not ends
    policy = showcase_policy(cfg)
    if not policy["enabled"] or not evidence.get("build_ok"):
        return evidence, evidence_path
    folder = Path(run) / f"showcase_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    inherited = inherited_traces(cfg)
    carried = carried_traces(incumbent, policy)
    workers = policy["replay_workers"]

    def produce():
        try:
            accepted, inherited_ok, record = _presenter().generate(
                Path(project), task.model_dump(), str(evidence_path), dict(inherited), folder / "work", gateway=gateway,
                **({"carried": dict(carried)} if carried else {}), **({"workers": workers} if workers > 1 else {}),
                **({"stability": policy["stability_replays"]} if policy["stability_replays"] > 1 else {}),
                **({"highlights": list(highlights)} if highlights else {}), **({"core_demo": True} if core else {}),
                **({"end_state_demo": True} if ends else {}))
            saved = {"ok": True, "accepted": accepted, "inherited_ok": inherited_ok, "record": record}
        except Exception as exc:
            saved = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
        write_json(folder / "showcase.json", {"protocol": PROTOCOL, **saved,
                                              **({"highlights": list(highlights)} if highlights else {}),
                                              **({"core_demo": True} if core else {}),
                                              **({"end_state_demo": True} if ends else {})})
        return {"ok": saved["ok"], "accepted": sorted(saved.get("accepted", {})),
                "carried": (saved.get("record") or {}).get("carried", {}),
                "inherited_ok": sorted(saved.get("inherited_ok", {})),
                "frames": (saved.get("record") or {}).get("frames", {}), "error": saved.get("error")}

    # The keys enter the stage inputs only when used, so earlier runs keep their journal keys on resume.
    stage_policy = {k: v for k, v in policy.items()        # motion strips are drawn after the stage, never inputs
                    if (k, v) not in (("carry", 0), ("replay_workers", 1), ("stability_replays", 1)) and k != "motion_strip"}
    inputs = {"protocol": PROTOCOL, "source_hash": project_hash(project),
              "evidence_digest": (evidence.get("integrity") or {}).get("digest"),
              "policy": stage_policy, "inherited": digest(inherited)}
    if carried:
        inputs["carried"] = digest(carried)
    if highlights:
        inputs["highlights"] = digest(list(highlights))
    if core:
        inputs["core_demo"] = True
    if ends:
        inputs["end_state_demo"] = True
    result = journal.call(f"showcase.{name}", inputs, produce, artifacts=[folder])
    # Strips live outside the stage's sealed artifact folder and are redrawn deterministically on resume.
    groups = showcase_groups(result, policy, Path(run) / f"showcase_{name}_strips") if result.get("ok") else []
    failed = paired_failures(result) if result.get("ok") else []
    if not groups and not failed:
        return evidence, evidence_path
    path = Path(run) / f"showcase_{name}_evidence.json"   # outside the stage's sealed artifact folder
    merged = combine(evidence, showcase_document(evidence, failed + groups), path)
    ids = [f"{probe_id}:f00000" for probe_id, _, pngs in failed if pngs] + round_robin(groups, policy["max_frames"])
    merged["priority_frame_ids"] = list(dict.fromkeys(ids + list(evidence.get("priority_frame_ids", []))))
    merged["showcase"] = {"protocol": PROTOCOL, "record": str(folder / "showcase.json"), "priority_frames": len(ids),
                          "showcase_demos": len(result.get("accepted", [])),
                          "codex_demos": len(result.get("inherited_ok", [])), "carried": result.get("carried", {})}
    seal(merged, path)
    return merged, path
