#!/usr/bin/env python
"""Official GameCraft-Bench scoring of a batch experiment.

    .venv/bin/python scripts/gamecraft/score.py base       # Native: recording 1 (2 judge repeats) + recording 2 (1)
    .venv/bin/python scripts/gamecraft/score.py classify   # freeze results/gamecraft/realtime_tasks.<experiment>.json
    .venv/bin/python scripts/gamecraft/score.py methods [--fixed-demos]

Recording 1 (the official replay) -> results/gamecraft/official/<exp>/ and official_scores.<exp>.csv.
Recording 2 (an independent offline replay of the same export; a fresh out-root, so offline/breakdown.json is not
reused) -> results/gamecraft/official/<exp>-replay2/ and official_scores.<exp>-replay2.csv. --fixed-demos scores the
same checkpoints exported with the demos of their shared native base under the tag <exp>-fixeddemo (diagnostic only).

Native is scored with Codex's own submission and demos. Native+Demos is the base checkpoint of the native-demos runs,
exported with the presenter's showcase demos. Fixed-Verify and PlayCompass export their final choice (and the
champion when it differs) with showcase demos.

Real-time tasks (fixed before any developed method is scored): genre in REALTIME_GENRES, or a native base whose two
recordings diverge (some demo frame differs by more than FRAME_DIFF mean grey levels, or the rewards differ by more
than REWARD_DIFF). Real-time tasks: every checkpoint gets both recordings, 1 judge repeat each; other tasks get
recording 1 only, 2 judge repeats. A checkpoint's score is the mean of its recordings' means (analyze.py).
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from playcompass.util import now, read_json, write_json  # noqa: E402

DATA = ROOT / "results/gamecraft"
SPLITS = ROOT / "data/gamecraft/splits.json"
REALTIME_PROTOCOL = "realtime-two-recordings-v1"
# Judge repeats per recording.
BASE_REPEATS = (2, 1)
REALTIME_REPEATS = 1
OTHER_REPEATS = 2
REALTIME_GENRES = ("horror", "shooter", "platformer", "racing", "sports", "rhythm")
FRAME_DIFF = 2.0
REWARD_DIFF = 0.03
BASE_ARM = "native"          # shared starting game of every method
STARTING_ARMS = ("native", "native-demos")   # methods whose checkpoint is the starting game


def index_path(experiment):
    return DATA / f"runs_index.{experiment}.csv"


def scores_csv(tag):
    return DATA / f"official_scores.{tag}.csv"


def genre(task_id):
    return task_id.removeprefix("gamecraft-").split("-")[0]


def latest_rows(experiment, tasks, statuses=("completed", "budget_exhausted")):
    last = {}
    with index_path(experiment).open() as handle:
        for row in csv.DictReader(handle):
            if row["task_id"] in tasks:
                last[(row["arm"], row["task_id"], row["seed"])] = row
    return {k: r for k, r in last.items() if r["status"] in statuses}


def failed_with_submission(row):
    """A failed native import that still left a Codex submission (project.godot): scored officially."""
    return row["status"] == "failed" and (ROOT / row["run"] / "codex_submission/game/project.godot").is_file()


def checkpoints(run, arm):
    """Starting-game methods: base only. Developed methods: base (for the gain), the final choice (retrospective; the
    champion without one) and the champion when it differs (secondary report); the base is never listed twice."""
    manifest = read_json(ROOT / run / "manifest.json")
    out = ["base"]
    champion = Path(manifest.get("champion") or "").name
    final = (manifest.get("final_choice") or {}).get("checkpoint") or champion
    if arm not in STARTING_ARMS:
        out += [name for name in dict.fromkeys((final, champion)) if name and name != "base"]
    if manifest.get("round0") and arm not in STARTING_ARMS:
        out.remove("base")      # the shared round-0 base is scored once, through the native-demos method
    return out


def valid_repeats(tag, model):
    """Distinct valid repeat indices per export name (eval_official re-appends rows of reused breakdowns)."""
    counts = defaultdict(set)
    path = scores_csv(tag)
    if path.exists():
        with path.open() as handle:
            for row in csv.DictReader(handle):
                if row.get("model") == model and str(row.get("errors") or "0").strip() == "0":
                    counts[Path(row["export"]).name].add(row.get("repeat"))
    return {k: len(v) for k, v in counts.items()}


def export_codex_submission(row, out):
    """Native: the Codex submission exactly as left in /workspace/game, with its own demo traces (official protocol)."""
    run = ROOT / row["run"]
    manifest = read_json(run / "manifest.json")
    game = run / "codex_submission/game"
    demos = sorted(p.name for p in (game / "demo_outputs").glob("*.json"))
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(game, tmp / "workspace/game")
    write_json(tmp / "export.json", {"protocol": "gamecraft-export-v1-codex-submission", "run": str(run),
                                     "task_id": manifest["task_id"], "checkpoint": "base",
                                     "project_hash": manifest["checkpoints"][0]["project_hash"],
                                     "demos": [{"file": d, "source": "codex"} for d in demos],
                                     "codex": manifest.get("codex", {}).get("trial")})
    tmp.rename(out)


def export(row, arm, task, checkpoint, tag, demo_run=None):
    out = DATA / "exports" / tag / f"{arm}-{task.removeprefix('gamecraft-')}-s{row['seed']}-{checkpoint}"
    if not out.exists() and arm == BASE_ARM and not demo_run:
        out.parent.mkdir(parents=True, exist_ok=True)
        export_codex_submission(row, out)
    if out.exists() and arm != BASE_ARM:
        protocol = read_json(out / "export.json").get("protocol", "")
        if not protocol.startswith("gamecraft-export-v3"):
            raise SystemExit(f"{out} is a {protocol or 'v1'} export; move it away before scoring (showcase exports only)")
    if not out.exists():
        cmd = [sys.executable, "scripts/gamecraft/export_gamecraft.py", "--run", row["run"], "--out", str(out),
               "--checkpoint", checkpoint, "--showcase"]
        if demo_run:
            cmd += ["--demo-run", demo_run, "--demo-checkpoint", "base"]
        out.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        (out.parent / f"{out.name}.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            print("export failed", out.name, flush=True)
            return None
    return out


def evaluate(exports, tag, repeats, args):
    """Score exports that have no valid row yet; partially scored exports are listed, never re-scored automatically."""
    have = valid_repeats(tag, args.judge_model)
    todo = [e for e in exports if have.get(e.name, 0) == 0]
    partial = [e.name for e in exports if 0 < have.get(e.name, 0) < repeats]
    if partial:
        print(json.dumps({"tag": tag, "partial_not_rescored": partial}), flush=True)
    print(json.dumps({"tag": tag, "repeats": repeats, "exports": len(todo)}), flush=True)
    if not todo:
        return
    listing = DATA / "lists" / f"exports.{tag}.r{repeats}.txt"
    listing.parent.mkdir(parents=True, exist_ok=True)
    listing.write_text("\n".join(str(e) for e in todo) + "\n")
    subprocess.run([sys.executable, "scripts/gamecraft/eval_official.py", "--exports-file", str(listing),
                    "--judge", "openai", "--model", args.judge_model, "--repeats", str(repeats),
                    "--jobs", str(args.jobs), "--judge-jobs", str(args.judge_jobs),
                    "--out-root", str(DATA / "official" / tag), "--scores-csv", str(scores_csv(tag))],
                   cwd=ROOT, check=True)


def realtime_path(experiment):
    return DATA / f"realtime_tasks.{experiment}.json"


def frame_divergence(demos_a, demos_b):
    """Per demo: max over same-index frames of the mean absolute grey-level difference between two recordings."""
    from PIL import Image, ImageChops, ImageStat
    out = {}
    for demo in sorted(p.name for p in Path(demos_a).iterdir() if p.is_dir()):
        fa = sorted((Path(demos_a) / demo / "frames").glob("*.png"))
        fb = sorted((Path(demos_b) / demo / "frames").glob("*.png"))
        worst = 0.0 if len(fa) == len(fb) else 255.0  # different frame counts: treated as diverged
        for x, y in zip(fa, fb):
            ia, ib = Image.open(x).convert("L"), Image.open(y).convert("L")
            if ia.size != ib.size:
                ib = ib.resize(ia.size)
            worst = max(worst, ImageStat.Stat(ImageChops.difference(ia, ib)).mean[0])
        out[demo] = worst
    return out


def base_phase(args, tasks):
    rows = latest_rows(args.experiment, tasks, statuses=("completed", "budget_exhausted", "failed"))
    exports = [e for (arm, task, _), row in sorted(rows.items()) if arm == BASE_ARM
               and (row["status"] != "failed" or failed_with_submission(row))
               for e in [export(row, arm, task, "base", args.experiment)] if e]
    evaluate(exports, args.experiment, BASE_REPEATS[0], args)
    evaluate(exports, f"{args.experiment}-replay2", BASE_REPEATS[1], args)


def mean_reward(tag, name, model):
    path, values = scores_csv(tag), []
    with path.open() as handle:
        for row in csv.DictReader(handle):
            if Path(row["export"]).name == name and row.get("model") == model and str(row.get("errors") or "0") == "0":
                values.append(float(row["reward"]))
    return sum(values) / len(values) if values else None


def classify(args, tasks):
    if realtime_path(args.experiment).exists():
        raise SystemExit(f"{realtime_path(args.experiment).relative_to(ROOT)} is frozen; it is never rewritten")
    path = scores_csv(args.experiment)
    if path.exists():
        with path.open() as handle:
            scored = {Path(r["export"]).name for r in csv.DictReader(handle)}
        developed = sorted(n for n in scored if not n.startswith(f"{BASE_ARM}-"))
        if developed:
            raise SystemExit(f"Developed methods already have official scores ({developed[:3]}...): too late to classify")
    rows = latest_rows(args.experiment, tasks, statuses=("completed", "budget_exhausted", "failed"))
    out = {}
    for task in sorted(tasks):
        seeds, failed = {}, False
        for (arm, t, seed), row in sorted(rows.items()):
            if arm != BASE_ARM or t != task:
                continue
            if row["status"] == "failed":       # no method starts from a failed base: nothing to classify
                failed = True
                continue
            name = f"{BASE_ARM}-{task.removeprefix('gamecraft-')}-s{seed}-base"
            r1 = mean_reward(args.experiment, name, args.judge_model) if scores_csv(args.experiment).exists() else None
            r2 = mean_reward(f"{args.experiment}-replay2", name, args.judge_model) \
                if scores_csv(f"{args.experiment}-replay2").exists() else None
            d1 = DATA / "official" / args.experiment / name / "offline/demos"
            d2 = DATA / "official" / f"{args.experiment}-replay2" / name / "offline/demos"
            if r1 is None or r2 is None or not d1.is_dir() or not d2.is_dir():
                raise SystemExit(f"{name}: both recordings must be scored before classification")
            frames = frame_divergence(d1, d2)
            seeds[seed] = {"reward_1": round(r1, 4), "reward_2": round(r2, 4),
                           "max_frame_diff": round(max(frames.values() or [0.0]), 2),
                           "diverged_demos": sorted(d for d, v in frames.items() if v > FRAME_DIFF)}
        if not seeds and failed:
            out[task] = {"realtime": False, "base_failed": True, "seeds": {}}
            continue
        if not seeds:
            raise SystemExit(f"{task}: no completed {BASE_ARM} base")
        by_genre = genre(task) in REALTIME_GENRES
        by_replay = any(s["diverged_demos"] or abs(s["reward_1"] - s["reward_2"]) > REWARD_DIFF for s in seeds.values())
        out[task] = {"realtime": by_genre or by_replay, "by_genre": by_genre, "by_replay": by_replay, "seeds": seeds}
    write_json(realtime_path(args.experiment), {
        "protocol": REALTIME_PROTOCOL, "experiment": args.experiment, "created_at": now(),
        "rule": {"genres": list(REALTIME_GENRES), "frame_diff": FRAME_DIFF, "reward_diff": REWARD_DIFF},
        "realtime_tasks": sorted(t for t, v in out.items() if v["realtime"]), "tasks": out})
    print(json.dumps({"realtime_tasks": sorted(t for t, v in out.items() if v["realtime"])}, indent=2))


def methods_phase(args, tasks):
    if not realtime_path(args.experiment).exists():
        raise SystemExit("Classify real-time tasks first (score.py classify)")
    realtime = set(read_json(realtime_path(args.experiment))["realtime_tasks"])
    tag = f"{args.experiment}-fixeddemo" if args.fixed_demos else args.experiment
    groups = defaultdict(list)  # realtime -> exports
    for (arm, task, _), row in sorted(latest_rows(args.experiment, tasks).items()):
        if arm == BASE_ARM and not args.fixed_demos:
            continue  # scored in the base phase
        demo_run = None
        if args.fixed_demos:
            manifest = read_json(ROOT / row["run"] / "manifest.json")
            demo_run = str(ROOT / (manifest["shared_base"]["run"] if arm != BASE_ARM else row["run"]))
        for checkpoint in (checkpoints(row["run"], arm) if not args.fixed_demos or arm == BASE_ARM
                           else checkpoints(row["run"], arm)[1:]):
            out = export(row, arm, task, checkpoint, tag, demo_run)
            if out:
                groups[task in realtime].append(out)
    evaluate(groups[False], tag, OTHER_REPEATS, args)
    evaluate(groups[True], tag, REALTIME_REPEATS, args)
    evaluate(groups[True], f"{tag}-replay2", REALTIME_REPEATS, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=["base", "classify", "methods"])
    parser.add_argument("--experiment", default="main")
    parser.add_argument("--fixed-demos", action="store_true", help="methods phase: score with the shared base demos")
    parser.add_argument("--judge-model", default="gpt-5.6", help="official judge model (the paper used gpt-5.6)")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--judge-jobs", type=int, default=8)
    parser.add_argument("--tasks", nargs="+", help="score only these tasks (id or upstream name), e.g. a trial subset")
    args = parser.parse_args()
    tasks = {e["id"] for e in read_json(SPLITS)["main"]} if args.experiment == "main" else \
        {r["task_id"] for r in csv.DictReader(index_path(args.experiment).open())}
    if args.tasks:
        wanted = {t if t.startswith("gamecraft-") else f"gamecraft-{t}" for t in args.tasks}
        if wanted - tasks:
            raise SystemExit(f"unknown tasks: {sorted(wanted - tasks)}")
        tasks = wanted
    {"base": base_phase, "classify": classify, "methods": methods_phase}[args.phase](args, tasks)


if __name__ == "__main__":
    main()
