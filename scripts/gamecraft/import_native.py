"""Import native Codex results from the official GameCraft-Bench Harbor harness as the ``native`` method: the
native-agent baseline and the shared starting game of every other method.

    .venv/bin/python scripts/gamecraft/import_native.py --jobs-root <harbor-jobs-dir> --model <codex-model> [--seed 0]

For each task of data/gamecraft/splits.json, the newest Harbor trial under --jobs-root is imported once into
runs/<ts>_import_codex_<task_id>/ :
    codex_submission/game/   the submission exactly as Codex left /workspace/game (with its demo_outputs); the Native
                             official score uses it unchanged
    projects/base/           the same project without demo_outputs (and without .godot/.git caches): the shared base
    asset_selection.json     the library packs Codex copied files from (file name + size match, at most 6), so every
                             method sees the same packs; no model call
    build_check/             headless build check of projects/base (no model call)
    manifest.json, config.json
and a batch job (results/gamecraft/jobs/<experiment>/native/<task>/s<seed>/job.json + attempts/NN.json) plus one
index row, so ``launch.shared_base: {arm: native}`` resolves it. Nothing in the project is edited. A trial without
project.godot, or whose build check fails, is imported with status "failed" (the other methods then never start on
that task). Absolute references to the mounted asset libraries (/workspace/assets/...) are listed in the manifest as
warnings, not rewritten.
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/gamecraft"))
import batch  # noqa: E402
from playcompass import assets as asset_lib  # noqa: E402
from playcompass.integrity import project_hash  # noqa: E402
from playcompass.runtime import check_build, copy_project, project_files  # noqa: E402
from playcompass.util import now, read_json, write_json  # noqa: E402

ARM = "native"
IMPORT_PROTOCOL = "codex-harbor-import-v1"
TEXT_SUFFIXES = {".gd", ".tscn", ".tres", ".godot", ".cfg", ".json", ".import"}
EXTERNAL = re.compile(r"/workspace/assets/[^\s\"')]+")


def trials(jobs_root):
    """Newest Harbor trial per task name: {task_name: trial_dir}."""
    found = {}
    for result in sorted(Path(jobs_root).glob("*/*/result.json"), key=lambda p: p.stat().st_mtime):
        data = read_json(result)
        name = (data.get("task_name") or "").split("/")[-1]
        if name:
            found[name] = result.parent
    return found


_PACK_INDEX = None


def pack_index():
    """(file name, size) -> pack ids, over every pack present on disk."""
    global _PACK_INDEX
    if _PACK_INDEX is None:
        _PACK_INDEX = {}
        for row in asset_lib.catalog():
            for f in asset_lib._files(asset_lib.pack_root(row["id"])):
                _PACK_INDEX.setdefault((f.name, f.stat().st_size), set()).add(row["id"])
    return _PACK_INDEX


def detect_packs(game, max_packs=asset_lib.DEFAULTS["max_packs"]):
    counts = {}
    for f in game.rglob("*"):
        if f.is_file() and f.suffix.lower() in asset_lib.SUFFIXES and ".godot" not in f.parts:
            for pack in pack_index().get((f.name, f.stat().st_size), ()):
                counts[pack] = counts.get(pack, 0) + 1
    return [p for p, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_packs]], counts


def source_chars(project):
    """Characters the agents' source view would hold (same file rule as runtime.project_files, no budget)."""
    return sum(len(v) for v in project_files(project, max_chars=10 ** 12).values())


def codex_log_tokens(trial):
    """Token usage summed from Codex's own JSON event log (agent/codex.txt), used when Harbor reports none."""
    totals, seen = {}, False
    log = trial / "agent/codex.txt"
    for line in (log.read_text(errors="ignore").splitlines() if log.exists() else []):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        usage = event.get("usage") if isinstance(event, dict) else None
        if isinstance(usage, dict):
            seen = True
            for key, value in usage.items():
                if isinstance(value, (int, float)):
                    totals[key] = totals.get(key, 0) + int(value)
    return totals if seen else None


def external_refs(game):
    refs = set()
    for path in game.rglob("*"):
        if path.is_file() and path.suffix in TEXT_SUFFIXES and ".godot" not in path.parts:
            refs.update(EXTERNAL.findall(path.read_text(errors="ignore")))
    return sorted(refs)


def import_trial(experiment, split, task_path, seed, trial, runtime_cfg, model):
    task = read_json(task_path)
    job = batch.Job(experiment, ARM, split, task_path, seed)
    previous = job.attempts()
    # A finished import is final. A failed one is replaced (as a new attempt) once a newer trial exists, e.g. after
    # run_native.sh reran a task whose first trial left no game.
    if previous and (previous[-1]["status"] != "failed"
                     or read_json(job.dir / "job.json")["import"]["trial"] == batch.rel(trial)):
        return job.key, "skipped_existing"
    result = read_json(trial / "result.json")
    agent = result.get("agent_result") or {}
    game = trial / "sandbox/workspace/game"
    run = ROOT / "runs" / f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}_import_codex_{task['id']}"
    run.mkdir(parents=True)
    started = now()
    error, warnings, phash, build, chars = None, [], None, None, None
    if (game / "project.godot").is_file():
        shutil.copytree(game, run / "codex_submission/game", ignore=shutil.ignore_patterns(".godot", ".git"))
        copy_project(game, run / "projects/base")
        shutil.rmtree(run / "projects/base/demo_outputs", ignore_errors=True)
        phash = project_hash(run / "projects/base")
        build = check_build(run / "projects/base", run / "build_check", runtime_cfg)
        warnings = [f"external asset reference: {r}" for r in external_refs(game)]
        chars = source_chars(run / "projects/base")
        # The developing methods' source budget (configs/gamecraft/fixed-verify.yaml; every method uses the same one).
        budget = batch.load_method("fixed-verify")[0]["loop"]["max_source_chars"]
        if chars > budget:
            warnings.append(f"source view {chars} chars exceeds loop.max_source_chars {budget}: developing methods "
                            "would fail until the budget is raised (same value for every method)")
        packs, counts = detect_packs(run / "projects/base")
        write_json(run / "asset_selection.json", {
            "protocol": asset_lib.ASSET_PROTOCOL, "pack_ids": packs, "listed_files": 0,
            "rationale": "native import: packs Codex copied files from (file name + size match against the library)",
            "matched_files": counts})
        if not build.get("ok"):
            error = f"native build check failed: {build.get('status')}: {'; '.join(build.get('errors', []))[:200]}"
        if not any((game / "demo_outputs").glob("*.json")):
            warnings.append("no demo traces in demo_outputs")
    else:
        error = "Codex left no project.godot under /workspace/game"
    if result.get("exception_info"):
        warnings.append(f"harbor exception: {str(result['exception_info'])[:200]}")
    status = "failed" if error else "completed"
    checkpoints = [{"name": "base", "project": str(run / "projects/base"), "project_hash": phash,
                    "accepted": None, "score": None}] if phash else []
    manifest = {"schema_version": 2, "task_id": task["id"], "mode": "live", "status": status, "started_at": started,
                "completed_at": now(), "error": error, "checkpoints": checkpoints,
                "champion": str(run / "projects/base") if phash else None,
                "codex": {"protocol": IMPORT_PROTOCOL, "trial": batch.rel(trial),
                          "trial_name": result.get("trial_name"), "model": model,
                          "agent_started_at": (result.get("agent_execution") or {}).get("started_at"),
                          "agent_finished_at": (result.get("agent_execution") or {}).get("finished_at"),
                          "tokens": {k: agent.get(k) for k in ("n_input_tokens", "n_cache_tokens", "n_output_tokens")},
                          "log_tokens": codex_log_tokens(trial), "source_chars": chars,
                          "build_check": build, "warnings": warnings}}
    write_json(run / "manifest.json", manifest)
    write_json(run / "config.json", {"loop": {"rounds": 0}, "mode": "live"})
    spec = {"experiment": experiment, "arm": ARM, "split": split, "task_id": task["id"], "seed": seed,
            "task": batch.rel(task_path), "genome": None, "config": {"mode": "live", "api": {"max_calls": None}},
            "budget": None, "arm_file": None, "models": {"codex": model},
            "import": {"protocol": IMPORT_PROTOCOL, "trial": batch.rel(trial)}, "created_at": now()}
    job.dir.mkdir(parents=True, exist_ok=True)
    write_json(job.dir / "job.json", spec)
    record = {"attempt": len(previous) + 1, "resume_from": None, "started_at": started, "run": batch.rel(run), "finished_at": now(),
              "wall_s": None, "exit_code": 0, "timed_out": False, "interrupted": False, "status": status,
              "error": error}
    (job.dir / "attempts").mkdir(exist_ok=True)
    write_json(job.dir / f"attempts/{record['attempt']:02d}.json", record)
    batch.append_index(experiment, batch.attempt_row(spec, record, previous + [record]))
    return job.key, status


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default=batch.MAIN)
    parser.add_argument("--jobs-root", required=True, help="Harbor jobs directory holding <job>/<trial>/result.json")
    parser.add_argument("--split", choices=["main"], default="main")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", required=True, help="model the native Codex runs used (recorded only)")
    args = parser.parse_args()
    splits = read_json(batch.SPLITS)
    tasks = {e["task"]: batch.task_path(e["task"]) for e in splits[args.split]}
    missing = [n for n, p in tasks.items() if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} tasks are not imported yet; run `batch.py prepare` first")
    found = trials(Path(args.jobs_root).resolve())
    # The build check uses the native-demos runtime limits (timeout_s 300, import stage 80 s).
    runtime_cfg = batch.load_method("native-demos")[0]["runtime"]
    out = {}
    for name, task_path in sorted(tasks.items()):
        trial = found.get(name)
        out[name] = import_trial(args.experiment, args.split, task_path, args.seed, trial, runtime_cfg, args.model)[1] \
            if trial else "no_trial"
    print(json.dumps({"experiment": args.experiment, "imported": out}, indent=1))


if __name__ == "__main__":
    main()
