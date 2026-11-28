#!/usr/bin/env python
"""Batch runner for the GameCraft-Bench experiment: a method x task x seed matrix of ``pipeline.develop`` runs.

Run from the repository root::

    .venv/bin/python scripts/gamecraft/batch.py prepare        # import the tasks of data/gamecraft/splits.json
    .venv/bin/python scripts/gamecraft/batch.py run --methods native-demos --jobs 8
    .venv/bin/python scripts/gamecraft/batch.py run --methods fixed-verify playcompass --jobs 8
    .venv/bin/python scripts/gamecraft/batch.py status
    .venv/bin/python scripts/gamecraft/batch.py reindex

Methods are the YAML files in ``configs/gamecraft/`` (``base`` config + overrides; the ``launch`` block is read only
here). The ``native`` starting games are imported beforehand with ``scripts/gamecraft/import_native.py``.

Each run is a separate child process (``batch.py _child``) calling ``pipeline.develop``. A job is one
(experiment, method, task, seed); its frozen spec and attempt records live in
``results/gamecraft/jobs/<experiment>/<method>/<task>/s<seed>/``. A job is done once its latest attempt is
``completed`` or ``budget_exhausted``; re-running the same command skips it. ``evaluation_error`` (the game could not be
evaluated; recovery replays that outcome on resume) stops the job until ``--restart-unfinished``. Other failures are
resumed with ``develop(resume_from=<last run>)`` (staged resume: completed stages are validated and reused, the parent
run is copied, never mutated) until the chain has ``--max-attempts`` attempts. The stage binding includes the hash of
``src/``: if ``src/`` changes, unfinished jobs can no longer resume (``launch_error``); rerun with
``--restart-unfinished`` to start them fresh.

Shared start: ``launch.shared_base`` makes a job wait for the finished job of the named method (``native``) on the same
task and start from its base project; ``launch.round0`` makes it reuse the ``round0_package.json`` of the finished
``native-demos`` job. Jobs whose reference is not finished are deferred to a later pass of the same invocation.

Every attempt appends one row to ``results/gamecraft/runs_index.<experiment>.csv``. Rows are append-only; the last row
of a job is its current summary because API metrics come from the run ledger, which a resumed run inherits from its
parent (cumulative). ``reindex`` recomputes the whole file from disk. Mock runs, ``--rounds`` overrides and
``--task-file`` runs must use an experiment other than ``main`` so fixtures never mix with results.

Budgets and provider limits
---------------------------
* Calls: ``api.max_calls`` in the run config (``--call-cap`` or ``launch.call_cap`` overrides it), enforced by the
  Gateway and counted across resumes.
* Tokens: ``--token-cap`` / ``launch.token_cap``. The child wraps ``Gateway._post``: before each HTTP attempt it sums
  ``total_tokens`` of the run ledger and raises ``API token budget exhausted`` once the cap is reached (soft cap).
* The Gateway rate-limits only within one process. The child therefore also takes one of ``--api-slots``
  cross-process slots and spaces requests by ``60/--rpm`` seconds across all children (``results/gamecraft/locks``).
  ``--parallel-calls`` lets independent calls of one run overlap; each still takes a slot. Official judging is not
  launched here (``scripts/gamecraft/score.py``).

Seeds
-----
``--seeds`` are replicate indices (0, 1, ...), not RNG seeds. LLM sampling is the only source that differs between
replicates; Player episode seeds and probe seeds are fixed by the configuration. The replicate index is recorded as
``config["experiment"]["seed"]`` and enters the stage binding, so replicates never share or resume each other's stages.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("PLAYCOMPASS_ROOT", Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402
from playcompass.cli import load_config  # noqa: E402
from playcompass.provider import DEFAULT_MODEL  # noqa: E402
from playcompass.util import config, read_json, write_json  # noqa: E402

DATA = ROOT / "results/gamecraft"
METHODS_DIR = ROOT / "configs/gamecraft"
SPLITS = ROOT / "data/gamecraft/splits.json"
LOCKS = DATA / "locks"
DEFAULT_GENOME = ROOT / "configs/gamecraft/genome.json"
METHOD_ORDER = ["native-demos", "fixed-verify", "playcompass"]
MAIN = "main"
DONE = {"completed", "budget_exhausted"}
RESUMABLE = {"failed", "killed", "timeout"}
FIELDS = ["experiment", "arm", "split", "task_id", "seed", "attempt", "mode", "status", "run", "resumed_from",
          "run_chain", "manifest_status", "stop_reason", "error", "rounds_planned", "rounds_completed",
          "rounds_promoted", "saturated", "initial_score", "final_score", "hard_requirements_satisfied",
          "api_calls", "api_calls_upper_bound", "api_errors", "tokens", "token_usage_complete",
          "unknown_usage_attempts", "images", "api_seconds", "wall_s_attempt", "wall_s_total", "token_cap",
          "call_cap", "evo_enabled", "evo_active_version", "evo_versions", "evo_proposals", "evo_active",
          "evo_probation", "evo_retired", "evo_failure_cases", "evo_same_gate_rubric", "config_hash",
          "implementation_hash", "started_at", "finished_at", "recorded_at"]


def now():
    return datetime.now(timezone.utc).isoformat()


def rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def sha256(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@contextmanager
def flocked(path, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield None
            return
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


# ---------------------------------------------------------------- tasks

def task_path(name):
    return ROOT / "data/tasks" / f"gamecraft-{name}.json"


def prepare():
    """Import every task of data/gamecraft/splits.json from the local GameCraft-Bench checkout (public instructions
    only) and check that already imported tasks still match upstream instruction.md."""
    from playcompass.pipeline import benchmark_tasks, import_benchmark
    splits = read_json(SPLITS)
    available = set(benchmark_tasks())
    imported, missing = [], []
    for split in ("main", "dev"):
        for entry in splits.get(split, []):
            name = entry["task"]
            if name not in available:
                missing.append(name)
                continue
            path = task_path(name)
            if not path.exists():
                import_benchmark(name)
                imported.append(name)
            upstream = (ROOT / "upstream/gamecraft-bench/tasks" / name / "instruction.md").read_text()
            expected = entry.get("instruction_sha256")
            if expected and hashlib.sha256(upstream.encode()).hexdigest() != expected:
                raise SystemExit(f"upstream instruction.md of {name} differs from the one used in our experiments")
            if read_json(path)["specification"] != upstream:
                raise SystemExit(f"{rel(path)} does not match upstream instruction.md")
    commit = subprocess.run(["git", "-C", str(ROOT / "upstream/gamecraft-bench"), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or None
    if commit and splits.get("source", {}).get("commit") and commit != splits["source"]["commit"]:
        print(f"warning: upstream checkout {commit} differs from the splits source {splits['source']['commit']}")
    print(json.dumps({"splits": rel(SPLITS), "main": len(splits["main"]), "imported": imported,
                      "missing_upstream": missing}, indent=2))
    if missing:
        raise SystemExit("Some split tasks are not in upstream/gamecraft-bench/tasks")


# ---------------------------------------------------------------- methods and jobs

def deep_merge(base, override):
    out = deepcopy(base)
    for key, value in override.items():
        out[key] = deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) \
            else deepcopy(value)
    return out


def load_method(method):
    """Method YAML = ``base`` config (itself resolved with its own base) + overrides; ``launch`` is batch-only."""
    spec = yaml.safe_load((METHODS_DIR / f"{method}.yaml").read_text()) or {}
    base = load_config(ROOT / spec.pop("base", "configs/default.yaml"))
    launch = spec.pop("launch", None) or {}
    return deep_merge(base, spec), launch


class Job:
    def __init__(self, experiment, arm, split, task_file, seed):
        self.experiment, self.arm, self.split, self.seed = experiment, arm, split, seed
        self.task_path = Path(task_file).resolve()
        self.task_id = read_json(self.task_path)["id"]
        self.dir = DATA / "jobs" / experiment / arm / self.task_id / f"s{seed}"

    @property
    def key(self):
        return f"{self.arm}/{self.task_id}/s{self.seed}"

    def attempts(self):
        folder = self.dir / "attempts"
        return [read_json(p) for p in sorted(folder.glob("[0-9][0-9].json"))] if folder.exists() else []


def resolve_shared_base(job, rule):
    """Base project of the finished reference job (``native``) with the same task, or None if not ready.
    rule["seed"]: take the reference job of that replicate (all replicates share seed 0's native game)."""
    from playcompass.integrity import project_hash
    arm = rule.get("arm", "native")
    seed = int(rule.get("seed", job.seed))
    rows = [row for row in collect_rows(job.experiment, latest_only=True)
            if row["arm"] == arm and row["task_id"] == job.task_id and int(row["seed"]) == seed
            and row["status"] in DONE]
    if not rows:
        return None
    run = ROOT / rows[-1]["run"]
    manifest = read_json(run / "manifest.json")
    base = run / "projects/base"
    phash = project_hash(base)
    if manifest["checkpoints"][0]["name"] != "base" or manifest["checkpoints"][0]["project_hash"] != phash:
        raise ValueError(f"Reference base of {rel(run)} does not match its recorded checkpoint")
    selection = run / "asset_selection.json"
    return {"arm": arm, "run": rel(run), "project": rel(base), "project_hash": phash,
            "asset_packs": read_json(selection)["pack_ids"] if selection.exists() else None, "rule": rule}


def resolve_round0(job, rule):
    """Round-0 package of the finished ``native-demos`` job with the same task, or None if not ready."""
    from playcompass.util import digest
    seed = int(rule.get("seed", job.seed))
    arm = rule.get("arm", "native-demos")
    rows = [row for row in collect_rows(job.experiment, latest_only=True)
            if row["arm"] == arm and row["task_id"] == job.task_id and int(row["seed"]) == seed
            and row["status"] in DONE]
    if not rows:
        return None
    package = ROOT / rows[-1]["run"] / "round0_package.json"
    if not package.exists():
        raise ValueError(f"{rel(package.parent)} has no round0_package.json")
    return {"arm": arm, "run": rows[-1]["run"], "package": rel(package),
            "package_hash": digest(read_json(package)), "rule": rule}


def freeze_job(job, args):
    """Write job.json on first launch; later launches must resolve to the same spec."""
    cfg, launch = load_method(job.arm)
    if args.mode:
        cfg["mode"] = args.mode
    if args.rounds is not None and cfg["loop"]["rounds"] > 0:
        cfg["loop"]["rounds"] = args.rounds
    call_cap = args.call_cap or launch.get("call_cap")
    if call_cap:
        cfg["api"]["max_calls"] = int(call_cap)
    existing = read_json(job.dir / "job.json") if (job.dir / "job.json").exists() else None
    budget = None
    if args.token_cap:
        budget = {"token_cap": int(args.token_cap), "rule": "cli --token-cap"}
    elif launch.get("token_cap"):
        budget = {"token_cap": int(launch["token_cap"]), "rule": "launch.token_cap"}
    if launch.get("shared_base"):
        shared = existing["config"].get("shared_base") if existing else resolve_shared_base(job, launch["shared_base"])
        if shared is None:
            return None, "deferred"
        cfg["shared_base"] = shared
    if launch.get("round0"):
        r0 = existing["config"].get("round0") if existing else resolve_round0(job, launch["round0"])
        if r0 is None:
            return None, "deferred"
        cfg["round0"] = r0
    cfg["experiment"] = {"name": job.experiment, "arm": job.arm, "split": job.split, "task_id": job.task_id,
                         "seed": job.seed, "token_cap": budget["token_cap"] if budget else None,
                         "splits_sha256": read_json(SPLITS).get("splits_sha256") if SPLITS.exists() else None}
    genome = ROOT / launch["genome"] if launch.get("genome") else args.genome
    spec = {"experiment": job.experiment, "arm": job.arm, "split": job.split, "task_id": job.task_id,
            "seed": job.seed, "task": rel(job.task_path), "genome": rel(genome), "config": cfg,
            "budget": budget, "arm_file": rel(METHODS_DIR / f"{job.arm}.yaml"),
            # Resolved agent-role models; a job never mixes model settings across attempts.
            "models": {role: os.environ.get(var) or os.environ.get("PLAYCOMPASS_MODEL") or DEFAULT_MODEL
                       for role, var in sorted(cfg["roles"].items())}}
    if existing:
        if {k: v for k, v in existing.items() if k != "created_at"} != spec:
            return existing, "spec_changed"
        return existing, None
    spec["created_at"] = now()
    if not args.dry_run:
        write_json(job.dir / "job.json", spec)
    return spec, None


# ---------------------------------------------------------------- metrics and index

def run_metrics(run):
    from playcompass.ledger import summarize
    run = Path(run)
    manifest = read_json(run / "manifest.json") if (run / "manifest.json").exists() else {}
    ledger = summarize([run / "api_usage.jsonl"] if (run / "api_usage.jsonl").exists() else [])
    cfg = read_json(run / "config.json") if (run / "config.json").exists() else {}
    checkpoints = manifest.get("checkpoints", [])
    evo = manifest.get("rubric_evolution") or {}
    last = (evo.get("versions") or [{}])[-1]
    return {"manifest_status": manifest.get("status"), "stop_reason": manifest.get("stop_reason"),
            "error": (manifest.get("error") or "")[:300],
            "rounds_planned": cfg.get("loop", {}).get("rounds"), "rounds_completed": max(0, len(checkpoints) - 1),
            "rounds_promoted": sum(1 for c in checkpoints[1:] if c.get("accepted")),
            "saturated": (manifest.get("saturation") or {}).get("saturated"),
            "initial_score": manifest.get("initial_score", checkpoints[0]["score"] if checkpoints else None),
            "final_score": manifest.get("final_score"),
            "hard_requirements_satisfied": (manifest.get("hard_gate") or {}).get("hard_requirements_satisfied"),
            "api_calls": ledger["calls"], "api_calls_upper_bound": ledger["calls_upper_bound"],
            "api_errors": ledger["errors"], "tokens": ledger["tokens"],
            "token_usage_complete": ledger["token_usage_complete"],
            "unknown_usage_attempts": ledger["unknown_usage_attempts"], "images": ledger["images"],
            "api_seconds": round(ledger["seconds"], 1),
            "evo_enabled": bool(evo.get("enabled")), "evo_active_version": evo.get("active_version"),
            "evo_versions": len(evo.get("versions") or []) or None,
            "evo_proposals": len(evo.get("proposals") or []) if evo else None,
            "evo_active": len(last.get("active", [])) if evo else None,
            "evo_probation": len(last.get("probation", [])) if evo else None,
            "evo_retired": len(last.get("retired", [])) if evo else None,
            "evo_failure_cases": evo.get("failure_cases"),
            "evo_same_gate_rubric": (evo.get("score_comparability") or {}).get("same_gate_rubric"),
            "config_hash": manifest.get("config_hash"), "implementation_hash": manifest.get("implementation_hash")}


def chain(attempts):
    """Attempts of the current run chain: from the last fresh (non-resumed) start onwards."""
    starts = [i for i, a in enumerate(attempts) if not a.get("resume_from")]
    return attempts[starts[-1] if starts else 0:]


def attempt_row(spec, record, attempts_so_far):
    attempts_so_far = chain(attempts_so_far)
    row = {k: spec.get(k) for k in ("experiment", "arm", "split", "task_id", "seed")}
    row.update(attempt=record["attempt"], mode=spec["config"]["mode"], status=record.get("status", "running"),
               run=record.get("run"), resumed_from=record.get("resume_from"),
               run_chain=";".join(a["run"] for a in attempts_so_far if a.get("run")),
               wall_s_attempt=record.get("wall_s"),
               wall_s_total=round(sum(a.get("wall_s") or 0 for a in attempts_so_far), 1),
               token_cap=(spec.get("budget") or {}).get("token_cap"), call_cap=spec["config"]["api"]["max_calls"],
               started_at=record.get("started_at"), finished_at=record.get("finished_at"), recorded_at=now())
    if record.get("run") and (ROOT / record["run"]).exists():
        row.update(run_metrics(ROOT / record["run"]))
    if record.get("error") and not row.get("error"):
        row["error"] = record["error"][:300]
    return row


def index_path(experiment):
    return DATA / f"runs_index.{experiment}.csv"


def append_index(experiment, row):
    path = index_path(experiment)
    with flocked(path.with_suffix(".lock")):
        fresh = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
            if fresh:
                writer.writeheader()
            writer.writerow(row)


def collect_rows(experiment, latest_only=False):
    rows = []
    for job_file in sorted((DATA / "jobs" / experiment).glob("*/*/s*/job.json")):
        spec = read_json(job_file)
        job = Job(experiment, spec["arm"], spec["split"], ROOT / spec["task"], spec["seed"])
        attempts = job.attempts()
        chosen = attempts[-1:] if latest_only else attempts
        for record in chosen:
            rows.append(attempt_row(spec, record, attempts[:record["attempt"]]))
    return rows


def reindex(experiment):
    path = index_path(experiment)
    rows = collect_rows(experiment)
    rows.sort(key=lambda r: (r.get("finished_at") or "", r["arm"], r["task_id"], r["seed"], r["attempt"]))
    with flocked(path.with_suffix(".lock")):
        tmp = path.with_name(path.name + ".partial")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    print(json.dumps({"index": rel(path), "rows": len(rows)}))


# ---------------------------------------------------------------- execution

ACTIVE = {}
ACTIVE_LOCK = threading.Lock()
STOP = threading.Event()


def classify(record):
    if not record.get("run"):
        return "launch_error"
    manifest_file = ROOT / record["run"] / "manifest.json"
    manifest = read_json(manifest_file) if manifest_file.exists() else {}
    status = manifest.get("status")
    if status == "completed":
        return "completed"
    if status == "failed":
        if "budget exhausted" in (manifest.get("error") or ""):
            return "budget_exhausted"
        # Exhausted evaluation receipts are reused on resume, so resuming would only replay the failure.
        return "evaluation_error" if manifest.get("failure_type") == "evaluation_error" else "failed"
    if record.get("timed_out"):
        return "timeout"
    return "killed"


def run_attempt(job, spec, args, resume_from):
    attempts_dir = job.dir / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    number = len(job.attempts()) + 1
    record_path = attempts_dir / f"{number:02d}.json"
    record = {"attempt": number, "resume_from": resume_from, "started_at": now(), "run": None,
              "argv": {"api_slots": args.api_slots, "rpm": args.rpm, "parallel_calls": args.parallel_calls}}
    write_json(record_path, record)
    command = [sys.executable, str(Path(__file__).resolve()), "_child", str(job.dir), str(number)]
    start = time.monotonic()
    with (attempts_dir / f"{number:02d}.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        with ACTIVE_LOCK:
            ACTIVE[job.key] = process
        timed_out = False
        try:
            process.wait(timeout=args.attempt_timeout_h * 3600)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_group(process)
        finally:
            with ACTIVE_LOCK:
                ACTIVE.pop(job.key, None)
    record = read_json(record_path)
    record.update(finished_at=now(), wall_s=round(time.monotonic() - start, 1), exit_code=process.returncode,
                  timed_out=timed_out, interrupted=STOP.is_set())
    record["status"] = classify(record)
    write_json(record_path, record)
    return record


def kill_group(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=20)
            return
        except subprocess.TimeoutExpired:
            continue


def settle_orphan(job, spec):
    """Finalize an attempt whose batch process died; returns False while its child still holds the run lock."""
    record = job.attempts()[-1]
    if record.get("run"):
        with flocked(ROOT / record["run"] / ".execution.lock", blocking=False) as free:
            if free is None:
                return False
    record.update(finished_at=now(), wall_s=None, orphaned=True)
    record["status"] = classify(record)
    write_json(job.dir / "attempts" / f"{record['attempt']:02d}.json", record)
    append_index(job.experiment, attempt_row(spec, record, job.attempts()))
    return True


def run_job(job, args):
    try:
        return _run_job(job, args)
    except Exception as exc:
        print(f"[{now()[:19]}] {job.key} batch error: {type(exc).__name__}: {exc}", flush=True)
        return job, f"batch_error: {type(exc).__name__}"


def _run_job(job, args):
    if STOP.is_set():
        return job, "interrupted"
    with flocked(job.dir.parent / f".s{job.seed}.lock", blocking=False) as held:
        if held is None:
            return job, "locked_by_other_batch"
        attempts = job.attempts()
        if attempts and "status" not in attempts[-1] and not args.dry_run:
            if not settle_orphan(job, read_json(job.dir / "job.json")):
                return job, "orphan_still_running"
            attempts = job.attempts()
        if attempts and attempts[-1].get("status") in DONE:
            return job, "skipped_" + attempts[-1]["status"]
        spec, problem = freeze_job(job, args)
        if problem:
            return job, problem
        if args.dry_run:
            return job, f"would_run(cap={(spec.get('budget') or {}).get('token_cap')},rounds={spec['config']['loop']['rounds']})"
        fresh = args.restart_unfinished
        while not STOP.is_set():
            attempts = job.attempts()
            last = attempts[-1] if attempts else None
            if last and last.get("status") in DONE:
                return job, last["status"]
            resume = None
            if last and not fresh:
                if len(chain(attempts)) >= args.max_attempts:
                    return job, "gave_up_" + last.get("status", "none")
                if last.get("status") not in RESUMABLE or not last.get("run"):
                    return job, last.get("status", "unknown")
                if not (ROOT / last["run"] / "stages/binding.json").exists():
                    return job, "not_resumable"
                resume = last["run"]
            fresh = False
            record = run_attempt(job, spec, args, resume)
            append_index(job.experiment, attempt_row(spec, record, job.attempts()))
            print(f"[{now()[:19]}] {job.key} attempt {record['attempt']}: {record['status']} "
                  f"({record['wall_s']}s) {record.get('run') or record.get('error', '')}", flush=True)
            if record["status"] == "launch_error":
                return job, "launch_error"
        return job, "interrupted"


def build_jobs(args):
    jobs = []
    tasks = []
    if args.task_file:
        tasks += [("adhoc", Path(p)) for p in args.task_file]
    if args.split or not args.task_file:
        split = args.split or "main"
        splits = read_json(SPLITS)
        tasks += [(split, task_path(e["task"])) for e in splits[split]
                  if not args.tasks or e["id"] in args.tasks or e["task"] in args.tasks]
    if not tasks:
        raise SystemExit("No tasks selected (use --split and/or --task-file)")
    for split, path in tasks:
        if not path.exists():
            raise SystemExit(f"{rel(path)} is missing; run `batch.py prepare` first")
    methods = sorted(args.methods, key=lambda a: METHOD_ORDER.index(a) if a in METHOD_ORDER else len(METHOD_ORDER))
    for method in methods:
        launch = load_method(method)[1]
        seeds = args.seeds if args.seeds else launch.get("seeds", [0])
        for split, path in tasks:
            for seed in seeds:
                jobs.append(Job(args.experiment, method, split, path, int(seed)))
    return jobs


def run_matrix(args):
    if args.experiment == MAIN and (args.mode == "mock" or args.rounds is not None or args.task_file):
        raise SystemExit("Mock runs, --rounds overrides and --task-file must use an experiment other than 'main'")
    jobs = build_jobs(args)
    print(json.dumps({"experiment": args.experiment, "jobs": len(jobs), "concurrency": args.jobs,
                      "index": rel(index_path(args.experiment))}), flush=True)

    def interrupt(signum, frame):
        STOP.set()
        with ACTIVE_LOCK:
            processes = list(ACTIVE.values())
        for process in processes:
            kill_group(process)
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    outcomes = {}
    pending = jobs
    # Deferred jobs (waiting for their shared native game or round-0 package) run in later passes.
    for _ in range(3):
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for job, outcome in pool.map(lambda j: run_job(j, args), pending):
                outcomes[job.key] = outcome
        pending = [j for j in pending if outcomes[j.key] == "deferred"]
        if not pending or STOP.is_set():
            break
    summary = {}
    for outcome in outcomes.values():
        summary[outcome] = summary.get(outcome, 0) + 1
    print(json.dumps({"outcomes": summary, "jobs": outcomes}, indent=2), flush=True)


def status(experiment):
    table = {}
    for row in collect_rows(experiment, latest_only=True):
        cell = table.setdefault(row["arm"], {})
        cell[row["status"]] = cell.get(row["status"], 0) + 1
    print(json.dumps({"experiment": experiment, "latest_status_by_method": table}, indent=2))


# ---------------------------------------------------------------- child process

def install_api_guards(token_cap, slots, rpm):
    """Wrap Gateway._post: per-job token cap plus cross-process concurrency and request spacing."""
    from playcompass.ledger import summarize
    from playcompass.provider import Gateway
    original = Gateway._post
    interval = 60.0 / rpm if rpm else 0.0

    @contextmanager
    def global_slot():
        LOCKS.mkdir(parents=True, exist_ok=True)
        while True:
            for index in range(slots):
                handle = (LOCKS / f"api_slot_{index:02d}.lock").open("a")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    continue
                try:
                    yield
                finally:
                    fcntl.flock(handle, fcntl.LOCK_UN)
                    handle.close()
                return
            time.sleep(0.2)

    def space_requests():
        if not interval:
            return
        with flocked(LOCKS / "api_rate.lock") as handle:
            handle.seek(0)
            try:
                last = float(handle.read().strip() or 0)
            except ValueError:
                last = 0.0
            delay = last + interval - time.time()
            if delay > 0:
                time.sleep(delay)
            handle.seek(0)
            handle.truncate()
            handle.write(f"{time.time():.3f}")
            handle.flush()

    def guarded(self, url, body, cfg, state):
        if token_cap is not None and self.ledger.exists():
            used = summarize([self.ledger])["tokens"]
            if used >= token_cap:
                raise RuntimeError(f"API token budget exhausted ({used} >= {token_cap})")
        if not slots:
            return original(self, url, body, cfg, state)
        with global_slot():
            space_requests()
            return original(self, url, body, cfg, state)
    Gateway._post = guarded


def parallel_calls(spec, record):
    """Concurrent independent calls for this attempt (playcompass.stages.independent; requests, their number,
    content and stage IDs are unchanged). Token-capped jobs stay sequential so the soft cap overshoots by at most one
    request."""
    if (spec.get("budget") or {}).get("token_cap") is not None:
        return 1
    return max(1, int(record.get("argv", {}).get("parallel_calls", 1)))


def child(job_dir, number):
    job_dir = Path(job_dir)
    spec = read_json(job_dir / "job.json")
    record_path = job_dir / "attempts" / f"{number:02d}.json"
    record = read_json(record_path)
    config()  # loads PLAYCOMPASS_* settings from .env into this process only
    import playcompass.pipeline as pipeline
    cfg = spec["config"]
    os.environ["PLAYCOMPASS_PARALLEL_CALLS"] = str(parallel_calls(spec, record))
    install_api_guards((spec.get("budget") or {}).get("token_cap"), record["argv"]["api_slots"],
                       record["argv"]["rpm"])
    original_new_run = pipeline.new_run

    def new_run(kind, name):
        # util.new_run names runs by microsecond timestamp and mkdir()s without exist_ok; concurrent
        # jobs on the same task can collide, so retry instead of failing the attempt.
        for _ in range(100):
            try:
                run = original_new_run(kind, name)
                break
            except FileExistsError:
                time.sleep(0.002 + random.random() * 0.01)
        else:
            raise FileExistsError("Could not allocate a unique run folder")
        record["run"] = rel(run)
        write_json(record_path, record)
        return run
    pipeline.new_run = new_run
    resume = ROOT / record["resume_from"] if record.get("resume_from") else None
    try:
        run, manifest = pipeline.develop(ROOT / spec["task"], ROOT / spec["genome"], cfg, resume_from=resume)
        print(json.dumps({"run": rel(run), "status": manifest["status"]}), flush=True)
    except BaseException as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        write_json(record_path, record)
        raise


# ---------------------------------------------------------------- CLI

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="import the tasks of data/gamecraft/splits.json from upstream/gamecraft-bench")
    p = sub.add_parser("run", help="launch the method x task x seed matrix")
    p.add_argument("--experiment", default=MAIN)
    p.add_argument("--methods", nargs="+", required=True, choices=[a.stem for a in sorted(METHODS_DIR.glob("*.yaml"))])
    p.add_argument("--split", choices=["main"],
                   help="task list in data/gamecraft/splits.json (default: main unless --task-file is given)")
    p.add_argument("--tasks", nargs="+", help="filter split tasks by id or upstream name")
    p.add_argument("--task-file", nargs="+", help="ad-hoc task JSON files (non-main experiments only)")
    p.add_argument("--seeds", nargs="+", type=int, help="replicate indices; default: launch.seeds or [0]")
    p.add_argument("--jobs", type=int, default=8, help="concurrent develop processes")
    p.add_argument("--mode", choices=["mock", "live"])
    p.add_argument("--rounds", type=int, help="override loop.rounds of methods with rounds > 0 (non-main only)")
    p.add_argument("--call-cap", type=int, help="api.max_calls per job (overrides launch.call_cap)")
    p.add_argument("--token-cap", type=int, help="total tokens per job (overrides launch.token_cap)")
    p.add_argument("--max-attempts", type=int, default=3, help="attempts per run chain, including resumes")
    p.add_argument("--restart-unfinished", action="store_true",
                   help="start unfinished jobs from scratch instead of resuming (e.g. after src/ changed, "
                        "which invalidates the stage binding); the old chain stays on disk and in the index")
    p.add_argument("--attempt-timeout-h", type=float, default=8.0)
    p.add_argument("--api-slots", type=int, default=20,
                   help="in-flight API requests summed over all develop runs (excludes official judging); 0 = off")
    p.add_argument("--rpm", type=float, default=45.0, help="API requests per minute across all children; 0 = off")
    p.add_argument("--parallel-calls", type=int, default=4,
                   help="max concurrent independent API calls inside one run; 1 = sequential. Same requests and "
                        "stage IDs for every value; each in-flight call still takes one --api-slots slot")
    p.add_argument("--genome", type=Path, default=DEFAULT_GENOME)
    p.add_argument("--dry-run", action="store_true")
    for name in ("status", "reindex"):
        p = sub.add_parser(name)
        p.add_argument("--experiment", default=MAIN)
    p = sub.add_parser("_child")
    p.add_argument("job_dir")
    p.add_argument("attempt", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "run":
        run_matrix(args)
    elif args.command == "status":
        status(args.experiment)
    elif args.command == "reindex":
        reindex(args.experiment)
    elif args.command == "_child":
        child(args.job_dir, args.attempt)


if __name__ == "__main__":
    main()
