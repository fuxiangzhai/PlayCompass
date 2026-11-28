"""Score exported submissions with the official GameCraft-Bench verifier in two isolated phases.

Phase A (offline): the official verifier runs inside bubblewrap with no network, no credentials and
a stub judge. It performs the official build check, real-time xdotool replay and ffmpeg recording.
Phase B (judging): `_judge_phase.py` re-runs the official scorer outside the sandbox with a real judge
(Claude/Gemini/...), reading phase A's build result and recordings instead of executing game code.
Both judges therefore see the same recordings. Results append to results/gamecraft/official_scores.csv.

The hidden task rubric is read only here, by the evaluator; the development pipeline never sees it.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GCB = ROOT / "upstream/gamecraft-bench"
EVAL_PROTOCOL = "gamecraft-official-two-phase-v1"
SCORES = ROOT / "results/gamecraft/official_scores.csv"
# Judge requests are capped separately from offline replays (CPU only): each judge-phase subprocess
# scores its demos sequentially, so this semaphore bounds in-flight judge API requests.
JUDGE_SLOTS = threading.BoundedSemaphore(4)
FIELDS = ["time", "export", "task", "run", "checkpoint", "judge", "model", "reward", "build_ok",
          "core_mechanics", "content_depth", "functional_visuals", "presentation_art", "demos", "errors", "protocol", "repeat"]

def task_name(export):
    task_id = json.loads((export / "export.json").read_text())["task_id"]
    return task_id[len("gamecraft-"):] if task_id.startswith("gamecraft-") else task_id

def rubric_path(task):
    path = GCB / "tasks" / task / "tests" / "rubric.json"
    if not path.is_file():
        raise ValueError(f"No official rubric for task {task}")
    return path

def offline_phase(export, out, task, timeout, *, replay_only=False):
    offline = out / "offline"
    if (offline / "breakdown.json").exists():
        return json.loads((offline / "breakdown.json").read_text())
    work = out / "workspace" / "game"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(export / "workspace" / "game", work)
    offline.mkdir(parents=True, exist_ok=True)
    verifier = GCB / "gamecraft_bench"
    if not (verifier / "verifier").is_dir():
        raise FileNotFoundError(f"GameCraft-Bench verifier missing at {verifier}; see README.md")
    if replay_only:
        build = {"id": "BUILD", "cmd": "godot --headless --path /workspace/game --quit-after 5"}
        caps = {"max_demos": 10, "max_demo_seconds": 20}
    else:
        official = json.loads(rubric_path(task).read_text())
        build = official["build_check"]
        caps = {name: official[name] for name in ("max_demos", "max_demo_seconds") if name in official}
    # The credential-free game sandbox receives replay settings only. The scoring process
    # reads the official requirement text separately, after the game has exited.
    replay_config = out / "replay-config.json"
    replay_config.write_text(json.dumps({
        "build_check": build, "score_formula": build.get("id", "BUILD"),
        "requirements": [], **caps,
    }))
    tools = ROOT / "tools"
    cmd = [str(tools / "sysroot/usr/bin/bwrap"), "--die-with-parent", "--new-session", "--unshare-all", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
           "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin", "--proc", "/proc", "--dev", "/dev",
           "--tmpfs", "/tmp", "--ro-bind", str(tools), "/tools", "--ro-bind", str(verifier), "/gcb/gamecraft_bench",
           "--bind", str(work), "/workspace/game", "--ro-bind", str(replay_config), "/tests/rubric.json",
           "--bind", str(offline), "/logs/verifier",
           "--setenv", "PATH", "/tools/verifier-bin:/usr/bin:/bin", "--setenv", "HOME", "/tmp",
           "--setenv", "PYTHONPATH", "/gcb", "--setenv", "LANG", "C.UTF-8",
           "--setenv", "LD_LIBRARY_PATH", "/tools/sysroot/usr/lib/x86_64-linux-gnu:/tools/verifier-sysroot/usr/lib/x86_64-linux-gnu",
           "--setenv", "GAMECRAFT_BENCH_GODOT_BIN", "/tools/verifier-bin/godot", "--setenv", "LIBGL_ALWAYS_SOFTWARE", "1",
           "--setenv", "XDG_CACHE_HOME", "/tmp/c", "--setenv", "XDG_DATA_HOME", "/tmp/d", "--setenv", "XDG_CONFIG_HOME", "/tmp/cfg"]
    if Path("/etc/fonts").exists():
        cmd += ["--ro-bind", "/etc/fonts", "/etc/fonts"]
    # Submit an imported project, as a developer who opened it in Godot would: assets (png/svg/ogg...)
    # need .import files and the .godot cache before scripts can preload them. Import log kept separately.
    cmd += ["--chdir", "/tmp", "--", "/bin/sh", "-c",
            "godot --headless --path /workspace/game --editor --import --quit > /logs/verifier/submission_import.log 2>&1; "
            "exec /usr/bin/python3 -m gamecraft_bench.verifier --project /workspace/game --rubric /tests/rubric.json "
            "--output /logs/verifier --judge stub"]
    with (out / "offline.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, env={"PATH": "/usr/bin:/bin"})
    if not (offline / "breakdown.json").exists():
        raise RuntimeError(f"Offline phase produced no breakdown; see {out / 'offline.log'}")
    return json.loads((offline / "breakdown.json").read_text())

def judge_env():
    env = {"PATH": f"{ROOT / 'tools/verifier-bin'}:/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"),
           "PYTHONPATH": str(GCB), "LANG": "C.UTF-8"}
    dotenv, gateway = ROOT / ".env", {}
    if dotenv.exists():
        for line in dotenv.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            value = value.strip().strip("'").strip('"')
            if sep and key.startswith("GAMECRAFT_BENCH_"):
                env[key] = value
            elif sep and key in ("PLAYCOMPASS_API_KEY", "PLAYCOMPASS_BASE_URL"):
                gateway[key] = value
    env.update({k: v for k, v in os.environ.items() if k.startswith("GAMECRAFT_BENCH_")})
    # Without dedicated OpenAI judge credentials, the openai backend uses the project's local
    # gateway (passed in-process only, never written). The judge model must then differ from the agent's.
    if "GAMECRAFT_BENCH_JUDGE_OPENAI_API_KEY" not in env and gateway.get("PLAYCOMPASS_API_KEY"):
        env["GAMECRAFT_BENCH_JUDGE_OPENAI_API_KEY"] = gateway["PLAYCOMPASS_API_KEY"]
        env.setdefault("GAMECRAFT_BENCH_JUDGE_OPENAI_BASE_URL", gateway.get("PLAYCOMPASS_BASE_URL", ""))
    for proxy in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "NO_PROXY", "no_proxy"):
        if proxy in os.environ:
            env[proxy] = os.environ[proxy]
    return env

# Up to ~45 min of judge retries per breakdown (60 s doubling, capped at 600 s) to ride out gateway outages.
JUDGE_ATTEMPTS, JUDGE_BACKOFF_S, JUDGE_BACKOFF_CAP_S = 8, 60, 600

def judge_phase(export, out, task, judge, model, timeout, repeat=0):
    # Repeat 0 keeps the original directory name; repeats re-judge the SAME offline recording (judge noise only).
    target = out / (f"judge-{judge}" + (f"-{model}" if model else "") + (f"-r{repeat}" if repeat else ""))
    log_path = out / (f"judge-{judge}" + (f"-r{repeat}" if repeat else "") + ".log")
    for attempt in range(JUDGE_ATTEMPTS):
        if (target / "breakdown.json").exists():
            breakdown = json.loads((target / "breakdown.json").read_text())
            # Upstream scores a demo whose judge call failed (e.g. gateway 503) as 0. Such a breakdown measures the
            # gateway, not the game: keep it aside for audit and judge again; never report it as a score.
            if not breakdown.get("errors"):
                return breakdown
            target.rename(target.with_name(target.name + f".judge-errors-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"))
            time.sleep(min(JUDGE_BACKOFF_S * 2 ** attempt, JUDGE_BACKOFF_CAP_S))
        cmd = [str(ROOT / "tools/verifier-venv/bin/python"), str(ROOT / "scripts/gamecraft/_judge_phase.py"),
               "--project", str(export / "workspace" / "game"), "--rubric", str(rubric_path(task)),
               "--offline", str(out / "offline"), "--output", str(target), "--judge", judge]
        if model:
            cmd += ["--model", model]
        with log_path.open("a") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, env=judge_env())
        if proc.returncode or not (target / "breakdown.json").exists():
            raise RuntimeError(f"Judge phase failed ({judge}); see {log_path}")
    breakdown = json.loads((target / "breakdown.json").read_text())
    if breakdown.get("errors"):
        raise RuntimeError(f"Judge errors persisted after {JUDGE_ATTEMPTS} attempts ({judge}): {breakdown['errors'][0][:200]}")
    return breakdown

def categories(breakdown, task):
    rubric = json.loads(rubric_path(task).read_text())
    variables = breakdown.get("variables", {})
    out = {}
    for category in rubric.get("categories", []):
        items = [variables.get(i, 0.0) for i in category["items"]]
        out[category["name"].lower().replace(" & ", "_").replace(" ", "_")] = round(sum(items) / len(items), 4) if items else None
    return out

def append_score(row):
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    new = not SCORES.exists()
    # Keep an older table's columns (written before the repeat column existed) aligned.
    fields = FIELDS if new else (SCORES.read_text().splitlines() or [",".join(FIELDS)])[0].split(",")
    with SCORES.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)

def evaluate(export, out_root, judges, model, timeout, repeats=1):
    if any(j == "openai" for j in judges) and not model:
        raise ValueError("The openai judge needs an explicit --model (pin it in the protocol; never the agent's model)")
    export = Path(export).resolve()
    record = json.loads((export / "export.json").read_text())
    task = task_name(export)
    out = Path(out_root).resolve() / export.name
    out.mkdir(parents=True, exist_ok=True)
    offline = offline_phase(export, out, task, timeout)
    rows = []
    for judge, repeat in ((j, r) for j in judges for r in range(max(1, repeats))):
        with JUDGE_SLOTS:
            breakdown = judge_phase(export, out, task, judge, model, timeout, repeat)
        cats = categories(breakdown, task)
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "export": str(export), "task": task, "run": record["run"],
               "checkpoint": record["checkpoint"], "judge": breakdown["judge"]["name"], "model": breakdown["judge"]["model"],
               "reward": round(breakdown["reward"], 4), "build_ok": breakdown["build_ok"],
               "core_mechanics": cats.get("core_mechanics"), "content_depth": cats.get("content_depth"),
               "functional_visuals": cats.get("functional_visuals"), "presentation_art": cats.get("presentation_art"),
               "demos": len(breakdown.get("demos", [])), "errors": len(breakdown.get("errors", [])), "protocol": EVAL_PROTOCOL, "repeat": repeat}
        append_score(row)
        rows.append(row)
    return {"export": str(export), "offline_build_ok": offline["build_ok"],
            "offline_errors": offline.get("errors", []), "scores": rows}

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export", action="append", default=[], help="Export directory (repeatable)")
    parser.add_argument("--exports-file", help="Text file with one export directory per line")
    parser.add_argument("--judge", action="append", default=[], help="claude / gemini / openai / kimi; omit for offline only")
    parser.add_argument("--model", help="Judge model override (else GAMECRAFT_BENCH_JUDGE_MODEL or backend default)")
    parser.add_argument("--out-root", default=str(ROOT / "results/gamecraft/official"))
    parser.add_argument("--jobs", type=int, default=4, help="Parallel exports (offline replays are CPU only)")
    parser.add_argument("--judge-jobs", type=int, default=4,
                        help="Maximum in-flight judge requests")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--repeats", type=int, default=1,
                        help="Independent judge passes per export on the same recording (protocol: 3; average them)")
    parser.add_argument("--scores-csv", help="Results table (default results/gamecraft/official_scores.csv); use another for calibration")
    args = parser.parse_args()
    global SCORES, JUDGE_SLOTS
    JUDGE_SLOTS = threading.BoundedSemaphore(max(1, args.judge_jobs))
    if args.scores_csv:
        SCORES = Path(args.scores_csv).resolve()
    exports = list(args.export)
    if args.exports_file:
        exports += [line.strip() for line in Path(args.exports_file).read_text().splitlines() if line.strip()]
    if not exports:
        parser.error("No exports given")
    def run(export):
        try:
            return evaluate(export, args.out_root, args.judge, args.model, args.timeout, args.repeats)
        except Exception as exc:  # Report and continue the batch; nothing is scored silently.
            return {"export": export, "error": f"{type(exc).__name__}: {exc}"}
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for result in pool.map(run, exports):
            print(json.dumps(result), flush=True)

if __name__ == "__main__":
    main()
