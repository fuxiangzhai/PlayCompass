"""Phase B of official GameCraft scoring: judge recordings made offline in phase A.

Runs under tools/verifier-venv with PYTHONPATH=upstream/gamecraft-bench. It calls the unmodified
official `score_project`, replacing only the two functions that would execute game code
(`_run_build_check`, `replay_trace`) with readers of phase A's sandboxed results. Frame sampling,
judge prompting, aggregation and the score formula are the upstream code paths. No game code runs here.
"""
import argparse
import json
import shutil
from pathlib import Path

from gamecraft_bench.verifier import cli as official_cli
from gamecraft_bench.verifier import score as official
from gamecraft_bench.verifier.judges import get_judge
from gamecraft_bench.verifier.replay import ReplayError, ReplayResult

PREFIX = "replay failed for "

def main():
    parser = argparse.ArgumentParser()
    for name in ("--project", "--rubric", "--offline", "--output", "--judge"):
        parser.add_argument(name, required=True)
    parser.add_argument("--model")
    args = parser.parse_args()
    offline = Path(args.offline)
    recorded = json.loads((offline / "breakdown.json").read_text())
    build_log = (offline / "build.log").read_text(errors="replace") if (offline / "build.log").exists() else ""
    failures = {}
    for error in recorded.get("errors", []):
        if error.startswith(PREFIX):
            demo, _, detail = error[len(PREFIX):].partition(": ")
            failures[demo] = detail

    def build_check(spec, output_dir):
        return bool(recorded["build_ok"]), build_log

    def replay(*, project_dir, trace_path, output_mp4, viewport=(1280, 720), record_size=None, fps=30, log_dir=None, **_):
        demo = Path(trace_path).stem
        if demo in failures:
            raise ReplayError(failures[demo])
        source = offline / "demos" / demo / f"{demo}.mp4"
        if not source.is_file():
            raise ReplayError(f"offline phase produced no recording for {demo}")
        Path(output_mp4).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output_mp4)
        trace = json.loads(Path(trace_path).read_text())
        events = list(trace.get("events", []))
        duration = int(trace.get("duration_frames", 0))
        frames = max(duration, *(int(e["frame"]) for e in events)) if events else duration
        # Same logical duration the official replay reports (trace timeline, not wall clock).
        return ReplayResult(output_mp4=Path(output_mp4), duration_seconds=frames / fps, godot_returncode=0)

    official._run_build_check = build_check
    official.replay_trace = replay
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    judge = get_judge(backend=args.judge, model=args.model)
    result = official.score_project(project_dir=Path(args.project), rubric_path=Path(args.rubric),
                                    output_dir=output, judge=judge)
    official_cli._write_reward(output, result)
    official_cli._write_ctrf(output, result)
    print(json.dumps({"reward": result.reward, "build_ok": result.build_ok, "judge": result.judge_name,
                      "model": result.judge_model, "errors": result.errors}))

if __name__ == "__main__":
    main()
