"""QA between the Codex sessions of one development round (the inner loop of codex_developer.develop).

After a session, the game in the Codex workspace gets: the fast build check; an official offline replay (the
showcase replay: fresh launch, 1280x720, real time, sandboxed) of the QA trace the session wrote for each acceptance
check (/workspace/notes/qa_traces/<check id>.json); and the checker's verdict on every check from frames sampled from
those recordings (non-visual arms: from the replay outcomes and the notes only, no images). The report goes only to the
next Codex session of the same round; evidence, review and selection of the candidate never see it.
"""
import json
from pathlib import Path

from .runtime import check_build
from .showcase_evidence import _presenter, _sample

PROTOCOL = "codex-qa-v1"
FRAMES_PER_TRACE = 3
MAX_FRAMES = 18


def load_traces(design, notes, showcase):
    """({trace name: official trace}, [replay rows of checks without a usable trace])."""
    traces, rows = {}, []
    for check in design.checks:
        path = Path(notes) / "qa_traces" / f"{check.id}.json"
        if not path.is_file():
            rows.append({"check_id": check.id, "ok": False, "reason": "no QA trace written"})
            continue
        try:
            raw = json.loads(path.read_text(errors="replace"))
            demo = showcase.ShowcaseDemo(name=check.id, purpose="qa", scenario=str(raw.get("scenario") or ""),
                                         duration_frames=int(raw.get("duration_frames", 0)),
                                         events=list(raw.get("events") or []))
            traces[f"qa_{check.id}"] = showcase.clean_trace(demo)
        except (ValueError, TypeError, AttributeError) as exc:
            rows.append({"check_id": check.id, "ok": False, "reason": f"invalid QA trace: {exc}"[:300]})
    return traces, rows


def run_qa(agents, task, design, game, notes, out, cfg, visual=True, workers=1):
    """QA report of one session: {protocol, build_ok, build_errors, replays, frames, checks, summary}."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    build = check_build(game, out / "build", cfg["runtime"])
    progress = Path(notes) / "progress.md"
    qa = {"build_ok": bool(build["ok"]), "build_errors": list(build.get("errors") or [])[:10],
          "progress": progress.read_text(errors="replace")[:8000] if progress.is_file() else "", "replays": [],
          "frames": []}
    if build["ok"]:
        showcase = _presenter()
        traces, rows = load_traces(design, notes, showcase)
        checks = showcase.replay_each(Path(game), traces, task.id, out / "replay", workers) if traces else {}
        per = min(FRAMES_PER_TRACE, max(1, MAX_FRAMES // max(1, len(traces))))
        for name, check in checks.items():
            rows.append({"check_id": name[3:], "ok": check["ok"], "reason": check["reason"], "changed": check["changed"]})
            if visual and check["ok"]:
                pngs = _sample(sorted(Path(check["frames"]).glob("*.png")), per)
                qa["frames"] += [{"id": f"qa-{name[3:]}:f{i}", "image": str(png),
                                  "label": f"QA replay of check {name[3:]}, frame {i + 1} of {len(pngs)} sampled "
                                           "evenly from its recording"} for i, png in enumerate(pngs)]
        order = [c.id for c in design.checks]
        qa["replays"] = sorted(rows, key=lambda r: order.index(r["check_id"]))
        qa["frames"] = qa["frames"][:MAX_FRAMES]
    report = agents.check(task, design, qa)
    return {"protocol": PROTOCOL, "build_ok": qa["build_ok"], "build_errors": qa["build_errors"],
            "replays": qa["replays"], "frames": [f["id"] for f in qa["frames"]], **report.model_dump()}
