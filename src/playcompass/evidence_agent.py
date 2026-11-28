"""Evidence agent: active evidence acquisition for undecided criteria (evidence-agent-v1).

After a candidate's review and recheck, the criteria still judged insufficient_evidence on either side are given to an
independent Codex session (same CLI, model and reasoning effort as the Developer; diagnostics.evidence_agent). It sees
the official task text, the undecided criteria (description, requirement, required evidence) and writable copies of
both versions' source as /workspace/game_a and /workspace/game_b (sides assigned by a hash, never named incumbent or
candidate), with the screenshot tool; it never sees a review, a verdict or the rubric's other criteria. It writes up to
max_traces_per_round input traces in the official demo trace format (fresh launch, 1280x720, real time, optional
scenario declared by both versions), each naming the criteria it is meant to show.

Every trace is replayed unchanged by the official verifier on BOTH versions (the offline replay; one sandbox per
trace). Frames of the replays (first image a motion strip) join both versions' evidence as priority frames; a trace
that plays on one version only is a paired-failure observation of the other (its last frame and the failure), and a
trace that plays on neither is dropped. Both merged packets get fresh reviews and the usual adjudication, exactly as the
probe planner's evidence did: this replaces the planner of active_diagnose in visual arms; non-visual arms (no images,
no screenshot tool) keep the planner. The agent's notes never reach the reviewer: only the recordings do.

Traces that played on at least one side are carried like supplemental probes: every later candidate replays them, up
to max_total_traces per run, so the incumbent and the candidate keep the same scripts. Evidence-trace frames lead the
priority frames on both sides (newest round first), ahead of the showcase demos (max_total_traces x frames_per_trace
<= 12 of the reviewer's 24 images).
Codex tokens go into the run's API ledger as role evidence_codex (B4's matched budget includes them).
"""
import json
import re
import shutil
from pathlib import Path

from . import codex_developer as cd
from .diagnostics import combine, reresolve, DIAGNOSTIC_PROTOCOL
from .integrity import project_hash, seal
from .runtime import copy_project, project_scenarios
from .showcase_evidence import _presenter, _sample, motion_strip, showcase_document, showcase_policy
from .util import digest, write_json

PROTOCOL = "evidence-agent-v1"
DEFAULTS = {"enabled": False, "timeout_s": 360, "max_traces_per_round": 3, "max_total_traces": 6,
            "frames_per_trace": 2}
NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def evidence_policy(cfg):
    """diagnostics.evidence_agent with defaults; `active` is false in non-visual arms (they keep the probe planner)."""
    value = {**DEFAULTS, **((cfg.get("diagnostics") or {}).get("evidence_agent") or {})}
    if set(value) - set(DEFAULTS):
        raise ValueError("Unknown diagnostics.evidence_agent settings: " + str(sorted(set(value) - set(DEFAULTS))))
    if type(value["enabled"]) is not bool:
        raise ValueError("diagnostics.evidence_agent.enabled must be true or false")
    for key, low, high in (("timeout_s", 120, 1200), ("max_traces_per_round", 1, 4), ("max_total_traces", 1, 8),
                           ("frames_per_trace", 1, 4)):
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError(f"diagnostics.evidence_agent.{key} must be an integer in {low}..{high}")
    if value["max_total_traces"] * value["frames_per_trace"] > 12:
        raise ValueError("diagnostics.evidence_agent: max_total_traces x frames_per_trace must be at most 12 (half of "
                         "the reviewer's images)")
    if value["enabled"] and (cfg.get("developer") or {}).get("engine") != "codex":
        raise ValueError("diagnostics.evidence_agent needs developer.engine codex (same CLI and sandbox)")
    return {**value, "active": value["enabled"] and cd.visual_tools(cfg)}


def sides(round_index, old_hash, new_hash):
    """{"game_a": "incumbent"|"candidate", "game_b": ...}: a fixed hash of the round and both sources decides."""
    first = "incumbent" if int(digest([round_index, old_hash, new_hash])[:8], 16) % 2 == 0 else "candidate"
    return {"game_a": first, "game_b": "candidate" if first == "incumbent" else "incumbent"}


def instruction(task, criteria, limit, minutes, shared=()):
    scenarios = (", ".join(shared) if shared else "none (every trace starts from the title)")
    listed = "\n".join(f"  - {c['id']}: {c['description']} - required: {c['requirement']} "
                       f"(evidence: {c['evidence_required']})" for c in criteria)
    return f"""{cd.specification(task, True)}

---
## This session: collect evidence (you do not develop the game)

An independent reviewer judges two versions of this game only from recordings of input traces that the official
verifier replays. Copies of the two versions' projects are in /workspace/game_a and /workspace/game_b (anything you
change there is discarded). For the criteria below, the existing recordings were not enough to decide:
{listed}

Write at most {limit} input traces that let the reviewer decide these criteria on BOTH versions:
- each trace is /workspace/notes/evidence_traces/<name>.json (name: letters, digits, - or _) in the demo trace format of
  the task (duration_frames at most 600, events, optional scenario);
- also write /workspace/notes/evidence_traces/index.json: a list of {{"trace": "<name>", "criterion_ids": [...]}};
- every trace is replayed unchanged from a fresh launch of each version at 1280x720 in real time (at most 20 s are
  recorded): it must reach the state where its criteria can be judged on screen, in both versions, and keep the result
  visible long enough to be seen. Scenarios declared by BOTH versions: {scenarios}. Use only these (a trace with any
  other scenario is discarded, because it cannot be replayed on both versions);
- one trace may cover several criteria; cover the criteria in the order listed when you cannot cover all.
Read the source of both versions for controls, layout coordinates and states, and look at the game with
/workspace/tools/screenshot.sh --path /workspace/game_a --out /tmp/a.png [--frames N] [--scenario <id>]
(likewise game_b). Do not judge or compare the versions: your notes and messages are never shown to the reviewer, only
the recordings are. You have about {minutes} minutes and are stopped at the limit: write the traces early, then refine.
"""


def load_traces(notes, targets, limit, shared_scenarios, presenter, round_index):
    """({trace name: {"trace", "criterion_ids", "written_as"}}, [rejections]) from the session's index and traces."""
    folder = Path(notes) / "evidence_traces"
    try:
        index = json.loads((folder / "index.json").read_text(errors="replace"))
    except (OSError, ValueError) as exc:
        return {}, [{"trace": None, "reason": f"no usable index.json: {exc}"[:300]}]
    traces, rejected = {}, []
    for row in index if isinstance(index, list) else []:
        name = str((row or {}).get("trace") or "") if isinstance(row, dict) else ""
        name = name.removesuffix(".json")
        ids = [i for i in (row.get("criterion_ids") or []) if i in targets] if isinstance(row, dict) else []
        if len(traces) >= limit:
            rejected.append({"trace": name, "reason": "over the per-round trace limit"})
            continue
        if not NAME.match(name) or not ids:
            rejected.append({"trace": name, "reason": "invalid name or no undecided criterion"})
            continue
        try:
            raw = json.loads((folder / f"{name}.json").read_text(errors="replace"))
            demo = presenter.ShowcaseDemo(name=name, purpose="evidence", scenario=str(raw.get("scenario") or ""),
                                          duration_frames=int(raw.get("duration_frames", 0)),
                                          events=list(raw.get("events") or []))
            trace = presenter.clean_trace(demo)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            rejected.append({"trace": name, "reason": f"invalid trace: {exc}"[:300]})
            continue
        if trace.get("scenario") and trace["scenario"] not in shared_scenarios:
            rejected.append({"trace": name, "reason": f"scenario {trace['scenario']!r} not declared by both versions"})
            continue
        traces[f"ev{round_index:03d}_{len(traces)}"] = {"trace": trace, "criterion_ids": ids, "written_as": name}
    return traces, rejected


def run_agent(task, criteria, old_project, new_project, round_index, folder, cfg, policy, ledger=None, runner=None):
    """One evidence session. Returns {"traces", "rejected", "sides", "session", "usage"} (also folder/record.json)."""
    developer = cd.developer_policy(cfg)
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "workspace/notes/evidence_traces").mkdir(parents=True)
    (folder / "workspace/brief").mkdir(parents=True)
    (folder / "codex_home").mkdir()
    mapping = sides(round_index, project_hash(old_project), project_hash(new_project))
    projects = {"incumbent": old_project, "candidate": new_project}
    for name, side in mapping.items():
        copy_project(projects[side], folder / "workspace" / name)
    shared = sorted({s["id"] for s in project_scenarios(old_project)} & {s["id"] for s in project_scenarios(new_project)})
    write_json(folder / "workspace/brief/criteria.json", {"criteria": criteria, "shared_scenarios": shared})
    limit = policy["max_traces_per_round"]
    (folder / "codex_home/instruction.md").write_text(instruction(task, criteria, limit, policy["timeout_s"] // 60, shared))
    command = cd.sandbox_command(developer, folder, cfg["runtime"], visual=True, games=("game_a", "game_b"))
    session, lost = cd.run_session_waiting(runner or cd.run_session, command, cd.sandbox_env(cfg), folder,
                                           policy["timeout_s"], cfg)          # outages are waited out
    message = cd.usage(folder / "codex_home/codex.jsonl")[1]          # session["usage"]: run_session_waiting
    session["attempt"] = 0
    if ledger is not None:
        for outage in lost:
            cd.ledger_events(ledger, developer, {**outage, "attempt": 0}, outage["usage"], role="evidence_codex")
        cd.ledger_events(ledger, developer, session, session["usage"], role="evidence_codex")
    if session["network_violation"]:
        raise RuntimeError("Evidence agent log mentions " + cd.FORBIDDEN_HOST)
    traces, rejected = {}, []
    if session["exit_code"] == 0 or session["timeout"]:      # a timeout keeps the traces written so far
        traces, rejected = load_traces(folder / "workspace/notes", {c["id"] for c in criteria}, limit, set(shared),
                                       _presenter(), round_index)
    else:
        rejected.append({"trace": None, "reason": f"session exit {session['exit_code']}"})
    for name in mapping:
        shutil.rmtree(folder / "workspace" / name)          # the projects of record are the two versions
    record = {"protocol": PROTOCOL, "model": developer["model"], "reasoning_effort": developer["reasoning_effort"],
              "sides": mapping, "criteria": [c["id"] for c in criteria], "shared_scenarios": shared,
              "session": session, "outage_sessions": lost, "usage": session["usage"],
              "final_message": (message or "")[:2000],
              "traces": traces, "rejected": rejected}
    write_json(folder / "record.json", record)
    return record


def replay_stage(journal, task, stage, project, traces, folder, workers):
    """Official replays of {name: trace} on one version as a journal stage: {name: {ok, reason, changed, frames,
    last_frame}}."""
    folder = Path(folder)

    def run():
        return _presenter().replay_each(Path(project), dict(traces), task.id, folder, workers)
    return journal.call(stage, {"protocol": PROTOCOL, "source_hash": project_hash(project), "traces": traces}, run,
                        artifacts=[folder])


def strip_text(strip, k):
    return (f"its first image is a MOTION STRIP: {k} consecutive frames of the recording, left to right (the part with "
            "the most change), then frames sampled evenly from the recording" if strip
            else "frames sampled evenly from its recording")


def purpose(name, ids, strip, k):
    return (f"evidence demo '{name}' for criteria {', '.join(ids)}: an input script written by an evidence collector that "
            "read both compared versions' source but saw no review; the same script was replayed by the official "
            "verifier on both compared versions (fresh launch, 1280x720, real time); " + strip_text(strip, k))


def groups_of(results, specs, policy, strips, other=None):
    """[(probe_id, purpose, [frame paths])] of one version in the order of `specs`: replays that played and (with
    `other`, the compared version's results) paired failures of scripts that played there but not here; scripts that
    played on neither are left out. A spec may carry its own "label" and "purpose" (the retrospective's scripts)."""
    k, per = policy["motion_strip"], policy["frames_per_trace"]
    groups = []
    for name, spec in specs.items():
        check = results.get(name) or {}
        label = spec.get("label") or f"evidence script '{name}' (criteria {', '.join(spec['criterion_ids'])})"
        recording = sorted(Path(check["frames"]).glob("*.png")) if check.get("ok") and check.get("frames") else []
        if recording:
            strip = k > 1 and len(recording) >= k
            pngs = _sample(recording, per - 1 if strip else per)
            if strip:
                path, _ = motion_strip(recording, k, Path(strips) / f"{name}.png")
                pngs = [path] + pngs
            text = (spec["purpose"] + strip_text(strip, k)) if spec.get("purpose") else \
                purpose(name, spec["criterion_ids"], strip, k)
            groups.append((f"evidence-{name}"[:60], text, pngs))
        elif other is not None and (other.get(name) or {}).get("ok"):
            last = check.get("last_frame")
            groups.append((f"evidence-failed-{name}"[:60],
                           f"PAIRED CHECK: {label} played on the compared version, but its official replay on THIS "
                           f"version failed ({check.get('reason')}); judge it with the other evidence"
                           + ("; the image is the last recorded frame" if last else ""),
                           [Path(last)] if last and Path(last).is_file() else []))
    return groups


def with_groups(evidence, groups, path, first):
    """Evidence merged with the groups; their frames lead (first) or follow the existing priority frames."""
    if not groups:
        return evidence
    merged = combine(evidence, showcase_document(evidence, groups), path)
    ids = [f"{p}:f{i:05d}" for p, _, pngs in groups for i in range(len(pngs))]
    old = list(evidence.get("priority_frame_ids", []))
    merged["priority_frame_ids"] = list(dict.fromkeys(ids + old if first else old + ids))
    seal(merged, path)
    return merged


def frame_policy(cfg, policy):
    return {"motion_strip": showcase_policy(cfg)["motion_strip"], "frames_per_trace": policy["frames_per_trace"]}


def acquire(journal, agents, task, rubric, old_review, new_review, old_evidence, new_evidence, old_project,
            new_project, carried, round_index, output, cfg, policy, original_recheck, *, raw_old=None, raw_new=None,
            ledger=None, runner=None):
    """active_diagnose with the evidence agent instead of the probe planner. Returns (resolved_old, resolved_new,
    evidence_old, evidence_new, {new carried traces}, recheck, record)."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    targets = sorted({f.criterion_id for r in (old_review, new_review) for f in r.findings
                      if f.status == "insufficient_evidence"} |
                     set(original_recheck.get("criterion_ids", []) if original_recheck.get("pending_reason") else []))
    hashes = {"incumbent": project_hash(old_project), "candidate": project_hash(new_project)}
    record = {"protocol": DIAGNOSTIC_PROTOCOL, "evidence_protocol": PROTOCOL, "criterion_ids": targets,
              "round": round_index, "state": "not_needed", "new_probes": [], "new_traces": {}, "source_hashes": hashes,
              "original_incumbent": old_review.model_dump(), "original_candidate": new_review.model_dump()}

    def finish(state):
        record["state"] = state
        write_json(output / "diagnostic.json", record)
        return old_review, new_review, old_evidence, new_evidence, {}, original_recheck, record
    if not targets:
        return finish("not_needed")
    if not old_evidence["build_ok"] or not new_evidence["build_ok"]:
        return finish("host_build_outcome")
    limit = min(policy["max_traces_per_round"], policy["max_total_traces"] - len(carried))
    if limit <= 0:
        return finish("trace_budget_exhausted")
    needed = (2 + 3 + (2 if cfg.get("selection", {}).get("paired", True) else 0)) * (cfg["api"]["retries"] + 1)
    enough = journal.call(f"diagnostic.{round_index:03d}.budget",
                          {"targets": targets, "budget": limit, "source_hashes": hashes, "evidence_agent": PROTOCOL},
                          lambda: agents.mock or agents.gateway.calls + needed <= cfg["api"]["max_calls"])
    record["reserved_max_api_attempts"] = needed
    if not enough:
        return finish("api_budget_exhausted")
    by_id = {c.id: c for c in rubric.criteria}
    criteria = [{k: getattr(by_id[i], k) for k in ("id", "description", "requirement", "evidence_required")}
                for i in targets if i in by_id]
    folder = output / "agent"
    session_policy = {**policy, "max_traces_per_round": limit}
    agent = journal.call(f"evidence.{round_index:03d}.session",
                         {"protocol": PROTOCOL, "criteria": criteria, "source_hashes": hashes,
                          "policy": {k: session_policy[k] for k in ("timeout_s", "max_traces_per_round")}},
                         lambda: run_agent(task, criteria, old_project, new_project, round_index, folder, cfg,
                                           session_policy, ledger=ledger, runner=runner),
                         artifacts=[folder])
    record.update(agent=str(folder / "record.json"), sides=agent["sides"], rejected_traces=agent["rejected"],
                  usage=agent["usage"])
    specs = agent["traces"]
    if not specs:
        return finish("no_trace")
    traces = {name: spec["trace"] for name, spec in specs.items()}
    workers = showcase_policy(cfg)["replay_workers"]
    record["state"] = "collecting"
    write_json(output / "diagnostic.json", record)
    sides = {label: (lambda label=label, project=project: replay_stage(
                 journal, task, f"evidence.{round_index:03d}.replay.{label}", project, traces, output / f"replay_{label}",
                 workers)) for label, project in (("incumbent", old_project), ("candidate", new_project))}
    if cfg["loop"].get("parallel_observation"):
        # both versions replay at once (own sandboxes, explicit stage names); errors keep incumbent-first order.
        from .pipeline import concurrently, settled
        done = concurrently(sides)
        results = {label: settled(done[label]) for label in sides}
    else:
        results = {label: replay() for label, replay in sides.items()}
    record["replays"] = {label: {n: {k: r[k] for k in ("ok", "reason", "changed")} for n, r in value.items()}
                         for label, value in results.items()}
    kept = {n: s for n, s in specs.items() if any(results[label][n]["ok"] for label in results)}
    if not kept:
        return finish("no_trace_played")
    frames = frame_policy(cfg, policy)
    merged = {}
    for label, evidence, other in (("incumbent", old_evidence, "candidate"), ("candidate", new_evidence, "incumbent")):
        groups = groups_of(results[label], kept, frames, output / f"strips_{label}", results[other])
        merged[label] = with_groups(evidence, groups, output / f"merged_{label}.json", first=True)
    if merged["incumbent"] is old_evidence or merged["candidate"] is new_evidence:
        return finish("no_trace_played")
    record["new_traces"] = kept
    resolved_old, resolved_new, recheck = reresolve(agents, task, rubric, targets, old_review, new_review,
                                                    merged["incumbent"], merged["candidate"], output,
                                                    raw_old=raw_old, raw_new=raw_new)
    record.update(state="collected", recheck=recheck, resolved_incumbent=resolved_old.model_dump(),
                  resolved_candidate=resolved_new.model_dump(),
                  effective_incumbent=str(output / "merged_incumbent.json"),
                  effective_candidate=str(output / "merged_candidate.json"))
    write_json(output / "diagnostic.json", record)
    return resolved_old, resolved_new, merged["incumbent"], merged["candidate"], kept, recheck, record


def replay_carried(journal, cfg, task, name, project, evidence, evidence_path, run, carried, policy):
    """A candidate replays every carried evidence trace (the incumbent's evidence has them): (evidence, path)."""
    if not carried or not evidence.get("build_ok"):
        return evidence, evidence_path
    folder = Path(run) / f"evidence_carried_{name}"
    # Newest round first, like the incumbent's evidence (each acquisition puts its frames before the earlier ones).
    carried = dict(sorted(carried.items(), key=lambda item: (-int(item[0][2:5]), int(item[0].split("_")[1]))))
    results = replay_stage(journal, task, f"evidence.carried.{name}", project,
                           {n: s["trace"] for n, s in carried.items()}, folder / "replay",
                           showcase_policy(cfg)["replay_workers"])
    # every carried trace played on a compared version, so a failure here is a paired failure
    groups = groups_of(results, carried, frame_policy(cfg, policy), folder.parent / f"{folder.name}_strips",
                       {n: {"ok": True} for n in carried})
    path = Path(run) / f"evidence_carried_{name}.json"
    merged = with_groups(evidence, groups, path, first=True)
    return (merged, path) if merged is not evidence else (evidence, evidence_path)
