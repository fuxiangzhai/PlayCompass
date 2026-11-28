"""Run Codex in a sandboxed game workspace and collect its edits and token usage.

The workspace contains a copy of the current Godot game and read-only round evidence.
A QA callback can replay acceptance-check traces between coding sessions."""
import json
import os
import random
import re
import shutil
import shlex
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

from .integrity import file_hash
from .ledger import append_event
from .runtime import copy_project
from .util import ROOT, contained, write_json

PROTOCOL = "codex-developer-v1"
DEFAULTS = {"engine": "model", "model": "gpt-5.6-sol", "reasoning_effort": "high", "timeout_s": 900,
            "retries": 1, "max_project_mb": 400, "max_sessions": 1, "contract": False, "min_session_s": 180,
            "codex_bin": str(ROOT / "tools/codex/bin"),
            "runtime_root": "data/codex-runtime"}
# With a custom gateway configured, a Codex log that mentions the default OpenAI host means the CLI bypassed the
# gateway, so the session is stopped and its change discarded. With the official OpenAI API configured, the guard is off.
FORBIDDEN_HOST = "api.openai.com"


def forbidden_host(env):
    """The host a session must never reach, or None when the configured base URL is that host itself."""
    return None if urlparse(env.get("OPENAI_BASE_URL") or "").hostname == FORBIDDEN_HOST else FORBIDDEN_HOST


def developer_policy(cfg):
    value = {**DEFAULTS, **(cfg.get("developer") or {})}
    value["codex_bin"] = os.environ.get("PLAYCOMPASS_CODEX_BIN") or value["codex_bin"]
    value["model"] = os.environ.get("PLAYCOMPASS_CODEX_MODEL") or os.environ.get("PLAYCOMPASS_MODEL") or value["model"]
    if set(value) - set(DEFAULTS):
        raise ValueError("Unknown developer settings: " + str(sorted(set(value) - set(DEFAULTS))))
    if value["engine"] not in ("model", "codex"):
        raise ValueError("developer.engine must be 'model' or 'codex'")
    for key, low, high in (("timeout_s", 60, 3600), ("retries", 0, 3), ("max_project_mb", 10, 4000),
                           ("max_sessions", 1, 5), ("min_session_s", 60, 900)):
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError(f"developer.{key} must be an integer in {low}..{high}")
    if type(value["contract"]) is not bool:
        raise ValueError("developer.contract must be true or false")
    if value["max_sessions"] > 1 and not value["contract"]:
        raise ValueError("developer.max_sessions > 1 needs developer.contract (the QA checker judges the contract)")
    return value


def _criteria(feedback, ids):
    by_id = {c["id"]: c for c in feedback.get("rubric", {}).get("criteria", [])}
    by_id.update({c["id"]: c for c in (feedback.get("probation_targets") or {}).get("criteria", [])})
    by_id.update({c["id"]: c for c in (feedback.get("target_buffer") or {}).get("criteria", [])})
    return [by_id[i] for i in ids if i in by_id]


def visual_tools(cfg):
    return bool(cfg.get("evaluation", {}).get("visual", True))


SCREENSHOT_HELPER = "A screenshot helper is available at `/workspace/tools/screenshot.sh`."


def specification(task, visual):
    """The official task text; non-visual arms drop its screenshot-helper paragraph (up to the next section), which
    describes a tool their sandbox does not have. Every main evaluation task has exactly this paragraph before '## Demos'."""
    text = task.specification
    start = text.find(SCREENSHOT_HELPER)
    if visual or start < 0:
        return text
    end = text.find("\n## ", start)
    return text[:start] + "(This setting has no display and no screenshot helper.)\n" + (text[end:] if end >= 0 else "")


def contract_text(design, visual):
    if not design.get("checks"):
        return ""
    checks = "\n".join(f"  - {c['id']} ({c['criterion_id']}, {c['kind']}): {c['observe']} - reach: {c['reach']}"
                       for c in design["checks"])
    judge = ("replays them with the official verifier and judges each check from the recordings"
             if visual else "replays them with the official verifier and judges each check from the replay outcome and "
             "your notes (this setting has no images)")
    return f"""

Acceptance contract (written before this round; an independent checker judges your work against exactly these):
{checks}
/workspace/notes/ is yours (outside the game, never submitted). Before you finish:
- write /workspace/notes/progress.md: what you changed, the state of every check (done / partly / not started) and
  what is left;
- for every check write one input trace /workspace/notes/qa_traces/<check id>.json in the demo trace format of the task
  (duration_frames, events, optional scenario) that starts from a fresh launch and reaches and shows that check's
  result. The checker {judge}."""


def instruction(task, feedback, frame_ids, minutes, visual=True, session=1, qa_report=None):
    design = feedback["design"]
    targets = "\n".join(f"  - {c['id']}: {c['description']} - required: {c['requirement']} "
                        f"(evidence: {c['evidence_required']})" for c in _criteria(feedback, design["criterion_ids"]))
    risks = "; ".join(design.get("risks") or []) or "none stated"
    contract = feedback.get("player_contract")
    contract_rule = ("" if not contract else
        "\n- Keep the automated player's state interface working exactly as listed in brief/round_brief.json "
        "(player_contract: the observer keys or bound public properties must keep their names and meaning).")
    unobserved = ("\nNo observed failure remains: the target criteria were never observed even after targeted probes, which "
                  "usually means the feature is missing, unreachable in normal play or not visibly presented. Implement or "
                  "complete it and make it clearly visible.") if feedback.get("unobserved_targets") else ""
    if feedback.get("expansion"):
        unobserved = ("\nExpansion round (no core control or rule is broken): build this extension of the game's "
                      f"{feedback['expansion']['category']} as completely as the time allows - a substantial, coherent "
                      "addition rather than a small patch - reachable in normal play and clearly visible on screen; "
                      "declare a scenario for content that normal play reaches only late.")
    if feedback.get("quality"):
        unobserved += ("\nQuality round: improve what a player sees and plays. Do not spend the time on "
                       "test hooks, debug or state text, labels or on-screen evidence displays; a scenario is only a launch "
                       "shortcut for late content. For art and presentation, use the packs in /workspace/assets/ (sprites, "
                       "tiles, backgrounds, UI skins, effects, fonts) instead of placeholder shapes or procedural drawing, "
                       "with animation, transitions and one consistent style.")
    if feedback.get("target_buffer"):
        unobserved += ("\nTarget list: the targets with ids like CONTENT-T03_... or ART-T05_... are concrete "
                       "additions this game still lacks. Build them into normal play, clearly visible on screen - never as "
                       "labels, test hooks or debug displays - and keep every criterion that passes passing.")
    frames_line = (f"/workspace/brief/frames/ holds the {len(frame_ids)} screenshots the reviewer saw (file name = evidence id)."
                   if visual else "This setting has no screenshots: the review is based on logs and recorded game state only.")
    check_line = " and look at the result with /workspace/tools/screenshot.sh" if visual else \
        " and read its log output; there is no display or screenshot tool"
    contract = contract_text(design, visual)
    notes_rule = " and /workspace/notes/" if contract else ""
    if session > 1:
        opening = f"""## This session: session {session} of development round {feedback['round']} (continue the same round)

An earlier session of this round already changed /workspace/game/; its notes are in /workspace/notes/progress.md and
its QA traces in /workspace/notes/qa_traces/. An independent checker replayed those traces on the official verifier:
/workspace/brief/qa_report_s{session - 1}.json gives, per acceptance check, done / not_done / not_visible with feedback
(summary: {(qa_report or {}).get('summary', '')[:600]}). First fix what it reports (not_visible usually means the trace
does not reach the state or the result is not on screen; a failed build comes before everything), then finish the
remaining checks. Keep what is done working. Update progress.md and the traces. The round's goal is unchanged:"""
    else:
        opening = f"""## This session: continue the development of the existing game (development round {feedback['round']})

/workspace/game/ already contains the current best version of the game specified above. Do NOT start over: improve it
in place. This round's goal comes from a review of the current version:"""
    return f"""{specification(task, visual)}

---
{opening}
- Objective: {design['objective']}
- Target criteria:
{targets}
- Hypothesis: {design['hypothesis']}
- Expected evidence: {design['expected_evidence']}
- Risks to avoid: {risks}{unobserved}{contract}

/workspace/brief/round_brief.json holds the full review of the current version (every criterion: pass, fail or
insufficient_evidence, with the reviewer's explanation and cited evidence ids), the rubric and the recent attempts.
{frames_line}

Rules:
- Work only inside /workspace/game/. It must stay a Godot 4.6 project that starts from project.godot and its main scene;
  keep its viewport and stretch settings.
- Keep everything that already works (criteria that pass) working.
- Keep scenarios.json and the `-- --scenario <id>` launch support; declare a scenario for any new state that normal
  play reaches only late.
- Do not delete or rewrite demo_outputs/ if it exists.{contract_rule}
- Do not write README or other documentation as evidence of a fix; do not touch anything outside
  /workspace/game/{notes_rule}.
- You have about {minutes} minutes and the session is stopped at the limit. Use most of that time: once the main
  change works, play-test it, fix what you find and complete its presentation instead of stopping early; keep the last
  2 minutes to check that the project still starts
  (godot --headless --path /workspace/game --quit-after 5){check_line}.
- Finish with a short summary of what you changed and why.
"""


def _snapshot(folder):
    folder = Path(folder)
    out = {}
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder)
        if p.is_file() and not p.is_symlink() and not any(x.startswith(".") for x in rel.parts):
            out[str(rel)] = (p.stat().st_size, file_hash(p))
    return out


def sanitize(game, limit_mb):
    """Remove what never belongs to a game copy (editor cache, symlinks, harness files); enforce the size cap."""
    game = Path(game)
    removed = []
    for p in sorted(game.rglob("*"), reverse=True):
        rel = p.relative_to(game)
        if p.is_symlink() or any(x.startswith("_pc_") for x in rel.parts):
            removed.append(str(rel))
            p.unlink() if (p.is_symlink() or p.is_file()) else shutil.rmtree(p)
    for cache in (game / ".godot", game / ".git"):
        if cache.exists():
            removed.append(cache.name)
            shutil.rmtree(cache)
    size = sum(p.stat().st_size for p in game.rglob("*") if p.is_file())
    if size > limit_mb * 1024 * 1024:
        raise RuntimeError(f"Codex developer left a project of {size // 1048576} MB (limit {limit_mb} MB)")
    return removed


def usage(log_path):
    """Token usage summed over the turn.completed events of `codex exec --json`, and the last agent message."""
    total, last = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "turns": 0}, None
    if not Path(log_path).is_file():
        return total, last
    for line in Path(log_path).read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "turn.completed":
            total["turns"] += 1
            for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
                total[key] += int((event.get("usage") or {}).get(key) or 0)
        item = event.get("item") or {}
        if event.get("type") == "item.completed" and item.get("type") == "agent_message":
            last = item.get("text")
    return total, last


def rollouts(folder):
    """Codex's own session transcripts (CODEX_HOME/sessions/**/rollout-*.jsonl) under a session folder."""
    return set((Path(folder) / "codex_home/sessions").glob("**/rollout-*.jsonl"))


def rollout_usage(paths):
    """(s39 clone ): token usage of sessions stopped before turn.completed (a timeout kills `codex exec`,
    whose --json log then reports no usage): the last token_count event (cumulative total_token_usage) of each rollout,
    summed; None when no rollout has one. For a completed session it equals the turn.completed usage."""
    total, found = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "turns": 0}, False
    for path in sorted(paths):
        last = None
        for line in Path(path).read_text(errors="replace").splitlines():
            if '"token_count"' not in line:
                continue
            try:
                payload = json.loads(line).get("payload") or {}
            except ValueError:
                continue
            info = payload.get("info") if payload.get("type") == "token_count" else None
            if isinstance(info, dict) and isinstance(info.get("total_token_usage"), dict):
                last = info["total_token_usage"]
        if last:
            found = True
            for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
                total[key] += int(last.get(key) or 0)
    return total if found else None


def session_usage(session, folder, known):
    """(usage, last agent message) of one finished session; a session without turn.completed (killed at its timeout)
    takes the usage of the rollouts it created (not in `known`) and records usage_source "rollout"."""
    tokens, message = usage(Path(folder) / "codex_home/codex.jsonl")
    session["usage_source"] = "turns"
    if not tokens["turns"]:
        fallback = rollout_usage(rollouts(folder) - known)
        if fallback:
            tokens, session["usage_source"] = fallback, "rollout"
        else:
            session["usage_source"] = "none"
    return tokens, message


def sandbox_command(policy, folder, runtime_cfg, script=None, visual=True, games=("game",)):
    """bwrap argv for one session; `script` replaces the Codex session (diagnostics only). visual=False: no Xvfb, no
    screenshot tool, no image tools (non-visual arms). games: the writable folders under folder/workspace bound at
    /workspace/<name> (the first is the working directory; the evidence agent gets game_a and game_b)."""
    rt = contained(ROOT, policy["runtime_root"])
    folder = Path(folder)
    binds = ["--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
             "--ro-bind", "/bin", "/bin", "--ro-bind", "/sbin", "/sbin", "--ro-bind", "/etc", "/etc",
             "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
             "--ro-bind", policy["codex_bin"], "/opt/codex",
             "--ro-bind", str(ROOT / "tools/godot"), "/opt/godot",
             *(["--ro-bind", str(ROOT / "tools/sysroot/usr/bin"), "/opt/xbin"] if visual else
               ["--ro-bind", str(ROOT / "tools/sysroot/usr/bin/rg"), "/opt/xbin/rg"]),
             *[x for name in games for x in ("--bind", str(folder / "workspace" / name), "/workspace/" + name)],
             "--ro-bind", str(folder / "workspace/brief"), "/workspace/brief",
             *(["--bind", str(folder / "workspace/notes"), "/workspace/notes"]
               if (folder / "workspace/notes").is_dir() else []),          # inner loop: notes and QA traces
             *(["--ro-bind", str(rt / "gamecraft-bench/tools"), "/workspace/tools"] if visual else []),
             "--ro-bind", str(rt / "assets/library"), "/workspace/assets/library",
             "--ro-bind", str(rt / "assets/library-oga"), "/workspace/assets/library-oga",
             "--bind", str(folder / "codex_home"), "/tmp/codex-home",
             "--chdir", "/workspace/" + games[0]]
    script = script or ('printf \'openai_base_url = "%s"\\n\' "$OPENAI_BASE_URL" > "$CODEX_HOME/config.toml" && '
              'printf "%s" "$OPENAI_API_KEY" | codex login --with-api-key >/dev/null && '
              'exec codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check '
              f'--model {shlex.quote(policy["model"])} --json --enable unified_exec '
              + ('' if visual else '--disable view_image --disable image_generation ')
              + f'-c model_reasoning_effort={policy["reasoning_effort"]} '
              '-- "$(cat /tmp/codex-home/instruction.md)" > /tmp/codex-home/codex.jsonl 2> /tmp/codex-home/codex.stderr')
    return [str(ROOT / runtime_cfg["bwrap"]), "--die-with-parent", "--new-session", "--unshare-all", "--share-net",
            *binds, "/bin/bash", "-c", script]


def sandbox_env(cfg):
    api = cfg["api"]
    key, base = os.environ.get(api["key_env"]), os.environ.get(api["base_url_env"])
    if not key or not base:
        raise RuntimeError("Codex developer needs the API base URL and key (api.base_url_env / api.key_env)")
    return {"OPENAI_API_KEY": key, "OPENAI_BASE_URL": base, "HOME": "/tmp/codex-home", "CODEX_HOME": "/tmp/codex-home",
            "TERM": "dumb", "LANG": "C.UTF-8", "PATH": "/opt/codex:/opt/godot:/opt/xbin:/usr/bin:/bin",
            "GODOT_SILENCE_ROOT_WARNING": "1", "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1"}


def _watch(proc, log, deadline, state, forbidden):
    """Stop the session on timeout or as soon as its log mentions the forbidden host."""
    while proc.poll() is None:
        if time.monotonic() > deadline:
            state["timeout"] = True
        elif forbidden and log.is_file() and forbidden in log.read_text(errors="replace"):
            state["network_violation"] = True
        if state.get("timeout") or state.get("network_violation"):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return
        time.sleep(5)


def run_session(command, env, folder, timeout_s):
    log = Path(folder) / "codex_home/codex.jsonl"
    started = time.monotonic()
    proc = subprocess.Popen(command, env=env, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    state, forbidden = {}, forbidden_host(env)
    watcher = threading.Thread(target=_watch, args=(proc, log, started + timeout_s, state, forbidden), daemon=True)
    watcher.start()
    _, stderr = proc.communicate()
    watcher.join(timeout=10)
    if forbidden and log.is_file() and forbidden in log.read_text(errors="replace"):
        state["network_violation"] = True
    return {"exit_code": proc.returncode, "duration_s": round(time.monotonic() - started, 1),
            "timeout": bool(state.get("timeout")), "network_violation": bool(state.get("network_violation")),
            "sandbox_stderr": (stderr or b"").decode(errors="replace")[-2000:]}


# Gateway outages: Codex CLI does not ride out an outage (it reconnects 5 times, then exits 1 with
# "unexpected status 503 ..."), so an outage would burn every retry and stage attempt of the rounds
# it hit. A session that ended on an outage error is rerun after ~api.outage_probe_s, up to api.outage_wait_s in total
# (the gateway's own outage mode, provider.Gateway). The lost sessions are billed but use no retry and no round budget.
OUTAGE = re.compile(r"unexpected status (429|5\d\d)|stream disconnected|error sending request|connection (refused|reset)",
                    re.IGNORECASE)
BEFORE_SESSION = None      # optional hook called before each Codex session (None in normal runs)
_sleep, _clock = time.sleep, time.monotonic        # tests replace both


def outage_error(log):
    """The final error of a Codex log (its last turn.failed, else a trailing error event) when it is a gateway outage
    (5xx, 429 or a connection error), else None."""
    log = Path(log)
    if not log.is_file():
        return None
    failed, last = None, None
    for line in log.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        last = event
        if event.get("type") == "turn.failed":
            failed = str((event.get("error") or {}).get("message", ""))
    if failed is None and last is not None and last.get("type") == "error":
        failed = str(last.get("message", ""))
    return failed if failed and OUTAGE.search(failed) else None


def run_session_waiting(runner, command, env, folder, timeout_s, cfg, tag=""):
    """runner(command, env, folder, timeout_s), rerun while it fails on a gateway outage. Returns (session, lost):
    lost = the outage sessions, each with "outage", logs kept as codex_home/codex<tag>.outage<N>.jsonl. Every session gets
    "usage" and "usage_source" (session_usage: the rollouts it created when it has no turn.completed; ). When
    api.outage_wait_s is spent, the last session is returned with "outage_wait_exhausted" (a normal failure)."""
    cap, probe = float(cfg["api"].get("outage_wait_s") or 0), float(cfg["api"].get("outage_probe_s", 300))
    log = Path(folder) / "codex_home/codex.jsonl"
    lost, started = [], None
    while True:
        if BEFORE_SESSION is not None:
            BEFORE_SESSION()
        known = rollouts(folder)
        session = runner(command, env, folder, timeout_s)
        session["usage"], _ = session_usage(session, folder, known)
        failed = session["exit_code"] != 0 and not session["timeout"] and not session["network_violation"]
        error = outage_error(log) if failed and cap > 0 else None
        if error is None:
            return session, lost
        started = _clock() if started is None else started
        waited = _clock() - started
        if waited >= cap:
            session["outage_wait_exhausted"] = error[:300]
            return session, lost
        session["outage"] = error[:300]
        shutil.move(log, log.with_name(f"codex{tag}.outage{len(lost) + 1:02d}.jsonl"))
        lost.append(session)
        _sleep(min(probe * random.uniform(0.8, 1.2), cap - waited))


def ledger_events(ledger, policy, session, tokens, role="developer_codex"):
    """Codex usage of one session as one finished attempt (role developer_codex; evidence agent: evidence_codex) in
    the run's API ledger."""
    attempt = "codex-" + uuid.uuid4().hex
    row = {"attempt_id": attempt, "request_id": attempt, "role": role, "model": policy["model"],
           "attempt": session["attempt"], "image_count": 0}
    usage = {"prompt_tokens": tokens["input_tokens"], "completion_tokens": tokens["output_tokens"],
             "total_tokens": tokens["input_tokens"] + tokens["output_tokens"],
             "prompt_tokens_details": {"cached_tokens": tokens["cached_input_tokens"]}}
    append_event(ledger, {**row, "event": "attempt_started", "status": "in_flight"})
    append_event(ledger, {**row, "event": "attempt_finished", "status": "ok" if session["exit_code"] == 0 else
                          "timeout" if session["timeout"] else "codex_exit_" + str(session["exit_code"]),
                          "usage": usage, "usage_available": tokens["turns"] > 0 or session.get("usage_source") == "rollout",
                          "seconds": session["duration_s"]})


def develop(task, project, feedback, frames, cfg, folder, runner=None, ledger=None, qa=None):
    """Let Codex edit `project` in place for one round. Returns the round record (also written to folder/record.json).
    runner(command, env, folder, timeout_s) -> session dict; tests pass a fake. ledger: the run's API ledger.
    qa(game, notes, session, out) -> QA report dict ({build_ok, checks: [{id, status, ...}], summary}); with
    developer.max_sessions > 1 it runs between sessions (inner loop)."""
    policy = developer_policy(cfg)
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    brief = folder / "workspace/brief"
    (brief / "frames").mkdir(parents=True)
    (folder / "codex_home").mkdir()
    contract = policy["contract"] and bool(feedback["design"].get("checks"))
    if policy["contract"] and not contract:
        raise ValueError("developer.contract is on but the design has no acceptance checks")
    if contract:
        (folder / "workspace/notes/qa_traces").mkdir(parents=True)
    game = folder / "workspace/game"
    copy_project(project, game)
    frame_ids = []
    for frame in frames:
        source = Path(frame["image"])
        name = frame["id"].replace("/", "_").replace(":", "_") + source.suffix
        shutil.copyfile(source, brief / "frames" / name)
        frame_ids.append(frame["id"])
    write_json(brief / "round_brief.json", {**{k: feedback.get(k) for k in
        ("round", "design", "review", "rubric", "recent_attempts", "observed_failure_ids", "unknown_ids",
         "unobserved_targets", "probation_targets", "player_contract", "expansion")}, "frame_ids": frame_ids,
        **({"target_buffer": feedback["target_buffer"]} if feedback.get("target_buffer") else {})})
    visual = visual_tools(cfg)
    if frames and not visual:
        raise ValueError("A non-visual arm must not hand frames to the Codex developer")
    before = _snapshot(game)
    command, env = sandbox_command(policy, folder, cfg["runtime"], visual=visual), sandbox_env(cfg)
    runner = runner or run_session
    max_sessions = policy["max_sessions"] if (contract and qa is not None) else 1
    sessions, loop, report, spent, stop = [], [], None, 0.0, "single_session"
    for index in range(1, max_sessions + 1):
        remaining = max(60, int(policy["timeout_s"] - spent))
        text = instruction(task, feedback, frame_ids, remaining // 60, visual, session=index, qa_report=report)
        (folder / "codex_home/instruction.md").write_text(text)
        start = _snapshot(game)
        for attempt in range(policy["retries"] + 1):
            session, lost = run_session_waiting(runner, command, env, folder, remaining, cfg,
                                                tag=f".s{index}.attempt{attempt}")
            for outage in lost:            # billed, but neither a retry nor round budget
                outage.update(attempt=attempt, session=index)
                sessions.append(outage)
                if ledger is not None:
                    ledger_events(ledger, policy, outage, outage["usage"])
            session.update(attempt=attempt, session=index)
            sessions.append(session)
            spent += session["duration_s"]                   # session["usage"]: run_session_waiting
            if ledger is not None:
                ledger_events(ledger, policy, session, session["usage"])
            if session["network_violation"]:
                raise RuntimeError("Codex developer log mentions " + FORBIDDEN_HOST + "; change discarded")
            # A timeout keeps the work done so far (the build check and repairs follow, as for every edit).
            if session["exit_code"] == 0 or session["timeout"]:
                break
            if (folder / "codex_home/codex.jsonl").is_file():
                shutil.move(folder / "codex_home/codex.jsonl",
                            folder / f"codex_home/codex.s{index}.attempt{attempt}.jsonl")
            remaining = max(60, int(policy["timeout_s"] - spent))
        else:
            tried = sum(1 for s in sessions if s["session"] == index and not s.get("outage"))
            raise RuntimeError(f"Codex developer failed after {tried} attempts (exit {sessions[-1]['exit_code']})")
        _, message = usage(folder / "codex_home/codex.jsonl")
        if index < max_sessions and (folder / "codex_home/codex.jsonl").is_file():
            # keep each session's log; the last session's stays codex.jsonl
            shutil.move(folder / "codex_home/codex.jsonl", folder / f"codex_home/codex.s{index}.jsonl")
        end = _snapshot(game)
        step = {"session": index, "duration_s": round(sum(s["duration_s"] for s in sessions
                                                           if s["session"] == index and not s.get("outage")), 1),
                "changed_files": sum(1 for k in set(start) | set(end) if start.get(k) != end.get(k)),
                "timeout": session["timeout"]}
        loop.append(step)
        if index == max_sessions:
            stop = "max_sessions" if max_sessions > 1 else stop
            break
        if session["timeout"] or policy["timeout_s"] - spent < policy["min_session_s"]:
            stop = "budget"
            break
        if not step["changed_files"]:
            stop = "no_change"
            break
        try:
            report = qa(game, folder / "workspace/notes", index, folder / f"qa_s{index}")
        except Exception as exc:          # QA is a development aid: its failure ends the loop, never the round
            step["qa_error"] = f"{type(exc).__name__}: {exc}"[:500]
            stop = "qa_error"
            break
        write_json(brief / f"qa_report_s{index}.json", report)
        step["qa"] = {"build_ok": report.get("build_ok"),
                      "checks": {c["id"]: c["status"] for c in report.get("checks", [])}}
        if report.get("build_ok") and report.get("checks") and all(c["status"] == "done" for c in report["checks"]):
            stop = "checks_done"
            break
    removed = sanitize(game, policy["max_project_mb"])
    after = _snapshot(game)
    changed = {"added": sorted(set(after) - set(before)), "deleted": sorted(set(before) - set(after)),
               "modified": sorted(k for k in set(before) & set(after) if before[k] != after[k])}
    shutil.rmtree(project)
    copy_project(game, project)
    tokens = {k: sum(s["usage"][k] for s in sessions) for k in sessions[0]["usage"]}      # every attempt is billed
    record = {"protocol": PROTOCOL, "model": policy["model"], "reasoning_effort": policy["reasoning_effort"],
              "timeout_s": policy["timeout_s"], "visual_tools": visual, "sessions": sessions, "removed_by_sanitizer": removed,
              "changed_files": changed, "usage": tokens, "final_message": (message or "")[:4000],
              "inner_loop": {"max_sessions": max_sessions, "contract": contract, "codex_seconds": round(spent, 1),
                             "steps": loop, "stop_reason": stop,
                             "outage_sessions": sum(1 for s in sessions if s.get("outage")),
                             "outage_seconds": round(sum(s["duration_s"] for s in sessions if s.get("outage")), 1)},
              "source_size": source_size(project)}
    shutil.rmtree(folder / "workspace/game")   # the candidate project is the round's source of record
    write_json(folder / "record.json", record)
    return record


def source_size(project):
    """Lines and bytes of the project's scripts (.gd), largest file first: the code-erosion trace of """
    files = sorted(((p.stat().st_size, str(p.relative_to(project)), len(p.read_text(errors="replace").splitlines()))
                    for p in Path(project).rglob("*.gd") if p.is_file()), reverse=True)
    return {"files": len(files), "bytes": sum(f[0] for f in files), "lines": sum(f[2] for f in files),
            "largest": {"path": files[0][1], "bytes": files[0][0], "lines": files[0][2]} if files else None}
