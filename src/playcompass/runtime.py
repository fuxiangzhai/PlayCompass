import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageStat
from .util import ROOT, contained, digest, read_json, write_json
from .integrity import project_hash, file_hash, seal
from .execution import PROTOCOL, TRUST_BOUNDARY, WIDTH, HEIGHT, GAME_OUTCOMES, EVALUATION_ERRORS, validate_probes, input_contract, stage_timeouts
from .events import EVENT_PROTOCOL, extract_events

ALLOWED = {".gd", ".tscn", ".tres", ".godot", ".svg", ".json"}
RESERVED = {"_pc_bridge.gd", "_pc_bridge.gd.uid"}
CAPTURE_PROTOCOL = "capture-staging-v1"
CAPTURE_FILES = {"observations.json": 64 * 1024**2, "player.json": 64 * 1024**2}
CAPTURE_PARTIAL = {"observations.json.partial", "player.json.partial"}
FRAME_FILE = re.compile(r"frame_\d{5}\.png")
FRAME_LIMIT = 8 * 1024**2

SCENARIO_PROTOCOL = "declared-scenarios-v1"

def project_scenarios(project):
    """Named scenarios a game declares in scenarios.json ({"scenarios": [{"id", "description"}]}).
    Malformed or missing declarations yield no scenarios; this is game metadata, never evidence."""
    path = Path(project) / "scenarios.json"
    if not path.is_file() or path.is_symlink():
        return []
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    rows = data.get("scenarios") if isinstance(data, dict) else None
    out = []
    for row in rows if isinstance(rows, list) else []:
        sid = row.get("id") if isinstance(row, dict) else None
        if isinstance(sid, str) and re.fullmatch(r"[a-z0-9_-]{1,40}", sid) and sid not in {r["id"] for r in out}:
            out.append({"id": sid, "description": str(row.get("description", ""))[:200]})
    return out[:16]

def import_capture(out):
    """Copy only bridge-shaped files from the game-writable staging area into trusted evidence.
    Anything else in the staging area means the game wrote into the evidence channel."""
    out = Path(out)
    staging = out / "capture"
    report = {"protocol": CAPTURE_PROTOCOL, "provenance": "in_process_bridge", "imported": 0, "anomalies": []}
    if not staging.is_dir() or staging.is_symlink():
        return report
    for item in sorted(staging.iterdir()):
        name = item.name
        info = item.lstat()
        limit = FRAME_LIMIT if FRAME_FILE.fullmatch(name) else CAPTURE_FILES.get(name)
        if name in CAPTURE_PARTIAL and item.is_file() and not item.is_symlink():
            continue  # Interrupted atomic write by the bridge; never evidence.
        if limit is None or item.is_symlink() or not item.is_file() or info.st_size > limit:
            report["anomalies"].append({"name": name[:120], "size": info.st_size,
                "kind": "symlink" if item.is_symlink() else "directory" if item.is_dir() else "file"})
            continue
        shutil.copyfile(item, out / name, follow_symlinks=False)
        item.unlink()
        report["imported"] += 1
    return report

def project_files(path, max_chars=100000):
    result, total = {}, 0
    for p in sorted(Path(path).rglob("*")):
        rel = p.relative_to(path)
        if p.is_symlink() or any(x.startswith(".") for x in rel.parts) or p.suffix not in ALLOWED or any(x.startswith("_pc_") for x in rel.parts):
            continue
        if not p.is_file():
            continue
        value = p.read_text(errors="replace")
        if total + len(value) > max_chars:
            raise ValueError("Project exceeds source context budget; increase max_source_chars explicitly")
        result[str(rel)] = value
        total += len(value)
    return result

def copy_project(source, target):
    source, target = Path(source), Path(target)
    if source.is_symlink() or any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("Project symlinks are not allowed")
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(".godot", ".git", "__pycache__"))

def validate_edits(project, edits):
    prepared = []
    for edit in edits:
        p = contained(project, edit.path)
        parts = Path(edit.path).parts
        if any(x.startswith(".") or x.startswith("_pc_") for x in parts) or p.suffix not in ALLOWED:
            raise ValueError("Developer edit outside allowed game-source files; use only .gd, .tscn, .tres, .godot, .svg or .json, never README.md")
        prepared.append((p, edit.content))
    if len({p for p, _ in prepared}) != len(prepared):
        raise ValueError("Duplicate file edits")
    return prepared

def apply_edits(project, edits):
    prepared = validate_edits(project, edits)
    for p, content in prepared:
        if content is None:
            p.unlink(missing_ok=True)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)

def _inject(project, cfg=None):
    p = project / "project.godot"
    text = p.read_text()
    text = re.sub(r"(?m)^PcReplay=.*\n?", "", text)
    entry = 'PcReplay="*res://_pc_bridge.gd"\n'
    if "[autoload]" in text:
        text = text.replace("[autoload]", "[autoload]\n" + entry, 1)
    else:
        text += "\n[autoload]\n" + entry
    p.write_text(text)
    native = (cfg or {}).get("_native_player")
    shutil.copy2(ROOT / ("harness/native_bridge.gd" if native else "harness/bridge.gd"), project / "_pc_bridge.gd")
    if native:
        from .native_player import validate_policy
        policy = validate_policy(native["policy"])
        shutil.copy2(ROOT / "harness/bridge.gd", project / "_pc_input.gd")
        (project / "_pc_policy.gd").write_text(policy.code)

def _sandbox_command(workspace, evidence, cfg):
    (Path(evidence) / "capture").mkdir(exist_ok=True)
    args = [str(ROOT / cfg["bwrap"]), "--die-with-parent", "--new-session", "--unshare-all",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
            "--ro-bind-try", "/lib64", "/lib64", "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--dir", "/run", "--clearenv",
            "--ro-bind", str(ROOT / "tools"), "/tools",
            "--ro-bind", str(ROOT / "harness"), "/runner",
            "--bind", str(workspace), "/workspace",
            "--bind", str(evidence), "/evidence",
            "--bind", str(evidence / "capture"), "/capture",
            "--ro-bind", str(ROOT / ("harness/native_bridge.gd" if cfg.get("_native_player") else "harness/bridge.gd")), "/workspace/_pc_bridge.gd",
            "--chdir", "/workspace"]
    args += ["--ro-bind", str(evidence / "trace.json"), "/evidence/trace.json"]
    if cfg.get("_native_player"):
        args += ["--ro-bind", str(ROOT / "harness/bridge.gd"), "/workspace/_pc_input.gd",
                 "--ro-bind", str(evidence / "policy.gd"), "/workspace/_pc_policy.gd",
                 "--ro-bind", str(evidence / "policy.gd"), "/evidence/policy.gd"]
    if Path("/etc/fonts").exists():
        args += ["--ro-bind", "/etc/fonts", "/etc/fonts"]
    return args + ["/usr/bin/python3", "/runner/worker.py"]

def _outcome(result, status, error=None):
    result["status"] = status
    result["evaluation_valid"] = status in GAME_OUTCOMES
    result["build_ok"] = status == "ok" if result["evaluation_valid"] else None
    if error:
        result["error"] = error

def _first_input_frame(probe):
    """Frame at which the probe delivers its first input (None for a probe that only waits)."""
    frame = 0
    for action in probe.actions:
        if action.key != "wait" or action.keys:
            return frame
        frame += action.frames
    return None

def _clean_exit_after_input(result, observations, probe, cfg):
    """Frames executed when the game closed itself (exit code 0, no bridge/script error) once the probe has delivered its first input"""
    worker = result.get("worker") or {}
    first = _first_input_frame(probe)
    executed = observations.get("total_frames")
    if (cfg.get("_native_player") or result["status"] != "observation_error" or worker.get("returncode") != 0
            or worker.get("error") != "No completed replay observation" or observations.get("completed")
            or observations.get("error") or first is None or not isinstance(executed, int) or executed < first
            or not any(f["nonblank"] for f in result["frames"])):
        return None
    return executed

def replay(project, probe, out, cfg):
    probe = validate_probes([probe], cfg)[0]
    godot = contained(ROOT, cfg["godot"]).relative_to(ROOT / "tools")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    result = {"protocol": PROTOCOL, "probe_id": probe.id, "purpose": probe.purpose, "frames": []}
    _outcome(result, "infrastructure_error")
    start = time.monotonic()
    try:
        workspace = out / "workspace"
        copy_project(project, workspace)
        if not (workspace / "project.godot").is_file():
            _outcome(result, "game_build_failed", "Game project is missing project.godot")
        else:
            _inject(workspace, cfg)
            trace = probe.model_dump()
            trace.update(protocol=PROTOCOL, total_frames=sum(a.frames for a in probe.actions),
                         fps=cfg["fps"], capture_every=cfg["capture_every"],
                         coordinate_space="logical viewport pixels", viewport={"width": WIDTH, "height": HEIGHT},
                         godot="/tools/" + godot.as_posix(),
                         bwrap="/tools/" + contained(ROOT, cfg["bwrap"]).relative_to(ROOT / "tools").as_posix())
            if cfg.get("_native_player"):
                suite = cfg["_native_player"]
                episode = next(e for e in suite["episodes"] if e["id"] == probe.id)
                trace["native_player"] = {"protocol":suite["protocol"], "suite_hash":suite["suite_hash"],
                    "profile":episode["profile"], "state_mode":suite["policy"]["state_mode"],
                    "bindings":suite["policy"]["bindings"], "max_action_frames":suite["max_action_frames"]}
                trace["actions"] = []  # No open-loop actions: the reserved budget belongs to act(state).
                (out / "policy.gd").write_text(suite["policy"]["code"])
            result["input_trace"] = trace
            write_json(out / "trace.json", {**trace, "stage_timeouts": stage_timeouts(cfg)})
            (out / "capture").mkdir()
            with (out / "sandbox.log").open("w") as log:
                proc = subprocess.Popen(_sandbox_command(workspace, out, cfg), stdout=log, stderr=subprocess.STDOUT,
                                        env={"PATH": "/usr/bin:/bin"}, start_new_session=True)
                try:
                    proc.wait(timeout=cfg["timeout_s"])
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    raise TimeoutError("Host replay timeout; game/environment cause is unverified")
            worker = read_json(out / "worker_result.json") if (out / "worker_result.json").exists() else {}
            result["worker"] = worker
            if proc.returncode or worker.get("status") not in GAME_OUTCOMES | EVALUATION_ERRORS:
                _outcome(result, "infrastructure_error", "Sandbox/worker failed to return a valid result")
            else:
                _outcome(result, worker["status"], worker.get("error"))
    except TimeoutError as exc:
        _outcome(result, "timeout", str(exc))
    except (OSError, ValueError, KeyError) as exc:
        _outcome(result, "infrastructure_error", f"{type(exc).__name__}: {exc}")
    result["seconds"] = round(time.monotonic() - start, 3)
    try:
        result["capture"] = import_capture(out)
    except OSError as exc:
        result["capture"] = {"protocol": CAPTURE_PROTOCOL, "error": f"{type(exc).__name__}: {exc}"}
        if result["status"] in GAME_OUTCOMES:
            _outcome(result, "infrastructure_error", "Capture import failed")
    if result["capture"].get("anomalies") and result["status"] in GAME_OUTCOMES:
        names = ", ".join(a["name"] for a in result["capture"]["anomalies"][:5])
        _outcome(result, "game_runtime_failed", "capture_channel_violation: game wrote unexpected files into the evidence staging area: " + names)
    # The bridge writes atomic progress snapshots, so timeouts retain diagnostic frames.
    try:
        observations = read_json(out / "observations.json") if (out / "observations.json").exists() else {}
        result["observation_completed"] = bool(observations.get("completed"))
        for raw in observations.get("frames", []):
            frame = dict(raw)
            if frame.get("image_error", 0):
                raise ValueError("Screenshot write failed")
            image = contained(out, frame["image"])
            with Image.open(image) as im:
                stat = ImageStat.Stat(im.convert("RGB"))
                frame["nonblank"] = max(stat.stddev) > 1.0
                frame["size"] = list(im.size)
            if frame["size"] != [WIDTH, HEIGHT]:
                raise ValueError("Screenshot dimensions violate 640x360 input contract")
            frame["image"] = str(image)
            frame["id"] = f"{probe.id}:f{frame['frame']:05d}"
            result["frames"].append(frame)
        exited = _clean_exit_after_input(result, observations, probe, cfg)
        if exited is not None:
            _outcome(result, "ok")
            result.pop("error", None)
            result["input_trace"].update(game_exited=True, executed_frames=exited)
        if result["status"] == "ok" and (not (observations.get("completed") or exited is not None) or not result["frames"]
                                              or not any(f["nonblank"] for f in result["frames"])):
            raise ValueError("Replay did not establish completed nonblank visual evidence")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["observation_error"] = f"{type(exc).__name__}: {exc}"
        if result["status"] == "ok":
            _outcome(result, "observation_error", result["observation_error"])
    if cfg.get("_native_player"):
        try:
            player = read_json(out / "player.json")
            suite = cfg["_native_player"]
            if player.get("suite_hash") != suite["suite_hash"] or player.get("seed") != probe.seed:
                raise ValueError("Native trajectory identity mismatch")
            if result["status"] == "ok" and player.get("termination") not in {"policy_done", "frame_budget"}:
                raise ValueError("Native episode did not reach a bounded termination")
            result["player"] = player  # Sealed raw trajectory, excluded from real-model verdict packets.
            result["input_trace"]["actions"] = [d["action"] for d in player.get("decisions",[]) if "action" in d]
            result["input_trace"]["termination"] = player["termination"]
            result["input_trace"]["executed_frames"] = player["total_frames"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if result["status"] == "ok":
                _outcome(result, "player_error", str(exc))
    if result["status"] == "ok":
        try:
            result["events"] = extract_events(result, cfg["fps"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # Event windows guide selection only; their failure never changes the game outcome.
            result["events"], result["event_error"] = [], f"{type(exc).__name__}: {exc}"
    result["logs"] = {}
    for name in ("import", "runtime", "sandbox", "xvfb"):
        p = out / f"{name}.log"
        if p.exists():
            result["logs"][name] = p.read_text(errors="replace")[-10000:]
    write_json(out / "evidence.json", result)
    return result

BUILD_ERROR_MARKERS = ("SCRIPT ERROR", "Parse Error", "ERROR:", "Failed to load", "Failed loading")

def build_errors(text, limit=40):
    """Godot error lines with their following location line, de-duplicated, sandbox paths kept as res://."""
    lines, out = text.splitlines(), []
    for i, line in enumerate(lines):
        if any(m in line for m in BUILD_ERROR_MARKERS):
            item = line.strip()
            if i + 1 < len(lines) and lines[i + 1].strip().startswith("at:"):
                item += " " + lines[i + 1].strip()
            if item not in out:
                out.append(item[:400])
    return out[:limit]

def check_build(project, out, cfg):
    """Fast compile/startup check in the game sandbox (import + headless --quit-after 5, no rendering).
    Used for the compile-repair loop before full evaluation; never a quality judgment."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    result = {"protocol": PROTOCOL, "ok": False, "status": "infrastructure_error", "errors": []}
    workspace = out / "workspace"
    copy_project(project, workspace)
    if not (workspace / "project.godot").is_file():
        result.update(status="game_build_failed", errors=["Game project is missing project.godot"])
        write_json(out / "build_check.json", result)
        return result
    local = {k: v for k, v in cfg.items() if k != "_native_player"}
    godot = contained(ROOT, local["godot"]).relative_to(ROOT / "tools")
    write_json(out / "trace.json", {"protocol": PROTOCOL, "build_only": True, "fps": local["fps"],
        "stage_timeouts": stage_timeouts(local),
        "godot": "/tools/" + godot.as_posix(),
        "bwrap": "/tools/" + contained(ROOT, local["bwrap"]).relative_to(ROOT / "tools").as_posix()})
    shutil.copy2(ROOT / "harness/bridge.gd", workspace / "_pc_bridge.gd")
    try:
        with (out / "sandbox.log").open("w") as log:
            proc = subprocess.Popen(_sandbox_command(workspace, out, local), stdout=log, stderr=subprocess.STDOUT,
                                    env={"PATH": "/usr/bin:/bin"}, start_new_session=True)
            try:
                proc.wait(timeout=local["timeout_s"])
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                result.update(status="timeout", errors=["Build check timed out"])
        worker = read_json(out / "worker_result.json") if (out / "worker_result.json").exists() else {}
        text = "\n".join((out / name).read_text(errors="replace") for name in ("import.log", "build.log") if (out / name).exists())
        if result["status"] != "timeout":
            result["status"] = worker.get("status", "infrastructure_error")
        result.update(ok=result["status"] == "ok", errors=build_errors(text) if result["status"] != "ok" else [],
                      stage=worker.get("stage"))
    except OSError as exc:
        result.update(status="infrastructure_error", errors=[f"{type(exc).__name__}: {exc}"])
    shutil.rmtree(workspace, ignore_errors=True)
    write_json(out / "build_check.json", result)
    return result

def evaluate_project(project, probes, out, cfg):
    probes = validate_probes(probes, cfg)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    evidence = {"protocol": PROTOCOL, "project_hash": project_hash(project), "probes": [],
                "input_contract": input_contract(cfg),
                "state_trust": "self-reported telemetry; never authoritative in live judging",
                "trust_boundary": TRUST_BOUNDARY, "event_protocol": EVENT_PROTOCOL}
    for probe in probes:
        evidence["probes"].append(replay(project, probe, out / probe.id, cfg))
    invalid = next((p for p in evidence["probes"] if not p["evaluation_valid"]), None)
    failed = next((p for p in evidence["probes"] if p["status"] != "ok"), None)
    decisive = invalid or failed
    _outcome(evidence, decisive["status"] if decisive else "ok", decisive.get("error") if decisive else None)
    if decisive:
        evidence["failed_probe"] = decisive["probe_id"]
    evidence["frames"] = [f for p in evidence["probes"] for f in p["frames"]]
    evidence["runtime_identity"] = {
        "protocol": PROTOCOL,
        "godot": next((p.get("worker", {}).get("godot_version") for p in evidence["probes"]
                       if p.get("worker", {}).get("godot_version")), None),
        "bridge_sha256": file_hash(ROOT/("harness/native_bridge.gd" if cfg.get("_native_player") else "harness/bridge.gd")),
        "input_bridge_sha256": file_hash(ROOT/"harness/bridge.gd"),
        "worker_sha256": file_hash(ROOT/"harness/worker.py"), "config": cfg}
    seal(evidence, out / "evidence.json")
    try:
        media(evidence, out)
    except (OSError, ValueError, RuntimeError) as exc:
        # Presentation encoding failure does not invalidate intact raw screenshot evidence.
        write_json(out / "media_error.json", {"error": f"{type(exc).__name__}: {exc}"})
    return evidence

def media(evidence, out):
    frames = evidence["frames"]
    if not frames:
        return
    count = min(12, len(frames))
    chosen = [frames[round(i * (len(frames) - 1) / (count - 1))] for i in range(count)] if count > 1 else frames
    canvas = Image.new("RGB", (960, 204 * ((len(chosen) + 2) // 3)), "#111827")
    draw = ImageDraw.Draw(canvas)
    for i, frame in enumerate(chosen):
        with Image.open(frame["image"]) as im:
            im = im.convert("RGB")
            im.thumbnail((320, 180))
            x, y = i % 3 * 320, i // 3 * 204
            canvas.paste(im, (x, y))
            draw.text((x + 5, y + 182), frame["id"], fill="white")
    canvas.save(out / "contact_sheet.jpg", quality=90)
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(str(out / "replay.mp4"), (640, 360), fps=2, codec="libx264", macro_block_size=2,
                                         output_params=["-threads", "2"], ffmpeg_log_level="error")
    writer.send(None)
    try:
        for frame in frames:
            with Image.open(frame["image"]) as im:
                writer.send(im.convert("RGB").resize((640, 360)).tobytes())
    finally:
        writer.close()
