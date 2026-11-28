"""Runs inside bubblewrap; all failures produce a typed worker result."""
import json
import os
import resource
import select
import subprocess
from pathlib import Path

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
resource.setrlimit(resource.RLIMIT_FSIZE, (128 * 1024**2, 128 * 1024**2))
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
resource.setrlimit(resource.RLIMIT_AS, (24 * 1024**3, 24 * 1024**3))
env = {
    "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
    "LD_LIBRARY_PATH": "/tools/sysroot/usr/lib/x86_64-linux-gnu",
    "XDG_CACHE_HOME": "/tmp/cache", "XDG_DATA_HOME": "/tmp/data", "XDG_CONFIG_HOME": "/tmp/config",
    "TMPDIR": "/tmp", "LIBGL_ALWAYS_SOFTWARE": "1", "GALLIUM_DRIVER": "llvmpipe",
    "LP_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "GODOT_SILENCE_ROOT_WARNING": "1",
}
result = {"import_ok": False, "render_ok": False, "status": "infrastructure_error", "stage": "setup"}

def game_sandbox(config):
    """Nested sandbox for every Godot process that loads game code (import may run @tool scripts).
    The game sees a writable workspace and capture staging area, a read-only trace, and no /evidence,
    so it cannot write worker results, engine logs or sealed evidence."""
    args = [config["bwrap"], "--die-with-parent", "--new-session", "--unshare-all", "--share-net",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--dir", "/tmp/cache", "--dir", "/tmp/data", "--dir", "/tmp/config",
            "--bind", "/tmp/.X11-unix", "/tmp/.X11-unix",
            "--ro-bind", "/tools", "/tools",
            "--bind", "/workspace", "/workspace",
            "--bind", "/capture", "/capture",
            "--ro-bind", "/evidence/trace.json", "/input/trace.json"]
    # Re-assert read-only harness files explicitly instead of relying on submount propagation.
    for name in ("_pc_bridge.gd", "_pc_input.gd", "_pc_policy.gd"):
        if Path("/workspace", name).exists():
            args += ["--ro-bind", "/workspace/" + name, "/workspace/" + name]
    if Path("/etc/fonts").exists():
        args += ["--ro-bind", "/etc/fonts", "/etc/fonts"]
    return args + ["--chdir", "/workspace", "--"]

def save():
    target = Path("/evidence/worker_result.json")
    tmp = target.with_suffix(".partial")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(target)

def run():
    config = json.loads(Path("/evidence/trace.json").read_text())
    Path("/tmp/.X11-unix").mkdir(mode=0o1777, exist_ok=True)
    for name in ("cache", "data", "config"):
        Path("/tmp", name).mkdir(exist_ok=True)
    godot = config["godot"]
    # Per-stage limits from the host (runtime.stage_timeouts); defaults are the previous fixed values.
    limits = {"import": 35, "build": 30, "runtime": 45, **config.get("stage_timeouts", {})}
    result["godot_version"] = subprocess.check_output([godot, "--version"], env=env, text=True, timeout=5).strip()
    result["stage"] = "import"; save()
    sandbox = game_sandbox(config)
    with Path("/evidence/import.log").open("w") as log:
        p = subprocess.run(sandbox + [godot, "--headless", "--path", "/workspace", "--editor", "--import", "--quit"],
                           env=env, stdout=log, stderr=subprocess.STDOUT, timeout=limits["import"])
    text = Path("/evidence/import.log").read_text(errors="replace")
    errors = any(s in text for s in ("SCRIPT ERROR", "Parse Error", "Failed to load script",
                                      "Failed loading resource: res://", "Failed loading scene: res://"))
    result["import_ok"] = p.returncode == 0 and not errors
    if not result["import_ok"]:
        result.update(status="player_error" if "_pc_policy.gd" in text else "game_build_failed" if errors and p.returncode >= 0 and "_pc_bridge.gd" not in text else "execution_error",
                      error="Godot import failed; see import.log", returncode=p.returncode)
        return
    if config.get("build_only"):
        # Same gate as GameCraft's BUILD check: headless launch of the main scene for 5 frames.
        result["stage"] = "build"; save()
        with Path("/evidence/build.log").open("w") as log:
            p = subprocess.run(sandbox + [godot, "--headless", "--path", "/workspace", "--quit-after", "5"],
                               env=env, stdout=log, stderr=subprocess.STDOUT, timeout=limits["build"])
        text = Path("/evidence/build.log").read_text(errors="replace")
        failed = p.returncode != 0 or any(s in text for s in ("SCRIPT ERROR", "Parse Error", "Failed to load script",
                                                              "Failed loading resource: res://", "Failed loading scene: res://"))
        result.update(returncode=p.returncode, build_only=True)
        if failed:
            result.update(status="game_build_failed" if p.returncode >= 0 else "execution_error",
                          error="Headless startup failed; see build.log")
        else:
            result.update(status="ok", import_ok=True)
        return
    result["stage"] = "display"; save()
    read_fd, write_fd = os.pipe()
    xvfb = None
    try:
        with Path("/evidence/xvfb.log").open("w") as log:
            xvfb = subprocess.Popen(["/tools/sysroot/usr/bin/Xvfb", "-displayfd", str(write_fd),
                "-screen", "0", "1280x720x24", "-nolisten", "tcp", "-ac"],
                env=env, pass_fds=(write_fd,), stdout=log, stderr=subprocess.STDOUT)
        os.close(write_fd); write_fd = None
        if not select.select([read_fd], [], [], 8)[0]:
            raise RuntimeError("Xvfb did not become ready")
        display = os.read(read_fd, 128).decode().strip()
        if not display.isdigit():
            raise RuntimeError("Invalid X display")
        env["DISPLAY"] = ":" + display
        result["stage"] = "runtime"; save()
        scenario = config.get("scenario")
        if scenario is not None and not (isinstance(scenario, str) and 1 <= len(scenario) <= 40
                                         and all(c in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in scenario)):
            raise ValueError("Invalid scenario id")
        # Same user-argument form as GameCraft: engine flags first, then -- --scenario <id>.
        user_args = ["--", "--scenario", scenario] if scenario else []
        with Path("/evidence/runtime.log").open("w") as log:
            p = subprocess.run(sandbox + [godot, "--path", "/workspace", "--rendering-method", "gl_compatibility",
                "--audio-driver", "Dummy", "--fixed-fps", str(config["fps"]),
                "--resolution", "640x360", "--disable-vsync"] + user_args,
                env=env, stdout=log, stderr=subprocess.STDOUT, timeout=limits["runtime"])
        runtime = Path("/evidence/runtime.log").read_text(errors="replace")
        result["returncode"] = p.returncode
        obs_path = Path("/capture/observations.json")
        obs = json.loads(obs_path.read_text()) if obs_path.exists() else {}
        if obs.get("error"):
            result.update(status="player_error" if obs["error"].startswith("player_error:") else "input_contract_error" if obs["error"].startswith("input_contract_error:") else "observation_error",
                          error=obs["error"])
        elif "SCRIPT ERROR" in runtime and "_pc_policy.gd" in runtime:
            result.update(status="player_error", error="Native policy raised a runtime error; see runtime.log")
        elif "PLAYCOMPASS_OBSERVATION_WRITE_FAILED" in runtime or ("SCRIPT ERROR" in runtime and "_pc_bridge.gd" in runtime):
            result.update(status="observation_error", error="Replay bridge failed; see runtime.log")
        elif "SCRIPT ERROR" in runtime:
            result.update(status="game_runtime_failed", error="Game script raised a runtime error; see runtime.log")
        elif p.returncode < 0:
            result.update(status="execution_error", error="Engine terminated by signal; cause unverified")
        elif any(marker in runtime for marker in ("Failed loading resource: res://", "Failed loading scene: res://")):
            result.update(status="game_build_failed", error="Game resource/scene could not be loaded; see runtime.log")
        elif p.returncode:
            result.update(status="execution_error", error="Engine exited nonzero without a confirmed game error; cause unverified")
        elif not obs.get("completed"):
            result.update(status="observation_error", error="No completed replay observation")
        else:
            result.update(status="ok", render_ok=True)
    finally:
        os.close(read_fd)
        if write_fd is not None: os.close(write_fd)
        if xvfb is not None:
            xvfb.terminate()
            try: xvfb.wait(timeout=3)
            except subprocess.TimeoutExpired:
                xvfb.kill(); xvfb.wait()

try:
    run()
except subprocess.TimeoutExpired:
    result.update(status="timeout", error=f"Worker timeout during {result['stage']}; cause unverified")
except (OSError, ValueError, KeyError, RuntimeError) as exc:
    result.update(status="infrastructure_error", error=f"{type(exc).__name__}: {exc}")
finally:
    save()
