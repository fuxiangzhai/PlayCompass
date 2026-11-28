import argparse
import json
import subprocess
from copy import deepcopy
from pathlib import Path

from .provider import Gateway
from .util import ROOT, config


def merge_settings(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_settings(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path):
    """Load a standalone configuration or a batch method configuration (its launch block is ignored)."""
    settings = config(path)
    base = settings.pop("base", None)
    settings.pop("launch", None)
    if base:
        return merge_settings(config(ROOT / base), settings)
    return settings


def doctor(settings, require_api):
    runtime = settings["runtime"]
    tools = {
        "godot": ROOT / runtime["godot"],
        "bubblewrap": ROOT / runtime["bwrap"],
        "xvfb": ROOT / "tools/sysroot/usr/bin/Xvfb",
    }
    installed = {name: path.is_file() for name, path in tools.items()}
    checks = {
        "tools": installed,
        "sandbox_ok": False,
    }
    if installed["bubblewrap"]:
        command = [
            str(tools["bubblewrap"]), "--unshare-all", "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
            "--proc", "/proc", "--dev", "/dev", "/usr/bin/true",
        ]
        outcome = subprocess.run(command, capture_output=True, text=True)
        checks["sandbox_ok"] = outcome.returncode == 0
        if outcome.returncode:
            checks["sandbox_error"] = outcome.stderr.strip()
    if installed["godot"]:
        checks["godot_version"] = subprocess.check_output(
            [str(tools["godot"]), "--version"], text=True
        ).strip()
    if require_api:
        checks["api_missing"] = Gateway(settings, ROOT / "tmp").missing()
    checks["ready"] = all(installed.values()) and checks["sandbox_ok"] and not checks.get("api_missing")
    return checks


def main():
    parser = argparse.ArgumentParser(description="PlayCompass game refinement")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--mode", choices=("mock", "live"))
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("doctor", help="Check the Linux runtime")
    check.add_argument("--require-api", action="store_true")
    develop = commands.add_parser("develop", help="Refine a starting Godot project")
    develop.add_argument("--task", type=Path, default=ROOT / "configs/demo-task.json")
    develop.add_argument("--genome", type=Path, default=ROOT / "configs/genome.json")
    develop.add_argument("--rounds", type=int)
    develop.add_argument("--resume-run", type=Path)
    importer = commands.add_parser("benchmark-import", help="Import a task from a local GameCraft-Bench checkout")
    importer.add_argument("--task", required=True)
    args = parser.parse_args()
    settings = load_config(args.config)
    if args.mode:
        settings["mode"] = args.mode

    if args.command == "doctor":
        result = doctor(settings, args.require_api)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["ready"] else 2)
    if args.command == "benchmark-import":
        from .pipeline import import_benchmark

        print(import_benchmark(args.task))
        return
    if args.rounds is not None:
        if args.rounds < 0:
            parser.error("--rounds must be nonnegative")
        settings["loop"]["rounds"] = args.rounds
    from .pipeline import develop as run_development

    run, result = run_development(args.task, args.genome, settings, resume_from=args.resume_run)
    print(json.dumps({"run": str(run), "result": result}, indent=2))


if __name__ == "__main__":
    main()
