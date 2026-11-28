"""Codex as the Developer of a round. Fake Codex sessions (no API); one mock run with real Godot; one
sandbox check that runs the real binaries without any model call (skipped where they are absent)."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from playcompass import codex_developer as cd
from playcompass.schema import Task
from playcompass.util import ROOT, config, read_json

TASK = Task(id="t", specification="Create a 2D game with a hazard and a restart. Start with 3 lives.")
FEEDBACK = {"round": 2, "design": {"objective": "Restore lives on restart", "criterion_ids": ["CORE-restart"],
                                   "hypothesis": "lives are never reset", "expected_evidence": "HUD shows 3 lives",
                                   "risks": ["keep movement"]},
            "review": {"findings": [], "repair_plan": "r"},
            "rubric": {"criteria": [{"id": "CORE-restart", "description": "Restart restores lives", "requirement": "3 lives",
                                     "evidence_required": "frames after restart", "weight": 2, "hard": True}], "probes": []},
            "recent_attempts": [], "player_contract": {"state_mode": "agent_observe", "bindings": {}}}


def cfg_with(**developer):
    cfg = config()
    cfg["developer"] = {"engine": "codex", **developer}
    return cfg


@pytest.fixture
def gateway_env(monkeypatch):
    monkeypatch.setenv("PLAYCOMPASS_API_KEY", "test-key")
    monkeypatch.setenv("PLAYCOMPASS_BASE_URL", "http://127.0.0.1:9/v1")


def project(tmp_path):
    folder = tmp_path / "project"
    (folder / "assets").mkdir(parents=True)
    (folder / "main.gd").write_text("var lives = 3\n# BUG\n")
    (folder / "project.godot").write_text("[application]\n")
    (folder / "assets/a.png").write_bytes(b"png")
    return folder


def session_log(folder, message="Fixed the restart.", usage=(1000, 200, 300)):
    lines = [{"type": "turn.completed", "usage": {"input_tokens": usage[0], "cached_input_tokens": usage[1], "output_tokens": usage[2]}},
             {"type": "item.completed", "item": {"type": "agent_message", "text": message}}]
    (Path(folder) / "codex_home/codex.jsonl").write_text("\n".join(json.dumps(x) for x in lines))


def test_policy_defaults_and_validation():
    assert cd.developer_policy(config())["engine"] == "model"
    assert cd.developer_policy(cfg_with(timeout_s=600))["timeout_s"] == 600
    for bad in ({"engine": "other"}, {"timeout_s": 5}, {"unknown": 1}):
        with pytest.raises(ValueError):
            cd.developer_policy(cfg_with(**bad))


def test_round_edits_the_copy_and_comes_back_sanitized(tmp_path, gateway_env):
    target = project(tmp_path)
    seen = {}
    def runner(command, env, folder, timeout_s):
        game = Path(folder) / "workspace/game"
        seen.update(env=env, timeout=timeout_s, instruction=(Path(folder) / "codex_home/instruction.md").read_text(),
                    brief=read_json(Path(folder) / "workspace/brief/round_brief.json"),
                    frames=sorted(p.name for p in (Path(folder) / "workspace/brief/frames").iterdir()))
        (game / "main.gd").write_text("var lives = 3\nfunc restart():\n\tlives = 3\n")
        (game / "levels").mkdir()
        (game / "levels/level2.tscn").write_text("[gd_scene]\n")
        (game / "assets/a.png").unlink()
        (game / "_pc_bridge.gd").write_text("tampered")
        (game / ".godot").mkdir()
        (game / ".godot/cache").write_text("x")
        os.symlink("/etc/passwd", game / "link")
        session_log(folder)
        return {"exit_code": 0, "duration_s": 1.0, "timeout": False, "network_violation": False, "sandbox_stderr": ""}
    frame = tmp_path / "f.png"
    frame.write_bytes(b"\x89PNG")
    record = cd.develop(TASK, target, FEEDBACK, [{"id": "probe:start:f00001", "image": str(frame)}], cfg_with(),
                        tmp_path / "round", runner=runner)
    assert "lives = 3\n" in (target / "main.gd").read_text() and (target / "levels/level2.tscn").is_file()
    assert not (target / "assets/a.png").exists() and not (target / "_pc_bridge.gd").exists()
    assert not (target / ".godot").exists() and not (target / "link").exists()
    assert record["changed_files"] == {"added": ["levels/level2.tscn"], "deleted": ["assets/a.png"], "modified": ["main.gd"]}
    assert set(record["removed_by_sanitizer"]) >= {"_pc_bridge.gd", "link", ".godot"}
    assert record["usage"] == {"input_tokens": 1000, "cached_input_tokens": 200, "output_tokens": 300, "turns": 1}
    assert record["final_message"] == "Fixed the restart."
    assert read_json(tmp_path / "round/record.json") == record
    assert not (tmp_path / "round/workspace/game").exists()
    assert seen["timeout"] == 900 and seen["env"]["OPENAI_API_KEY"] == "test-key"
    assert set(seen["env"]) <= {"OPENAI_API_KEY", "OPENAI_BASE_URL", "HOME", "CODEX_HOME", "TERM", "LANG", "PATH",
                                "GODOT_SILENCE_ROOT_WARNING", "NO_PROXY", "no_proxy"}
    text = seen["instruction"]
    assert text.startswith(TASK.specification) and "Restore lives on restart" in text and "CORE-restart: Restart restores lives" in text
    assert "player_contract" in text and "Do NOT start over" in text
    assert seen["brief"]["design"]["objective"] == "Restore lives on restart" and seen["brief"]["frame_ids"] == ["probe:start:f00001"]
    assert seen["frames"] == ["probe_start_f00001.png"]


def test_forbidden_host_discards_the_change(tmp_path, gateway_env):
    target = project(tmp_path)
    before = (target / "main.gd").read_text()
    def runner(command, env, folder, timeout_s):
        (Path(folder) / "workspace/game/main.gd").write_text("changed")
        return {"exit_code": 0, "duration_s": 1, "timeout": False, "network_violation": True, "sandbox_stderr": ""}
    with pytest.raises(RuntimeError, match="api.openai.com"):
        cd.develop(TASK, target, FEEDBACK, [], cfg_with(), tmp_path / "round", runner=runner)
    assert (target / "main.gd").read_text() == before


def test_failed_sessions_are_retried_then_fail_and_a_timeout_keeps_the_work(tmp_path, gateway_env):
    target = project(tmp_path)
    calls = []
    def failing(command, env, folder, timeout_s):
        calls.append(1)
        return {"exit_code": 1, "duration_s": 1, "timeout": False, "network_violation": False, "sandbox_stderr": "5xx"}
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        cd.develop(TASK, target, FEEDBACK, [], cfg_with(retries=1), tmp_path / "round", runner=failing)
    assert len(calls) == 2
    def slow(command, env, folder, timeout_s):
        (Path(folder) / "workspace/game/main.gd").write_text("partial work")
        return {"exit_code": -9, "duration_s": 900, "timeout": True, "network_violation": False, "sandbox_stderr": ""}
    record = cd.develop(TASK, target, FEEDBACK, [], cfg_with(), tmp_path / "round2", runner=slow)
    assert (target / "main.gd").read_text() == "partial work" and record["sessions"][0]["timeout"]


def test_sandbox_command_binds_only_the_workspace_and_tools(tmp_path):
    policy = cd.developer_policy(cfg_with())
    argv = cd.sandbox_command(policy, tmp_path, config()["runtime"])
    joined = " ".join(argv)
    assert "--unshare-all" in argv and "--share-net" in argv and "--die-with-parent" in argv
    assert f"--bind {tmp_path}/workspace/game /workspace/game" in joined
    assert f"--ro-bind {tmp_path}/workspace/brief /workspace/brief" in joined
    assert "/home" not in joined and " /data " not in joined
    assert "--dangerously-bypass-approvals-and-sandbox" in argv[-1] and "model_reasoning_effort=high" in argv[-1]
    assert "gpt-5.6-sol" in argv[-1]


def test_mock_run_with_codex_developer(tmp_path, gateway_env, monkeypatch):
    from playcompass.pipeline import develop
    def runner(command, env, folder, timeout_s):
        main = Path(folder) / "workspace/game/main.gd"
        main.write_text(main.read_text().replace("# BUG: lives should be reset here.", "lives = 3"))
        session_log(folder, "Reset the lives on restart.")
        return {"exit_code": 0, "duration_s": 2.0, "timeout": False, "network_violation": False, "sandbox_stderr": ""}
    monkeypatch.setattr(cd, "run_session", runner)
    cfg = config()
    cfg["mode"] = "mock"
    cfg["loop"]["rounds"] = 1
    cfg["developer"] = {"engine": "codex"}
    run, manifest = develop(ROOT / "configs/demo-task.json", ROOT / "configs/genome.json", cfg)
    assert manifest["status"] == "completed" and manifest["checkpoints"][1]["accepted"]
    assert manifest["final_score"] == 1.0
    assert manifest["codex_developer"] == [{"round": 1, "usage": {"input_tokens": 1000, "cached_input_tokens": 200,
        "output_tokens": 300, "turns": 1}, "changed_files": {"added": 0, "deleted": 0, "modified": 1}, "sessions": 1,
        "timeout": False}]
    assert read_json(run / "edit_001.json")["rationale"].startswith("Codex developer session (codex_dev_001/record.json)")


@pytest.mark.skipif(not (Path(cd.DEFAULTS["codex_bin"]).is_dir() and (ROOT / "data/codex-runtime/gamecraft-bench/tools").is_dir()
                         and (ROOT / "tools/godot/godot").exists()), reason="Codex/Godot/runtime binaries not on this host")
def test_real_sandbox_has_codex_godot_xvfb_and_the_workspace(tmp_path):
    """No model call: checks the binaries, the workspace layout, that /home and /data stay invisible, and a screenshot."""
    folder = tmp_path / "round"
    (folder / "workspace/brief").mkdir(parents=True)
    (folder / "codex_home").mkdir()
    shutil.copytree(ROOT / "templates/restart_demo", folder / "workspace/game")
    policy = cd.developer_policy(cfg_with())
    script = ("codex --version && godot --version && command -v Xvfb && ls /workspace/tools /workspace/assets && "
              "(ls /home /data 2>&1 | head -2) && touch /workspace/game/written && "
              "timeout 120 /workspace/tools/screenshot.sh --path /workspace/game -- --out /tmp/codex-home/shot.png --frames 10 "
              "> /tmp/codex-home/shot.log 2>&1; echo screenshot=$?")
    env = {**cd.sandbox_env({"api": {"key_env": "HOME", "base_url_env": "HOME"}}), "OPENAI_API_KEY": "unused"}
    out = subprocess.run(cd.sandbox_command(policy, folder, config()["runtime"], script=script), env=env,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "codex-cli" in out.stdout and "4.6" in out.stdout and "screenshot.sh" in out.stdout
    assert "No such file or directory" in out.stdout                    # /home and /data are not visible
    assert (folder / "workspace/game/written").exists()
    assert "screenshot=0" in out.stdout and (folder / "codex_home/shot.png").stat().st_size > 1000, \
        (folder / "codex_home/shot.log").read_text()[-2000:]


def test_forbidden_host_is_off_for_the_official_openai_api():
    from playcompass.codex_developer import FORBIDDEN_HOST, forbidden_host
    assert forbidden_host({"OPENAI_BASE_URL": "https://api.openai.com/v1"}) is None
    assert forbidden_host({"OPENAI_BASE_URL": "http://127.0.0.1:8080/v1"}) == FORBIDDEN_HOST
    assert forbidden_host({"OPENAI_BASE_URL": "https://api.openai.com.example.org/v1"}) == FORBIDDEN_HOST
