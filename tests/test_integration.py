import os
import subprocess
from pathlib import Path
from playcompass.pipeline import develop
from playcompass.runtime import _sandbox_command, evaluate_project, copy_project
from playcompass.schema import Task
from playcompass.util import ROOT, config, read_json, new_run

def test_real_godot_repair_and_rollback():
    cfg=config();cfg["mode"]="mock"
    run,manifest=develop(ROOT/"configs/demo-task.json",ROOT/"configs/genome.json",cfg)
    assert manifest["status"]=="completed"
    assert manifest["initial_score"]==0.5 and manifest["final_score"]==1.0
    assert manifest["checkpoints"][1]["accepted"]
    assert manifest["checkpoints"][2]["reason"]=="previously_passing_criterion_regressed"
    assert manifest["checkpoints"][3]["reason"]=="no_verified_gain"
    assert manifest["champion"].endswith("round_001")
    assert (run/"evidence_001/replay.mp4").stat().st_size>1000
    import imageio_ffmpeg
    video=imageio_ffmpeg.read_frames(str(run/"evidence_001/replay.mp4"))
    try:
        assert next(video)["size"]==(640,360)
    finally:
        video.close()
    evidence=read_json(run/"evidence_001/evidence.json")
    assert len(evidence["frames"])>=10 and all(f["nonblank"] for f in evidence["frames"])
    assert all(p["input_trace"]["actions"] and p["input_trace"]["fps"]==30 for p in evidence["probes"])
    assert manifest["api_calls"] == 0
    # A resumed run replays existing proposals against the same frozen contract.
    from copy import deepcopy
    resumed_cfg=deepcopy(cfg);resumed_cfg["loop"]["rounds"]=1
    resumed,resumed_manifest=develop(ROOT/"configs/demo-task.json",ROOT/"configs/genome.json",resumed_cfg,resume_from=run)
    assert resumed_manifest["resumed_from"]==str(run)
    assert resumed_manifest["final_score"]==1.0 and resumed_manifest["api_calls"]==0
    assert read_json(resumed/"frozen_probes.json")==read_json(run/"frozen_probes.json")
    assert read_json(resumed/"rubric.json")==read_json(run/"rubric.json")

def test_sandbox_cannot_read_host_home_or_inherited_api_key(tmp_path,monkeypatch):
    cfg=config()
    workspace=tmp_path/"workspace";workspace.mkdir()
    (workspace/"_pc_bridge.gd").touch()
    evidence=tmp_path/"evidence";evidence.mkdir()
    (evidence/"trace.json").write_text("{}")
    cmd=_sandbox_command(workspace,evidence,cfg["runtime"])[:-2]
    code="import os; assert not os.path.exists('/home'); assert 'PLAYCOMPASS_API_KEY' not in os.environ; print('isolated')"
    monkeypatch.setenv("PLAYCOMPASS_API_KEY","TEST_SECRET")
    p=subprocess.run(cmd+["/usr/bin/python3","-c",code],capture_output=True,text=True,timeout=10)
    assert p.returncode==0,p.stderr
    assert "isolated" in p.stdout

def test_script_parse_error_is_a_failed_build():
    cfg=config();task=Task.model_validate(read_json(ROOT/"configs/demo-task.json"))
    run=new_run("test","invalid-script")
    project=run/"project";copy_project(ROOT/task.initial_project,project)
    (project/"main.gd").write_text("extends Node2D\nthis is not valid GDScript !!!\n")
    evidence=evaluate_project(project,task.probes,run/"evidence",cfg["runtime"])
    assert not evidence["build_ok"]
    assert not evidence["frames"]

def test_real_simultaneous_controls_are_injected():
    from playcompass.schema import Probe
    cfg=config();run=new_run("test","simultaneous-input")
    project=run/"project";copy_project(ROOT/"templates/restart_demo",project)
    (project/"main.gd").write_text("extends Node2D\nfunc _draw():\n    draw_rect(Rect2(40,40,100,100),Color.RED)\nfunc playcompass_observe():\n    return {\"both\": Input.is_key_pressed(KEY_W) and Input.is_key_pressed(KEY_SHIFT)}\n")
    probe=Probe(id="chord",purpose="Simultaneous movement and jump",actions=[{"key":"wait","keys":["w","shift"],"frames":30}])
    evidence=evaluate_project(project,[probe],run/"evidence",cfg["runtime"])
    assert evidence["build_ok"]
    assert any(frame["self_reported_state"].get("both") for frame in evidence["frames"])

def test_targeted_exploration_replays_both_versions(monkeypatch):
    from playcompass.agents import Agents
    from playcompass.schema import PlayPlan
    cfg=config();cfg["mode"]="mock";cfg["loop"]["rounds"]=1;cfg["selection"]["exploration"]=True
    original=Agents.plan
    def plan(self,task,rubric,evidence=None,context=None):
        if context is None:return original(self,task,rubric,evidence,context)
        return PlayPlan(probes=[{"id":"discovery","purpose":"Check a new startup window","actions":[{"key":"wait","frames":30}]}])
    monkeypatch.setattr(Agents,"plan",plan)
    run,manifest=develop(ROOT/"configs/demo-task.json",ROOT/"configs/genome.json",cfg)
    assert manifest["checkpoints"][1]["accepted"]
    old=read_json(run/"explore_001/incumbent/evidence.json")
    new=read_json(run/"explore_001/candidate/evidence.json")
    assert old["probes"][0]["input_trace"]==new["probes"][0]["input_trace"]
    assert (run/"comparison_001/order_0.json").is_file() and (run/"comparison_001/order_1.json").is_file()
    assert len(read_json(run/"frozen_probes.json"))==1  # Discovery does not redefine the anchor suite.
