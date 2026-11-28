"""Evidence contracts: event windows, atomic event-frame selection, game/evidence write isolation and native
episodes. All games are diagnostic fixtures."""
import json
from copy import deepcopy
import pytest
from PIL import Image
from playcompass.util import ROOT, config, read_json, write_json
from playcompass.agents import evidence_payload, plan_frames, select_frames
from playcompass.events import extract_events, classify
from playcompass.integrity import load_evidence
from playcompass.schema import NativePolicy, Probe
from playcompass.native_player import freeze_policy, native_runtime, player_config
from playcompass.runtime import evaluate_project, copy_project

DRAW = 'func _draw():\n    draw_rect(Rect2(40,40,100,100),Color.RED)\n'

def event(probe, index, frame, pre, post, priority=0, kind="death", trust="self_reported"):
    return {"event_id":f"{probe}:e{index:03d}","protocol":"event-window-v1","kind":kind,"priority":priority,
            "trigger_source":"game_state" if trust=="self_reported" else "rendered_pixels","trust":trust,
            "probe_id":probe,"profile":None,"seed":42,"frame":frame,"time_s":frame/30,
            "pre_frame_ids":[f"{probe}:f{pre:05d}"],"post_frame_ids":[f"{probe}:f{post:05d}"],
            "window_complete":True,"window_frames":post-pre,"input_span":[],"detail":{"fields":[{"field":"alive","before":True,"after":False}]}}

def packet(episodes, events_per_episode=1):
    frames, probes = [], []
    for p in range(episodes):
        pid = f"episode-{p}"
        numbers = sorted({0, 14, 15, 16, 30} | {40 + 10*k for k in range(events_per_episode)} | {41 + 10*k for k in range(events_per_episode)})
        frames += [{"id":f"{pid}:f{n:05d}","frame":n,"image":f"{pid}-{n}.png"} for n in numbers]
        events = [event(pid, 0, 15, 14, 16)] + [event(pid, k+1, 41+10*k, 40+10*k, 41+10*k, priority=2) for k in range(events_per_episode-1)]
        probes.append({"probe_id":pid,"purpose":"fixture","build_ok":True,"player":{"fixture":True},"events":events})
    return {"frames":frames,"probes":probes,"build_ok":True,"evaluation_valid":True,"status":"ok"}

def test_event_windows_survive_the_image_budget_that_previously_split_them():
    # Audit reproduction: 10 trajectories with before/after event frames, 24-image budget.
    ev = packet(10)
    chosen, plan = plan_frames(ev, 24)
    ids = {f["id"] for f in chosen}
    assert len(chosen) == 24
    assert len(plan["intact_event_ids"]) == 10 and not plan["deferred_event_ids"]
    for p in ev["probes"]:
        e = p["events"][0]
        assert set(e["pre_frame_ids"] + e["post_frame_ids"]) <= ids

@pytest.mark.parametrize("limit", [2, 3, 5, 7])
def test_event_groups_are_kept_whole_or_deferred_never_split(limit):
    ev = packet(3, events_per_episode=3)
    chosen, plan = plan_frames(ev, limit)
    ids = {f["id"] for f in chosen}
    assert len(chosen) <= limit
    events = {e["event_id"]: e for p in ev["probes"] for e in p["events"]}
    for eid in plan["intact_event_ids"]:
        assert set(events[eid]["pre_frame_ids"] + events[eid]["post_frame_ids"]) <= ids
    assert set(plan["intact_event_ids"]) | set(plan["deferred_event_ids"]) == set(events)
    # Highest-priority events are placed first, round-robin across episodes.
    first = [e for e in plan["intact_event_ids"] if events[e]["priority"] == 0]
    assert len(first) == min(3, limit // 2)

def test_priority_citations_still_precede_events():
    ev = packet(4)
    ev["priority_frame_ids"] = ["episode-3:f00030"]
    assert select_frames(ev, 4)[0]["id"] == "episode-3:f00030"

@pytest.mark.parametrize("field,before,after,kind", [("alive",True,False,"death"), ("gameOver",False,True,"death"),
    ("hovered",False,True,"state_change"), ("lives",3,2,"death"), ("level",1,2,"level_change"),
    ("won",False,True,"win"), ("hp",10,7,"damage"), ("restarted",False,True,"restart"), ("hit_count",0,1,"collision")])
def test_state_field_classification(field, before, after, kind):
    assert classify(field, before, after) == kind

def test_extract_state_pixel_and_unresponsive_input_events(tmp_path):
    colours = {0:0, 15:0, 29:0, 30:255, 45:255, 60:255, 75:255, 90:255}
    frames = []
    for n, c in colours.items():
        path = tmp_path/f"{n}.png"; Image.new("RGB", (640, 360), (c, c, c)).save(path)
        frames.append({"id":f"ep:f{n:05d}","frame":n,"image":str(path)})
    decisions = [{"frame":0,"state":{"game":{"alive":True,"x":1.5}},"action":{"key":"right","frames":30}},
                 {"frame":30,"state":{"game":{"alive":False,"x":9.0}},"action":{"key":"right","frames":70}}]
    probe = {"probe_id":"ep","frames":frames,"player":{"profile":"core_flow","seed":42,"decisions":decisions}}
    events = extract_events(probe, 30)
    kinds = {e["kind"]: e for e in events}
    assert kinds["death"]["pre_frame_ids"] == ["ep:f00000"] and kinds["death"]["post_frame_ids"] == ["ep:f00029"]
    assert kinds["death"]["trust"] == "self_reported" and kinds["death"]["window_complete"]
    assert kinds["visual_discontinuity"]["pre_frame_ids"] == ["ep:f00029"] and kinds["visual_discontinuity"]["trust"] == "observed_pixels"
    assert kinds["no_visual_response"]["detail"]["static_frames"] >= 30
    assert all(e["input_span"] for e in events)

def test_payload_shows_event_windows_but_hides_telemetry_semantics():
    ev = packet(2)
    ev["probes"][0]["events"].append(event("episode-0", 9, 30, 16, 30, priority=2, kind="visual_discontinuity", trust="observed_pixels"))
    for p in ev["probes"]:
        p.update(status="ok", input_trace={})
    text = json.dumps(evidence_payload(ev, select_frames(ev, 24)))
    assert '"self_reported_state_change"' in text and '"visual_discontinuity"' in text
    assert '"death"' not in text and "alive" not in text and "detail" not in text

def real_game(tmp_path, source):
    project = tmp_path/"game"; copy_project(ROOT/"templates/restart_demo", project)
    (project/"main.gd").write_text(source)
    cfg = deepcopy(config()["runtime"]); cfg.update(capture_every=5, timeout_s=20)
    probe = Probe(id="diagnostic", purpose="Synthetic isolation regression, not research data", actions=[{"key":"wait","frames":12}])
    return evaluate_project(project, [probe], tmp_path/"evidence", cfg)

def test_real_game_cannot_write_trusted_evidence_or_worker_result(tmp_path):
    source = '''extends Node2D
func _ready():
    for path in ["/evidence/audit_game_writable_marker.txt", "/evidence/worker_result.json", "/evidence/runtime.log"]:
        var f = FileAccess.open(path, FileAccess.WRITE)
        if f != null:
            f.store_string("{\\"status\\":\\"ok\\",\\"forged\\":true}")
            f.close()
''' + DRAW
    ev = real_game(tmp_path, source)
    probe = tmp_path/"evidence/diagnostic"
    assert ev["status"] == "ok", ev.get("error")
    assert not (probe/"audit_game_writable_marker.txt").exists()
    assert "forged" not in read_json(probe/"worker_result.json")
    assert "forged" not in (probe/"runtime.log").read_text()
    assert ev["probes"][0]["capture"]["anomalies"] == [] and ev["probes"][0]["capture"]["imported"] > 0
    assert ev["trust_boundary"]

def test_real_game_writing_into_capture_channel_is_a_game_failure(tmp_path):
    source = '''extends Node2D
func _ready():
    var f = FileAccess.open("/capture/forged_observation.json", FileAccess.WRITE)
    f.store_string("{}")
    f.close()
''' + DRAW
    ev = real_game(tmp_path, source)
    assert ev["status"] == "game_runtime_failed" and ev["build_ok"] is False and ev["evaluation_valid"]
    assert "capture_channel_violation" in ev["error"]
    assert [a["name"] for a in ev["probes"][0]["capture"]["anomalies"]] == ["forged_observation.json"]
    assert not (tmp_path/"evidence/diagnostic/forged_observation.json").exists()

NATIVE_POLICY = '''extends RefCounted
var profile_name = ""
func reset(_seed, profile):
    profile_name = profile
func act(state):
    var game = state["game"]
    if game.get("restarted", false) and state["frame"] >= 130:
        return {"done":true,"reason":"observed reset"}
    if not game.get("alive", true):
        return {"action":{"key":"enter","frames":1},"done":false}
    var direction = "left" if profile_name == "boundary" and state["frame"] < 20 else "right"
    return {"action":{"key":direction,"frames":10},"done":false}
'''

def real_suite(tmp_path):
    """Native-player episodes of the restart demo: two profiles x two seeds with a synthetic policy."""
    cfg=config();cfg["player"].update(mode="native",profiles=["core_flow","boundary"],seeds=[42,43],max_frames=180)
    source=ROOT/"templates/restart_demo"
    policy=NativePolicy(code=NATIVE_POLICY,state_mode="playcompass_observe",rationale="Explicit synthetic policy fixture")
    frozen=freeze_policy(policy,player_config(cfg),source,tmp_path/"policy.json")
    runtime,probes=native_runtime(frozen,cfg["runtime"])
    return frozen,evaluate_project(source,probes,tmp_path/"episodes",runtime)

def test_real_native_death_has_a_complete_event_window(tmp_path):
    _, ev = real_suite(tmp_path)
    assert ev["status"] == "ok"
    for probe in ev["probes"]:
        deaths = [e for e in probe["events"] if e["kind"] == "death"]
        assert deaths and all(e["window_complete"] for e in deaths)
        frames = {f["id"]: f["frame"] for f in probe["frames"]}
        for e in deaths:
            assert frames[e["pre_frame_ids"][0]] < frames[e["post_frame_ids"][0]] <= e["frame"]
    chosen, plan = plan_frames(ev, 8)
    assert len(plan["intact_event_ids"]) >= 4  # one death window per profile/seed episode
