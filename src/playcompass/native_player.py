"""Frozen source-authored, state-feedback Player policies; no LLM calls per action."""
import re
from copy import deepcopy
from pathlib import Path
from .schema import NativePolicy, Probe
from .util import digest, read_json, write_json
from .integrity import project_hash
from .execution import validate_probes

PLAYER_PROTOCOL = "native-state-policy-v6"
DEFAULTS = {"mode": "auto", "profiles": ["core_flow", "boundary", "recovery"],
            "seeds": [42, 43], "max_frames": 300, "max_action_frames": 30,
            "inherit_from": None, "max_repairs": 2, "max_repair_seconds": 1800}

def player_config(cfg):
    raw = cfg.get("player", {})
    if set(raw) - set(DEFAULTS):
        raise ValueError("Unknown player settings: " + str(sorted(set(raw)-set(DEFAULTS))))
    value = {**DEFAULTS, **raw}
    if value["mode"] not in {"auto", "native", "replay"}:
        raise ValueError("player.mode must be auto/native/replay")
    value["enabled"] = value["mode"] == "native" or (value["mode"] == "auto" and cfg["mode"] == "live")
    profiles, seeds = value["profiles"], value["seeds"]
    if (not isinstance(profiles,list) or not 1 <= len(profiles) <= 4 or
        any(not isinstance(p,str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,32}",p) for p in profiles) or len(set(profiles)) != len(profiles)):
        raise ValueError("Player requires 1..4 unique named profiles")
    if (not isinstance(seeds,list) or not 1 <= len(seeds) <= 4 or
        any(type(s) is not int or not 0 <= s < 2**31 for s in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("Player requires 1..4 unique integer seeds")
    for key, maximum in (("max_frames",min(450,cfg["runtime"]["max_frames"]) if value["enabled"] else 450),("max_action_frames",60)):
        if type(value[key]) is not int or not 1 <= value[key] <= maximum:
            raise ValueError("Invalid player." + key)
    if type(value["max_repairs"]) is not int or not 0 <= value["max_repairs"] <= 3:
        raise ValueError("player.max_repairs must be an integer in 0..3")
    if type(value["max_repair_seconds"]) not in (int,float) or not 0 <= value["max_repair_seconds"] <= 7200:
        raise ValueError("Invalid player.max_repair_seconds")
    return value

def validate_policy(value):
    policy = NativePolicy.model_validate(value.model_dump() if hasattr(value,"model_dump") else value)
    # Defense in depth, not a language sandbox: the OS sandbox still isolates execution.
    code = re.sub(r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|#[^\n]*""", " ", policy.code)
    if not re.search(r"(?m)^extends RefCounted\s*$", code):
        raise ValueError("Native policy must extend RefCounted")
    forbidden = {"Node", "SceneTree", "SceneTreeTimer", "OS", "Engine", "FileAccess", "DirAccess",
        "Input", "DisplayServer", "RenderingServer", "PhysicsServer2D", "PhysicsServer3D", "ClassDB",
        "ResourceLoader", "ResourceSaver", "JavaScriptBridge", "Thread", "WorkerThreadPool", "TCPServer",
        "HTTPClient", "HTTPRequest", "StreamPeerTCP", "PacketPeerUDP", "load", "preload", "get_tree",
        "get_node", "get_script", "set_script", "instance_from_id", "weakref", "Callable", "Expression",
        "call", "callv", "call_deferred", "emit_signal", "print", "prints", "print_debug", "printerr",
        "push_error", "push_warning", "await", "yield", "quit"}
    bad = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code)) & forbidden
    if bad:
        raise ValueError("Policy uses forbidden engine/IO operations: " + ", ".join(sorted(bad)))
    if len(re.findall(r"(?m)^extends\s+",code)) != 1 or not all(re.search(r"(?m)^func " + name + r"\(", code) for name in ("reset", "act")):
        raise ValueError("Policy must implement reset(seed, profile) and act(state)")
    for name, binding in policy.bindings.items():
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,63}", name):
            raise ValueError("Invalid state field name")
        if binding.node != "." and (not re.fullmatch(r"[A-Za-z0-9_ /-]+",binding.node) or any(p in ("", ".", "..") for p in binding.node.split("/"))):
            raise ValueError("State bindings must be relative child-node paths")
        if binding.property.startswith("_") or binding.property in {"script", "owner"}:
            raise ValueError("State binding may expose only public value properties")
    if policy.state_mode == "bindings" and not policy.bindings:
        raise ValueError("Bindings state mode requires fields")
    if policy.state_mode != "bindings" and policy.bindings:
        raise ValueError("Method observers must not also declare bindings")
    return policy

def load_inherited(path):
    if not path:
        return None
    path = Path(path).resolve()
    value = read_json(path)
    if value.get("protocol") != PLAYER_PROTOCOL or value.get("suite_hash") != suite_hash(value):
        raise ValueError("Inherited native policy integrity/protocol mismatch")
    validate_policy(value["policy"])
    return {"path": str(path), "suite_hash": value["suite_hash"], "policy": value["policy"]}

def suite_hash(suite):
    return digest({k:v for k,v in suite.items() if k not in {"suite_hash", "inherited_from"}})

def freeze_policy(policy, settings, project, output, inherited=None):
    policy = validate_policy(policy)
    episodes = [{"id":f"native-{p}-s{s}","profile":p,"seed":s} for p in settings["profiles"] for s in settings["seeds"]]
    suite = {"protocol":PLAYER_PROTOCOL,"policy":policy.model_dump(),"source_hash":project_hash(project),
             "episodes":episodes,"max_frames":settings["max_frames"],"max_action_frames":settings["max_action_frames"],
             "inherited_from": {k:v for k,v in inherited.items() if k != "policy"} if inherited else None}
    suite["suite_hash"] = suite_hash(suite)
    write_json(output,suite)
    Path(output).with_suffix(".gd").write_text(policy.code)
    return suite

def native_runtime(suite, runtime):
    if suite.get("suite_hash") != suite_hash(suite):
        raise ValueError("Frozen native policy integrity mismatch")
    validate_policy(suite["policy"])
    cfg = deepcopy(runtime)
    cfg["max_probes"] = len(suite["episodes"])
    cfg["_native_player"] = suite
    probes = []
    for episode in suite["episodes"]:
        remaining = suite["max_frames"]
        actions = []
        while remaining:
            n = min(240,remaining); actions.append({"key":"wait","frames":n}); remaining -= n
        # Placeholder actions reserve the budget only; native bridge decides every action.
        probes.append(Probe(id=episode["id"], purpose="Native policy profile " + episode["profile"],
                            seed=episode["seed"], actions=actions))
    validate_probes(probes,cfg)
    return cfg, probes
