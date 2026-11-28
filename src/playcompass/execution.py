"""Versioned execution contract. Legacy artifacts remain readable, never migrated in place."""
PROTOCOL = "godot-input-evidence-v3"
# v3: Godot runs in a nested sandbox without /evidence; the host imports whitelisted capture files.
TRUST_BOUNDARY = ("Game code runs in a nested sandbox that cannot reach trusted evidence, worker results or engine logs. "
                  "Screenshots and trajectories are written by an in-process bridge to a staging area and imported by the host "
                  "through a filename whitelist; same-process tampering with bridge output is not excluded.")
WIDTH, HEIGHT = 640, 360
GAME_OUTCOMES = {"ok", "game_build_failed", "game_runtime_failed"}
EVALUATION_ERRORS = {"infrastructure_error", "execution_error", "timeout", "observation_error", "input_contract_error", "player_error"}

class EvaluationError(RuntimeError):
    """No trustworthy game-quality judgment can be made from this execution."""
    def __init__(self, status, detail):
        self.status = status
        super().__init__(f"{status}: {detail}")

def require_evaluable(evidence):
    # v1 has no evaluation_valid field: keep historical results readable as recorded.
    if (evidence.get("evaluation_valid") is False
            or evidence.get("status") in EVALUATION_ERRORS
            or ("build_ok" in evidence and evidence["build_ok"] is None)):
        raise EvaluationError(evidence.get("status", "observation_error"),
                              evidence.get("error") or "Execution did not establish a valid game outcome")
    return evidence

MAX_ACTIONS_PER_PROBE = 30
ALLOWED_KEYS = ("wait", "left", "right", "up", "down", "enter", "space", "r", "escape", "mouse_left", "mouse_move",
                "w", "a", "s", "d", "q", "e", "f", "shift", "ctrl", "tab", "1", "2", "3", "4", "5")

def input_contract(cfg):
    return {"protocol": PROTOCOL, "coordinate_space": "logical viewport pixels",
            "viewport": {"width": WIDTH, "height": HEIGHT},
            "x_range": [0, WIDTH-1], "y_range": [0, HEIGHT-1],
            "fps": cfg["fps"], "max_frames": cfg["max_frames"], "max_probes": cfg["max_probes"],
            # Schema limits stated up front (schema.Probe / schema.InputKey); responses beyond them are rejected.
            "max_actions_per_probe": MAX_ACTIONS_PER_PROBE, "allowed_keys": list(ALLOWED_KEYS),
            "mouse": "mouse_move moves without clicking; mouse_left clicks/holds at x,y. "
                     "Adjacent actions retain shared held keys/buttons; insert wait to release between clicks.",

            "game_coordinates": "Screenshots and action x,y use the 640x360 logical space. A project's own positions "
                                "(node positions, mouse) are in its base viewport: 640x360 (logical_scale 1) or "
                                "1280x720 (logical_scale 2); divide them by logical_scale to get action x,y."}

STAGE_TIMEOUTS = {"import": 35, "build": 30, "runtime": 45}

def stage_timeouts(cfg):
    """Worker subprocess limits per stage (import / build / runtime). Defaults are the original fixed values
    (the host timeout_s still bounds the whole replay); configured values must be below timeout_s."""
    value = cfg.get("stage_timeouts", {})
    if not isinstance(value, dict) or set(value) - set(STAGE_TIMEOUTS):
        raise ValueError("runtime.stage_timeouts keys must be among " + str(sorted(STAGE_TIMEOUTS)))
    for key, seconds in value.items():
        if type(seconds) is not int or not 0 < seconds < cfg["timeout_s"]:
            raise ValueError(f"runtime.stage_timeouts.{key} must be an integer in 1..timeout_s-1")
    return {**STAGE_TIMEOUTS, **value}

def validate_probes(probes, cfg):
    """Validate the entire batch before any output directory or Godot process is created."""
    from .schema import Probe
    for key in ("fps", "capture_every", "max_frames", "max_probes"):
        if type(cfg.get(key)) is not int or cfg[key] <= 0:
            raise ValueError(f"runtime.{key} must be a positive integer")
    if cfg.get("timeout_s", 0) <= 0:
        raise ValueError("runtime.timeout_s must be positive")
    stage_timeouts(cfg)
    if cfg.get("viewport_width", WIDTH) != WIDTH or cfg.get("viewport_height", HEIGHT) != HEIGHT:
        raise ValueError("This execution protocol requires a 640x360 logical viewport")
    values = [Probe.model_validate(p.model_dump() if hasattr(p, "model_dump") else p) for p in probes]
    if not 1 <= len(values) <= cfg["max_probes"]:
        raise ValueError(f"Expected 1..{cfg['max_probes']} probes; silent truncation is forbidden")
    if len({p.id for p in values}) != len(values):
        raise ValueError("Duplicate probe IDs")
    for probe in values:
        if sum(a.frames for a in probe.actions) > cfg["max_frames"]:
            raise ValueError(f"Probe {probe.id} exceeds runtime frame budget")
        for i, action in enumerate(probe.actions):
            if not (0 <= action.x < WIDTH and 0 <= action.y < HEIGHT):
                raise ValueError(f"Probe {probe.id} action {i}: coordinates must be within "
                                 f"640x360 logical viewport (x=0..639, y=0..359)")
    return values
