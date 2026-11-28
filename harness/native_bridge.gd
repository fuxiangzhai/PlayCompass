extends "res://_pc_input.gd"

var policy
var native: Dictionary
var trajectory: Array = []
var termination := "running"
var busy := false
var state_error := ""
# Event windows: keep the image seen at the previous decision so a salient state change
# can be saved with both its before and after frames. Bounded per episode.
const MAX_EVENT_WINDOWS := 16
var captured: Dictionary = {}
var previous_image: Image = null
var previous_image_frame := -1
var previous_signature = null
var event_windows := 0
var salient := RegEx.create_from_string("(?i)alive|dead|death|die|lives|life|health|hp|level|stage|room|scene|state|phase|mode|over|win|won|lose|lost|victor|complete|clear|restart|reset|respawn|hit|collid|contact|goal|pause")

func _ready() -> void:
    process_mode = Node.PROCESS_MODE_ALWAYS
    process_priority = -1000
    Input.use_accumulated_input = false
    trace = JSON.parse_string(FileAccess.get_file_as_string(TRACE))
    native = trace["native_player"]
    seed(int(trace["seed"]))
    var script = load("res://_pc_policy.gd")
    if script == null or not script.can_instantiate():
        fail_player("policy cannot be instantiated")
        return
    policy = script.new()
    if not policy is RefCounted or not policy.has_method("reset") or not policy.has_method("act"):
        fail_player("policy requires RefCounted reset/act")
        return
    policy.reset(int(trace["seed"]), str(native["profile"]))

func fail_player(message: String) -> void:
    finished = true
    termination = "player_error"
    transition({"key":"wait", "keys":[]})
    save_observations(false, "player_error: " + message)
    save_trajectory()
    get_tree().quit(2)

func save_trajectory() -> void:
    var out := FileAccess.open(CAPTURE + "player.json.partial", FileAccess.WRITE)
    if out == null:
        push_error("PLAYCOMPASS_OBSERVATION_WRITE_FAILED")
        return
    out.store_string(JSON.stringify({"protocol":native["protocol"], "suite_hash":native["suite_hash"],
        "profile":native["profile"], "seed":trace["seed"], "termination":termination,
        "total_frames":frame_index, "decisions":trajectory}))
    out.close()
    if DirAccess.rename_absolute(CAPTURE + "player.json.partial", CAPTURE + "player.json") != OK:
        push_error("PLAYCOMPASS_OBSERVATION_WRITE_FAILED")

func json_value(value, depth: int = 0):
    if depth > 8:
        state_error = "state exceeds nesting limit"
        return null
    match typeof(value):
        TYPE_NIL, TYPE_BOOL, TYPE_INT, TYPE_STRING:
            return value
        TYPE_FLOAT:
            if not is_finite(value):
                state_error = "non-finite state value"
                return null
            return value
        TYPE_VECTOR2, TYPE_VECTOR2I:
            return json_value([value.x, value.y], depth + 1)
        TYPE_VECTOR3, TYPE_VECTOR3I:
            return json_value([value.x, value.y, value.z], depth + 1)
        TYPE_STRING_NAME, TYPE_NODE_PATH:
            return str(value)
        TYPE_COLOR:
            return json_value([value.r, value.g, value.b, value.a], depth + 1)
        TYPE_RECT2, TYPE_RECT2I:
            return json_value([value.position.x, value.position.y, value.size.x, value.size.y], depth + 1)
        TYPE_PACKED_BYTE_ARRAY, TYPE_PACKED_INT32_ARRAY, TYPE_PACKED_INT64_ARRAY, TYPE_PACKED_FLOAT32_ARRAY, TYPE_PACKED_FLOAT64_ARRAY, TYPE_PACKED_STRING_ARRAY, TYPE_PACKED_VECTOR2_ARRAY, TYPE_PACKED_VECTOR3_ARRAY, TYPE_PACKED_COLOR_ARRAY:
            return json_value(Array(value), depth)
        TYPE_OBJECT:
            # A tag, never the reference: no Object crosses the state boundary.
            return "<Object:%s>" % value.get_class() if is_instance_valid(value) else "<Object:freed>"
        TYPE_ARRAY:
            var result: Array = []
            if value.size() > 512:
                state_error = "state array too large"
                return null
            for item in value:
                result.append(json_value(item, depth + 1))
            return result
        TYPE_DICTIONARY:
            var result: Dictionary = {}
            if value.size() > 128:
                state_error = "state object too large"
                return null
            for key in value:
                var name: String = key if key is String else str(key)
                if result.has(name):
                    state_error = "state keys collide after conversion to strings"
                    return null
                result[name] = json_value(value[key], depth + 1)
            return result
        _:
            return "<%s>" % type_string(typeof(value))

func observe() -> Dictionary:
    state_error = ""
    var scene = get_tree().current_scene
    if scene == null:
        state_error = "no current game scene"
        return {}
    var game = {}
    var mode: String = native["state_mode"]
    if mode == "bindings":
        for field in native["bindings"]:
            var binding: Dictionary = native["bindings"][field]
            var node = scene if binding["node"] == "." else scene.get_node_or_null(NodePath(binding["node"]))
            if node == null:
                state_error = "missing state node for " + field
                return {}
            var found := false
            for property in node.get_property_list():
                if property["name"] == binding["property"]:
                    found = true
                    break
            if not found:
                state_error = "missing state property for " + field
                return {}
            game[field] = node.get(binding["property"])
    else:
        if not scene.has_method(mode):
            state_error = "game lacks state method " + mode
            return {}
        game = scene.call(mode)
    if not game is Dictionary:
        state_error = "game observation must be a Dictionary"
        return {}
    var safe = json_value(game)
    if not state_error.is_empty():
        return {}
    if JSON.stringify(safe).length() > 32768:
        state_error = "state exceeds 32 KB"
        return {}
    return {"game":safe, "frame":frame_index, "elapsed_s":float(frame_index) / float(trace["fps"]),
        "seed":trace["seed"], "profile":native["profile"], "logical_scale":logical_scale}

func action_problem(action) -> String:
    # The exact violated rule is reported so a Player repair can fix the policy, not guess.
    if not action is Dictionary:
        return "action must be a Dictionary"
    for field in action:
        if field not in ["key", "keys", "frames", "x", "y"]:
            return "unknown action field " + str(field) + " (allowed: key, keys, frames, x, y)"
    var duration = action.get("frames", 1)
    if not (duration is int or duration is float) or float(duration) != floor(float(duration)) or duration < 1 or duration > int(native["max_action_frames"]):
        return "frames must be a whole number in 1.." + str(native["max_action_frames"])
    var keys = action.get("keys", [])
    if not keys is Array or keys.size() > 8:
        return "keys must be an Array of at most 8 key names"
    for key in keys + [action.get("key", "wait")]:
        if not key is String or (key not in ["wait", "mouse_move", "mouse_left"] and key_code(key) == 0):
            return "unsupported key " + str(key) + " (use the execution_contract key names, e.g. left, space, enter, a, 1)"
    for field in ["x", "y"]:
        var value = action.get(field, 320 if field == "x" else 180)
        if not (value is int or value is float) or not is_finite(float(value)) or value < 0 or value >= (640 if field == "x" else 360):
            return field + " must be a number in the 640x360 logical viewport"
    return ""

func store_image(index: int, image: Image, flags: Dictionary) -> bool:
    # One file per frame number: later requests only add flags to the existing record.
    if captured.has(index):
        var existing: Dictionary = captured[index]
        for key in flags:
            if flags[key]:
                existing[key] = flags[key]
        return true
    var filename := "frame_%05d.png" % index
    var error := image.save_png(CAPTURE + filename)
    var entry := {"frame":index,"image":filename,"image_error":error,
        "before_input_change":false,"after_input_change":false}
    for key in flags:
        if flags[key]:
            entry[key] = flags[key]
    captured[index] = entry
    frames_out.append(entry)
    frames_out.sort_custom(func(a, b): return int(a["frame"]) < int(b["frame"]))
    if error != OK:
        finished = true
        save_observations(false, "observation_error: screenshot write failed")
        get_tree().quit(2)
        return false
    return true

func capture_frame(index: int, before_change: bool = false, after_change: bool = false) -> bool:
    return store_image(index, get_viewport().get_texture().get_image(),
        {"before_input_change":before_change, "after_input_change":after_change})

func salient_signature(game: Dictionary) -> Dictionary:
    # Booleans always; integers/strings only for event-like names (not positions or timers).
    var signature := {}
    for key in game:
        var value = game[key]
        if value is bool or ((value is int or value is String) and salient.search(str(key)) != null):
            signature[key] = value
    return signature

func capture_event_window(state: Dictionary) -> bool:
    if frame_index == 0:
        previous_signature = salient_signature(state["game"])
        return true
    var image := get_viewport().get_texture().get_image()
    var signature := salient_signature(state["game"])
    if previous_signature != null and signature != previous_signature and event_windows < MAX_EVENT_WINDOWS:
        event_windows += 1
        if previous_image != null and not store_image(previous_image_frame, previous_image, {"event_window_pre":true}):
            return false
        if not store_image(frame_index - 1, image, {"event_window_post":true}):
            return false
    previous_signature = signature
    previous_image = image
    previous_image_frame = frame_index - 1
    return true

func _process(_delta: float) -> void:
    if finished or busy:
        return
    logical_scale = viewport_scale()
    if logical_scale == 0.0:
        logical_scale = 1.0
        fail_player("expected a 640x360 or 1280x720 base viewport")
        return
    var last := frame_index >= int(trace["total_frames"])
    var input_boundary := false
    var state: Dictionary = {}
    if not last and frame_index >= action_end:
        state = observe()
        if not state_error.is_empty():
            fail_player(state_error)
            return
        if not capture_event_window(state):
            return
        # No Node or other engine Object crosses this boundary; nested values are copied.
        var decision = policy.act(state.duplicate(true))
        if not decision is Dictionary or not decision.get("done", false) is bool:
            fail_player("act must return a Dictionary with boolean done")
            return
        if decision.get("done", false):
            termination = "policy_done"
            last = true
            trajectory.append({"frame":frame_index,"state":state,"done":true,
                "reason":str(decision.get("reason", "")).left(1000)})
        else:
            var action = decision.get("action")
            var problem := action_problem(action)
            if not problem.is_empty():
                fail_player("invalid action at frame " + str(frame_index) + ": " + problem + "; action=" + JSON.stringify(action).left(300))
                return
            action = action.duplicate(true)
            action["frames"] = min(int(action.get("frames", 1)), int(trace["total_frames"]) - frame_index)
            action["x"] = action.get("x", 320)
            action["y"] = action.get("y", 180)
            action_end = frame_index + int(action["frames"])
            var requested_keys := action_keys(action)
            requested_keys.sort()
            var previous_keys := active_keys.duplicate()
            previous_keys.sort()
            input_boundary = requested_keys != previous_keys
            # The previous rendered image shows the state that caused this decision,
            # before a reset/click can erase it. Repeated one-frame holds need no extra PNG.
            if input_boundary and frame_index > 0:
                if not capture_frame(frame_index - 1, true):
                    return
            transition(action)
            trajectory.append({"frame":frame_index,"state":state,"action":action,
                "done":false,"reason":str(decision.get("reason", "")).left(1000)})
        save_trajectory()
    if last:
        if termination == "running":
            termination = "frame_budget"
        transition({"key":"wait", "keys":[]})
    if input_boundary or frame_index % int(trace.get("capture_every",15)) == 0 or last:
        var this_frame := frame_index
        busy = true
        await RenderingServer.frame_post_draw
        if not capture_frame(this_frame, false, input_boundary):
            return
        save_observations(last)
        busy = false
        if last:
            finished = true
            save_trajectory()
            get_tree().quit(0)
    frame_index += 1
