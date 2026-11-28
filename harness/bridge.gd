extends Node

var frame_index := 0
var trace: Dictionary
var actions: Array
var action_index := 0
var action_end := 0
var active_keys: Array = []
var frames_out: Array = []
var finished := false
var pointer := Vector2(320, 180)
var logical_scale := 1.0
# v3 trust boundary: the game process sees only a writable capture staging area and a
# read-only trace. The host imports whitelisted capture files into trusted evidence.
const CAPTURE := "/capture/"
const TRACE := "/input/trace.json"

func _ready() -> void:
    process_mode = Node.PROCESS_MODE_ALWAYS
    process_priority = -1000
    Input.use_accumulated_input = false
    trace = JSON.parse_string(FileAccess.get_file_as_string(TRACE))
    actions = trace["actions"]
    seed(int(trace.get("seed", 42)))
    action_end = int(actions[0]["frames"])
    set_process(true)

func save_observations(completed: bool, error: String = "") -> void:
    var out := FileAccess.open(CAPTURE + "observations.json.partial", FileAccess.WRITE)
    if out == null:
        push_error("PLAYCOMPASS_OBSERVATION_WRITE_FAILED")
        get_tree().quit(2)
        return
    out.store_string(JSON.stringify({"protocol": trace["protocol"], "frames": frames_out,
        "completed": completed, "total_frames": frame_index, "error": error,
        "viewport_size": [get_viewport().get_visible_rect().size.x, get_viewport().get_visible_rect().size.y],
        "logical_scale": logical_scale}))
    out.close()
    if DirAccess.rename_absolute(CAPTURE + "observations.json.partial", CAPTURE + "observations.json") != OK:
        push_error("PLAYCOMPASS_OBSERVATION_WRITE_FAILED")
        get_tree().quit(2)

func key_code(key: String) -> int:
    var codes := {"left": KEY_LEFT, "right": KEY_RIGHT, "up": KEY_UP, "down": KEY_DOWN, "enter": KEY_ENTER, "space": KEY_SPACE, "r": KEY_R, "escape": KEY_ESCAPE, "w": KEY_W, "a": KEY_A, "s": KEY_S, "d": KEY_D, "q": KEY_Q, "e": KEY_E, "f": KEY_F, "shift": KEY_SHIFT, "ctrl": KEY_CTRL, "tab": KEY_TAB, "1": KEY_1, "2": KEY_2, "3": KEY_3, "4": KEY_4, "5": KEY_5}
    return int(codes.get(key, 0))

func move_pointer(action: Dictionary) -> void:
    var destination := Vector2(float(action["x"]), float(action["y"]))
    # Warping synchronizes position queries; motion also reaches hover/drag handlers.
    get_viewport().warp_mouse(destination * logical_scale) # warp_mouse takes viewport coordinates
    var event := InputEventMouseMotion.new()
    event.position = destination
    event.global_position = destination
    event.relative = destination - pointer
    event.button_mask = Input.get_mouse_button_mask()
    pointer = destination
    Input.parse_input_event(event)
    Input.flush_buffered_events()

func send_key(key: String, pressed: bool) -> void:
    if key == "mouse_left":
        var event := InputEventMouseButton.new()
        event.button_index = MOUSE_BUTTON_LEFT
        event.position = pointer
        event.global_position = pointer
        event.pressed = pressed
        event.button_mask = MOUSE_BUTTON_MASK_LEFT if pressed else 0
        Input.parse_input_event(event)
    else:
        var event := InputEventKey.new()
        event.keycode = key_code(key)
        event.physical_keycode = key_code(key)
        event.pressed = pressed
        Input.parse_input_event(event)
    Input.flush_buffered_events()

func action_keys(action: Dictionary) -> Array:
    var selected: Array = []
    for key in action.get("keys", []) + [action.get("key", "wait")]:
        if str(key) not in ["wait", "mouse_move"] and not selected.has(key):
            selected.append(key)
    return selected

func transition(action: Dictionary) -> void:
    var next_keys := action_keys(action)
    for key in active_keys:
        if not next_keys.has(key):
            send_key(str(key), false)
    var requested: Array = action.get("keys", []) + [action.get("key", "wait")]
    if requested.has("mouse_move") or requested.has("mouse_left"):
        move_pointer(action)
    for key in next_keys:
        if not active_keys.has(key):
            send_key(str(key), true)
    active_keys = next_keys

func viewport_scale() -> float:
    # 0 when the base viewport is neither 640x360 nor 1280x720.
    var size := get_viewport().get_visible_rect().size
    for k in [1.0, 2.0]:
        if size == Vector2(640, 360) * k:
            return k
    return 0.0

func _process(_delta: float) -> void:
    if finished:
        return
    logical_scale = viewport_scale()
    if logical_scale == 0.0:
        finished = true
        logical_scale = 1.0
        save_observations(false, "input_contract_error: expected a 640x360 or 1280x720 base viewport")
        get_tree().quit(2)
        return
    if frame_index == 0:
        transition(actions[0])
    if frame_index >= action_end:
        action_index += 1
        if action_index < actions.size():
            action_end += int(actions[action_index]["frames"])
            transition(actions[action_index])
        else:
            transition({"key": "wait", "keys": []})
    var last := frame_index >= int(trace["total_frames"])
    if frame_index % int(trace.get("capture_every", 15)) == 0 or last:
        var this_frame := frame_index
        if last:
            finished = true
        await RenderingServer.frame_post_draw
        var filename := "frame_%05d.png" % this_frame
        var error := get_viewport().get_texture().get_image().save_png(CAPTURE + filename)
        var state: Dictionary = {}
        var scene = get_tree().current_scene
        if scene != null and scene.has_method("playcompass_observe"):
            state = scene.playcompass_observe()
        frames_out.append({"frame": this_frame, "image": filename, "self_reported_state": state, "image_error": error})
        save_observations(last, "observation_error: screenshot write failed" if error != OK else "")
        if error != OK or last:
            finished = true
            get_tree().quit(2 if error != OK else 0)
    frame_index += 1
