extends Node2D

var player_x := 80.0
var lives := 3
var alive := true
var restarted := false
var collision_seen := false

func _process(delta: float) -> void:
    if alive:
        player_x += Input.get_axis("ui_left", "ui_right") * 160.0 * delta
        player_x = clampf(player_x, 30.0, 610.0)
        if player_x >= 390.0:
            lives = 0
            alive = false
            collision_seen = true
    if Input.is_action_just_pressed("ui_accept"):
        restart()
    queue_redraw()

func restart() -> void:
    player_x = 80.0
    alive = true
    restarted = true
    # BUG: lives should be reset here.

func _draw() -> void:
    draw_rect(Rect2(0, 0, 640, 360), Color("#101828"))
    draw_rect(Rect2(24, 270, 592, 14), Color("#344054"))
    draw_rect(Rect2(390, 214, 42, 56), Color("#f97066"))
    draw_rect(Rect2(player_x, 238, 28, 32), Color("#2dd4bf") if alive else Color("#667085"))
    var font := ThemeDB.fallback_font
    draw_string(font, Vector2(28, 40), "PLAYCOMPASS / RESTART LAB", HORIZONTAL_ALIGNMENT_LEFT, -1, 24, Color("#f8fafc"))
    draw_string(font, Vector2(28, 82), "Lives: %d" % lives, HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Color("#fbbf24"))
    draw_string(font, Vector2(28, 116), "Arrow keys: move   |   Enter: restart", HORIZONTAL_ALIGNMENT_LEFT, -1, 16, Color("#cbd5e1"))
    if not alive:
        draw_string(font, Vector2(180, 180), "GAME OVER - press Enter", HORIZONTAL_ALIGNMENT_LEFT, -1, 20, Color("#f97066"))
    elif restarted:
        draw_string(font, Vector2(180, 180), "RESTARTED", HORIZONTAL_ALIGNMENT_LEFT, -1, 20, Color("#2dd4bf"))

func playcompass_observe() -> Dictionary:
    return {"x": player_x, "lives": lives, "alive": alive, "restarted": restarted, "collision_seen": collision_seen}
