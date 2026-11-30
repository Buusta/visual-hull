extends Node

@export var screenshot_key := KEY_F12

func _input(event):
	if event is InputEventKey and event.pressed and not event.echo and event.keycode == screenshot_key:
		take_screenshot()

func take_screenshot():
	await RenderingServer.frame_post_draw   # make sure the frame is fully rendered

	var dir := "res://screenshots"
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(dir))

	var stamp := Time.get_datetime_string_from_system().replace(":", "-")
	var path := "%s/screenshot_%s.png" % [dir, stamp]

	var img := get_viewport().get_texture().get_image()
	var err := img.save_png(path)
	if err == OK:
		print("Saved ", ProjectSettings.globalize_path(path))
	else:
		push_error("Screenshot failed: %s" % err)
