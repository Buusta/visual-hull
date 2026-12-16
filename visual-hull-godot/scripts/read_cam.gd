extends Node
# Attach to any node. Assign everything in the inspector.

@export var host := "127.0.0.1"
@export var port := 9000

@export_group("Camera views")
@export var cam_a_view: TextureRect
@export var cam_b_view: TextureRect

@export_group("UI")
@export var background_button: Button     # record empty scene (remove object first)
@export var capture_button: Button        # capture object -> clouds + hull
@export var status_label: Label           # optional

@export_group("Manual alignment of camera B (Godot axes)")
@export var slider_tx: Range              # translation, meters
@export var slider_ty: Range
@export var slider_tz: Range
@export var slider_rx: Range              # rotation, degrees (about the object's center)
@export var slider_ry: Range
@export var slider_rz: Range
@export var translation_range := 0.15     # slider range +/- meters
@export var rotation_range := 180.0       # slider range +/- degrees (180 = full turn on any axis)
@export var icp_button: Button            # auto-refine from current alignment
@export var reset_button: Button          # zero the manual offset
@export var save_button: Button           # write alignment to extrinsics.npy

@export_group("3D viewer")
@export var view_container: Control       # optional: SubViewportContainer, enables drag-orbit + wheel zoom
@export var pivot: Node3D
@export var camera: Camera3D
@export var hull_mesh: MeshInstance3D
@export var points_mesh: MeshInstance3D   # camera A points
@export var points_b_mesh: MeshInstance3D # camera B points
@export var hull_color := Color(0.3, 0.7, 1.0, 0.25)
@export var points_a_color := Color(1.0, 0.6, 0.2)
@export var points_b_color := Color(0.2, 0.9, 1.0)
@export var point_size := 3.0
@export var orbit_distance := 1.0

const MSG_HULL := 2
const MSG_POINTS_A := 3
const MSG_POINTS_B := 4

var tcp := StreamPeerTCP.new()
var buf := PackedByteArray()
var tex: Array = [null, null]
var retry := 0.0
var last_status := -1
var yaw := 0.0
var pitch := 0.0
var recenter_next := false


func _ready() -> void:
	if background_button:
		background_button.pressed.connect(record_background)
	if capture_button:
		capture_button.pressed.connect(capture)
	if icp_button:
		icp_button.pressed.connect(func(): _cmd_and_zero("I", "ICP refining..."))
	if reset_button:
		reset_button.pressed.connect(func(): _cmd_and_zero("R", "Offset reset"))
	if save_button:
		save_button.pressed.connect(func(): _cmd_and_zero("S", "Saved extrinsics.npy"))
	var tr := translation_range
	var ro := rotation_range
	var ranges := [[tr, 0.0005], [tr, 0.0005], [tr, 0.0005], [ro, 0.1], [ro, 0.1], [ro, 0.1]]
	var sl := _sliders()
	for i in 6:
		if sl[i] == null:
			continue
		sl[i].min_value = -ranges[i][0]
		sl[i].max_value = ranges[i][0]
		sl[i].step = ranges[i][1]
		sl[i].value = 0.0
		sl[i].value_changed.connect(func(_v): _send_offsets())
	if view_container:
		view_container.gui_input.connect(_on_view_input)
	_update_camera()
	tcp.connect_to_host(host, port)


func _sliders() -> Array:
	return [slider_tx, slider_ty, slider_tz, slider_rx, slider_ry, slider_rz]


func _zero_sliders() -> void:
	for s in _sliders():
		if s:
			s.set_value_no_signal(0.0)


func _send_offsets() -> void:
	if tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		return
	var b := PackedByteArray()
	b.resize(25)
	b[0] = 78  # 'N'
	var sl := _sliders()
	for i in 6:
		b.encode_float(1 + i * 4, sl[i].value if sl[i] != null else 0.0)
	tcp.put_data(b)


func _send_cmd(c: String, msg: String) -> void:
	if tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED:
		tcp.put_data(c.to_ascii_buffer())
		_set_status(msg)
	else:
		_set_status("Not connected to Python")


func _cmd_and_zero(c: String, msg: String) -> void:
	_zero_sliders()
	_send_cmd(c, msg)


func record_background() -> void:
	_send_cmd("B", "Recording background (keep object out)...")


func capture() -> void:
	recenter_next = true
	_send_cmd("C", "Capture requested...")


func _set_status(s: String) -> void:
	print("[realsense] ", s)
	if status_label:
		status_label.text = s


func _update_camera() -> void:
	if camera == null or pivot == null:
		return
	var target := pivot.global_position
	var b := Basis.from_euler(Vector3(pitch, yaw, 0))
	camera.global_position = target + b * Vector3(0, 0, orbit_distance)
	camera.look_at(target, Vector3.UP)


func _on_view_input(e: InputEvent) -> void:
	if pivot == null or camera == null:
		return
	if e is InputEventMouseMotion and (e.button_mask & MOUSE_BUTTON_MASK_LEFT):
		yaw -= e.relative.x * 0.01
		pitch = clampf(pitch - e.relative.y * 0.01, -1.5, 1.5)
	elif e is InputEventMouseButton and e.pressed:
		if e.button_index == MOUSE_BUTTON_WHEEL_UP:
			orbit_distance = maxf(0.2, orbit_distance * 0.9)
		elif e.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			orbit_distance *= 1.1
	_update_camera()


func _process(dt: float) -> void:
	tcp.poll()
	var st := tcp.get_status()
	if st != last_status:
		last_status = st
		_set_status("Connection status: %d (2 = connected)" % st)
	if st == StreamPeerTCP.STATUS_NONE or st == StreamPeerTCP.STATUS_ERROR:
		retry -= dt
		if retry <= 0.0:
			retry = 1.0
			tcp.connect_to_host(host, port)
		return
	if st != StreamPeerTCP.STATUS_CONNECTED:
		return

	var n := tcp.get_available_bytes()
	if n > 0:
		buf.append_array(tcp.get_data(n)[1])

	var latest := [PackedByteArray(), PackedByteArray()]
	while buf.size() >= 5:
		var type: int = buf[0]
		var length := buf.decode_u32(1)
		if buf.size() < 5 + length:
			break
		var payload := buf.slice(5, 5 + length)
		buf = buf.slice(5 + length)
		if type <= 1:
			latest[type] = payload
		elif type == MSG_HULL:
			_show_hull(payload)
		elif type == MSG_POINTS_A:
			_show_points(payload, points_mesh, points_a_color)
		elif type == MSG_POINTS_B:
			_show_points(payload, points_b_mesh, points_b_color)

	var views := [cam_a_view, cam_b_view]
	for i in 2:
		if latest[i].size() == 0 or views[i] == null:
			continue
		var img := Image.new()
		if img.load_jpg_from_buffer(latest[i]) != OK:
			continue
		if tex[i] == null or tex[i].get_size() != Vector2(img.get_size()):
			tex[i] = ImageTexture.create_from_image(img)
			views[i].texture = tex[i]
		else:
			tex[i].update(img)


func _to_verts(payload: PackedByteArray) -> PackedVector3Array:
	var f := payload.to_float32_array()
	var v := PackedVector3Array()
	v.resize(f.size() / 3)
	for i in v.size():
		v[i] = Vector3(f[i * 3], f[i * 3 + 1], f[i * 3 + 2])
	return v


func _show_hull(payload: PackedByteArray) -> void:
	var verts := _to_verts(payload)
	_set_status("Hull: %d triangles" % (verts.size() / 3))
	if hull_mesh == null:
		return
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for v in verts:
		st.add_vertex(v)
	st.generate_normals()
	hull_mesh.mesh = st.commit()
	var m := StandardMaterial3D.new()
	m.albedo_color = hull_color
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	hull_mesh.material_override = m

	# Only recenter on a fresh capture, so dragging sliders doesn't move the view
	if pivot and recenter_next:
		recenter_next = false
		var c := Vector3.ZERO
		for v in verts:
			c += v
		pivot.global_position = hull_mesh.to_global(c / maxf(verts.size(), 1.0))
		_update_camera()


func _show_points(payload: PackedByteArray, target: MeshInstance3D, color: Color) -> void:
	if target == null:
		return
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = _to_verts(payload)
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, arrays)
	target.mesh = mesh
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.albedo_color = color
	m.use_point_size = true
	m.point_size = point_size
	target.material_override = m
