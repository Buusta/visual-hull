@tool
extends MeshInstance3D

# Attach to a MeshInstance3D at the world origin (identity transform).
# Needs Godot 4.4+ (for @export_tool_button).
@export_file("*.ply") var ply_path: String = "res://laser_points/laser_points.ply"
@export var point_size := 3.0
@export var max_abs_position := 1000.0  # drop any point with |x|, |y| or |z| above this
@export_range(0.01, 1.0, 0.01) var keep_fraction := 0.25 # for decreasing pointcloud density

@export_tool_button("Load points", "Load") var load_button = load_points
@export_tool_button("Clear points", "Remove") var clear_button = clear_points


func clear_points() -> void:
	mesh = null


func load_points() -> void:
	var file := FileAccess.open(ply_path, FileAccess.READ)
	if file == null:
		push_error("Could not open %s" % ply_path)
		return

	var rng := RandomNumberGenerator.new()
	rng.seed = 12345  # fixed seed, so the same points survive each reload

	# Parse the ASCII PLY: skip the header, then read "x y z" lines.
	var verts := PackedVector3Array()
	var in_header := true
	while not file.eof_reached():
		var line := file.get_line()
		if in_header:
			if line.begins_with("end_header"):
				in_header = false
			continue
		var parts := line.split(" ", false)
		if parts.size() < 3:
			continue
		var p := Vector3(float(parts[0]), float(parts[1]), float(parts[2]))
		if absf(p.x) > max_abs_position or absf(p.y) > max_abs_position or absf(p.z) > max_abs_position:
			continue
		if rng.randf() > keep_fraction:
			continue
		verts.append(p)

	if verts.is_empty():
		push_error("No points found in %s" % ply_path)
		return

	var before := verts.size()
	verts = prune_outliers(verts)
	print("Pruned %d outliers" % (before - verts.size()))

	# Colour by height (blue = low, red = high).
	var min_y := INF
	var max_y := -INF
	for v in verts:
		min_y = minf(min_y, v.y)
		max_y = maxf(max_y, v.y)
	var span := maxf(max_y - min_y, 0.0001)

	var colors := PackedColorArray()
	colors.resize(verts.size())
	for i in verts.size():
		var t := (verts[i].y - min_y) / span
		colors[i] = Color.from_hsv(0.66 * (1.0 - t), 1.0, 1.0)

	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_COLOR] = colors

	var array_mesh := ArrayMesh.new()
	array_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, arrays)

	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.vertex_color_use_as_albedo = true
	mat.use_point_size = true
	mat.point_size = point_size
	array_mesh.surface_set_material(0, mat)

	mesh = array_mesh
	print("Loaded %d points" % verts.size())

	print("y range: %f .. %f" % [min_y, max_y])


func prune_outliers(verts: PackedVector3Array, lo := 0.01, hi := 0.99, margin := 0.5) -> PackedVector3Array:
	var n := verts.size()
	var xs := PackedFloat32Array()
	var ys := PackedFloat32Array()
	var zs := PackedFloat32Array()
	for v in verts:
		xs.append(v.x)
		ys.append(v.y)
		zs.append(v.z)
	xs.sort()
	ys.sort()
	zs.sort()

	var i0 := int(n * lo)
	var i1 := mini(int(n * hi), n - 1)
	var min_v := Vector3(xs[i0], ys[i0], zs[i0])
	var max_v := Vector3(xs[i1], ys[i1], zs[i1])

	# Pad the core box so real points near the edges survive.
	var pad := (max_v - min_v) * margin
	min_v -= pad
	max_v += pad

	var out := PackedVector3Array()
	for v in verts:
		if v.x >= min_v.x and v.x <= max_v.x \
		and v.y >= min_v.y and v.y <= max_v.y \
		and v.z >= min_v.z and v.z <= max_v.z:
			out.append(v)
	return out
