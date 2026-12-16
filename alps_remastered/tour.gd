extends Node3D
## Track inspection camera. Uses exported cross sections rather than assumed world axes.

const SHOTS := [441.0, 420.0, 409.0, 454.0, 395.0]
const MODELS := ["Pass", "Before", "Alps"]
var routes: Dictionary
var model: Node3D
var mode := 0
var branch := false
var station := 441.0
var step_count := 4
var direction := -1
var travel := false
var shot := 0
var yaw := 0.0
var pitch := 0.0
var height := 2.25
var path := PackedVector3Array()
var lengths := PackedFloat32Array()
var camera := Camera3D.new()
var hud := CanvasLayer.new()
var title := Label.new()
var detail := Label.new()
var progress := ProgressBar.new()
var env := Environment.new()


func vector(a: Array) -> Vector3:
	return Vector3(a[0], a[1], a[2])


func _ready() -> void:
	routes = JSON.parse_string(FileAccess.get_file_as_string("res://routes.json"))
	step_count = routes.steps
	add_child(camera)
	camera.fov = 54.0
	camera.far = 3600.0
	camera.near = 0.08
	var world := WorldEnvironment.new()
	add_child(world)
	world.environment = env
	env.background_mode = Environment.BG_SKY
	env.sky = Sky.new()
	var sky := ProceduralSkyMaterial.new()
	sky.sky_top_color = Color("4576af")
	sky.sky_horizon_color = Color("d3e0ea")
	sky.ground_horizon_color = sky.sky_horizon_color
	env.sky.sky_material = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("c3d9fa")
	env.ambient_light_energy = 0.62
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.fog_enabled = true
	env.fog_light_color = Color("c6d5ed")
	env.fog_density = 0.0011
	var sun := DirectionalLight3D.new()
	add_child(sun)
	sun.look_at(Vector3(0.63,-0.72,-0.49))
	sun.light_color = Color("ffe7cb")
	sun.light_energy = 1.75
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 310
	for pos in routes.lights:
		var lamp := OmniLight3D.new()
		add_child(lamp)
		lamp.position = vector(pos)
		lamp.light_color = Color("ffdcab")
		lamp.omni_range = 13
		lamp.light_energy = 5
		lamp.omni_attenuation = 0.85
	setup_hud()
	change_model(0)
	if "--verify" in OS.get_cmdline_user_args():
		verify.call_deferred()


func setup_hud() -> void:
	add_child(hud)
	var box := PanelContainer.new()
	hud.add_child(box)
	box.position = Vector2(32,32)
	var panel := StyleBoxFlat.new()
	panel.bg_color = Color("091524de")
	panel.set_content_margin_all(18)
	panel.border_width_left = 4
	panel.border_color = Color("fcab49")
	box.add_theme_stylebox_override("panel",panel)
	var col := VBoxContainer.new()
	box.add_child(col)
	title.add_theme_font_size_override("font_size",22)
	col.add_child(title)
	detail.add_theme_color_override("font_color",Color("c5d8ea"))
	col.add_child(detail)
	progress.custom_minimum_size = Vector2(340,5)
	progress.show_percentage = false
	col.add_child(progress)
	var help := Label.new()
	help.text = "   W / S   沿路移动     空格   巡航     R   掉头     拖动   环视     滚轮   高度     C   机位     1   样板     2   原版     3   全图     4   另一线路     H   隐藏   "
	help.add_theme_font_size_override("font_size",17)
	help.add_theme_stylebox_override("normal",panel)
	hud.add_child(help)
	help.set_anchors_and_offsets_preset(Control.PRESET_CENTER_BOTTOM)
	help.position.y -= 28


func change_model(next: int, other := false) -> void:
	var resource: String = "res://"+MODELS[next]+".glb"
	if not ResourceLoader.exists(resource):
		push_error("Missing imported GLB: "+resource)
		return
	if model == null or mode != next:
		if model != null:
			model.free()
		model = load(resource).instantiate()
		add_child(model)
	mode = next
	if branch != other:
		station = 1.0 if other else 441.0
		direction = 1 if other else -1
	branch = other
	travel = false
	var bounds: Array = routes.secondary.bounds if branch else routes.main.bounds
	path.clear()
	lengths.clear()
	var distance := 0.0
	for pair in bounds:
		var center := (vector(pair[0])+vector(pair[1]))*0.5
		if not path.is_empty():
			distance += path[-1].distance_to(center)
		path.append(center)
		lengths.append(distance)
	if mode != 2 and (station < 392 or station > 456):
		set_shot(0)
	if mode != 1 and not model.has_node("TrackCollision"):
		var body := StaticBody3D.new()
		body.name = "TrackCollision"
		model.add_child(body)
		add_road_collision(body,routes.main.bounds,mode==0)
		if mode == 2:
			add_road_collision(body,routes.secondary.bounds,false)
		for node in model.get_children():
			if node is MeshInstance3D and (node.name.begins_with("Armco") or node.name in ["Gallery_vault","Gallery_lining","Portal","Gallery_floor"]):
				var shape := CollisionShape3D.new()
				shape.shape = node.mesh.create_trimesh_shape()
				body.add_child(shape)
	update_view()


func add_road_collision(body: StaticBody3D, rows: Array, sample: bool) -> void:
	var faces := PackedVector3Array()
	var first := 352*step_count if sample else 0
	var last := 504*step_count if sample else rows.size()-1
	for i in range(first,last):
		var l := vector(rows[i][0])
		var r := vector(rows[i][1])
		var nl := vector(rows[i+1][0])
		var nr := vector(rows[i+1][1])
		faces.append_array(PackedVector3Array([r,nl,nr,r,l,nl]))
	var shape := ConcavePolygonShape3D.new()
	shape.set_faces(faces)
	var collider := CollisionShape3D.new()
	collider.shape = shape
	body.add_child(collider)


func at(s: float) -> Vector3:
	var i := clampf(s*step_count,0,path.size()-1)
	return path[int(i)].lerp(path[mini(int(i)+1,path.size()-1)],fmod(i,1))


func update_view() -> void:
	camera.position = at(station)+Vector3.UP*height
	var target := at(station+direction*3.25)-at(station)
	if target.length() < 0.05:
		target = at(station)-at(station-direction*2)
	camera.look_at(camera.position+target+Vector3.UP*.1)
	camera.rotate_y(yaw)
	camera.rotate_object_local(Vector3.RIGHT,pitch)
	var underground: bool = not branch and station>routes.entry and station<routes.exit
	env.ambient_light_energy = .23 if underground else .62
	var i := roundi(station*step_count)
	title.text = "ALPS   /   %s     RD%04d" % [["雪山样板","原版几何","28 号线" if branch else "全图主路"][mode],int(station)]
	detail.text = "%6.2f km    ·    高程 %.1f m    ·    %s" % [lengths[i]/1000,path[i].y,"巡航" if travel else "自由查看"]
	progress.value = 100*lengths[i]/lengths[-1] if mode==2 else (station-392)*100/64.0


func set_shot(index: int) -> void:
	shot = index
	station = SHOTS[shot]
	direction = -1 if station>=435 else 1
	height = 2.25
	pitch = 0
	yaw = 0
	travel = false


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and event.button_mask & MOUSE_BUTTON_MASK_LEFT:
		yaw -= event.relative.x*.004
		pitch = clampf(pitch-event.relative.y*.004,-1.3,1.3)
	if event is InputEventMouseButton and event.pressed:
		if event.button_index == MOUSE_BUTTON_WHEEL_UP:
			height = minf(height+.5,140)
		if event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			height = maxf(height-.5,1)
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_1: change_model(0)
			KEY_2: change_model(1)
			KEY_3: change_model(2)
			KEY_4: change_model(2,true)
			KEY_C:
				if branch:
					change_model(2)
				set_shot((shot+1)%SHOTS.size())
			KEY_R:
				direction *= -1
				yaw = 0
				pitch = 0
			KEY_SPACE: travel = not travel
			KEY_H: hud.visible = not hud.visible


func _process(delta: float) -> void:
	var speed := int(Input.is_key_pressed(KEY_W))-int(Input.is_key_pressed(KEY_S))
	if speed:
		travel = false
	var move: float = delta*direction*(1 if travel else speed)*(14.0 if Input.is_key_pressed(KEY_SHIFT) else 2.5)
	var next := station+move
	station = clampf(next,0,(path.size()-1)/float(step_count)) if mode==2 else clampf(next,392,456)
	if station != next:
		travel = false
	update_view()


func verify() -> void:
	for i in [0,1,2,3]:
		change_model(mini(i,2),i==3)
		assert(mode == mini(i,2) and branch == (i==3))
		assert(model.get_child_count()>0)
		assert(camera.position.is_finite())
		assert(mode==1 or model.has_node("TrackCollision"))
		await get_tree().physics_frame
		var probes := 0
		if mode != 1:
			var state := get_world_3d().direct_space_state
			var first := 392*step_count if mode==0 else 0
			var last := 456*step_count if mode==0 else path.size()-1
			for k in range(first,last,step_count):
				var point := path[k].lerp(path[k+1],.39)
				var ray := PhysicsRayQueryParameters3D.create(point+Vector3.UP,point-Vector3.UP)
				var result := state.intersect_ray(ray)
				if result.is_empty() or point.distance_to(result.position)>.12:
					push_error("Road collision mismatch at sample %d" % k)
					get_tree().quit(1)
					return
				probes += 1
		print("Scene OK: ",MODELS[mode]," | ",path.size()," samples | ",probes," physics probes")
	get_tree().quit()
