"""Run with Blender --background --factory-startup --python tools/render.py -- Pass 442 420 ..."""
import json
from math import pi
from pathlib import Path
import sys
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
model, *views = sys.argv[sys.argv.index("--")+1:]
folder = ROOT/"alps_remastered"
output = ROOT/"previews"/"B2.3"
output.mkdir(exist_ok=True)
route = json.loads((folder/"routes.json").read_text())


def z_up(p):
    return Vector((p[0],-p[2],p[1]))


def at(s):
    a,b = route["main"]["bounds"][int(s*route["steps"])]
    return (z_up(a)+z_up(b))*.5


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(folder/(model+".glb")))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 8
scene.cycles.max_bounces = 4
scene.cycles.use_denoising = True
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.view_settings.look = "AgX - Medium High Contrast"
world = bpy.data.worlds.new("Alpine daylight")
scene.world = world
world.use_nodes = True
nodes = world.node_tree.nodes
sky = nodes.new("ShaderNodeTexSky")
sky.sun_elevation = .55
sky.sun_rotation = 2.4
sky.sun_disc = False
bg = nodes.get("Background")
bg.inputs["Strength"].default_value = .34
world.node_tree.links.new(sky.outputs["Color"],bg.inputs["Color"])
bpy.ops.object.light_add(type="SUN")
sun = bpy.context.object
sun.data.energy = 4.1
sun.data.angle = .048
sun.data.color = (1,.855,.68)
sun.rotation_euler = Vector((.63,.49,-.72)).to_track_quat("-Z","Y").to_euler()
for pt in route["lights"]:
    bpy.ops.object.light_add(type="POINT",location=z_up(pt))
    lamp = bpy.context.object.data
    lamp.energy = 510
    lamp.shadow_soft_size = 1.25
    lamp.color = (1,.76,.48)
bpy.ops.object.camera_add()
camera = bpy.context.object
scene.camera = camera
camera.data.lens = 22
camera.data.clip_end = 4000
if views == ["top"]:
    # The horizon is scenic background, not driveable terrain.
    for obj in scene.objects:
        if obj.name.startswith("Northern_range"):
            obj.hide_render = True
    corners = [obj.matrix_world @ Vector(p) for obj in scene.objects
               if obj.type=="MESH" and not obj.hide_render for p in obj.bound_box]
    lo = Vector([min(axis) for axis in zip(*corners)])
    hi = Vector([max(axis) for axis in zip(*corners)])
    camera.location = (lo+hi)*.5+Vector((0,0,1750))
    camera.rotation_euler = (0,0,-pi/2)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = (hi.y-lo.y)*1.06
    scene.render.resolution_x = 3200
    scene.render.resolution_y = int(3200*(hi.x-lo.x)/(hi.y-lo.y))+96
    scene.render.film_transparent = True
    scene.cycles.samples = 4
    scene.render.filepath = str(output/f"{model}_top.png")
    bpy.ops.render.render(write_still=True)
    views = []
for view in views:
    s = float(view)
    direction = -1 if s>=435 else 1
    camera.location = at(s)+Vector((0,0,2.25))
    target = at(s+3.25*direction)+Vector((0,0,2.35))
    camera.rotation_euler = (target-camera.location).to_track_quat("-Z","Y").to_euler()
    scene.view_settings.exposure = 1.3 if 414<s<432 else -.25
    scene.render.filepath = str(output/f"{model}_{view}.png")
    bpy.ops.render.render(write_still=True)
