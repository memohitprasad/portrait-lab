# Run with Blender in a disposable session after installing the ZIP.
from pathlib import Path
import bpy

scene = bpy.context.scene
options = scene.portrait_lab
options.front = str(Path(__file__).resolve().parents[1] / "docs" / "sample-views.png")
options.strip = True
options.resolution = "1024"

for full in (False, True):
    options.full_body = options.hair = full
    options.physics = options.eyes = True
    assert bpy.ops.portrait_lab.generate() == {"FINISHED"}
    mesh = bpy.context.object
    assert mesh["portrait_views"] == 3
    assert len(mesh.children) == 2
    assert len(mesh.data.shape_keys.key_blocks) == 8
    assert mesh.data.uv_layers.get("Portrait")
    assert not mesh.data.validate()
    if full:
        assert mesh.particle_systems[0].use_hair_dynamics
        scene.frame_set(2)
    print("Generated", len(mesh.data.vertices), "vertices")
assert sum(bool(i.packed_file) for i in bpy.data.images if i.name.startswith("PL")) >= 4
print("Portrait Lab smoke test passed")
