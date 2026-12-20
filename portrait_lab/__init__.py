# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
from bpy.props import BoolProperty, FloatProperty, FloatVectorProperty, StringProperty, EnumProperty
from pathlib import Path
import sys
import tempfile
import subprocess
import json
import numpy as np
from . import model


class PL_Settings(bpy.types.PropertyGroup):
    title: StringProperty(name="Name", default="Portrait")
    front: StringProperty(name="Front", subtype='FILE_PATH')
    angle1: StringProperty(name="Angle 1", subtype='FILE_PATH')
    angle2: StringProperty(name="Angle 2", subtype='FILE_PATH')
    angle3: StringProperty(name="Angle 3", subtype='FILE_PATH')
    angle4: StringProperty(name="Angle 4", subtype='FILE_PATH')
    strip: BoolProperty(name="Three photos in one strip", description="Split Front into three equal columns. Front view comes first")
    resolution: EnumProperty(name="Texture", items=[('1024','1K','Quick test'),('2048','2K','Standard'),('3072','3K','Fine detail')],default='2048')
    strength: FloatProperty(name="Face fit", default=1.,min=0.,max=1.,subtype='FACTOR')
    pores: FloatProperty(name="Pore bump", default=.16,min=0.,max=1.)
    full_body: BoolProperty(name="Full body")
    height: FloatProperty(name="Height (cm)", min=145,max=215,default=174)
    frame: FloatProperty(name="Frame",description="Blend adult female and male body shapes",min=0,max=1,default=.5)
    muscle: FloatProperty(name="Muscle",min=0,max=1,default=.25)
    eyes: BoolProperty(name="Separate eyes", default=True)
    iris_color: FloatVectorProperty(name="Iris",subtype='COLOR',min=0,max=1,default=(.125,.055,.021))
    iris_size: FloatProperty(name="Iris radius (cm)",min=.42,max=.72,default=.645)
    pupil: FloatProperty(name="Pupil ratio",min=.2,max=.82,default=.42)
    eye_depth: FloatProperty(name="Eye offset (mm)",min=-2.,max=2.,default=0.)
    hair: BoolProperty(name="Short hair")
    length: FloatProperty(name="Length (mm)",min=3,max=75,default=7)
    hair_color: FloatVectorProperty(name="Hair",subtype='COLOR',min=0,max=1,default=(.036,.017,.009))
    physics: BoolProperty(name="Hair dynamics",default=True)


def analyze(options, tmp):
    root = Path(__file__).resolve().parent
    py = Path(sys.prefix)/'bin'/'python.exe'
    if not py.exists():
        raise RuntimeError("Requires Blender 5.3 for Windows x64 with bundled Python")
    entries = [options.front]
    if not options.strip:
        entries.extend(p for p in (options.angle1,options.angle2,options.angle3,options.angle4) if p)
    if not options.front:
        raise ValueError('Choose a front portrait first')
    photos = [str(Path(bpy.path.abspath(p)).resolve()) for p in entries]
    if len(set(photos)) != len(photos):
        raise ValueError("Choose a different photo for each angle")
    for p in photos:
        if not Path(p).is_file():
            raise ValueError('Missing photo: '+Path(p).name)
    cfg = tmp/'settings.json'
    out = tmp/'portrait.npz'
    cfg.write_text(json.dumps(dict(photos=photos, strip=options.strip, strength=options.strength,
                                   result=str(out),size=int(options.resolution))),encoding='utf-8')
    proc = subprocess.run([str(py),'-I','-B',str(root/'worker.py'),str(cfg)],cwd=tmp,
                          capture_output=True,timeout=180,creationflags=subprocess.CREATE_NO_WINDOW)
    if proc.returncode or not out.exists():
        msg = proc.stderr.decode(errors='replace').strip()
        print(msg)
        raise RuntimeError(msg.splitlines()[-1][:220] if msg else 'Face analysis failed')
    return np.load(out,allow_pickle=False)


class PL_OT_generate(bpy.types.Operator):
    bl_idname = 'portrait_lab.generate'
    bl_label = 'Build Portrait'
    bl_description = 'Create a new collection at the 3D cursor. Processing may take several seconds'
    bl_options = {'REGISTER','UNDO'}

    @classmethod
    def poll(cls,context):
        return context.mode == 'OBJECT'

    def execute(self,context):
        opt = context.scene.portrait_lab
        col = None
        if context.window:
            context.window.cursor_set('WAIT')
        try:
            with tempfile.TemporaryDirectory(prefix='portrait_') as tmp:
                with analyze(opt,Path(tmp)) as result:
                    col = bpy.data.collections.new('Portrait Lab • '+opt.title)
                    context.scene.collection.children.link(col)
                    model.assemble(context,opt,result,col)
                    count, skipped = int(result['count']),str(result['skipped'])
        except Exception as exc:
            import traceback
            traceback.print_exc()
            if col is not None:
                for obj in list(col.objects):
                    bpy.data.objects.remove(obj,do_unlink=True)
                bpy.data.collections.remove(col)
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        finally:
            if context.window:
                context.window.cursor_set('DEFAULT')
        if skipped:
            self.report({'WARNING'},f'Built from {count} view(s). No single face in view(s) {skipped}')
        else:
            self.report({'INFO'},f'Built from {count} view(s). Frame Selected, then switch to Material Preview.')
        return {'FINISHED'}


class PL_PT_main(bpy.types.Panel):
    bl_label = 'Portrait Lab'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Portrait Lab'

    def draw(self,context):
        opt = context.scene.portrait_lab
        col = self.layout
        col.prop(opt,'title')
        box = col.box()
        box.label(text='01   Reference photos',icon='IMAGE_DATA')
        box.prop(opt,'front')
        box.prop(opt,'strip')
        if not opt.strip:
            box.label(text='Optional • turn 30–60° each way')
            for key in ('angle1','angle2','angle3','angle4'):
                box.prop(opt,key)
        else:
            box.label(text='Front first • three equal columns')
        box = col.box()
        box.label(text='02   Face and skin',icon='MESH_DATA')
        for key in ('strength','resolution','pores'):
            box.prop(opt,key)
        box = col.box()
        box.label(text='03   Character', icon='OUTLINER_OB_ARMATURE')
        for toggle,keys in [('eyes',('iris_color','iris_size','pupil','eye_depth')),
                            ('full_body',('height','frame','muscle')),
                            ('hair',('hair_color','length','physics'))]:
            box.prop(opt,toggle)
            if getattr(opt,toggle):
                for key in keys:
                    box.prop(opt,key)
        row = col.row()
        row.scale_y = 1.65
        row.operator('portrait_lab.generate',icon='ADD')
        col.label(text='New collection at 3D cursor')
        col.label(text='Local processing • Windows x64',icon='LOCKED')


classes = (PL_Settings, PL_OT_generate, PL_PT_main)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.portrait_lab = bpy.props.PointerProperty(type=PL_Settings)


def unregister():
    del bpy.types.Scene.portrait_lab
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
