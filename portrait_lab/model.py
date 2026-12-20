# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def mesh_object(col, label, points, faces, uvs):
    data = bpy.data.meshes.new(label)
    data.from_pydata(points.tolist(), [], faces.tolist())
    data.update()
    data.polygons.foreach_set("use_smooth", np.ones(len(faces),dtype=bool))
    for key, uv in uvs.items():
        layer = data.uv_layers.new(name=key)
        layer.uv.foreach_set('vector', np.ascontiguousarray(uv, dtype='f').ravel())
    obj = bpy.data.objects.new(label, data)
    col.objects.link(obj)
    return obj


def surface(label, color, roughness, pixels=None, uv='Portrait'):
    mat = bpy.data.materials.new(label)
    mat.diffuse_color = (*color,1)
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.get('Principled BSDF')
    bs.inputs['Roughness'].default_value = roughness
    bs.inputs['Base Color'].default_value = (*color,1)
    if pixels is not None:
        h,w,_ = pixels.shape
        img = bpy.data.images.new(label+' • Color', width=w, height=h, alpha=False)
        rgba = np.ones((h,w,4),dtype='f')
        rgba[:,:,:3] = pixels/255.
        img.pixels.foreach_set(rgba.ravel())
        img.update()
        img.pack()
        src = tree.nodes.new('ShaderNodeTexImage')
        src.image,src.location = img,(-530,300)
        layer = tree.nodes.new('ShaderNodeUVMap')
        layer.uv_map,layer.location = uv,(-760,300)
        tree.links.new(layer.outputs[0],src.inputs[0])
        tree.links.new(src.outputs[0],bs.inputs['Base Color'])
    return mat, bs


def skin_material(skin, pores):
    col = tuple((skin[0,0]/255.)**2.2)
    mat, bs = surface('PL • Skin', col, .51, skin)
    bs.inputs['Subsurface Weight'].default_value = .095
    bs.inputs['Subsurface Scale'].default_value = .001
    tree = mat.node_tree
    space = tree.nodes.new('ShaderNodeTexCoord')
    space.location = (-940,-110)
    grain = tree.nodes.new('ShaderNodeTexNoise')
    grain.location = (-705,-110)
    grain.inputs['Scale'].default_value = 1900
    grain.inputs['Detail'].default_value = 2.
    bump = tree.nodes.new('ShaderNodeBump')
    bump.location = (-375,-110)
    bump.inputs['Strength'].default_value = pores
    bump.inputs['Distance'].default_value = .000085
    tree.links.new(space.outputs['Object'],grain.inputs['Vector'])
    tree.links.new(grain.outputs['Fac'],bump.inputs['Height'])
    tree.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    return mat


def eye_material(opt):
    # Planar polar coordinates on each eye. Fibres use periodic radial noise.
    y,x = np.mgrid[-1:1:640j,-1:1:640j]
    r = np.hypot(x,y)*1.39/opt.iris_size
    t = np.arctan2(y,x)
    rng = np.random.default_rng(27)
    fibres = sum(np.sin(i*t+np.sin(r*9+i)*1.5+rng.uniform(0,6.28))
                 for i in (23,39,61,82,104,127,181,207,240,294))*.054
    color = np.sqrt(np.array(opt.iris_color))*255
    ring = .92+fibres+.1*np.sin(29*r+np.sin(14*t))
    iris = color*ring[:,:,None]
    iris += np.exp(-((r-.45)/.16)**2)[:,:,None]*[27,12,0]
    iris *= (1-.68*np.clip((r-.82)*8,0,1))[:,:,None]
    iris[r<opt.pupil] = [9,6,6]
    white = np.array([197,188,182]) - np.clip((r-1)*.57,0,1)[:,:,None]*[62,99,93]
    pixels = iris+(white-iris)*np.clip((r-.965)*17,0,1)[:,:,None]
    mat, bs = surface('PL • Iris and sclera',(.48,.41,.37),.27,
                      np.clip(pixels,0,255),'Eye')
    bs.inputs['Specular IOR Level'].default_value = .68
    bs.inputs['Coat Weight'].default_value = .65
    bs.inputs['Coat Roughness'].default_value = .075
    return mat


def eyes(col, parent, p, fitted, scale, opt):
    mat = eye_material(opt)
    rings, seg = 52, 96
    angles = np.linspace(0,np.pi,rings+1)[1:-1,None]
    phi = np.arange(seg)[None,:]*2*np.pi/seg
    axes = np.stack(np.broadcast_arrays(np.sin(angles)*np.cos(phi),
                        -np.cos(angles), np.sin(angles)*np.sin(phi)),axis=-1).reshape(-1,3)
    # Tiny polar rings avoid a large texture seam.
    a = np.arange(len(axes)-seg)
    b = (a//seg)*seg+(a+1)%seg
    faces = np.stack([a,a+seg,b+seg,b],1)[:,::-1]
    uv = axes[:,[0,2]]*.498+.5
    for sign, label in [(-1,'R'),(1,'L')]:
        anchors = [0,1,41,44,6,54,36,47]
        if sign>0:
            anchors = [np.argmin(np.linalg.norm(p-p[i]*[-1,1,1],axis=1)) for i in anchors]
        center = fitted[anchors].mean(0)
        center[0] += sign*(-.165)
        center[1] -= .045
        center[2] -= 1.535-opt.eye_depth*.1
        radius = 1.39
        sphere = axes.copy()
        sphere[:,1] -= .032*np.maximum(-axes[:,1],0)**23
        ob = mesh_object(col,'PL • Eye.'+label, sphere*radius*scale,faces,{'Eye':uv[faces]})
        ob.location = center[[0,2,1]]*[1,-1,1]*scale
        ob.parent = parent
        ob.data.materials.append(mat)
        # Close the poles with triangle fans.
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.holes_fill(bm,edges=[e for e in bm.edges if e.is_boundary],sides=0)
        bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
        bm.to_mesh(ob.data)
        bm.free()


def tint(obj, values, color, label, slot):
    # Interpolate a rest-space distance field to keep smooth edges under subdivision.
    attr = obj.data.attributes.new(label,'FLOAT','POINT')
    attr.data.foreach_set('value',np.ascontiguousarray(values,dtype='f'))
    tree = obj.data.materials[0].node_tree
    bs = tree.nodes.get('Principled BSDF')
    target = bs.inputs['Base Color']
    old = target.links[0].from_socket
    layer = tree.nodes.new('ShaderNodeAttribute')
    layer.attribute_name = label
    layer.location = (-790+slot*380,630)
    mask = tree.nodes.new('ShaderNodeMath')
    mask.operation = 'MULTIPLY_ADD'
    mask.use_clamp = True
    mask.inputs[1].default_value = 1.
    mask.inputs[2].default_value = .5
    mask.location = (-600+slot*380,630)
    tree.links.new(layer.outputs['Fac'],mask.inputs[0])
    mix = tree.nodes.new('ShaderNodeMixRGB')
    mix.label = label
    mix.inputs[2].default_value = (*color,1.)
    mix.location = (-180+slot*220,320)
    tree.links.new(mask.outputs[0],mix.inputs[0])
    tree.links.new(old,mix.inputs[1])
    tree.links.new(mix.outputs[0],target)
    bs.location.x = 320
    tree.nodes.get('Material Output').location.x = 690


def hair(context, obj, base, opt):
    x,y,z = base.T
    edge = 69.2+np.clip((z-1)*.93,0,9.7)+np.clip((abs(x)-4)*.95,0,2.8)
    keep = (y>edge)&(y>68)&(abs(x)<7.24)
    tint(obj, np.minimum(y-edge-.55, (7.15-abs(x))*2)*.66, opt.hair_color, 'Scalp shade', 1)
    group = obj.vertex_groups.new(name='PL • Scalp')
    group.add(np.flatnonzero(keep).tolist(),1.,'REPLACE')
    mat,_ = surface('PL • Hair',tuple(opt.hair_color),.38)
    obj.data.materials.append(mat)
    bpy.ops.object.particle_system_add()
    sys = obj.particle_systems[-1]
    sys.name = 'PL • Crop'
    sys.vertex_group_density = group.name
    cfg = sys.settings
    cfg.name = 'PL • Strands'
    cfg.type = 'HAIR'
    cfg.count = 4100
    cfg.hair_length = opt.length*.001
    cfg.hair_step = 4
    cfg.use_advanced_hair = True
    cfg.material = len(obj.data.materials)
    cfg.child_type = 'INTERPOLATED'
    cfg.child_percent = 5
    cfg.rendered_child_count = 24
    cfg.clump_factor = .18
    cfg.roughness_1 = .0006
    cfg.roughness_endpoint = .0006
    cfg.radius_scale = .00009
    cfg.root_radius = .77
    cfg.tip_radius = .1
    cfg.use_hair_bspline = True
    sys.use_hair_dynamics = opt.physics
    if opt.physics:
        sys.point_cache.frame_start = context.scene.frame_start
        sys.point_cache.frame_end = context.scene.frame_end


def sculpt_controls(obj, base, points, scale):
    x,y,z = base.T
    cheek = np.exp(-((abs(x)-4.6)/1.8)**2-((y-70.4)/1.9)**2-((z-12.)/3.4)**2)
    jaw = np.exp(-((y-66.)/3.3)**2-((z-9)/6.)**2)
    chin = np.exp(-(x/2.6)**2-((y-63.7)/1.6)**2-((z-13)/3.)**2)
    nose = np.exp(-(x/1.45)**2-((y-70.3)/1.5)**2-((z-15.7)/1.7)**2)
    lips = np.exp(-(x/2.)**2-((y-66.9)/.82)**2-((z-14.8)/1.15)**2)
    obj.shape_key_add(name='Basis')
    for name,axis,amount in [('Jaw width',0,.14*x*jaw),
                             ('Cheek volume',1,-.56*cheek),
                             ('Chin length',2,-.60*chin),
                             ('Chin projection',1,-.57*chin),
                             ('Nose projection',1,-.57*nose),
                             ('Nose width',0,.46*x*nose),
                             ('Lip fullness',1,-.3*lips)]:
        key = obj.shape_key_add(name=name,from_mix=False)
        key.slider_min = -1.
        coords = points.copy()
        coords[:,axis] += amount*scale
        key.data.foreach_set('co',coords.astype('f').ravel())


def assemble(context, opt, result, col):
    with np.load(ROOT/'human.npz') as asset:
        p, forms, f, tex = [asset[key] for key in ('p','forms','f','tex')]
    fit = result['fitted']
    t,m = opt.frame,opt.muscle
    body = (1-m)*((1-t)*forms[0]+t*forms[1])+m*((1-t)*forms[2]+t*forms[3])
    # Blend the neck at a common eye height. The face stays independent of body preset.
    body[:,1:] += p[0,1:]-body[0,1:]
    w = np.clip((p[:,1]-53)/9,0,1)[:,None]
    w = w*w*(3-2*w)
    final = body*(1-w)+fit*w
    if opt.full_body:
        keep = np.ones(len(f),bool)
        scale = opt.height*.01/np.ptp(final[:,1])
    else:
        keep = (p[f,1].mean(1)>50)
        scale = .01
    ids, reduced = np.unique(f[keep],return_inverse=True)
    reduced = reduced.reshape(-1,4)
    base = p[ids]
    shift = np.array([0,final[ids,1].min(),4.5])
    points = (final[ids]-shift)[:,[0,2,1]]*[1,-1,1]*scale
    if not opt.full_body:
        # Level the open shoulder cut to form a bust.
        edges = np.sort(np.stack([reduced,np.roll(reduced,1,axis=1)],2).reshape(-1,2),axis=1)
        edges, counts = np.unique(edges,axis=0,return_counts=True)
        points[np.unique(edges[counts==1]),2] = 0.
    obj = mesh_object(col, opt.title.strip() or 'Portrait',points,reduced,
                      {'Body':tex[keep], 'Portrait':result['atlas'][keep]})
    obj.data.uv_layers.active_index = 1
    obj.location = context.scene.cursor.location
    obj.data.materials.append(skin_material(result['skin'],opt.pores))
    x,y,z = base.T
    collar = 57.9 + .034*np.minimum(x*x,80) - .19*(z-4)
    tint(obj, np.minimum(collar-y, 43-abs(x))*13, (.026,.037,.052), 'Graphite suit', 0)
    sculpt_controls(obj,base,points,scale)
    sub = obj.modifiers.new('Portrait • Smooth surface','SUBSURF')
    sub.levels,sub.render_levels = 1,2
    obj['portrait_views'] = int(result['count'])
    obj['portrait_version'] = '0.1.0'
    for old in context.selected_objects:
        old.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    if opt.eyes:
        eyes(col,obj,p,final-shift,scale,opt)
    if opt.hair:
        hair(context,obj,base,opt)
    return obj
