# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolated CPU fitting process. Geometry in cm, Y up, Z toward viewer."""
import sys
from pathlib import Path
import json
import numpy as np
import OpenImageIO as oi

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat


def read_images(paths, strip):
    for path in paths:
        buf = oi.ImageBuf(path)
        if not buf.read():
            raise ValueError("Cannot read " + Path(path).name)
        buf = oi.ImageBufAlgo.reorient(buf)
        w, h = buf.spec().width, buf.spec().height
        if max(w, h) > 3200:
            k = 3200 / max(w, h)
            buf = oi.ImageBufAlgo.resize(buf, roi=oi.ROI(0, round(w*k), 0, round(h*k)))
        a = buf.get_pixels(oi.UINT8)
        if a.shape[2] < 3:
            a = np.repeat(a[:, :, :1], 3, axis=2)
        for img in np.array_split(a[:, :, :3], 3 if strip else 1, axis=1):
            yield np.ascontiguousarray(img)


def detect(paths, strip=False):
    opts = FaceLandmarkerOptions(base_options=BaseOptions(
        model_asset_buffer=(ROOT/'face_landmarker.task').read_bytes()), num_faces=2,
        min_face_detection_confidence=.35, min_face_presence_confidence=.45)
    results, skipped = [], []
    with FaceLandmarker.create_from_options(opts) as detector:
        for k, img in enumerate(read_images(paths, strip)):
            h, w, _ = img.shape
            r = detector.detect(Image(image_format=ImageFormat.SRGB, data=img))
            if len(r.face_landmarks) != 1:
                if not k:
                    raise ValueError("Use a clear front photo with exactly one visible face.")
                skipped.append(str(k+1))
                continue
            pts = np.array([(p.x*w, p.y*h, -p.z*w) for p in r.face_landmarks[0]])
            pts[:, 1] *= -1
            results.append((img, pts))
    return results, skipped


def similarity(p, q):
    a, b = p-p.mean(0), q-q.mean(0)
    u, s, v = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(u @ v))
    rot = (u * [1, 1, sign]) @ v
    scale = (s @ [1, 1, sign]) / np.sum(a*a)
    return rot, scale, q.mean(0) - p.mean(0) @ rot * scale


EYES = [33, 133, 263, 362]
ORIGIN = np.array([0., 73.36, 12.94])


def smooth(t):
    u = np.clip(t, 0., 1.)
    return u*u*(3.-2.*u)


def fuse(c, views):
    # Inverse weak perspective cameras. Depth predictions are a soft prior,
    # with observed image coordinates carrying most of the weight.
    rows, rhs, cameras = [], [], []
    for i, (image, pts) in enumerate(views):
        rot, scale, offset = similarity(c, pts[:468])
        if not i and abs(rot[0, 2]) > .42:
            raise ValueError('First view must be straight on. Move angled photos to the other slots.')
        normalized = (pts[:468]-offset)/scale
        confidence = np.array([1., 1., .18]) * (2.4 if not i else 1.)
        rows.append(rot * np.sqrt(confidence))
        rhs.append(normalized * np.sqrt(confidence))
        cameras.append((rot, scale, offset))
    A, b = np.hstack(rows), np.hstack(rhs)
    estimate = np.linalg.lstsq(A.T, b.T, rcond=None)[0].T
    # Suppress view-dependent silhouette drift with a robust residual pass.
    weights = 1/(1+((estimate@A-b)/.5)**2)
    ata = np.einsum('ij,nj,kj->nik', A, weights, A)
    atb = (weights*b)@A.T
    result = np.linalg.solve(ata, atb[..., None])[:, :, 0]
    return result-result[EYES].mean(0), cameras


def controls(p, c):
    # Map landmarks to anatomical surface controls, mirroring paired sites.
    pairs = [(10,251),(9,227),(168,136),(6,133),(195,5063),(5,201),
             (4,5054),(1,302),(2,317),(164,5342),(0,455),(13,474),
             (17,492),(18,724),(199,5162),(175,5171),(152,780),
             (33,21),(160,6),(159,0),(158,54),(133,66),(153,47),
             (145,44),(144,36),(70,3743),(105,224),(107,180),
             (48,336),(98,318),(37,456),(40,411),(61,403),(84,486),
             (181,480),(50,5323),(205,5287),(116,5327),(123,5176),
             (172,895),(136,737),(150,5297),(176,5222),(148,918),
             (127,5403),(162,5399),(67,5231),(103,5229)]
    out = []
    for i,j in pairs:
        out.append((i,j))
        if c[i,0] < -.01:
            ii = np.argmin(np.linalg.norm(c - c[i]*[-1,1,1], axis=1))
            jj = np.argmin(np.linalg.norm(p - p[j]*[-1,1,1], axis=1))
            out.append((ii,jj))
    return np.array(out).T


def warp(sites, delta, points, reg=.17):
    # Regularized polyharmonic spline with constant polynomial tail.
    def kernel(a):
        return np.linalg.norm(a[:,None,:] - sites, axis=2)
    n = len(sites)
    mat = np.ones((n+1,n+1))
    mat[:n,:n] = kernel(sites)-reg*np.eye(n)
    mat[n,n] = 0
    coeff = np.linalg.solve(mat, np.vstack((delta, np.zeros(delta.shape[1]))))
    return kernel(points)@coeff[:-1]+coeff[-1]


def fit(p, c, subject, strength):
    ids, mesh = controls(p,c)
    src = p[mesh]
    ref = c-c[EYES].mean(0)
    d = (subject[ids]-ref[ids])*[.78,.77,.67]
    # Use measured positions on high-confidence interior features.
    direct = subject[ids]+ORIGIN-src
    inside = (src[:,2]>12.6) & (src[:,1]>64) & (src[:,1]<77)
    d[inside,:2] = direct[inside,:2]*.91
    # Place the silhouette from image measurements rather than transferring
    # the canonical mask's unusually wide temple proportions.
    for i in (127,162,172,136,150,176,148):
        sel = (ids==i)|(ids==np.argmin(np.linalg.norm(c-c[i]*[-1,1,1],axis=1)))
        d[sel,0] = direct[sel,0]*.86
    d[ids==152,1] = direct[ids==152,1]*.87
    d[ids==13,1] = ((subject[13,1]+subject[14,1])*.5+73.36-66.89)*.93
    d[ids==13,2] = d[ids==0,2]
    d = np.clip(d, [-.85,-1.35,-.9],[.85,1.35,.9])
    bound = np.array([[x,y,z] for x in (-6,0,6) for y,z in
                      [(60,7),(72,0),(82,5),(83,11)]])
    sel = p[:,1]>58
    result = np.zeros_like(p)
    result[sel] = warp(np.vstack((src,bound)), np.vstack((d,np.zeros_like(bound))),p[sel])
    result *= (smooth((p[:,1]-58)/5)*smooth((p[:,2]+1)/8))[:,None]
    # Retain jaw volume between the jawline samples and the cheek.
    jaw = np.exp(-((p[:,1]-65.8)/3.)**2)*smooth((p[:,2]-4)/4)
    result[:,0] += .087*p[:,0]*jaw
    return p+strength*result, ids, mesh


def skin_tone(img, pts):
    h,w = img.shape[:2]
    r = max(2,int(abs(pts[263,0]-pts[33,0])*.055))
    patches = []
    for j in [50,280,205,425,151,108,337]:
        x,y = np.rint(pts[j,:2]*[1,-1]).astype(int)
        if r<x<w-r and r<y<h-r:
            patches.append(img[y-r:y+r,x-r:x+r].reshape(-1,3))
    if not patches:
        raise ValueError('Face too close to edge of photo')
    return np.median(np.vstack(patches), axis=0)


def project(p, fitted, views, cameras, ids, mesh):
    positions, weights = [], []
    x,y,z = p.T
    # Keep high-frequency detail from the same exposure around eyes and lips.
    side = smooth((abs(x)-4.)/2.6)
    for k, ((img,pts), (rot, scale, offset)) in enumerate(zip(views,cameras)):
        uv = (fitted-ORIGIN)@rot[:,:2]*scale
        anchors = (p[mesh,2] > 10.2) & (ids!=152)
        dest = pts[ids,:2].copy()
        dest[ids==13] = (pts[13,:2]+pts[14,:2])/2
        residual = dest[anchors]-uv[mesh[anchors]]
        uv += warp(p[mesh[anchors]],residual,p,reg=.10)
        positions.append(uv*[1,-1])
        if k == 0:
            weights.append(1.-side*.94)
        else:
            visible = smooth((np.sign(rot[0,2])*x-2.8)/2.8)
            weights.append(visible * (.05+.95*side)*min(1.,abs(rot[0,2])*2))
    return np.array(positions),np.array(weights)


def bake(p, fitted, f, tex, views, cameras, ids, mesh, size):
    # A second UV set magnifies the front of the MakeHuman head.
    atlas = (tex[:,:,[1,0]]-[.483168,.851])*[2.55,-3.18]+.5
    ok = np.all((atlas>.002)&(atlas<.998),axis=(1,2))
    ok &= np.all((p[f,1]>60)&(p[f,2]>3),axis=1)
    atlas[~ok] = .001
    used, idx = np.unique(f[ok],return_inverse=True)
    idx = idx.reshape(-1,4)
    xyz = p[used]
    local = np.searchsorted(used,mesh)
    valid = used[np.minimum(local,len(used)-1)]==mesh
    coords, weights = project(xyz,fitted[used],views,cameras,ids[valid],local[valid])
    x,y,z = xyz.T
    visibility = smooth((z-6.8)/3.9)*smooth((82-y)/3.1)*smooth((y-62.5)/1.7)
    # Suppress background spill below the jaw and on unobserved sides.
    visibility *= smooth((z-8.8)/2.4)+(1-smooth((z-8.8)/2.4))*smooth((y-66)/3)
    if len(views)==1:
        visibility *= smooth((z-9)/2.6)
    else:
        covered = np.max(weights[1:],axis=0)
        visibility *= np.maximum(smooth(covered/.3),smooth((z-9)/2.6))
    exposure = [skin_tone(img,pts) for img,pts in views]
    base = np.clip(exposure[0]*.96, 5, 250)
    out = np.full((size,size,3),base,dtype=np.uint8)
    pix = atlas[ok]*size-.5
    # Rasterize UV triangles, then sample photos in chunks.
    pixels, vertex, bary = [], [], []
    for tri in [[0,1,2],[0,2,3]]:
        for a, vi in zip(pix[:,tri],idx[:,tri]):
            low = np.ceil(a.min(0)).astype(int)
            high = np.floor(a.max(0)).astype(int)
            if np.any(high<low):
                continue
            e, g = a[1:]-a[0]
            det = e[0]*g[1]-e[1]*g[0]
            if abs(det)<1e-6:
                continue
            yy, xx = np.mgrid[low[1]:high[1]+1,low[0]:high[0]+1]
            dx,dy = xx-a[0,0], yy-a[0,1]
            b = (dx*g[1]-dy*g[0])/det
            d = (dy*e[0]-dx*e[1])/det
            sel = (b>=-1.e-5)&(d>=-1.e-5)&(b+d<=1.00001)
            if not sel.any():
                continue
            pixels.append((yy[sel]*size+xx[sel]).astype(np.int32))
            vertex.append(np.broadcast_to(vi,(len(pixels[-1]),3)))
            bary.append(np.stack([1-b[sel]-d[sel],b[sel],d[sel]],1).astype('f'))
    pixels,vertex,bary = map(np.concatenate,(pixels,vertex,bary))
    for start in range(0,len(pixels),80000):
        sl = slice(start,start+80000)
        v, bc = vertex[sl],bary[sl]
        value = np.zeros((len(v),3))
        total = np.zeros((len(v),1))
        for j,(im,_) in enumerate(views):
            h,w = im.shape[:2]
            u = np.einsum('ni,nij->nj',bc,coords[j,v])
            factor = (weights[j,v]*bc).sum(1)
            factor *= ((u[:,0]>=0)&(u[:,0]<w-1)&(u[:,1]>=0)&(u[:,1]<h-1))
            u = u.clip([0,0],[w-1.01,h-1.01])
            a,b = u.astype(int).T
            dx,dy = (u-u.astype(int)).T
            sample = (im[b,a]*(1-dx[:,None])+im[b,a+1]*dx[:,None])*(1-dy[:,None])
            sample += (im[b+1,a]*(1-dx[:,None])+im[b+1,a+1]*dx[:,None])*dy[:,None]
            value += sample*factor[:,None]*np.clip(exposure[0]/np.maximum(exposure[j],1),.75,1.3)
            total += factor[:,None]
        fade = (visibility[v]*bc).sum(1)[:,None]*smooth(total/.12)
        mixed = base+(value/np.maximum(total,.001)-base)*fade
        out.reshape(-1,3)[pixels[sl]] = np.clip(mixed,0,255)
    return out, atlas


def run(job):
    with np.load(ROOT/'human.npz') as asset:
        p,c,f,tex = [asset[key] for key in ('p','c','f','tex')]
    views, skipped = detect(job['photos'], job['strip'])
    subject,cameras = fuse(c,views)
    fitted,ids,mesh = fit(p,c,subject,job['strength'])
    skin, atlas = bake(p,fitted,f,tex,views,cameras,ids,mesh,job['size'])
    np.savez(job['result'],fitted=fitted,skin=skin,atlas=atlas,
             count=len(views),skipped=','.join(skipped))


if __name__ == '__main__':
    try:
        run(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')))
    except ValueError as e:
        sys.exit(str(e))
