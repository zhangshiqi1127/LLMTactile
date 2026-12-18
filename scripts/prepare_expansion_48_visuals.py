"""Prepare appearance-only visual candidates for the 48-object expansion.

Run with the project's Python. For the two projectSIM USD sources, install
usd-core separately and include its site-packages on PYTHONPATH. Original
assets are never changed. Lengths are provisional, not measured material data.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import trimesh

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'risk_mvp/assets/expansion_48'
OUT = ASSETS / 'visual_v1'
SELECTION = ROOT / 'docs/dataset_48_selection.json'

# Longest dimension in metres, chosen as plausible object sizes, not measurements.
TARGET = {'猕猴桃': .075, '番茄': .080, '彩椒': .090, '空薄塑料瓶': .200,
          '薄塑料餐盒': .1524, '薄塑料杯': .100, '空冰淇淋脆筒': .100,
          '木块': .145, '洗护瓶': .160, '笔筒': .100, '厨房海绵': .110,
          '天然沐浴海绵': .120, '杯子蛋糕': .090, '小毛绒兔': .130,
          '橡胶鸭': .090, '大果冻': .085}
TARGET_REASON = {'薄塑料餐盒': '缩放到常见 6 英寸餐盒的外宽；视觉形状仍为源模型',
                 '天然沐浴海绵': '按源作者记载的实物约 12 cm',
                 '木块': '缩放为约 14.5 cm 的较小木块；不再是原 YCB 实例尺寸'}
GENERATED = {'纸筒': 'paper_tube', '豆腐块': 'tofu_block', '软解压球': 'stress_ball'}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def texture(name: str) -> Image.Image:
    rng = np.random.default_rng({'paper_tube': 7, 'tofu_block': 11, 'stress_ball': 13}[name])
    h, w = 512, 1024
    if name == 'paper_tube':
        n = rng.normal(0, 6, (h, w, 1)); base = np.array([171, 130, 86])
        a = np.clip(base + n * np.array([1.0, .9, .72]), 0, 255).astype(np.uint8)
        im = Image.fromarray(a); d = ImageDraw.Draw(im, 'RGBA')
        for _ in range(2500):
            x, y = int(rng.integers(w)), int(rng.integers(h)); length = int(rng.integers(1, 12))
            shade = (105, 73, 43, int(rng.integers(15, 40))) if rng.random() < .55 else (227, 190, 138, 28)
            d.line((x, y, x + length, y + int(rng.integers(-1, 2))), fill=shade, width=1)
    elif name == 'tofu_block':
        noise = rng.normal(0, 2.2, (h, w, 1)); base = np.array([235, 229, 209])
        a = np.clip(base + noise * np.array([1., 1., .9]), 0, 255).astype(np.uint8)
        im = Image.fromarray(a); d = ImageDraw.Draw(im, 'RGBA')
        for _ in range(5500):
            x, y = int(rng.integers(w)), int(rng.integers(h)); r = int(rng.integers(1, 3))
            d.ellipse((x, y, x+r, y+r), fill=(156, 148, 124, int(rng.integers(8, 40))))
    else:
        n = rng.normal(0, 2.0, (h, w, 1)); base = np.array([63, 155, 184])
        im = Image.fromarray(np.clip(base + n, 0, 255).astype(np.uint8))
    return im


def cylinder_with_uv(radius_outer: float, radius_inner: float, height: float, image: Image.Image) -> trimesh.Trimesh:
    n = 128; vs = []; uv = []
    # Separate side and end strips, preserving the UV seam on the circular wrap.
    for r, z, v in [(radius_outer, -height/2, 0), (radius_outer, height/2, 1),
                    (radius_inner, -height/2, 0), (radius_inner, height/2, 1)]:
        for i in range(n+1):
            a = 2*math.pi*i/n; vs.append([r*math.cos(a), r*math.sin(a), z]); uv.append([i/n, v])
    f=[]; stride=n+1
    for i in range(n):
        ob, ot, ib, it = i, stride+i, 2*stride+i, 3*stride+i
        f.extend([[ob, ob+1, ot], [ob+1, ot+1, ot], [ib, it, ib+1], [ib+1, it, it+1],
                  [ot, ot+1, it], [ot+1, it+1, it], [ob, ib, ob+1], [ob+1, ib, ib+1]])
    m=trimesh.Trimesh(vertices=np.array(vs), faces=np.array(f), process=False)
    m.visual=trimesh.visual.TextureVisuals(uv=np.array(uv), material=trimesh.visual.material.PBRMaterial(baseColorTexture=image, baseColorFactor=[255,255,255,255], roughnessFactor=.9, metallicFactor=0.))
    return m


def box_with_uv(extents, image):
    b=trimesh.creation.box(extents=extents); v=b.vertices[b.faces].reshape(-1, 3); f=np.arange(len(v)).reshape(-1,3)
    normals=np.repeat(b.face_normals,3,axis=0); uv=[]
    for point, normal in zip(v,normals):
        k=int(np.argmax(np.abs(normal))); axes=[i for i in range(3) if i!=k]
        uv.append([point[axes[0]]/extents[axes[0]]+.5, point[axes[1]]/extents[axes[1]]+.5])
    m=trimesh.Trimesh(vertices=v, faces=f, process=False)
    m.visual=trimesh.visual.TextureVisuals(uv=np.array(uv), material=trimesh.visual.material.PBRMaterial(baseColorTexture=image, baseColorFactor=[255,255,255,255], roughnessFactor=.9, metallicFactor=0.))
    return m


def sphere_with_uv(radius, image):
    sphere=trimesh.creation.icosphere(subdivisions=4, radius=radius)
    v=sphere.vertices[sphere.faces].reshape(-1,3); f=np.arange(len(v)).reshape(-1,3)
    unit=v/radius; u=np.arctan2(unit[:,1],unit[:,0])/(2*np.pi)+.5; vv=np.arcsin(np.clip(unit[:,2],-1,1))/np.pi+.5
    uv=np.column_stack((u,vv))
    for tri in f:
        if np.ptp(uv[tri,0])>.5: uv[tri[uv[tri,0]<.5],0]+=1
    m=trimesh.Trimesh(vertices=v,faces=f,process=False)
    mat=trimesh.visual.material.PBRMaterial(baseColorTexture=image,baseColorFactor=[255,255,255,255],roughnessFactor=.85,metallicFactor=0.)
    m.visual=trimesh.visual.TextureVisuals(uv=uv,material=mat)
    return m


def generated(name):
    im=texture(name)
    if name=='paper_tube': m=cylinder_with_uv(.025,.0235,.100,im)
    elif name=='tofu_block': m=box_with_uv([.08,.07,.045],im)
    else: m=sphere_with_uv(.035,im)
    return trimesh.Scene(m),im


def usd_scene(path: Path, name: str):
    from pxr import Usd, UsdGeom, UsdShade
    stage=Usd.Stage.Open(str(path)); assert stage
    xforms=UsdGeom.XformCache(); scene=trimesh.Scene(); cache={}
    for prim in stage.Traverse():
        if prim.GetTypeName()!='Mesh' or UsdGeom.Imageable(prim).ComputePurpose()=='guide': continue
        if UsdGeom.Imageable(prim).ComputeVisibility()=='invisible': continue
        mesh=UsdGeom.Mesh(prim); points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
        counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),dtype=int)
        if not np.all(counts==3): raise ValueError(f'non-triangle mesh {prim.GetPath()}')
        inds=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=int)
        world=np.asarray(xforms.GetLocalToWorldTransform(prim),dtype=float).T
        xyz=trimesh.transform_points(points,world)[inds]; faces=np.arange(len(inds)).reshape(-1,3)
        m=trimesh.Trimesh(vertices=xyz,faces=faces,process=False)
        mat=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        matpath=str(mat.GetPath()) if mat else ''
        uvvar=UsdGeom.PrimvarsAPI(prim).GetPrimvar('st')
        if name=='金属文具盒' and ('ReferencePencilCaseLid' in matpath or 'Material_001' in matpath):
            fn='pencil_case_reference_lid.png' if 'ReferencePencilCaseLid' in matpath else 'hinged_pencil_case_basecolor_texture0png.png'
            imgpath=path.parent/'textures'/fn
            if fn not in cache: cache[fn]=Image.open(imgpath).convert('RGB')
            uv=np.asarray(uvvar.ComputeFlattened(),dtype=float)
            if uvvar.GetInterpolation()!='faceVarying': raise ValueError(f'Unexpected UV {prim.GetPath()}')
            m.visual=trimesh.visual.TextureVisuals(uv=uv,material=trimesh.visual.material.PBRMaterial(baseColorTexture=cache[fn], baseColorFactor=[255,255,255,255], roughnessFactor=.5, metallicFactor=0.))
        else:
            if name=='薄塑料餐盒': col=[228,237,238,150]  # translucent approximation; original USD retained
            else: col=[145,151,151,255]
            m.visual.vertex_colors=col
        scene.add_geometry(m,geom_name=str(prim.GetPath()))
    return scene, {'USD_up_axis':str(UsdGeom.GetStageUpAxis(stage)),
                   'USD_metres_per_unit':UsdGeom.GetStageMetersPerUnit(stage),
                   'visual_mesh_parts':len(scene.geometry),
                   'conversion':'USD visual triangle meshes flattened to GLB; joints and PhysX collision not transferred'}


def wafer_scene():
    path=ASSETS/'grab3d/milkshake-glass/derived_wafer_partial.glb'
    scene=trimesh.load(path,force='scene',process=False)
    m=scene.to_geometry(); v=np.asarray(m.vertices); center=v.mean(axis=0)
    _,basis=np.linalg.eigh(np.cov(v.T)); factors=np.diag([1.6,1.6,1.0]); linear=basis@factors@basis.T
    transform=np.eye(4);transform[:3,:3]=linear;transform[:3,3]=center-linear@center
    scene.apply_transform(transform)
    return scene, {'source':str(path.relative_to(ROOT)), 'cross_section_scale':1.6,
                   'length_scale':1.0, 'cross_section_before_mm':10.4,
                   'note':'以主方向增加横截面尺寸；源模型是低多边形装饰、未闭合'}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    selection=json.loads(SELECTION.read_text())['objects']; report=[]
    yup=np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]],dtype=float)
    for ix,item in enumerate(selection,1):
        name=item['name']; src=ROOT/item['geometry_path']; d=OUT/f'{ix:02d}';d.mkdir(exist_ok=True)
        extra={}; img=None
        if name in GENERATED:
            scene,img=generated(GENERATED[name]);extra={'source':'项目生成','appearance':'程序生成颜色与细微纹理；尺寸为暂定原型'}; up='z'
        elif name=='粗蛋卷': scene,extra=wafer_scene();up='y'
        elif src.suffix.lower()=='.usd': scene,extra=usd_scene(src,name);up='z'
        else:
            scene=trimesh.load(src,force='scene',process=False);up='y' if src.suffix.lower()=='.glb' else 'z'
        if up=='y':scene.apply_transform(yup)
        before=scene.extents.copy();scale=TARGET.get(name,float(max(before)))/float(max(before))
        if not np.isfinite(scale) or scale<=0:raise ValueError(name)
        scene.apply_scale(scale)
        # Centre the object in XY and put its lowest point at Z=0.
        bounds=scene.bounds;translation=np.array([-(bounds[0,0]+bounds[1,0])/2, -(bounds[0,1]+bounds[1,1])/2, -bounds[0,2]])
        scene.apply_translation(translation)
        path=d/'visual.glb';scene.export(path)
        if img is not None: img.save(d/'appearance_texture.png')
        record={'slot':ix,'name':name,'category':item['category'], 'input':extra.get('source', item['geometry_path']) if name=='粗蛋卷' else item['geometry_path'],
                'visual_file':str(path.relative_to(ROOT)), 'size_xyz_mm':np.round(scene.extents*1000,2).tolist(),
                'scale':float(scale),'target_reason':TARGET_REASON.get(name,'参考常见实物的暂定尺寸' if name in TARGET else '保留原尺寸；单位未实测的几何原型除外'),
                'orientation':'Z-up；底部位于 z=0','original_up':up,'sha256':digest(path),'details':extra,
                'warning':'仅视觉外观和尺寸，物理、抓取与损伤尚未验证'}
        (d/'metadata.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        report.append(record);print(ix,name,record['size_xyz_mm'],flush=True)
    (OUT/'manifest.json').write_text(json.dumps({'objects':report},ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
