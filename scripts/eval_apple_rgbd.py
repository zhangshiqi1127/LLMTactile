"""Offline wrist 1+3 evaluation. Only scoring reads the third view or previous SAM labels."""
from pathlib import Path
import json
import sys
import time

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risk_mvp.frontend import depth_obs as D
from risk_mvp.frontend.mesh_registration import fit_asset
from risk_mvp.frontend.multiview_geometry import TABLE_Z, View

OUT = ROOT/'outputs/apple_offline'
ASSET = Path('/home/amax/下载/asset_apple/apple.obj')
FIT = ['wrist_1', 'wrist_3']
TEST = 'wrist_2'


def segment(image, camera):
    depth, K = image
    xyz = D.backproject(depth, K, *D.cam_pose(camera))
    roi = (abs(xyz[:, :2]-[-.42,-.2]).max(1) < .18)
    table = roi & (abs(xyz[:, 2]-TABLE_Z) < .015)
    floor = np.median(xyz[table, 2]) if table.sum() > 500 else TABLE_Z
    binary = np.zeros(depth.shape, np.uint8)
    binary[(depth > .05) & (depth < 3)] = 255*(roi & (xyz[:,2] > floor+.012) & (xyz[:,2] < TABLE_Z+.21))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((9,9), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    ids = [i for i, (_, _, w, h, area) in enumerate(stats[1:], 1)
           if 500 <= area <= .58*binary.size and min(w,h) >= 12]
    if len(ids) != 1:
        raise ValueError(f'expected one depth component, found {len(ids)}')
    return np.uint8(labels == ids[0])*255


def fit(root, out, cams):
    inputs = {k:cams[k] for k in FIT}
    images, _ = D.read_capture(root/'capture', inputs)
    (out/'sam').mkdir(parents=True, exist_ok=True)  # View expects masks here, all synthesized from depth.
    for k in FIT:
        if not cv2.imwrite(str(out/'sam'/f'{k}_mask.png'), segment(images[k], inputs[k])):
            raise IOError(k)
    if not (out/'capture').exists():
        (out/'capture').symlink_to(root/'capture', target_is_directory=True)
    if not (out/'localization.json').exists():
        fit_asset(out, out, inputs, ASSET, images=images)
    return json.loads((out/'localization.json').read_text()), [View(out,k,inputs[k],images[k]) for k in FIT]


def cases():
    for root in sorted((ROOT/'runs/real_A/relocalized').glob('apple_*')):
        cams = json.loads((root/'capture/capture.json').read_text())['views']
        out = OUT/root.name
        yield root, out, cams, *fit(root, out, cams)


def sample(im, xy):
    return cv2.remap(im, xy.astype(np.float32).reshape(-1,1,2), None, cv2.INTER_LINEAR).reshape(-1,3)


def features(bgr):
    b,g,r = np.moveaxis(bgr.astype(float),-1,0)
    return np.column_stack([(r-g)/(r+g+20), (r-b)/(r+b+20), (r+g+b)/3])


def textures(mesh):
    # Transfer the UV texture to a deterministic, area-uniform subset of the surface.
    rng = np.random.default_rng(17)
    ids = rng.choice(len(mesh.faces), 4800, p=mesh.area_faces/mesh.area)
    tri = mesh.faces[ids]
    bary = rng.dirichlet([1,1,1], len(ids))
    points = np.einsum('ij,ijk->ik',bary,mesh.vertices[tri])
    uv = np.einsum('ij,ijk->ik',bary,mesh.visual.uv[tri])
    tex = np.asarray(mesh.visual.material.image.convert('RGB'))[:,:,::-1]
    uv[:,1] = 1-uv[:,1]
    expected = features(sample(cv2.GaussianBlur(tex,(0,0),5),uv*(np.array(tex.shape[1::-1])-1)))
    return points, mesh.face_normals[ids], expected


def prepare(v):
    v.smooth = cv2.GaussianBlur(v.rgb,(0,0),1.6)
    v.inner = cv2.erode(v.mask,np.ones((7,7),np.uint8))
    cloud = v.p+v.depth[:,None]*v.rays
    v.cloud = cloud[(cloud[:,2] > TABLE_Z+.002) & (cloud[:,2] < TABLE_Z+.30)]
    return v


def correlation(v, world, normals, expected):
    # Facing-camera test excludes the silhouette and back side.
    ray = v.p-world
    front = np.einsum('ij,ij->i',normals,ray) > .38*np.linalg.norm(ray,axis=1)
    xy = v.project(world[front])
    use = cv2.remap(v.inner,xy.astype(np.float32).reshape(-1,1,2),None,cv2.INTER_NEAREST).ravel()>0
    if use.sum() < 100:
        return -1.
    a = features(sample(v.smooth,xy[use]))
    b = expected[front][use]
    a -= a.mean(0)
    b -= b.mean(0)
    return float(np.mean(np.sum(a*b,0)/np.sqrt((a*a).sum(0)*(b*b).sum(0)+1e-12)))


def refine(mesh, texture, pose, views, local=False):
    xyz, normals, expected = texture
    r0 = np.array(pose['rotation'])
    tr0 = np.array(pose['translation'])
    vertices = np.asarray(mesh.vertices)
    anchors = vertices[::12]
    cloud = np.vstack([v.cloud[::60] for v in views])
    tree = cKDTree(vertices[::4])

    def transform(x):
        r = r0@Rotation.from_euler('xyz',x,degrees=True).as_matrix()
        t = tr0.copy()
        t[2] = TABLE_Z-(anchors@r[2]).min()
        return r,t

    def cost(x):
        r,t = transform(x)
        color = np.mean([correlation(v, xyz@r.T+t, normals@r.T, expected) for v in views])
        d = tree.query((cloud-t)@r)[0]*1000
        return .045*np.mean(np.minimum(d,10))-color

    seeds = [[0.,0.,0.]] if local else [[0.,0.,yaw] for yaw in range(-180,180,15)]
    seeds.sort(key=cost)
    opts = [minimize(cost, x, method='Powell', bounds=[(-15,15),(-15,15),(x[2]-15,x[2]+15)],
                     options={'xtol':.2,'ftol':.0005,'maxiter':5}) for x in seeds[:2]]
    r,t = transform(min(opts,key=lambda s:s.fun).x)
    t[2] = TABLE_Z-(vertices@r[2]).min()
    world = vertices@r.T+t
    return dict(rotation=r.tolist(), translation=t.tolist(),
                center=((world.min(0)+world.max(0))/2).tolist())


def angle(a,b):
    return np.rad2deg(Rotation.from_matrix(np.array(a['rotation'])@np.array(b['rotation']).T).magnitude())


def score(mesh, texture, test, pose, ref):
    r,t = np.array(pose['rotation']),np.array(pose['translation'])
    world = mesh.vertices@r.T+t
    xy = np.rint(test.project(world)).astype(np.int32)
    mask = np.zeros_like(test.mask)
    for tri in xy[mesh.faces]:
        cv2.fillConvexPoly(mask,tri,255)
    iou = np.count_nonzero(mask & test.mask)/np.count_nonzero(mask | test.mask)
    err = cKDTree(world).query(test.cloud)[0]*1000
    xyz,normals,expected = texture
    rgb = correlation(test,xyz@r.T+t,normals@r.T,expected)
    stats = dict(center_mm=np.linalg.norm(np.subtract(pose['center'],ref['center']))*1000,
                 rotation_deg=angle(pose,ref), iou=iou, median_mm=np.median(err),
                 p90_mm=np.percentile(err,90), rgb_ncc=rgb)
    return stats,mask


def main():
    mesh=trimesh.load(ASSET, process=False)
    texture=textures(mesh)
    results={}
    panels=[]
    for root,out,cams,geo,views in cases():
        start=time.monotonic()
        prepared = [prepare(v) for v in views]
        refined=refine(mesh,texture,geo,prepared)
        refined['seconds']=time.monotonic()-start
        (out/'rgb_pose.json').write_text(json.dumps(refined,indent=2))
        local=refine(mesh,texture,geo,prepared,local=True)
        (out/'local_pose.json').write_text(json.dumps(local,indent=2))
        # The held-out view and SAM reference enter only here.
        ref=json.loads((root/'localization.json').read_text())
        images,_=D.read_capture(root/'capture',{TEST:cams[TEST]})
        test=prepare(View(root,TEST,cams[TEST],images[TEST]))
        row={}
        tiles=[]
        x,y,w,h=cv2.boundingRect(test.mask)
        for label,pose in [('3-view SAM',ref),('Depth',geo),('RGB global',refined),('RGB local',local)]:
            row[label],mask=score(mesh,texture,test,pose,ref)
            tile=test.rgb.copy()
            for m,color in [(test.mask,(65,245,120)),(mask,(235,82,237))]:
                cv2.drawContours(tile,cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,color,1,cv2.LINE_AA)
            cx,cy=x+w//2,y+h//2
            tile=cv2.resize(tile[cy-115:cy+115,cx-115:cx+115],(290,290))
            tile=cv2.copyMakeBorder(tile,32,0,0,0,cv2.BORDER_CONSTANT,value=(32,27,22))
            cv2.putText(tile,f"{label}   IoU {row[label]['iou']:.3f}",(10,22),cv2.FONT_HERSHEY_SIMPLEX,.56,(245,245,245),1,cv2.LINE_AA)
            tiles.append(tile)
        results[root.name]=row
        strip = np.hstack(tiles)
        cv2.putText(strip,root.name,(10,310),cv2.FONT_HERSHEY_SIMPLEX,.54,(255,255,255),1,cv2.LINE_AA)
        panels.append(strip)
        print(root.name, json.dumps(row['RGB local']), flush=True)
    (OUT/'metrics.json').write_text(json.dumps(results,indent=2))
    cv2.imwrite(str(OUT/'heldout.png'),np.vstack(panels))


if __name__ == '__main__':
    main()
