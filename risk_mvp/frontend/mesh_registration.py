"""Fit a local mesh asset to measured RGB-D views in world metres."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from risk_mvp.frontend import api, depth_obs as D
from risk_mvp.frontend.multiview_geometry import DEPTH_CLEARANCE_M, TABLE_Z, View, directions

def depth_silhouette_mesh(mesh):
    """Match the depth mask's height above the table, without capping the open cup."""
    vertices, faces, _ = trimesh.intersections.slice_faces_plane(
        mesh.vertices, mesh.faces, [0, 0, 1], [0, 0, TABLE_Z + DEPTH_CLEARANCE_M])
    clipped = trimesh.Trimesh(vertices, faces, process=False)
    if not len(clipped.faces):
        raise ValueError('No mesh above the depth segmentation cutoff')
    return clipped


def fit_asset(root, out, cameras, asset, *, images=None):
    from risk_mvp.frontend.mesh_asset import metric_scale, resolve_asset
    path = resolve_asset(asset)
    if (out/'obs.npz').exists():
        raise SystemExit('输出目录已有抓取输入，请使用新目录')
    out.mkdir(parents=True, exist_ok=True)
    units = metric_scale(path)
    # The open cupcake liner is standing on its base. The OBJ uses +Z up.
    upright = path.stem.casefold() == 'cupcake_box' and path.suffix.lower() == '.obj' and units is not None
    if images is None:
        images, _ = D.read_capture(root/'capture', cameras)
    views = [View(root, n, cameras[n], images[n]) for n in cameras]
    mesh = trimesh.load(path, force='mesh', process=False, skip_materials=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f'Expected a triangle mesh: {path}')
    mesh.remove_unreferenced_vertices()
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or min(mesh.extents) <= 0 or mesh.area <= 0:
        raise ValueError(f'Invalid triangle mesh: {path}')
    origin = mesh.bounds.mean(0)
    length = max(mesh.extents)
    vertices = (mesh.vertices-origin)/length
    # Uniform surface samples avoid over-weighting finely tessellated parts.
    rng = np.random.default_rng(42)
    faces = rng.choice(len(mesh.faces), 12000, p=mesh.area_faces/mesh.area)
    weights = rng.dirichlet([1.,1.,1.], len(faces))
    surface = np.einsum('ij,ijk->ik', weights, vertices[mesh.faces[faces]])
    tree = cKDTree(surface)
    outline = surface[:900]
    clouds = []
    for view in views:
        pts = view.p + view.rays*view.depth[:,None]
        pts = pts[(pts[:,2] > TABLE_Z+.002) & (pts[:,2] < TABLE_Z+.30)]
        if len(pts) < 80:
            raise ValueError(f'{view.name}: too few object depths')
        clouds.append(pts)
    measured = np.vstack([c[np.linspace(0,len(c)-1,120,dtype=int)] for c in clouds])
    height = np.percentile(measured[:,2], 99)-TABLE_Z
    xy = np.median(measured[:,:2], axis=0)
    scale0 = np.clip(max(height, np.ptp(np.percentile(measured,[2,98],axis=0),axis=0).max()), .018, .28)

    if upright:
        scale_z_min = units*(mesh.bounds[0, 2]-origin[2])
        # A frame edge is not an observed silhouette edge. Keep a fixed set
        # of support directions whose extrema are inside the captured image.
        visible = []
        for v in views:
            y, x = np.nonzero(v.mask)
            h, w = v.mask.shape
            hull = cv2.convexHull(np.column_stack((x,y)).astype(np.int32)).reshape(-1,2)
            extrema = hull[np.argmax(hull @ directions[:,::2], axis=0)]
            visible.append((extrema > 1).all(1) & (extrema < [w-2,h-2]).all(1))

    def transform(x):
        if upright:
            return Rotation.from_euler('z', x[0]).as_matrix(), length*units, np.r_[x[1:3], TABLE_Z-scale_z_min]
        rot = Rotation.from_rotvec(x[:3]).as_matrix()
        scale = length*units if units is not None else np.exp(x[5])
        tr = np.r_[x[3:5], TABLE_Z-scale*np.min(outline @ rot[2])]
        return rot, scale, tr

    def residual(x):
        rot, scale, tr = transform(x)
        posed = outline @ rot.T * scale + tr
        pieces = []
        for i, v in enumerate(views):
            support = (v.project(posed) @ directions[:,::2]).max(axis=0)
            error = (support-v.support[::2])/3.
            pieces.append(error[visible[i]] if upright else error)
        # Distance from each measured point to the transformed prior, in metres.
        dist = tree.query((measured-tr) @ rot / scale)[0]*scale
        return np.concatenate([*pieces, dist/.005, [(posed[:,2].max()-TABLE_Z-height)/.004]])

    seeds = [np.r_[r, xy, np.log(scale0)] for r in Rotation.create_group('O').as_rotvec()]
    lower = np.r_[[-np.inf]*3, xy-.15, np.log(.012)]
    upper = np.r_[[np.inf]*3, xy+.15, np.log(.35)]
    if units is not None:
        # Use an exact rigid transform when the physical units are known.
        seeds = [x[:5] for x in seeds]
        lower, upper = lower[:5], upper[:5]
    if upright:
        seeds = [np.r_[yaw, xy] for yaw in np.linspace(0, 2*np.pi, 8, endpoint=False)]
        lower, upper = lower[2:5], upper[2:5]
    seeds.sort(key=lambda x: np.mean(np.abs(residual(x))))
    results = [least_squares(residual, x, bounds=(lower,upper), loss='soft_l1',
                             x_scale='jac', max_nfev=100) for x in seeds[:4]]
    result = min(results, key=lambda r:r.cost)
    rot, scale, tr = transform(result.x)
    tr[2] = TABLE_Z-scale*np.min(vertices @ rot[2])
    world = vertices @ rot.T * scale + tr
    mesh.vertices = world
    depth_mask = D.mask_directory(root).name == 'depth_masks'
    # Only use the clipped surface for scoring. Retain the full grasp geometry.
    silhouette = depth_silhouette_mesh(mesh) if upright and depth_mask else mesh
    scores = {}
    for v, cloud in zip(views, clouds):
        if np.min((world-v.p) @ v.R[:,2]) <= 0:
            raise ValueError(f'{v.name}: mesh behind camera')
        pixels = np.rint(v.project(silhouette.vertices)).astype(np.int32)
        mask = np.zeros_like(v.mask)
        for triangle in pixels[silhouette.faces]:
            cv2.fillConvexPoly(mask, triangle, 255)
        iou = np.count_nonzero(mask & v.mask)/np.count_nonzero(mask | v.mask)
        errors = tree.query((cloud-tr) @ rot / scale)[0]*scale*1000
        scores[v.name] = dict(iou=float(iou), median_surface_mm=float(np.median(errors)),
                              p90_surface_mm=float(np.percentile(errors,90)))
        overlay = v.rgb.copy()
        for im, color in [(v.mask,(0,255,0)), (mask,(255,0,255))]:
            contours = cv2.findContours(im,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(overlay,contours,-1,color,2)
        cv2.imwrite(str(out/f'{v.name}.png'),overlay)
    center = mesh.bounds.mean(0)
    ok = bool(result.success and all(s['iou'] >= .5 and s['median_surface_mm'] <= 10 for s in scores.values()))
    report = dict(method='asset', camera_frames=list(cameras),
                  segmentation='depth' if depth_mask else 'sam',
                  asset=str(path), scale_locked=units is not None,
                  frame='world, metres', center=center.tolist(), size_m=mesh.extents.tolist(),
                  rotation=rot.tolist(), scale=scale/length, translation=(tr-rot@origin*scale/length).tolist(),
                  views=scores, accepted=ok)
    if upright:
        report['orientation_constraint'] = 'upright_z'
        if depth_mask:
            report['silhouette_clearance_m'] = DEPTH_CLEARANCE_M
    (out/'localization.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    trimesh.Trimesh(world, mesh.faces, process=False).export(out/'object_world.obj')
    print('资产配准', out, '中心 (m)', center, '尺寸 (m)', mesh.extents, scores, flush=True)
    if not ok:
        raise SystemExit('配准未通过，保留网格和报告供检查，未生成抓取输入')
    points = surface @ rot.T * scale + tr
    indices = np.unique(np.r_[points.argmin(0),points.argmax(0)])
    extra = rng.choice(np.setdiff1d(np.arange(len(points)), indices), api.MAX_POINTS-len(indices), replace=False)
    np.savez_compressed(out/'obs.npz',center=center,points=points[np.r_[indices,extra]]-center,
                        height=mesh.extents[2])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('capture_root', type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--asset', required=True, type=Path)
    a = ap.parse_args()
    meta = json.loads((a.capture_root/'capture/capture.json').read_text())
    fit_asset(a.capture_root, a.out, meta.get('views') or D.views(), a.asset)
