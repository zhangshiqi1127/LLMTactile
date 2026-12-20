"""Class-independent tabletop localization from an aligned RGB-D capture.

Use the same world frame as real_ac. The object label is metadata, not a
classifier. With multiple separate objects specify the approximate world XY.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull
import trimesh

from risk_mvp.frontend import api, depth_obs as D, multiview_geometry as geometry, wrist_views
from risk_mvp.frontend.multiview_geometry import TABLE_Z, View

CHECKPOINT = Path(__file__).resolve().parents[2]/'.venv/sam_vit_b_01ec64.pth'


def depth_target(image, view, xy, name):
    depth, K = image
    h, w = depth.shape
    rows, cols = np.nonzero((depth > .05) & (depth < 3))
    pos, rot = D.cam_pose(view)
    xyz = D.backproject(depth, K, pos, rot)
    # Filter in world coordinates so the background beyond the table and
    # the camera mount do not become SAM prompts.
    center = np.asarray(xy if xy is not None else [-.42, -.2])
    delta = np.abs(xyz[:, :2]-center)
    roi = (delta.max(1) < (.13 if xy is not None else .18))
    on_table = roi & (np.abs(xyz[:, 2]-TABLE_Z) < .015)
    floor = float(np.median(xyz[on_table, 2])) if on_table.sum() > 500 else TABLE_Z
    keep = roi & (xyz[:, 2] > floor+geometry.DEPTH_CLEARANCE_M) & (xyz[:, 2] < TABLE_Z+.21)
    mask = np.zeros((h,w), np.uint8)
    mask[rows[keep], cols[keep]] = 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9,9), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    choices = []
    for i, (x,y,bw,bh,area) in enumerate(stats[1:], 1):
        if area < 500 or area > .58*w*h or min(bw,bh) < 12:
            continue
        pixels = keep & (labels[rows, cols] == i)
        if pixels.sum() < 300:
            continue
        distance = np.linalg.norm(np.median(xyz[pixels, :2], axis=0)-center)
        if xy is not None and distance > .065:
            continue
        pad = max(8, round(.15*max(bw,bh)))
        box = [max(0,int(x)-pad), max(0,int(y)-pad),
               min(w-1,int(x+bw)+pad), min(h-1,int(y+bh)+pad)]
        choices.append((distance, box, i))
    if not choices or (xy is None and len(choices) != 1):
        raise SystemExit(f'{name}: 找到 {len(choices)} 个候选物，请单独摆放目标或指定 --target-xy X Y（世界坐标，米）')
    _, box, index = min(choices)
    return box, np.uint8(labels == index)*255


def depth_box(image, view, xy, name):
    return depth_target(image, view, xy, name)[0]


def reconstruct(views, clouds, images):
    # Intersect silhouette cones with the tabletop half-space, then remove
    # voxels in measured free space. This preserves the taper below a fruit's
    # equator instead of extruding every visible point to the table.
    pts = np.vstack(list(clouds.values()))
    pts = pts[(pts[:, 2] > TABLE_Z+.003) & (pts[:, 2] < TABLE_Z+.22)]
    if len(pts) < 100:
        raise SystemExit('目标缺少有效的桌面上方深度点')
    lo, hi = np.percentile(pts, [1,99], axis=0)
    lo[:2] -= .05
    hi[:2] += .05
    lo[2], hi[2] = TABLE_Z, hi[2]+.008
    if np.max(hi-lo) > .38:
        raise SystemExit('候选区域过大，请检查各视角是否分割了同一物体')
    step = .002
    axes = [np.arange(a, b, step) for a,b in zip(lo,hi)]
    xyz = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1,3)
    for v in views:
        d = images[v.name][0]
        mask = cv2.dilate(v.mask, np.ones((5,5), np.uint8))
        cam = (xyz-v.p) @ v.R
        ok = cam[:,2] > .05
        xyz, cam = xyz[ok], cam[ok]
        pix = cam @ v.K.T
        u, y = np.rint(pix[:,:2]/pix[:,2:]).astype(int).T
        ok = (u >= 0) & (u < d.shape[1]) & (y >= 0) & (y < d.shape[0])
        u, y = u[ok], y[ok]
        depth = d[y,u]
        visible = (depth < .05) | (depth > 3) | (cam[ok,2] >= depth-.006)
        xyz = xyz[ok][(mask[y,u] > 0) & visible]
        if len(xyz) < 100:
            raise SystemExit(f'{v.name}: 多视角深度和轮廓没有足够重叠')
    hull = ConvexHull(xyz)
    surface = xyz[hull.vertices]
    if surface[:,2].min() > TABLE_Z+.015:
        raise SystemExit('重建物体与桌面分离，请检查深度或手眼标定')
    return trimesh.convex.convex_hull(surface)


def yellow_box(path, max_fraction):
    """Prompt SAM with the single yellow sponge visible in this camera."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot read {path}')
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (17, 90, 90), (39, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    h, w = mask.shape
    boxes = []
    for x, y, bw, bh, area in stats[1:].tolist():
        if not 600 <= area <= max_fraction*w*h or area < .35*bw*bh:
            continue
        if max(bw, bh) > 3.5*min(bw, bh):
            continue
        pad = max(5, round(.1*max(bw, bh)))
        boxes.append([max(0, x-pad), max(0, y-pad), min(w-1, x+bw+pad), min(h-1, y+bh+pad)])
    if len(boxes) != 1:
        raise SystemExit(f'{path.name}: 找到 {len(boxes)} 个黄色候选物，需要一个清晰可见的海绵擦')
    return boxes[0]


def fit_yellow_sponge(root, views, wrist, diagnostics):
    seed = wrist_views.triangulate(views) if wrist else None
    x = geometry.fit_cuboid(views, TABLE_Z, thickness=.027, seed_xy=seed[:2] if wrist else None)
    if x[2] > x[3]:
        x[2], x[3] = x[3], x[2]
        x[5] += np.pi/2
    geom = geometry.geometry(x)
    center, _, size, vertices = geom
    scores = {v.name: v.evaluate(geom, root) for v in views}
    report = dict(frame='world, metres', center=center.tolist(), size_m=size.tolist(),
                  width_yaw_deg=float(np.degrees(x[5]) % 180), views=scores, diagnostics=diagnostics)
    if wrist:
        report.update(triangulated_center_m=seed.tolist(), calibration=str(wrist_views.CALIB),
                      camera_frames=[v.name for v in views])
    (root/'localization.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('海绵定位中心 (m)', center, '尺寸 (m)', size, flush=True)
    if any(s['iou'] < .5 for s in scores.values()):
        raise SystemExit(f'多视角无法一致定位，请查看 {root} 下的叠加图')
    trimesh.Trimesh(vertices, geometry.unit.faces, process=False).export(root/'sponge_world.obj')
    obs = D.obs_from_points(vertices, TABLE_Z)
    np.savez_compressed(root/'obs.npz', center=obs['center'], points=obs['points'], height=obs['height'])


def locate(root, wrist, label, xy, asset=None, segmentation="sam"):
    capture = root/'capture'
    cameras = wrist_views.views(root) if wrist else D.views()
    images, _ = D.read_capture(capture, cameras)
    if segmentation == 'depth':
        if asset is None:
            raise ValueError('Depth segmentation requires a known mesh')
        from risk_mvp.frontend.mesh_registration import fit_asset
        masks = root/'depth_masks'
        masks.mkdir()
        for name, camera in cameras.items():
            box, mask = depth_target(images[name], camera, xy, name)
            path = masks/f'{name}_mask.png'
            if not cv2.imwrite(str(path), mask):
                raise OSError(path)
            print('深度去桌面和背景', name, box, flush=True)
        return fit_asset(root, root, cameras, asset, images=images)
    sponge = asset is None and label == 'sponge'
    if sponge:
        boxes = [yellow_box(capture/f'{n}_color.png', .55 if wrist else .12) for n in cameras]
    else:
        boxes = [depth_box(images[n], cameras[n], xy, n) for n in cameras]
    print('SAM 提示框', boxes, flush=True)
    sam = root/'sam'
    sam.mkdir()
    clouds, diagnostics = D.sam_clouds(capture, sam, images, cameras, CHECKPOINT, boxes, TABLE_Z)
    if asset is not None:
        from risk_mvp.frontend.mesh_registration import fit_asset
        return fit_asset(root, root, cameras, asset, images=images)
    views = [View(root, n, cameras[n], images[n]) for n in cameras]
    if sponge:
        return fit_yellow_sponge(root, views, wrist, diagnostics)
    mesh = reconstruct(views, clouds, images)
    pts = np.asarray(mesh.vertices)
    low, high = mesh.bounds
    center = (low+high)/2
    scores = {}
    for v in views:
        contour = cv2.convexHull(np.rint(v.project(pts)).astype(np.int32))
        pred = np.zeros_like(v.mask)
        cv2.fillConvexPoly(pred, contour, 255)
        scores[v.name] = float(np.count_nonzero(pred & v.mask)/np.count_nonzero(pred | v.mask))
        overlay = v.rgb.copy()
        outlines = cv2.findContours(v.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(overlay, outlines, -1, (0,255,0), 2)
        cv2.polylines(overlay, [contour], True, (255,0,255), 1)
        cv2.imwrite(str(root/f'{v.name}.png'), overlay)
    report = dict(label=label, frame='world, metres', center=center.tolist(), size_m=mesh.extents.tolist(),
                  iou=scores, diagnostics=diagnostics, camera_frames=list(cameras))
    (root/'localization.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('目标', label, '中心 (m)', center, '包围盒尺寸 (m)', mesh.extents, 'IoU', scores, flush=True)
    if min(scores.values()) < .5:
        raise SystemExit(f'轮廓不一致，请查看 {root} 下的叠加图')
    mesh.export(root/'object_world.obj')
    if len(pts) > api.MAX_POINTS:
        pts = pts[np.random.default_rng(0).choice(len(pts), api.MAX_POINTS, replace=False)]
    np.savez_compressed(root/'obs.npz', center=center, points=pts-center, height=mesh.extents[2])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--wrist', action='store_true')
    parser.add_argument('--contact-views', action='store_true')
    parser.add_argument('--object', default='generic')
    parser.add_argument('--asset', type=Path)
    parser.add_argument('--segmentation', choices=('sam', 'depth'), default='sam')
    parser.add_argument('--target-xy', type=float, nargs=2)
    args = parser.parse_args()
    locate(args.root, args.wrist, args.object, args.target_xy, args.asset, args.segmentation)
    if args.contact_views:
        from risk_mvp.frontend.real_risk import save_contact_views
        save_contact_views(args.root, args.root)
