"""RGB-D camera geometry, silhouette projection and tabletop cuboid fitting."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from risk_mvp.frontend import depth_obs as D

TABLE_Z = .2
DEPTH_CLEARANCE_M = .012
angles = np.arange(64)*np.pi/32
directions = np.stack([np.cos(angles), np.sin(angles)])
unit = trimesh.creation.box()


def geometry(x):
    # World frame in metres. Width axis yaw is measured from +X.
    cx, cy, w, length, h, yaw, bottom = x
    center = np.array([cx, cy, bottom+h/2])
    rot = Rotation.from_euler('z', yaw).as_matrix()
    size = np.array([w, length, h])
    vertices = (unit.vertices*size)@rot.T+center
    return center, rot, size, vertices


class View:
    def __init__(self, root, name, view, image):
        self.name = name
        d, self.K = image
        self.p, self.R = D.cam_pose(view)
        self.mask = cv2.imread(str(D.mask_directory(root)/f'{name}_mask.png'), 0)
        self.rgb = cv2.imread(str(root/'capture'/f'{name}_color.png'))
        if self.mask is None or self.rgb is None or self.mask.shape != d.shape or self.rgb.shape[:2] != d.shape:
            raise ValueError(f'{name}: missing or misaligned input')
        pixels = np.argwhere(self.mask)[:, ::-1]
        hull = cv2.convexHull(pixels.astype(np.int32)).reshape(-1, 2)
        self.support = (hull@directions).max(0)
        inner = cv2.erode(self.mask, np.ones((7, 7), np.uint8))
        y, x = np.where((inner > 0) & (d > .05) & (d < 3))
        if len(x) < 100:
            raise ValueError(f'{name}: insufficient depth')
        self.depth = d[y, x]
        self.rays = np.c_[x, y, np.ones(len(x))]@np.linalg.inv(self.K).T@self.R.T
        ring = (cv2.dilate(self.mask, np.ones((51, 51), 'uint8')) > 0) & (
            cv2.dilate(self.mask, np.ones((15, 15), 'uint8')) == 0)
        table = D.backproject(d*ring, self.K, self.p, self.R)
        self.table_z = float(np.median(table[np.abs(table[:, 2]-.2) < .08, 2]))

    def project(self, vertices):
        px = (vertices-self.p)@self.R@self.K.T
        return px[:, :2]/px[:, 2:]

    def ray_depth(self, geom, sample):
        center, rot, size, _ = geom
        origin = (self.p-center)@rot
        rays = self.rays[sample]@rot
        rays[np.abs(rays) < 1e-10] = 1e-10
        a, b = (-size/2-origin)/rays, (size/2-origin)/rays
        near = np.minimum(a, b).max(1)
        far = np.maximum(a, b).min(1)
        return near-self.depth[sample], (near > 0) & (near <= far)

    def loss(self, geom):
        outline = (self.project(geom[-1])@directions).max(0)-self.support
        # Sample identical pixel indices at each iteration. Penalize missed rays.
        err, hit = self.ray_depth(geom, np.linspace(0, len(self.depth)-1, 96, dtype=int))
        return np.r_[outline/2, np.where(hit, err/.010, 4.)*.6]

    def evaluate(self, geom, out):
        pred = np.zeros_like(self.mask)
        hull = cv2.convexHull(np.rint(self.project(geom[-1])).astype(np.int32))
        cv2.fillConvexPoly(pred, hull, 255)
        iou = np.count_nonzero(pred & self.mask)/np.count_nonzero(pred | self.mask)
        err, hit = self.ray_depth(geom, slice(None))
        if not hit.any():
            raise ValueError('No visible depth intersection')
        preview = self.rgb.copy()
        outline = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(preview, outline, -1, (0, 255, 0), 2)
        cv2.polylines(preview, [hull], True, (255, 0, 255), 1, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(self.mask)
        roi = preview[max(0,y-30):y+h+30, max(0,x-30):x+w+30]
        cv2.imwrite(str(out/f'{self.name}.png'), cv2.resize(roi, None, fx=3, fy=3))
        return dict(iou=iou, ray_coverage=float(hit.mean()),
                    median_abs_depth_mm=float(np.median(abs(err[hit]))*1000),
                    signed_depth_mm=float(np.median(err[hit])*1000))


def read(root):
    vs = D.views()
    images, _ = D.read_capture(root/'capture', vs)
    return [View(root, c, vs[c], images[c]) for c in D.CAMERAS]


def fit_cuboid(views, fixed, *, thickness=None, seed_xy=None):
    # Initial XY from the mask centres, independent of a single camera's depth.
    xy = []
    for v in views:
        y, x = np.where(v.mask)
        ray = v.R@np.linalg.solve(v.K, [x.mean(), y.mean(), 1])
        xy.append((v.p+ray*((.215-v.p[2])/ray[2]))[:2])
    start = [*np.mean(xy, axis=0), .07, .105, .027, 0., .2]
    bounds = np.array([[-.72,-.67,.035,.065,.01,-np.pi,.12],
                       [.48,.13,.11,.17,.06,np.pi,.28]])
    if seed_xy is not None:
        start[:2] = np.clip(seed_xy, bounds[0,:2], bounds[1,:2])
    active = [0, 1, 2, 3, 4, 5, 6]
    if fixed is not None:
        start[6] = fixed
        active.remove(6)
    if thickness is not None:
        start[4] = thickness
        active.remove(4)

    def expand(x):
        full = np.array(start, dtype=float)
        full[active] = x
        return full
    def residual(x):
        geom = geometry(expand(x))
        return np.concatenate([v.loss(geom) for v in views])
    candidates = []
    for yaw in (-1.4, -.7, 0., .7, 1.4):
        start[5] = yaw
        result = least_squares(residual, np.array(start)[active], bounds=bounds[:, active], loss='soft_l1',
                               x_scale='jac', max_nfev=200)
        if result.success:
            candidates.append(result)
    if not candidates:
        raise ValueError('RGB-D fit did not converge')
    return expand(min(candidates, key=lambda r: r.cost).x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    train, test = read(root), read(root/'repeat')
    report = {'offline_only': True, 'frame': 'simulation world, metres', 'overlay': 'green SAM, magenta mesh'}
    measured = float(np.mean([v.table_z for v in train]))
    report['surrounding_z_m'] = {v.name: v.table_z for v in train}
    for name, fixed in [('nominal_table', .2), ('free_height', None), ('local_table', measured)]:
        out = root/'mesh_fit'/name
        out.mkdir(exist_ok=True, parents=True)
        x = fit_cuboid(train, fixed)
        if x[2] > x[3]:
            x[2], x[3] = x[3], x[2]
            x[5] += np.pi/2
        center, rot, size, vertices = geom = geometry(x)
        mesh = trimesh.Trimesh(vertices, unit.faces, process=False)
        assert mesh.is_watertight and mesh.volume > 0
        mesh.export(out/'sponge_world.obj')
        row = dict(center_m=center.tolist(), size_m=size.tolist(), bottom_m=float(x[6]),
                   width_yaw_deg=float((np.degrees(x[5])+90)%180-90))
        for label, views in [('fit',train),('repeat',test)]:
            (out/label).mkdir(exist_ok=True)
            row[label] = {v.name:v.evaluate(geom, out/label) for v in views}
        report[name] = row
    data = json.dumps(report, indent=2, allow_nan=False)
    (root/'mesh_fit'/'report.json').write_text(data+'\n')
    print(data)


if __name__ == '__main__':
    main()
