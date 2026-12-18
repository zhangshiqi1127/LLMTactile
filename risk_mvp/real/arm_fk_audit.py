"""Compare nominal URDF FK with previously recorded UR RTDE TCP poses.

This derives a candidate tool0-to-active-TCP transform for each sample. Stable
results support a frame convention; they do not measure the hand mount, verify
factory calibration, or prove which TCP is active during a future experiment.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ARM_JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
              'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
UR_BASE_FROM_BASE_LINK = np.diag([-1., -1., 1., 1.])


def tool_pose_base_link(urdf_path, q):
    q = np.asarray(q, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('q must be six finite measured joint positions')
    xml = Path(urdf_path).read_text()
    # The remote reference was exported with the ROS CLI's text prefix.
    if xml.startswith('String value is: '):
        xml = xml[len('String value is: '):]
    root = ET.fromstring(xml)
    children = {j.find('child').attrib['link']: j for j in root.findall('joint')}
    chain, link = [], 'tool0'
    while link != 'base_link':
        if link not in children:
            raise ValueError(f'no URDF path from base_link to {link}')
        j = children[link]
        chain.append(j)
        link = j.find('parent').attrib['link']
    T = np.eye(4)
    angles = dict(zip(ARM_JOINTS, q))
    for joint in reversed(chain):
        origin = joint.find('origin')
        xyz = (origin.get('xyz', '0 0 0') if origin is not None else '0 0 0').split()
        rpy = (origin.get('rpy', '0 0 0') if origin is not None else '0 0 0').split()
        O = np.eye(4)
        O[:3, 3] = [float(x) for x in xyz]
        O[:3, :3] = Rotation.from_euler('xyz', [float(x) for x in rpy]).as_matrix()
        T = T @ O
        if joint.get('type') in ('revolute', 'continuous'):
            axis_node = joint.find('axis')
            axis = np.asarray([float(x) for x in (axis_node.get('xyz', '1 0 0') if axis_node is not None else '1 0 0').split()])
            M = np.eye(4)
            M[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * angles[joint.get('name')]).as_matrix()
            T = T @ M
        elif joint.get('type') != 'fixed':
            raise ValueError(f'unsupported joint type {joint.get("type")}')
    return T


def audit(urdf_path, states):
    rows = []
    for label, s in states:
        s = np.asarray(s, dtype=float)
        if s.shape != (1972,) or not np.isfinite(s[:28]).all():
            raise ValueError(f'{label}: expected the recorded LeRobot state with a finite arm pose')
        T_base_tcp = s[12:28].reshape(4, 4)
        if not np.allclose(T_base_tcp[3], [0, 0, 0, 1], atol=1e-6):
            raise ValueError(f'{label}: recorded TCP pose is not homogeneous')
        T_base_tool = UR_BASE_FROM_BASE_LINK @ tool_pose_base_link(urdf_path, s[:6])
        T_tool_tcp = np.linalg.inv(T_base_tool) @ T_base_tcp
        rows.append(dict(sample=label, T_tool0_active_tcp=T_tool_tcp.tolist(),
                         translation_m=T_tool_tcp[:3, 3].tolist(),
                         rpy_xyz_deg=Rotation.from_matrix(T_tool_tcp[:3, :3]).as_euler('xyz', degrees=True).tolist()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urdf', type=Path, required=True)
    parser.add_argument('--state', type=Path, nargs='+', required=True,
                        help='.npy state or audit .npz containing robot_state')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    states = []
    for p in args.state:
        if p.suffix == '.npz':
            with np.load(p) as d:
                s = d['robot_state'].copy()
        else:
            s = np.load(p)
        states.append((str(p), s))
    result = dict(urdf=str(args.urdf), rows=audit(args.urdf, states),
                  limitation='Nominal FK versus recorded TCP; not hand-mount calibration.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
