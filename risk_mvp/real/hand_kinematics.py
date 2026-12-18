"""XHand URDF forward kinematics and fingertip Jacobians, in the palm frame.

Joint order follows XHand SDK IDs 0..11. The URDF is a nominal robot model;
these calculations do not establish actual installed geometry or TCP pose.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from risk_mvp.force_ctrl import FINGER_JOINTS, FINGER_LINKS

HAND_JOINTS = ('right_hand_thumb_bend_joint', 'right_hand_thumb_rota_joint1',
               'right_hand_thumb_rota_joint2', 'right_hand_index_bend_joint',
               'right_hand_index_joint1', 'right_hand_index_joint2',
               'right_hand_mid_joint1', 'right_hand_mid_joint2',
               'right_hand_ring_joint1', 'right_hand_ring_joint2',
               'right_hand_pinky_joint1', 'right_hand_pinky_joint2')
DEFAULT_URDF = Path(__file__).resolve().parents[2]/'ur7e_xhand_sim/generated/ur7e_xhand.urdf'


def _vec(text, default):
    return np.asarray([float(x) for x in (text or default).split()], dtype=float)


class HandKinematics:
    def __init__(self, urdf=DEFAULT_URDF):
        root = ET.parse(urdf).getroot()
        by_child = {j.find('child').attrib['link']: j for j in root.findall('joint')}
        self.chains = {}
        for finger, link in FINGER_LINKS.items():
            chain = []
            while link != 'right_hand_link':
                if link not in by_child:
                    raise ValueError(f'no URDF path from palm to {link}')
                joint = by_child[link]
                chain.append(joint)
                link = joint.find('parent').attrib['link']
            self.chains[finger] = chain[::-1]

    def fingertip(self, finger, q_hand, point_link=None):
        """Return 4x4 palm-from-link and 3x2 point Jacobian for two flexion joints."""
        q = np.asarray(q_hand, dtype=float)
        if q.shape != (12,) or not np.isfinite(q).all():
            raise ValueError('q_hand must contain 12 finite SDK-order joint angles')
        if finger not in self.chains:
            raise ValueError(f'unknown finger {finger}')
        point = np.zeros(3) if point_link is None else np.asarray(point_link, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError('point_link must be a finite 3-vector')
        positions = dict(zip(HAND_JOINTS, q))
        T = np.eye(4)
        joint_axes = {}
        for joint in self.chains[finger]:
            origin = joint.find('origin')
            O = np.eye(4)
            if origin is not None:
                O[:3, 3] = _vec(origin.get('xyz'), '0 0 0')
                O[:3, :3] = Rotation.from_euler('xyz', _vec(origin.get('rpy'), '0 0 0')).as_matrix()
            T = T @ O
            kind, name = joint.get('type'), joint.get('name')
            if kind in ('revolute', 'continuous'):
                if name not in positions:
                    raise ValueError(f'unknown movable hand joint {name}')
                axis_tag = joint.find('axis')
                axis = _vec(axis_tag.get('xyz') if axis_tag is not None else None, '1 0 0')
                axis = axis/np.linalg.norm(axis)
                joint_axes[name] = (T[:3, 3].copy(), T[:3, :3] @ axis)
                M = np.eye(4)
                M[:3, :3] = Rotation.from_rotvec(axis*positions[name]).as_matrix()
                T = T @ M
            elif kind != 'fixed':
                raise ValueError(f'unsupported URDF joint type {kind}')
        p = T[:3, :3] @ point + T[:3, 3]
        J = np.column_stack([np.cross(joint_axes[name][1], p-joint_axes[name][0])
                             for name in FINGER_JOINTS[finger]])
        return T, J
