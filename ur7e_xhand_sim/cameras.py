"""Camera-only import from the user-supplied RaiSim configuration."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def fixed_link_transform(urdf_path, parent, child):
    """Return T_parent_child from a fixed-only URDF chain."""
    root = ET.parse(urdf_path).getroot()
    joints = {joint.find('child').get('link'): joint for joint in root.findall('joint')}
    chain, visited = [], set()
    link = child
    while link != parent:
        if link in visited or link not in joints:
            raise ValueError(f'No fixed URDF chain from {parent} to {child}')
        visited.add(link)
        joint = joints[link]
        if joint.get('type') != 'fixed':
            raise ValueError(f'Non-fixed joint in camera mount chain: {joint.get("name")}')
        chain.append(joint)
        link = joint.find('parent').get('link')
    transform = np.eye(4)
    for joint in reversed(chain):
        origin = joint.find('origin')
        xyz = [0., 0., 0.] if origin is None else [float(x) for x in origin.get('xyz', '0 0 0').split()]
        rpy = [0., 0., 0.] if origin is None else [float(x) for x in origin.get('rpy', '0 0 0').split()]
        step = np.eye(4)
        step[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
        step[:3, 3] = xyz
        transform = transform @ step
    return transform


def load_camera_views():
    path=Path(__file__).parent/'sources/cameras/cfg_reg_xhand.yaml'
    data=yaml.safe_load(path.read_text())['environment']['realtime_obj_pc']
    rgb_path=Path(__file__).parent/'sources/cameras/rgb_intrinsics_20261208.json'
    rgb_config=json.loads(rgb_path.read_text())
    wrist_path=Path(__file__).parent/'sources/cameras/wrist_extrinsic_20261229.json'
    wrist_config=json.loads(wrist_path.read_text())
    urdf_path=Path(__file__).parent/'sources/ur5_xhand.urdf'
    # Source URDF pedestal is 0.9 m; this scene mounts the same base at 0.2 m.
    # Source external positions/quaternions already include the x/y convention.
    shift=np.array([0.,0.,-.7])
    source={'file':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'world_translation_from_source_m':shift.tolist(),
            'rgb_intrinsics_file':str(rgb_path), 'rgb_intrinsics_sha256':hashlib.sha256(rgb_path.read_bytes()).hexdigest(),
            'wrist_extrinsic_file':str(wrist_path), 'wrist_extrinsic_sha256':hashlib.sha256(wrist_path.read_bytes()).hexdigest(),
            'wrist_mount_urdf_file':str(urdf_path), 'wrist_mount_urdf_sha256':hashlib.sha256(urdf_path.read_bytes()).hexdigest(),
            'note':'RGB pinhole intrinsics; fixed-camera poses from YAML; wrist pose from real calibration and fixed URDF chain'}
    def optics(spec,name):
        color=rgb_config['views'][name]
        width,height=int(color['width']),int(color['height'])
        fx,fy=float(color['fx']),float(color['fy'])
        cx,cy=float(color['cx']),float(color['cy'])
        near,far=float(spec['near']),float(spec['far'])
        if not (width>0 and height>0 and fx>0 and fy>0 and 0<near<far and
                np.isfinite([fx,fy,cx,cy]).all()):raise ValueError('Invalid camera optics')
        fov_x=float(np.rad2deg(2*np.arctan(width/(2*fx))))
        fov_y=float(np.rad2deg(2*np.arctan(height/(2*fy))))
        return {'resolution':[width,height], 'fov_y_deg':fov_y, 'fov_x_deg_requested':fov_x,
                'fov_x_deg_effective':fov_x, 'intrinsics':[[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]],
                'distortion_applied':False, 'recorded_distortion_model':color['distortion_model'],
                'recorded_distortion_coefficients':color['distortion_coefficients'],
                'near_m':near,'far_m':far,'rgb_far_m':20.,
                'source_ray_grid':[spec['width'],spec['height']]}
    views={}
    for name,key,role in [('scene_front','external','front'),('scene_left','external_2','left')]:
        spec=data[key];pos=np.asarray(spec['position'],float)+shift
        R=Rotation.from_quat(spec['quaternion_xyzw']).as_matrix()
        # Optical +Z forward, +Y down; Genesis takes a world up vector.
        look=pos+R[:,2];up=-R[:,1]
        np.testing.assert_allclose(look,np.asarray(spec['look_at'])+shift,atol=1e-6)
        views[name]={**optics(spec,name),'frame':'world','role':role,
            'position_m':pos.tolist(),'lookat_m':look.tolist(),'up':up.tolist(),
            'optical_quaternion_xyzw':spec['quaternion_xyzw'],'source_key':key}
    if wrist_config['parent_frame'] != 'wrist_3_link' or wrist_config['child_frame'] != 'camera_color_optical_frame':
        raise ValueError('Unexpected wrist calibration coordinate frames')
    wrist_to_color=np.eye(4)
    wrist_to_color[:3,:3]=Rotation.from_quat(wrist_config['quaternion_xyzw']).as_matrix()
    wrist_to_color[:3,3]=wrist_config['translation_m']
    wrist_to_hand=fixed_link_transform(urdf_path,'wrist_3_link','right_hand_link')
    hand_to_color=np.linalg.inv(wrist_to_hand) @ wrist_to_color
    pos=hand_to_color[:3,3]
    R=hand_to_color[:3,:3]
    rpy=Rotation.from_matrix(R).as_euler('xyz').tolist()
    views['wrist']={**optics(data['wrist'],'wrist'),'frame':'right_hand_link','role':'wrist',
        'position_m':pos.tolist(),'lookat_m':(pos+R[:,2]).tolist(),'up':(-R[:,1]).tolist(),
        'optical_rotation_rpy_rad':rpy,'source_key':'wrist_extrinsic_20261229',
        'calibration':'real wrist_3_link to color optical calibration converted via fixed URDF chain; serial association not independently verified'}
    return views,source


def camera_kwargs(view):
    return {'res':tuple(view['resolution']),'pos':view['position_m'],
            'lookat':view['lookat_m'],'up':view['up'],'fov':view['fov_y_deg'],
            # YAML near/far bound the ray-depth point cloud, not the RGB image.
            'near':view['near_m'],'far':view['rgb_far_m'],'GUI':False}


def configure_intrinsics(camera, view):
    """Apply calibrated pinhole K before scene.build, for both RGB and depth."""
    K=np.asarray(view['intrinsics'],dtype=float)
    if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0:
        raise ValueError('invalid camera intrinsic matrix')
    if getattr(camera,'is_built',False):
        raise ValueError('camera intrinsics must be set before the scene is built')
    camera._intrinsics_override=K.copy()
    camera.__dict__.pop('intrinsics',None)
    camera.__dict__.pop('projection_matrix',None)
    return camera
