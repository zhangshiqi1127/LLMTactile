"""D405 stationary observations. Capture uses LeRobot Python, geometry uses repo Python."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CALIB = Path('/home/amax/.ros2/easy_handeye2/calibrations/wrist_calibration_dan.calib')


def view_names(count):
    if count == 2:
        return ('wrist_1', 'wrist_3')
    if count not in (3, 4):
        raise ValueError('Expected two, three or four wrist views')
    return tuple(f'wrist_{i+1}' for i in range(count))


NAMES = view_names(3)


def capture(out, ip, *, position=None, poll=None, expected_serial=None, receiver=None, count=3):
    import pyrealsense2 as rs
    from PIL import Image
    from rtde_receive import RTDEReceiveInterface

    out.mkdir()
    (out/CALIB.name).write_bytes(CALIB.read_bytes())
    devices = [d for d in rs.context().query_devices() if 'D405' in d.get_info(rs.camera_info.name)]
    if len(devices) != 1:
        raise SystemExit('需要连接一台腕部 D405')
    serial = devices[0].get_info(rs.camera_info.serial_number)
    if expected_serial is not None and serial != expected_serial:
        raise SystemExit(f'示教相机 {expected_serial} 与当前 D405 {serial} 不一致')
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    rx = receiver if receiver is not None else RTDEReceiveInterface(ip)
    try:
        profile = pipe.start(cfg)
        try:
            align = rs.align(rs.stream.color)
            data = dict(serial=serial, depth_scale=profile.get_device().first_depth_sensor().get_depth_scale(),
                        samples={}, intrinsics={})
            for i, name in enumerate(view_names(count)):
                target = None
                if position is None:
                    input(f'第 {i+1}/{count} 帧：手动换到不同视角，保持目标完整可见，机械臂静止后按 Enter ')
                else:
                    target = position(name, rx)
                for _ in range(15):
                    if poll is not None:
                        poll()
                    pipe.wait_for_frames(1000)
                q0 = np.asarray(rx.getActualQ(), float)
                frames = align.process(pipe.wait_for_frames(1000))
                q1 = np.asarray(rx.getActualQ(), float)
                if (q0.shape != (6,) or q1.shape != (6,) or not np.isfinite([q0,q1]).all()
                        or np.max(np.abs(q1-q0)) > .001):
                    raise SystemExit('关节读数无效或拍摄时机械臂在移动')
                if target is not None and np.max(np.abs(q1-target)) > .01:
                    raise SystemExit(f'{name} 实际关节位置偏离示教位置')
                color, depth = frames.get_color_frame(), frames.get_depth_frame()
                k = color.profile.as_video_stream_profile().intrinsics
                Image.fromarray(np.asarray(color.get_data())).save(out/f'{name}_color.png')
                Image.fromarray(np.asarray(depth.get_data())).save(out/f'{name}_depth.png')
                data['samples'][name] = dict(q=((q0+q1)/2).tolist(), coeffs=list(k.coeffs), model=str(k.model))
                data['intrinsics'][name] = [[k.fx,0,k.ppx],[0,k.fy,k.ppy],[0,0,1]]
                print('已保存', out/f'{name}_color.png', flush=True)
            (out/'capture.json').write_text(json.dumps(data, indent=2))
        finally:
            pipe.stop()
    finally:
        if receiver is None:
            rx.disconnect()


def views(root):
    import cv2
    import yaml
    from risk_mvp.frontend.real_ac import Arm, BASE

    src = root/'raw'
    dst = root/'capture'
    dst.mkdir()
    data = json.loads((src/'capture.json').read_text())
    calib = yaml.safe_load((src/CALIB.name).read_text())
    expected = dict(calibration_type='eye_in_hand', robot_effector_frame='wrist_3_link',
                    tracking_base_frame='camera_color_optical_frame')
    if any(calib['parameters'][k] != v for k, v in expected.items()):
        raise ValueError('Unexpected wrist calibration frames')
    tr = calib['transform']
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = Rotation.from_quat([tr['rotation'][k] for k in 'xyzw']).as_matrix()
    extrinsic[:3, 3] = [tr['translation'][k] for k in 'xyz']
    arm = Arm('wrist_3_link')
    cameras = {}
    for name in view_names(len(data['samples'])):
        sample = data['samples'][name]
        # Project URDF already uses the AC base convention. No ROS base_link
        # rotation here: the measured transform starts at wrist_3_link.
        T = arm.fk(sample['q']) @ extrinsic
        T[:3, 3] += BASE
        K = np.array(data['intrinsics'][name], float)
        size = (640, 480)
        model = sample['model'].split('.')[-1]
        coeffs = np.array(sample['coeffs'], float)
        if model == 'inverse_brown_conrady':
            pixels = np.indices(size[::-1], dtype=np.float32)[::-1].transpose(1,2,0).copy()
            norm = cv2.undistortPoints(pixels.reshape(-1,1,2), K, coeffs, P=K)
            mx, my = cv2.split(norm.reshape(*size[::-1], 2))
        elif model in ('brown_conrady', 'none'):
            mx, my = cv2.initUndistortRectifyMap(K, coeffs, None, K, size, cv2.CV_32FC1)
        else:
            raise ValueError(f'Unsupported D405 distortion model {model}')
        for stream, mode in [('color', cv2.INTER_LINEAR), ('depth', cv2.INTER_NEAREST)]:
            file = f'{name}_{stream}.png'
            img = cv2.imread(str(src/file), cv2.IMREAD_UNCHANGED)
            if not cv2.imwrite(str(dst/file), cv2.remap(img, mx, my, mode)):
                raise OSError(file)
        cameras[name] = dict(position_m=T[:3,3].tolist(), lookat_m=(T[:3,3]+T[:3,2]).tolist(),
                             up=(-T[:3,1]).tolist(), resolution=size, intrinsics=K.tolist())
    (dst/'capture.json').write_text(json.dumps(dict(depth_scale=data['depth_scale'],
        intrinsics=data['intrinsics'], views=cameras), indent=2))
    return cameras


def triangulate(views):
    """Least-squares intersection of SAM centroid rays, used only as a fit seed."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for v in views:
        y, x = np.where(v.mask)
        ray = v.R @ np.linalg.solve(v.K, [x.mean(), y.mean(), 1.])
        ray /= np.linalg.norm(ray)
        normal = np.eye(3) - np.outer(ray, ray)
        A += normal
        b += normal @ v.p
    if np.linalg.cond(A) > 1000:
        raise ValueError('腕部视角基线不足，请横向移动相机后重新采集')
    point = np.linalg.solve(A, b)
    if any((point-v.p) @ v.R[:,2] <= 0 for v in views):
        raise ValueError('三角测量结果位于相机后方')
    return point
