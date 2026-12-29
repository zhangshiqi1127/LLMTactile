"""检查渲染相机内参和各路相机的安装位姿。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from cameras import camera_kwargs, configure_intrinsics, fixed_link_transform, load_camera_views
from genesis.ext.pyrender import IntrinsicsCamera


class CameraCalibrationTest(unittest.TestCase):
    def test_views_use_selected_rgb_k_and_preserve_left_pose(self):
        views, source = load_camera_views()
        config = json.loads(Path(source['rgb_intrinsics_file']).read_text())
        for name in ('scene_front','scene_left','wrist'):
            view, selected = views[name], config['views'][name]
            self.assertEqual(view['resolution'], [640,480])
            K = np.asarray(view['intrinsics'])
            np.testing.assert_allclose(K, [[selected['fx'],0,selected['cx']],
                                           [0,selected['fy'],selected['cy']],[0,0,1]], atol=0, rtol=0)
            self.assertFalse(view['distortion_applied'])
            self.assertEqual(camera_kwargs(view)['res'], (640,480))
        np.testing.assert_allclose(views['scene_left']['position_m'],
            [.08527090340184479,-.5182037571409527,.8274463554969547],atol=1e-12)

    def test_wrist_calibration_is_converted_to_hand_link(self):
        views, source = load_camera_views()
        wrist = views['wrist']
        self.assertEqual(wrist['frame'], 'right_hand_link')
        wrist_to_hand = fixed_link_transform(source['wrist_mount_urdf_file'], 'wrist_3_link', 'right_hand_link')
        hand_to_color = np.eye(4)
        hand_to_color[:3,:3] = Rotation.from_euler('xyz', wrist['optical_rotation_rpy_rad']).as_matrix()
        hand_to_color[:3,3] = wrist['position_m']
        wrist_to_color = wrist_to_hand @ hand_to_color
        expected = np.eye(4)
        expected[:3,3] = [-0.06395266956836236, 0.03805873370552338, 0.10577145786835612]
        expected[:3,:3] = Rotation.from_quat([0.3916054778328453, 0.16240929508332425,
                                              0.3784551533159865, 0.8228244451463628]).as_matrix()
        np.testing.assert_allclose(wrist_to_color, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(wrist['position_m'], [.0657713398635304,.018338378886279857,-.032125967965156495], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.asarray(wrist['lookat_m']) - wrist['position_m'], hand_to_color[:3,2], atol=1e-12)
        np.testing.assert_allclose(wrist['up'], -hand_to_color[:3,1], atol=1e-12)

    def test_wrist_mount_chain_must_be_fixed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'robot.urdf'
            path.write_text('<robot name="test"><link name="a"/><link name="b"/>'
                            '<joint name="moving" type="revolute"><parent link="a"/>'
                            '<child link="b"/></joint></robot>')
            with self.assertRaisesRegex(ValueError, 'Non-fixed joint'):
                fixed_link_transform(path, 'a', 'b')

    def test_front_0909_ros_to_world(self):
        views, source = load_camera_views()
        env = yaml.safe_load(Path(source['file']).read_text())['environment']
        self.assertEqual(env['camera_position'], env['realtime_obj_pc']['external']['position'])
        # 0909 原始标定给出 RGB 光学系到 ROS base_link 的变换。
        t = [0.6167348565778532, 0.8848916335301228, 0.7848614787690984]
        q = [-0.14581575224402568, -0.8779840511052588, 0.44876722470345026, 0.0805589872966991]
        flip = np.diag([-1., -1., 1.])
        position = flip @ t + [0., 0., .2]
        rotation = flip @ Rotation.from_quat(q).as_matrix()
        front = views['scene_front']
        np.testing.assert_allclose(front['position_m'], position, atol=1e-12, rtol=0)
        np.testing.assert_allclose(front['lookat_m'], position + rotation[:, 2], atol=1e-12, rtol=0)
        np.testing.assert_allclose(front['up'], -rotation[:, 1], atol=1e-12, rtol=0)

    def test_pinhole_projection_matches_selected_camera_matrix(self):
        views,_=load_camera_views()
        for view in views.values():
            K=np.asarray(view['intrinsics']); w,h=view['resolution']
            renderer=IntrinsicsCamera(K[0,0],K[1,1],K[0,2],K[1,2],znear=.02,zfar=20.)
            P=renderer.get_projection_matrix(w,h)
            xyz=np.array([.1,-.05,1.5])
            clip=P@np.array([xyz[0],-xyz[1],-xyz[2],1.])
            pixel=np.array([(clip[0]/clip[3]+1)*w/2,(1-clip[1]/clip[3])*h/2])
            target=np.array([K[0,0]*xyz[0]/xyz[2]+K[0,2],K[1,1]*xyz[1]/xyz[2]+K[1,2]])
            np.testing.assert_allclose(pixel,target,atol=1e-10)

    def test_overrides_are_copied_and_reject_built_cameras(self):
        views,_=load_camera_views(); view=views['scene_front']
        class Camera:
            is_built=False
        cam=Camera(); cam.intrinsics='old cached value'; cam.projection_matrix='old cached value'
        self.assertIs(configure_intrinsics(cam,view),cam)
        self.assertNotIn('intrinsics',cam.__dict__)
        view['intrinsics'][0][0]=1.
        self.assertNotEqual(cam._intrinsics_override[0,0],1.)
        cam.is_built=True
        with self.assertRaises(ValueError): configure_intrinsics(cam,view)


if __name__ == '__main__': unittest.main()
