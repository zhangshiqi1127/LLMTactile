"""Offline tests for the automatic known-mesh entry point."""
import sys

import numpy as np

from risk_mvp.frontend import locate_object, real_ac, wrist_views


def test_auto_asset_defaults(monkeypatch, tmp_path):
    asset = tmp_path/'apple.obj'
    asset.write_text('v 0 0 0')
    class Checked(Exception):
        pass

    def check(args):
        assert args.segmentation == 'depth'
        assert wrist_views.view_names(args.views) == ('wrist_1', 'wrist_3')
        raise Checked

    import pytest
    monkeypatch.setattr(real_ac.R, 'require_root', check)
    monkeypatch.setattr(sys, 'argv', ['grasp_ac', '--live', '--auto-wrist', '--asset', str(asset)])
    with pytest.raises(Checked):
        real_ac.main()
    assert wrist_views.view_names(3) == ('wrist_1', 'wrist_2', 'wrist_3')


def test_table_and_background_removal():
    depth = np.full((100, 100), .30)
    depth[30:70, 30:70] = .24
    depth[:10, :] = .6
    camera = dict(position_m=[-.42,-.2,.5], lookat_m=[-.42,-.2,.2], up=[0,1,0])
    k = np.array([[150.,0,50],[0,150.,50],[0,0,1]])
    box, mask = locate_object.depth_target((depth,k),camera,None,'wrist_3')
    assert mask[50,50] and not mask[:25].any() and not mask[:,75:].any()
    assert box == [22,22,78,78]


def test_cup_depth_projection_removes_base_without_cutting_grasp_mesh():
    import trimesh
    from risk_mvp.frontend.mesh_registration import depth_silhouette_mesh
    from risk_mvp.frontend.multiview_geometry import TABLE_Z, DEPTH_CLEARANCE_M

    # Open square cup with a solid bottom and four walls crossing the cutoff.
    base = np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) * .04
    vertices = np.c_[np.tile(base, (2,1)), TABLE_Z + np.repeat([0., .047], 4)]
    faces = [[0,1,2], [0,2,3]]
    for i in range(4):
        j = (i+1) % 4
        faces.extend([[i,j,j+4], [i,j+4,i+4]])
    mesh = trimesh.Trimesh(vertices.copy(), faces, process=False)
    projected = depth_silhouette_mesh(mesh)
    np.testing.assert_allclose(projected.bounds[:,2], TABLE_Z + np.array([DEPTH_CLEARANCE_M, .047]))
    assert np.allclose(projected.face_normals[:,2], 0)
    np.testing.assert_array_equal(mesh.vertices, vertices)
    np.testing.assert_array_equal(mesh.faces, faces)
