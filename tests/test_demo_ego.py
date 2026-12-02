import numpy as np
from PIL import Image
from unrealityview.demo.ego_car import project_vertices,orbit_camera,render_ego_car,SKINS
from prepare_chase_teacher import chase_calibration
from unrealityview.data.real_world import CV_TO_FLU


def calibration():
    front=np.eye(4);front[:3,:3]=CV_TO_FLU
    pose,k=chase_calibration(front,width=512,height=320,back=5.5,height_m=3,pitch=17)
    return pose,k


def test_exact_pinhole_and_camera_rotation_lock():
    k=np.array([[200,0,256],[0,200,160],[0,0,1.]])
    uv,z=project_vertices([[0,0,5],[1,2,5]],k,np.eye(4));np.testing.assert_allclose(uv,[[256,160],[296,240]]);np.testing.assert_allclose(z,[5,5])
    pose,k=calibration();points=np.array([[0,0,0],[1,.5,1],[-1,-.7,.4]])
    for yaw in (-25,-12,0,12,25):
        rotated=orbit_camera(pose,yaw);rotation=orbit_camera(np.eye(4),yaw)
        actual=project_vertices(points,k,np.linalg.inv(rotated))[0]
        expected=project_vertices(points@rotation[:3,:3],k,np.linalg.inv(pose))[0]
        np.testing.assert_allclose(actual,expected,atol=1e-9)


def test_deterministic_z_buffered_four_theme_car():
    pose,k=calibration();background=Image.new('RGB',(512,320),'#888888');fingerprints=[]
    for skin in SKINS:
        a,meta=render_ego_car(background,k,np.linalg.inv(pose),skin);b,_=render_ego_car(background,k,np.linalg.inv(pose),skin)
        assert a.size==(512,320) and meta['vehicle_pixels']>100 and np.array_equal(a,b)
        fingerprints.append(np.asarray(a).tobytes())
    assert len(set(fingerprints))==4
    _,meta=render_ego_car(background,k,np.linalg.inv(pose),scene_depth=np.ones((320,512)))
    assert meta['vehicle_pixels']==0
