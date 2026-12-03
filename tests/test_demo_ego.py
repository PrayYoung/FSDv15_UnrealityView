import numpy as np
from PIL import Image
from unrealityview.demo.ego_car import project_vertices,orbit_camera,render_ego_car,SKINS,GROUND_Z,X_OFFSET,MESH_SCALE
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


def test_deterministic_painter_sorted_four_theme_car():
    pose,k=calibration();background=Image.new('RGB',(512,320),'#888888');fingerprints=[]
    for skin in SKINS:
        a,meta=render_ego_car(background,k,np.linalg.inv(pose),skin);b,_=render_ego_car(background,k,np.linalg.inv(pose),skin)
        assert a.size==(512,320) and meta['vehicle_pixels']>100 and np.array_equal(a,b)
        fingerprints.append(np.asarray(a).tobytes())
    assert len(set(fingerprints))==4
    _,meta=render_ego_car(background,k,np.linalg.inv(pose),scene_depth=np.ones((320,512)))
    assert meta['vehicle_pixels']==0


def test_grounded_roof_and_tire_contacts_across_orbit():
    pose,k=calibration()
    roof=np.array([[-.65,0,1.30],[.35,0,1.30]])*MESH_SCALE+[X_OFFSET,0,GROUND_Z]
    wheels=np.array([[x,y,0] for x in (-1.15,1.38) for y in (-.965,.965)])*MESH_SCALE+[X_OFFSET,0,GROUND_Z]
    assert np.all(wheels[:,2]==GROUND_Z)
    for yaw in np.linspace(-25,25,11):
        cam=np.linalg.inv(orbit_camera(pose,yaw))
        roof_uv,_=project_vertices(roof,k,cam);wheel_uv,_=project_vertices(wheels,k,cam)
        assert np.all((roof_uv[:,1]>=210)&(roof_uv[:,1]<=275))
        assert np.all((wheel_uv[:,1]>=230)&(wheel_uv[:,1]<=312))
    image,meta=render_ego_car(Image.new('RGB',(512,320),'#888888'),k,np.linalg.inv(pose))
    assert meta['supersampling']==2 and meta['overlay_rows']==[210,313]
    assert meta['vehicle_bounds_xyxy'][1]>=210 and meta['vehicle_bounds_xyxy'][3]<=312
    assert np.all(np.asarray(image)[:210]==136) and np.all(np.asarray(image)[313:]==136)
    assert meta['cropped_vehicle_fraction']<.05


def test_sprite_cache_is_pose_skin_and_intrinsics_specific():
    from unrealityview.demo.ego_car import clear_sprite_cache
    clear_sprite_cache();pose,k=calibration();cam=np.linalg.inv(pose);background=Image.new('RGB',(512,320),'#888888')
    first,a=render_ego_car(background,k,cam);second,b=render_ego_car(background,k,cam)
    assert not a['cache_hit'] and b['cache_hit'] and np.array_equal(first,second)
    _,moved=render_ego_car(background,k,np.linalg.inv(orbit_camera(pose,12)))
    _,skin=render_ego_car(background,k,cam,'comic');changed_k=k.copy();changed_k[0,0]*=1.01
    _,intrinsics=render_ego_car(background,changed_k,cam)
    assert not moved['cache_hit'] and not skin['cache_hit'] and not intrinsics['cache_hit']


def test_uncached_overlay_local_speed_budget():
    from unrealityview.demo.ego_car import benchmark_overlay
    pose,k=calibration();report=benchmark_overlay(Image.new('RGB',(512,320),'#888888'),k,np.linalg.inv(pose),repeats=9)
    assert report['ego_overlay_dynamic_ms']['median_ms']<25.,report
