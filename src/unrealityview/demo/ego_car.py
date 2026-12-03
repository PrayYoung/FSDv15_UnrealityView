"""Deterministic supersampled painter-sorted car in the front-camera-center FLU proxy.

Ground -1.60 m and center x +1.0 m are presentation assumptions, not measured
PandaSet vehicle extrinsics. All parts and the contact shadow share this frame.
"""
import math,time
from functools import lru_cache
import numpy as np
from PIL import Image

GROUND_Z=-1.60
X_OFFSET=1.0
MESH_SCALE=np.array([.80,.88,.90])
SKINS={
 'reality':dict(body=(.86,.90,.94),glass=(.025,.055,.075),light=(1.,.12,.08)),
 'comic':dict(body=(.93,.23,.045),glass=(.015,.055,.08),light=(1.,.13,.055)),
 'cyberpunk':dict(body=(.065,.075,.115),glass=(.015,.065,.08),light=(1.,.015,.24)),
 'alien':dict(body=(.48,.67,.61),glass=(.018,.12,.085),light=(.10,1.,.58)),
}


def project_vertices(vertices,k,cam_from_ego):
    vertices=np.asarray(vertices,dtype=np.float64);k=np.asarray(k,dtype=np.float64);transform=np.asarray(cam_from_ego,dtype=np.float64)
    xyz=vertices@transform[:3,:3].T+transform[:3,3];uvz=xyz@k.T
    uv=uvz[:,:2]/np.where(abs(xyz[:,2:3])>1e-10,xyz[:,2:3],np.nan)
    return uv,xyz[:,2]


def orbit_camera(camera_to_ego,yaw_degrees):
    angle=math.radians(yaw_degrees);c,s=math.cos(angle),math.sin(angle);rotation=np.eye(4);rotation[:2,:2]=[[c,-s],[s,c]]
    return rotation@np.asarray(camera_to_ego)


@lru_cache(maxsize=4)
def vehicle_mesh(skin):
    """Each triangle stores vertices, smooth normals, base color and material."""
    if skin not in SKINS:raise ValueError('Unknown vehicle skin')
    theme=SKINS[skin];triangles=[];shift=np.array([X_OFFSET,0,GROUND_Z])
    def patch(vertices,faces,material,color):
        vertices=np.asarray(vertices,dtype=np.float64);normals=np.zeros_like(vertices)
        for ids in faces:
            a,b,c=vertices[list(ids)];normal=np.cross(b-a,c-a)
            for i in ids:normals[i]+=normal
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10)
        for ids in faces:
            ids=list(ids);triangles.append((vertices[ids]*MESH_SCALE+shift,(normals[ids]/MESH_SCALE),np.asarray(color),material))
    # A continuous tapered fastback shell; longitudinal and cross-section normals
    # are shared before rasterization, so highlights do not break at triangle edges.
    xs=np.linspace(-2.22,2.22,25);knots=[-2.22,-1.8,-1.25,-.65,.35,1.05,1.65,2.22]
    widths=np.interp(xs,knots,[.72,.93,.99,1.,.99,.94,.86,.65]);roofs=np.interp(xs,knots,[.66,.82,1.08,1.30,1.30,1.02,.75,.60])
    vertices=[];rings=14
    for x,w,roof in zip(xs,widths,roofs):
        ys=np.array([-.72,-1,-1,-.94,-.77,-.53,0,.53,.77,.94,1,1,.72,0])*w
        zs=np.array([.24,.31,.53,.73,roof*.94,roof,roof,roof,roof*.94,.73,.53,.31,.24,.22])
        # Raise the side sill over each tire: the wheel arch is an actual opening.
        for j in (1,2,3,9,10,11):
            for axle in (-1.15,1.38):
                dx=abs(x-axle)
                if dx<.39:zs[j]=max(zs[j],.35+math.sqrt(.39**2-dx**2))
        if x<-1.15:zs=np.maximum(zs,.24+(-1.15-x)/1.07*.28)
        vertices.extend(np.column_stack((np.full(rings,x),ys,zs)))
    groups={}
    for i in range(len(xs)-1):
        x=(xs[i]+xs[i+1])/2
        for j in range(rings):
            material='body'
            if j in (3,4,7,8) and -1.25<x<.85:material='glass'
            if j in (4,5,6,7) and (-1.72<x<-.95 or .62<x<1.15):material='glass'
            if j in (12,13):material='trim'
            a=i*rings+j;b=i*rings+(j+1)%rings;c=(i+1)*rings+(j+1)%rings;d=(i+1)*rings+j
            groups.setdefault(material,[]).extend(((a,b,c),(a,c,d)))
    for mat,faces in groups.items():patch(vertices,faces,mat,theme.get(mat,(.035,.04,.045)))
    for end,reverse in ((0,True),(len(xs)-1,False)):
        ring=np.asarray(vertices[end*rings:(end+1)*rings]);center=ring.mean(0);v=np.vstack((ring,center));faces=[]
        for j in range(rings):faces.append((rings,(j+1)%rings,j) if reverse else (rings,j,(j+1)%rings))
        patch(v,faces,'body',theme['body'])
    def quad(v,color,material='trim'):patch(v,[(0,1,2),(0,2,3)],material,color)
    # Recessed arch liners, fine tire tread rings and a metallic radial alloy rim.
    for x in (-1.15,1.38):
        for side in (-1,1):
            y=side*.965;count=24
            for kind,radius,width,color in (('trim',.374,.17,(.025,.027,.032)),('rubber',.345,.19,(.025,.027,.029)),('metal',.245,.195,(.42,.46,.49))):
                verts=[]
                for yy in (y-width/2,y+width/2):
                    for angle in np.linspace(0,2*math.pi,count,endpoint=False):verts.append([x+radius*math.cos(angle),yy,.35+radius*math.sin(angle)])
                faces=[]
                for j in range(count):k=(j+1)%count;faces.extend(((j,k,count+k),(j,count+k,count+j)))
                patch(verts,faces,kind,color)
                outer=y+side*(width/2+.001);disc=[[x,outer,.35]]+[[x+radius*math.cos(a),outer,.35+radius*math.sin(a)] for a in np.linspace(0,2*math.pi,count,endpoint=False)]
                patch(disc,[(0,j+1,(j+1)%count+1) for j in range(count)],kind,color)
            for angle in np.linspace(0,2*math.pi,10,endpoint=False):
                yface=y+side*.100
                v=[[x+.055*math.cos(angle-.1),yface,.35+.055*math.sin(angle-.1)],[x+.23*math.cos(angle-.05),yface,.35+.23*math.sin(angle-.05)],[x+.23*math.cos(angle+.05),yface,.35+.23*math.sin(angle+.05)],[x+.055*math.cos(angle+.1),yface,.35+.055*math.sin(angle+.1)]]
                quad(v,(.10,.13,.16),'metal')
    # Thin full-width rear LED and recessed rear diffuser; no block red lamps.
    for y0,y1 in zip(np.linspace(-.64,.64,25)[:-1],np.linspace(-.64,.64,25)[1:]):
        curve=lambda y:-2.235+.055*(abs(y)/.64)**2
        quad([[curve(y0),y0,.589],[curve(y1),y1,.589],[curve(y1),y1,.618],[curve(y0),y0,.618]],theme['light'],'emissive')
    quad([[-2.24,-.51,.52],[-2.24,.51,.52],[-2.24,.57,.565],[-2.24,-.57,.565]],(.025,.03,.035))
    quad([[-2.247,-.16,.53],[-2.247,.16,.53],[-2.247,.16,.57],[-2.247,-.16,.57]],(.12,.15,.18))
    for side in (-1,1):
        quad([[2.23,side*.34,.54],[2.23,side*.57,.54],[2.23,side*.57,.567],[2.23,side*.34,.567]],(.8,.91,1.),'emissive')
        # Narrow side mirror and handles catch the sky reflection.
        y=side*1.03
        quad([[.46,y,.85],[.67,y,.86],[.65,y,.93],[.48,y,.94]],theme['body'],'metal')
        if skin=='cyberpunk':quad([[-1.,side*1.002,.30],[.92,side*.98,.30],[.92,side*.98,.318],[-1.,side*1.002,.318]],(.0,.8,1.),'emissive')
        if skin=='alien':
            for x in (-1.15,1.38):
                quad([[x-.16,side*1.035,.18],[x+.16,side*1.035,.18],[x+.13,side*1.035,.34],[x-.13,side*1.035,.34]],(.08,.9,.5),'emissive')
    return tuple(triangles)


def _shade(normals,positions,color,material,cam_from_ego,skin):
    normals=normals/np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),1e-10)
    camera=-np.asarray(cam_from_ego)[:3,:3].T@np.asarray(cam_from_ego)[:3,3];view=camera-positions;view/=np.maximum(np.linalg.norm(view,axis=-1,keepdims=True),1e-10)
    normals=np.where((normals*view).sum(-1,keepdims=True)<0,-normals,normals)
    sky=np.clip(normals[...,2:3]*.5+.5,0,1);key=np.array([-.45,-.35,.82]);key/=np.linalg.norm(key)
    lambert=np.maximum((normals*key).sum(-1,keepdims=True),0);half=view+key;half/=np.maximum(np.linalg.norm(half,axis=-1,keepdims=True),1e-10)
    spec=np.maximum((normals*half).sum(-1,keepdims=True),0)**(65 if material=='glass' else 38)
    fresnel=(1-np.clip((normals*view).sum(-1,keepdims=True),0,1))**4
    if material=='emissive':return np.broadcast_to(color,normals.shape)
    if material=='glass':return np.clip(color+sky*np.array([.055,.10,.14])+fresnel*np.array([.20,.27,.30])+spec*.6,0,1)
    amount=.33+.39*sky+.28*lambert
    if skin=='comic':amount=np.round(amount*5)/5
    return np.clip(color*amount+spec*(.32 if material in ('body','metal') else .05)+fresnel*.055,0,1)


@lru_cache(maxsize=4)
def _painter_mesh(skin):
    triangles=vehicle_mesh(skin);polygons=[];normals=[];colors=[];materials=[];i=0
    while i<len(triangles):
        v,n,c,m=triangles[i];vertices=np.vstack((v,v[-1]));normal=n.mean(0)
        if i+1<len(triangles):
            vv,nn,cc,mm=triangles[i+1]
            if mm==m and np.array_equal(c,cc) and np.array_equal(v[0],vv[0]) and np.array_equal(v[2],vv[1]):
                vertices=np.vstack((v,vv[2]));normal=(n.sum(0)+nn[2])/4;i+=1
        polygons.append(vertices);normals.append(normal);colors.append(c);materials.append(m);i+=1
    return np.asarray(polygons),np.asarray(normals),np.asarray(colors),np.asarray(materials)



def _sprite_key(skin,k,cam,width,height):
    # Sub-millimetre/milliradian pose precision and exact intrinsics/image size.
    return (skin,tuple(np.round(np.asarray(cam).reshape(-1),4)),tuple(np.asarray(k).reshape(-1)),width,height)


def _raster_sprite(skin,k,cam,width,height):
    import cv2
    scale=2;hh,ww=height*scale,width*scale;k=np.asarray(k,dtype=float);cam=np.asarray(cam,dtype=float)
    polygons,normals,colors,materials=_painter_mesh(skin);vertices=polygons.reshape(-1,3)
    projected,z=project_vertices(vertices,k,cam);projected=projected.reshape(-1,4,2)*scale;depth=z.reshape(-1,4)
    valid=(depth.min(1)>.05)&np.isfinite(projected).all((1,2))
    valid&=(projected[:,:,0].max(1)>=0)&(projected[:,:,0].min(1)<ww)&(projected[:,:,1].max(1)>=210*scale)&(projected[:,:,1].min(1)<min(313,height)*scale)
    ids=np.flatnonzero(valid);order=ids[np.argsort(-depth[ids].mean(1),kind='stable')]
    # Uniform materials are shaded together; only scan conversion is per polygon,
    # and cv2 fills each complete convex face in C++ (no Python pixel grids).
    shaded=np.zeros_like(colors);centers=polygons.mean(1)
    for material in np.unique(materials):
        take=materials==material;shaded[take]=_shade(normals[take],centers[take],colors[take],str(material),cam,skin)
    if not len(order):return (0,0,np.zeros((0,0,4),np.uint8)),dict(vehicle_pixels=0,vehicle_bounds_xyxy=None,cropped_vehicle_fraction=0.)
    visible_projection=projected[order]
    ox=max(0,int(np.floor(visible_projection[:,:,0].min()/2))*2-24);oy=max(0,int(np.floor(visible_projection[:,:,1].min()/2))*2-16)
    ex=min(ww,int(np.ceil(visible_projection[:,:,0].max()/2))*2+24);ey=min(hh,int(np.ceil(visible_projection[:,:,1].max()/2))*2+16)
    rw=ex-ox;rh=ey-oy
    rgba=np.zeros((rh,rw,4),np.uint8)
    projected=projected-np.array([ox,oy])
    points=np.rint(np.clip(projected,-32700,32700)).astype(np.int32);rgb=np.uint8(np.clip(shaded,0,1)*255)
    face_colors=[(*color,255 if material=='emissive' else 254) for color,material in zip(rgb.tolist(),materials)]
    for index in order:cv2.fillConvexPoly(rgba,points[index],face_colors[index],lineType=cv2.LINE_8)
    emission=np.where((rgba[:,:,3]==255)[:,:,None],rgba[:,:,:3],0)
    rgba[:,:,3]=np.where(rgba[:,:,3]>0,255,0);car_mask=rgba[:,:,3].copy()
    if skin=='comic':
        outline=cv2.dilate(car_mask,np.ones((3,3),np.uint8));take=(outline>0)&(car_mask==0);rgba[take]=(5,5,5,255)
    # Project filled concentric ground ellipses; no per-pixel inverse rays/powers.
    top=max(0,210*scale-oy);bottom=min(rh,313*scale-oy)
    shadow=np.zeros((rh,rw),np.uint8);angles=np.linspace(0,2*np.pi,48,endpoint=False)
    def ellipse(x,y,rx,ry,alpha):
        world=np.column_stack(((x+rx*np.cos(angles))*MESH_SCALE[0]+X_OFFSET,(y+ry*np.sin(angles))*MESH_SCALE[1],np.full(len(angles),GROUND_Z)))
        uv,zz=project_vertices(world,k,cam)
        if (zz>.05).all():cv2.fillConvexPoly(shadow,np.rint(uv*scale-[ox,oy]).astype(np.int32),alpha)
    for radius,alpha in ((1.13,15),(1.,28),(.83,43),(.65,49)):ellipse(0,0,2.*radius,.90*radius,alpha)
    for axle in (-1.15,1.38):
        for side in (-.965,.965):ellipse(axle,side,.37,.18,77)
    # Downsample coverage/color first; blur only the final-resolution ROI.
    full_car_coverage=float(car_mask.sum());rgba[:top]=0;rgba[bottom:]=0;car_mask[:top]=0;car_mask[bottom:]=0
    cropped_fraction=max(0.,1-float(car_mask.sum())/max(full_car_coverage,1))
    target_size=(rw//2,rh//2);rgba=cv2.resize(rgba,target_size,interpolation=cv2.INTER_AREA);mask=cv2.resize(car_mask,target_size,interpolation=cv2.INTER_AREA)
    shadow=cv2.GaussianBlur(cv2.resize(shadow,target_size,interpolation=cv2.INTER_AREA),(0,0),1.5).astype(np.float32)/255
    alpha=rgba[:,:,3].astype(np.float32)/255;combined_alpha=alpha+shadow*(1-alpha)
    glow=cv2.GaussianBlur(cv2.resize(emission,target_size,interpolation=cv2.INTER_AREA),(0,0),2.2)
    rgba[:,:,:3]=cv2.addWeighted(rgba[:,:,:3],1.,glow,.22,0)
    rgba[:,:,3]=np.uint8(np.maximum(combined_alpha,glow.max(2).astype(np.float32)/255*.22)*255)
    low_top=max(0,210-oy//2);low_bottom=min(rh//2,313-oy//2)
    rgba[:low_top]=0;rgba[low_bottom:]=0;mask[:low_top]=0;mask[low_bottom:]=0
    yy,xx=np.where(rgba[:,:,3]>0)
    if not len(yy):return (0,0,np.zeros((0,0,4),np.uint8)),dict(vehicle_pixels=0,vehicle_bounds_xyxy=None,cropped_vehicle_fraction=0.)
    x0,x1=int(xx.min()),int(xx.max())+1;y0,y1=int(yy.min()),int(yy.max())+1
    my,mx=np.where(mask>127);bounds=[int(mx.min())+ox//2,int(my.min())+oy//2,int(mx.max())+ox//2,int(my.max())+oy//2] if len(my) else None
    return (x0+ox//2,y0+oy//2,rgba[y0:y1,x0:x1].copy()),dict(vehicle_pixels=int((mask>127).sum()),vehicle_bounds_xyxy=bounds,cropped_vehicle_fraction=cropped_fraction,painter_polygons=len(order),minimum_camera_depth_m=float(depth[valid].min()) if valid.any() else float('inf'))


@lru_cache(maxsize=128)
def _cached_sprite(key):
    skin,pose,intrinsics,width,height=key
    return _raster_sprite(skin,np.asarray(intrinsics).reshape(3,3),np.asarray(pose).reshape(4,4),width,height)


def clear_sprite_cache():_cached_sprite.cache_clear()


def render_ego_car(background,k,cam_from_ego,skin='reality',scene_depth=None,use_cache=True):
    start=time.perf_counter();original=np.array(background.convert('RGB') if isinstance(background,Image.Image) else background,copy=True)
    if original.dtype!=np.uint8:original=np.uint8(np.clip(original,0,1)*255)
    h,w=original.shape[:2];key=_sprite_key(skin,k,cam_from_ego,w,h);hits=_cached_sprite.cache_info().hits
    (x,y,sprite),geometry=_cached_sprite(key) if use_cache else _raster_sprite(skin,k,cam_from_ego,w,h)
    cache_hit=use_cache and _cached_sprite.cache_info().hits>hits
    if sprite.size:
        sh,sw=sprite.shape[:2];roi=original[y:y+sh,x:x+sw];alpha=sprite[:,:,3:4].astype(np.uint16);color=sprite[:,:,:3].astype(np.uint16)
        if scene_depth is not None:
            visible=np.asarray(scene_depth)[y:y+sh,x:x+sw]>geometry['minimum_camera_depth_m'];alpha=alpha*visible[:,:,None];color=color*visible[:,:,None]
            if not visible.any():geometry={**geometry,'vehicle_pixels':0,'vehicle_bounds_xyxy':None}
        # Sprite color is already premultiplied; exact integer alpha blend in ROI.
        roi[:]=np.minimum(255,color+(roi.astype(np.uint16)*(255-alpha)+127)//255).astype(np.uint8)
    return Image.fromarray(original),dict(cpu_wall_ms=(time.perf_counter()-start)*1000,**geometry,skin=skin,supersampling=2,overlay_rows=[210,313],ground_z_m=GROUND_Z,x_offset_m=X_OFFSET,cache_hit=cache_hit,renderer='OpenCVpainter_sorted_convex_faces;cachedpremultipliedRGBA',reference='front-camera-centerFLUproxy;groundheightandvehiclepositionassumed',scene_occlusion='Approximatewhole-sprite minimum depth;not a per-pixel zbuffer')


def benchmark_overlay(background,k,cam,skin='reality',repeats=15):
    import cv2
    cv2.setNumThreads(1)
    render_ego_car(background,k,cam,skin,use_cache=False);render_ego_car(background,k,cam,skin,use_cache=True)
    result={}
    for name,cached in (('ego_overlay_dynamic_ms',False),('ego_overlay_cached_ms',True)):
        values=[render_ego_car(background,k,cam,skin,use_cache=cached)[1]['cpu_wall_ms'] for _ in range(repeats)]
        result[name]=dict(median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),fps=float(1000/np.median(values)),repeats=repeats,device='CPU',includes='Freshpainterraster+blend' if not cached else 'WarmRGBAcachelookup+blend',opencv_threads=1)
    return result
