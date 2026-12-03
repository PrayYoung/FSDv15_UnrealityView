"""Deterministic supersampled triangle car in the front-camera-center FLU proxy.

Ground -1.60 m and center x +1.0 m are presentation assumptions, not measured
PandaSet vehicle extrinsics. All parts and the contact shadow share this frame.
"""
import math,time
from functools import lru_cache
import numpy as np
from PIL import Image,ImageFilter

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
    xs=np.linspace(-2.22,2.22,41);knots=[-2.22,-1.8,-1.25,-.65,.35,1.05,1.65,2.22]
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
            y=side*.965;count=40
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


def render_ego_car(background,k,cam_from_ego,skin='reality',scene_depth=None):
    start=time.perf_counter();original=np.asarray(background.convert('RGB') if isinstance(background,Image.Image) else background)
    if original.dtype!=np.uint8:original=np.uint8(np.clip(original,0,1)*255)
    h,w=original.shape[:2];scale=2;hh,ww=h*scale,w*scale;k=np.asarray(k,dtype=float).copy();k[:2]*=scale
    source=np.asarray(Image.fromarray(original).resize((ww,hh),Image.Resampling.BICUBIC),dtype=np.float32)/255
    zbuf=np.full((hh,ww),np.inf) if scene_depth is None else np.asarray(Image.fromarray(np.asarray(scene_depth,dtype=np.float32)).resize((ww,hh),Image.Resampling.NEAREST),dtype=np.float64)
    mask=np.zeros((hh,ww),bool);emission=np.zeros_like(source)
    # Inverse-project screen rays onto the assumed road plane: a smooth, filled
    # AO ellipse under the body plus four compact tire-contact darkenings.
    ys,xs=np.mgrid[:hh,:ww];rays=np.stack((xs+.5,ys+.5,np.ones_like(xs)),axis=-1)@np.linalg.inv(k).T;rotation=np.asarray(cam_from_ego)[:3,:3];translation=np.asarray(cam_from_ego)[:3,3];origin=-rotation.T@translation;directions=rays@rotation
    denominator=directions[...,2];distance=np.divide(GROUND_Z-origin[2],denominator,out=np.zeros_like(denominator),where=abs(denominator)>1e-9);plane=origin+distance[...,None]*directions
    px=(plane[...,0]-X_OFFSET)/MESH_SCALE[0];py=plane[...,1]/MESH_SCALE[1];shadow=.19*np.exp(-((px/2.0)**4+(py/.90)**4))
    for axle in (-1.15,1.38):
        for side in (-.965,.965):shadow+=.21*np.exp(-((px-axle)/.42)**2-((py-side)/.22)**2)
    shadow*=((distance>0)&(distance<zbuf));shadow=np.asarray(Image.fromarray(np.uint8(np.clip(shadow,0,.55)*255)).filter(ImageFilter.GaussianBlur(1.5*scale)),dtype=np.float32)/255
    source*=1-shadow[...,None]
    for vertices,normals,color,material in vehicle_mesh(skin):
        uv,z=project_vertices(vertices,k,cam_from_ego)
        if min(z)<=.05 or not np.isfinite(uv).all():continue
        lo=np.maximum(np.floor(uv.min(0)).astype(int),0);hi=np.minimum(np.ceil(uv.max(0)).astype(int),[ww-1,hh-1])
        if (hi<lo).any():continue
        a,b,c=uv;den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-9:continue
        yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1];x=xx+.5;y=yy+.5
        u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/den;v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/den;t=1-u-v
        weights=np.stack((u,v,t),axis=-1)/z;inverse=weights.sum(-1);depth=np.divide(1.,inverse,out=np.full_like(inverse,np.inf),where=abs(inverse)>1e-12);current=zbuf[lo[1]:hi[1]+1,lo[0]:hi[0]+1];visible=(u>=0)&(v>=0)&(t>=0)&(depth>0)&(depth<current)
        if not visible.any():continue
        perspective=weights[visible]*depth[visible,None];n=perspective@normals;position=perspective@vertices;rgb=_shade(n,position,color,material,cam_from_ego,skin)
        current[visible]=depth[visible];source[yy[visible],xx[visible]]=rgb;mask[yy[visible],xx[visible]]=True
        emission[yy[visible],xx[visible]]=color if material=='emissive' else 0
    if skin=='comic':
        outer=np.asarray(Image.fromarray(mask.astype('uint8')*255).filter(ImageFilter.MaxFilter(3)))>0;source[outer&~mask]=.02
    glow=np.asarray(Image.fromarray(np.uint8(np.clip(emission,0,1)*255)).filter(ImageFilter.GaussianBlur(2.2*scale)),np.float32)/255
    result=Image.fromarray(np.uint8(np.clip(source+.22*glow,0,1)*255)).resize((w,h),Image.Resampling.LANCZOS)
    # The presentation viewport keeps the illustrative ego overlay below traffic.
    projected_pixels=int(mask.sum());mask[:210*scale]=False;mask[313*scale:]=False
    result_array=np.array(result);result_array[:210]=original[:210];result_array[313:]=original[313:];result=Image.fromarray(result_array)
    rows,cols=np.where(mask);bounds=[int(cols.min()/scale),int(rows.min()/scale),int(cols.max()/scale),int(rows.max()/scale)] if len(rows) else None
    return result,dict(cpu_wall_ms=(time.perf_counter()-start)*1000,vehicle_pixels=int(mask.sum()/scale**2),vehicle_bounds_xyxy=bounds,skin=skin,supersampling=scale,overlay_rows=[210,313],cropped_vehicle_fraction=1-float(mask.sum())/max(projected_pixels,1),ground_z_m=GROUND_Z,x_offset_m=X_OFFSET,reference='front-camera-centerFLUproxy;groundheightandvehiclepositionassumed')
