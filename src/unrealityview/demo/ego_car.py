"""Pure NumPy pinhole/z-buffer vehicle overlay in a caller-defined FLU frame.

The compact PandaSet reference is front-camera-center FLU, not a measured IMU
or vehicle-center frame. Callers must disclose that distinction.
"""
import math,time
import numpy as np
from PIL import Image,ImageFilter

SKINS={
 'reality':dict(body=(.87,.90,.91),glass=(.07,.13,.18),light=(1.,.89,.63)),
 'comic':dict(body=(.95,.26,.08),glass=(.04,.16,.26),light=(1.,.98,.59)),
 'cyberpunk':dict(body=(.07,.08,.12),glass=(.04,.17,.22),light=(.0,1.,1.)),
 'alien':dict(body=(.35,.72,.55),glass=(.02,.25,.20),light=(.15,1.,.64)),
}


def project_vertices(vertices,k,cam_from_ego):
    vertices=np.asarray(vertices,dtype=np.float64);k=np.asarray(k,dtype=np.float64);transform=np.asarray(cam_from_ego,dtype=np.float64)
    xyz=vertices@transform[:3,:3].T+transform[:3,3];uvz=xyz@k.T
    uv=uvz[:,:2]/np.where(abs(xyz[:,2:3])>1e-10,xyz[:,2:3],np.nan)
    return uv,xyz[:,2]


def orbit_camera(camera_to_ego,yaw_degrees):
    angle=math.radians(yaw_degrees);c,s=math.cos(angle),math.sin(angle);rotation=np.eye(4);rotation[:2,:2]=[[c,-s],[s,c]]
    return rotation@np.asarray(camera_to_ego)


def vehicle_mesh(skin):
    if skin not in SKINS:raise ValueError('Unknown vehicle skin')
    theme=SKINS[skin];triangles=[]
    def face(vertices,color,emissive=False):
        v=np.asarray(vertices,dtype=np.float64)
        for i in range(1,len(v)-1):triangles.append((np.stack((v[0],v[i],v[i+1])),np.asarray(color),emissive))
    def box(x0,x1,y0,y1,z0,z1,color):
        v=np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]])
        for ids in ((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)):face(v[list(ids)],color)
    hover=.55 if skin=='alien' else 0.
    sections=[]
    for x,w in ((-2.25,.62),(-1.9,.88),(-.9,.96),(.9,.96),(1.9,.83),(2.25,.58)):
        sections.append(np.array([[x,-w*.65,.30+hover],[x,-w,.48+hover],[x,-w,.78+hover],[x,-w*.8,.92+hover],[x,w*.8,.92+hover],[x,w,.78+hover],[x,w,.48+hover],[x,w*.65,.30+hover]]))
    face(sections[0][::-1],theme['body']);face(sections[-1],theme['body'])
    for a,b in zip(sections[:-1],sections[1:]):
        for i in range(8):face([a[i],a[(i+1)%8],b[(i+1)%8],b[i]],theme['body'])
    cabin=np.array([[-1.3,-.76,.9], [1.15,-.76,.9],[1.15,.76,.9],[-1.3,.76,.9],[-.85,-.58,1.5],[.5,-.58,1.5],[.5,.58,1.5],[-.85,.58,1.5]])+np.array([0,0,hover])
    for ids,color in (((4,5,6,7),theme['body']),((0,1,5,4),theme['glass']),((1,2,6,5),theme['glass']),((2,3,7,6),theme['glass']),((3,0,4,7),theme['glass'])):face(cabin[list(ids)],color)
    for x in (-1.42,1.40):
        for y in (-.96,.96):
            if skin=='alien':
                box(x-.2,x+.2,y-.15,y+.15,.15,.65,theme['light']);continue
            for i in range(12):
                a=2*math.pi*i/12;b=2*math.pi*(i+1)/12
                ring=lambda angle,side:np.array([x+.35*math.cos(angle),y+side*.12,.36+.35*math.sin(angle)])
                face([ring(a,-1),ring(b,-1),ring(b,1),ring(a,1)],(.025,.025,.03))
                for side in (-1,1):face([[x,y+side*.121,.36],ring(a,side),ring(b,side)],(.27,.29,.32))
    for y in (-.5,.5):
        face([[2.26,y-.18,.57+hover],[2.26,y+.18,.57+hover],[2.26,y+.18,.76+hover],[2.26,y-.18,.76+hover]],theme['light'],True)
        face([[-2.26,y-.18,.56+hover],[-2.26,y-.18,.74+hover],[-2.26,y+.18,.74+hover],[-2.26,y+.18,.56+hover]],(1.,.03,.06),True)
    if skin=='cyberpunk':
        for y in (-.97,.97):box(-1.7,1.6,y-.02,y+.02,.32,.37,(.1,.9,1.))
        box(-2.27,-2.25,-.7,.7,.78,.83,(1.,.0,.6))
    return triangles


def render_ego_car(background,k,cam_from_ego,skin='reality',scene_depth=None):
    start=time.perf_counter();source=np.asarray(background.convert('RGB') if isinstance(background,Image.Image) else background)
    if source.dtype==np.uint8:source=source.astype(np.float32)/255
    source=source.copy();h,w=source.shape[:2];zbuf=np.full((h,w),np.inf) if scene_depth is None else np.asarray(scene_depth,dtype=np.float64).copy();mask=np.zeros((h,w),bool);emission=np.zeros_like(source)
    # Project a soft elliptical contact shadow from the FLU ground plane.
    yy,xx=np.mgrid[-1.4:1.4:25j,-2.9:2.9:41j];points=np.stack((xx,yy,np.zeros_like(xx)),axis=-1).reshape(-1,3);uv,z=project_vertices(points,k,cam_from_ego);alpha=np.exp(-((points[:,0]/2.2)**2+(points[:,1]/.85)**2))*0.27
    shadow=np.zeros((h,w),np.float32)
    for p,depth,a in zip(uv,z,alpha):
        if depth>.05 and np.isfinite(p).all():
            x,y=np.rint(p).astype(int)
            if 0<=x<w and 0<=y<h and depth<zbuf[y,x]+.02:shadow[y,x]=max(shadow[y,x],a)
    shadow=np.asarray(Image.fromarray(np.uint8(shadow*255)).filter(ImageFilter.GaussianBlur(3)),dtype=np.float32)/255
    source*=1-shadow[...,None]
    light=np.array([-.3,-.5,1.]);light/=np.linalg.norm(light)
    for vertices,color,emissive in vehicle_mesh(skin):
        uv,z=project_vertices(vertices,k,cam_from_ego)
        if min(z)<=.05 or not np.isfinite(uv).all():continue
        lo=np.maximum(np.floor(uv.min(0)).astype(int),0);hi=np.minimum(np.ceil(uv.max(0)).astype(int),[w-1,h-1])
        if (hi<lo).any():continue
        a,b,c=uv;den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-9:continue
        ys,xs=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1];px=xs+.5;py=ys+.5
        u=((b[1]-c[1])*(px-c[0])+(c[0]-b[0])*(py-c[1]))/den;v=((c[1]-a[1])*(px-c[0])+(a[0]-c[0])*(py-c[1]))/den;t=1-u-v
        depth=1/(u/z[0]+v/z[1]+t/z[2]);current=zbuf[lo[1]:hi[1]+1,lo[0]:hi[0]+1];visible=(u>=0)&(v>=0)&(t>=0)&(depth<current)
        normal=np.cross(vertices[1]-vertices[0],vertices[2]-vertices[0]);normal/=max(np.linalg.norm(normal),1e-12);shade=.35+.65*abs(normal@light)
        if skin=='comic':shade=round(shade*3)/3
        rgb=color if emissive else np.clip(color*shade,0,1)
        current[visible]=depth[visible];source[ys[visible],xs[visible]]=rgb;mask[ys[visible],xs[visible]]=True
        if emissive:emission[ys[visible],xs[visible]]=color
    if skin=='comic':
        silhouette=Image.fromarray(mask.astype('uint8')*255);outer=np.asarray(silhouette.filter(ImageFilter.MaxFilter(5)))>0;source[outer&~mask]=.02
    glow=np.asarray(Image.fromarray(np.uint8(np.clip(emission,0,1)*255)).filter(ImageFilter.GaussianBlur(3)),np.float32)/255
    result=Image.fromarray(np.uint8(np.clip(source+.25*glow,0,1)*255))
    return result,dict(cpu_wall_ms=(time.perf_counter()-start)*1000,vehicle_pixels=int(mask.sum()),skin=skin,reference='caller-definedFLU;PandaSetfront-camera-centerproxy')
