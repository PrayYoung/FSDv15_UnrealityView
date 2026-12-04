"""Six real PandaSet camera views beside the preserved v3 Reality GIF.

CPU-only media assembly. Fetch exactly scene047 camera timestamps/JPEGs via ZIP
HTTP ranges; never save the native archive, source JPEGs, LiDAR, or model weights.
"""
import hashlib,io,json,subprocess,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
import fsspec
from unrealityview.data.cache import atomic_json

SEQUENCE='047'
FRAMES=list(range(12,80))
CAMERAS=['front_left_camera','front_camera','front_right_camera','left_camera','back_camera','right_camera']
LABELS=['FRONT LEFT','FRONT','FRONT RIGHT','LEFT','REAR','RIGHT']
CACHE=Path('.private/input_reality_047')
OUTPUT=Path('docs/showcase/input-vs-reality-047')
RENDER=Path('docs/results/pandaset-unrealityview-demo-512-v3/unreality_047_day_4styles.gif')
SIZE=(1312,412)
GIF_SIZE=(960,302)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def font(size):
    path=Path('/System/Library/Fonts/Supplemental/Arial.ttf')
    return ImageFont.truetype(str(path),size) if path.exists() else ImageFont.load_default(size=size)


def remote_zip(spec):
    url=f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{spec['filename']}"
    return fsspec.open(url,'rb',block_size=256*1024,cache_type='blockcache',cache_options={'maxblocks':8}).open()


def fetch_inputs(spec):
    CACHE.mkdir(parents=True,exist_ok=True);plan_file=CACHE/'plan.json'
    if plan_file.exists():
        plan=json.loads(plan_file.read_text())
        if plan['revision']!=spec['revision'] or plan['frames']!=FRAMES:raise ValueError('Cached plan mismatch')
    else:
        with remote_zip(spec) as remote,zipfile.ZipFile(remote) as archive:
            timestamps={name:np.asarray(json.loads(archive.read(f'pandaset/{SEQUENCE}/camera/{name}/timestamps.json'))) for name in CAMERAS}
            reference=timestamps['front_camera'];rows=[]
            for name in CAMERAS:
                for frame in FRAMES:
                    index=int(np.abs(timestamps[name]-reference[frame]).argmin());offset=float(timestamps[name][index]-reference[frame])
                    if abs(offset)>.06:raise ValueError('Camera timestamp skew exceeds60ms')
                    member=f'pandaset/{SEQUENCE}/camera/{name}/{index:02d}.jpg';info=archive.getinfo(member)
                    if info.file_size>8*2**20:raise ValueError('Unexpected large camera image')
                    rows.append(dict(camera=name,frame=frame,native_index=index,member=member,crc32=info.CRC,source_bytes=info.file_size,offset_seconds=offset))
            plan=dict(revision=spec['revision'],frames=FRAMES,rows=rows,source_jpeg_bytes=sum(r['source_bytes'] for r in rows))
            if plan['source_jpeg_bytes']>128*2**20:raise ValueError('Selected JPEGs exceed128MiB budget')
            atomic_json(plan_file,plan)
    print('SELECTED_SOURCE_JPEG_MIB',round(plan['source_jpeg_bytes']/2**20,2),flush=True)
    def worker(names):
        ledger_file=CACHE/('-'.join(names)+'.json');ledger=json.loads(ledger_file.read_text()) if ledger_file.exists() else {};records=[]
        wanted=[r for r in plan['rows'] if r['camera'] in names]
        # Each worker has an independent ZIP seek cursor. Original JPEGs stay in RAM.
        needed=[]
        for row in wanted:
            dest=CACHE/row['camera']/f"{row['frame']:02d}.png";prior=ledger.get(row['member'])
            if not prior or not dest.exists() or sha(dest)!=prior['preview_sha256']:needed.append(row)
        if needed:
            with remote_zip(spec) as remote,zipfile.ZipFile(remote) as archive:
                for i,row in enumerate(needed):
                    info=archive.getinfo(row['member'])
                    if (info.CRC,info.file_size)!=(row['crc32'],row['source_bytes']):raise ValueError('Pinned source inventory changed')
                    payload=archive.read(info) # ZipFile checks native member CRC.
                    with Image.open(io.BytesIO(payload)) as im:
                        preview=ImageOps.contain(im.convert('RGB'),(256,142),Image.Resampling.LANCZOS)
                        native_size=list(im.size)
                    dest=CACHE/row['camera']/f"{row['frame']:02d}.png";dest.parent.mkdir(parents=True,exist_ok=True);preview.save(dest)
                    ledger[row['member']]={**row,'source_sha256':hashlib.sha256(payload).hexdigest(),'native_size':native_size,'preview_sha256':sha(dest)}
                    if i%16==15:atomic_json(ledger_file,ledger);print('INPUT_PREVIEWS',','.join(names),i+1,'/',len(needed),flush=True)
                atomic_json(ledger_file,ledger)
        for row in wanted:records.append({**ledger[row['member']],**row})
        return records
    with ThreadPoolExecutor(max_workers=3) as pool:records=sum(list(pool.map(worker,[CAMERAS[:2],CAMERAS[2:4],CAMERAS[4:]])),[])
    return plan,records


def compose(frame,render):
    canvas=Image.new('RGB',SIZE,'#101820');draw=ImageDraw.Draw(canvas)
    draw.text((12,15),'INPUT  /  SIX REAL CAMERAS',font=font(20),fill='#f2f5f7')
    draw.text((796,15),'OUTPUT  /  REALITY VIEW',font=font(20),fill='#f2f5f7')
    for camera_index,(name,label) in enumerate(zip(CAMERAS,LABELS)):
        x=8+(camera_index%3)*256;y=52+(camera_index//3)*160
        draw.rectangle((x,y,x+254,y+158),fill='#172633')
        draw.text((x+6,y+2),label,font=font(12),fill='#c3d2dd')
        with Image.open(CACHE/name/f'{frame:02d}.png') as preview:canvas.paste(preview,(x+(256-preview.width)//2,y+18+(142-preview.height)//2))
    # Crop the existing Reality quadrant. No new inference or teacher substitution.
    canvas.paste(render.crop((0,0,512,320)),(792,52))
    draw.text((12,383),f'PandaSet 047  |  source frame {frame:02d}  |  synchronized 10 fps',font=font(14),fill='#c3d2dd')
    draw.text((796,383),'Generated elevated view; not ground truth',font=font(12),fill='#c3d2dd')
    return canvas


def main():
    spec=json.loads(Path('configs/pandaset_archive.json').read_text());plan,records=fetch_inputs(spec)
    from unrealityview.data.flying_cache import load_scene,CAMERAS as CACHE_ORDER
    tensors,_,_,_=load_scene(Path('.private/hybrid_p25_cache_links')/SEQUENCE,verify_rgb=False)
    for row in records:
        i=row['frame']-12;j=CACHE_ORDER.index(row['camera']);offset=float(tensors['camera_timestamps'][i,j]-tensors['camera_timestamps'][i,0])
        if abs(offset-row['offset_seconds'])>1e-5:raise ValueError('Native input alignment differs from the verified render cache')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    frames=[]
    with Image.open(RENDER) as im:
        if im.size!=(1024,640) or im.n_frames!=68:raise ValueError('Unexpected source render')
        for i,frame in enumerate(FRAMES):im.seek(i);frames.append(compose(frame,im.convert('RGB')))
    frames[31].save(OUTPUT/'poster.png')
    video=OUTPUT/'input-vs-reality-047.mp4'
    process=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{SIZE[0]}x{SIZE[1]}','-r','10','-i','-','-an','-c:v','libx264','-preset','medium','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
    for frame in frames:process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait():raise RuntimeError('Video encoding failed')
    # Fixed shared palette avoids palette changes between comparison frames.
    sample=Image.new('RGB',(328,103*8))
    for i,index in enumerate(np.linspace(0,67,8).astype(int)):sample.paste(frames[index].resize((328,103)),(0,i*103))
    palette=sample.quantize(colors=256,method=Image.Quantize.MEDIANCUT)
    gifs=[frame.resize(GIF_SIZE,Image.Resampling.LANCZOS).quantize(palette=palette,dither=Image.Dither.NONE) for frame in frames]
    gif=OUTPUT/'input-vs-reality-047.gif';gifs[0].save(gif,save_all=True,append_images=gifs[1:],duration=100,loop=0,optimize=True,disposal=1)
    with Image.open(gif) as check:
        if check.n_frames!=68 or check.size!=GIF_SIZE:raise ValueError('Comparison GIF verification failed')
    receipt=dict(sequence=SEQUENCE,source_frames=FRAMES,fps=10,duration_seconds=6.8,video_size=list(SIZE),gif_size=list(GIF_SIZE),matches_verified_cache_camera_offsets=True,left='Six native camera JPEGs, timestamp-aligned, resized preserving aspect ratio',right='Reality quadrant cropped from preserved v3 GIF;sharpstep700eagerrefiner;one neutral white ego car',render_source=str(RENDER),render_sha256=sha(RENDER),source_dataset=dict(**spec,full_archive_downloaded=False,selected_jpeg_bytes=plan['source_jpeg_bytes'],member_verification='Selected ZIP CRC and SHA256;not a new full-archive SHA validation'),camera_frame_samples=len(records),distinct_source_jpegs=len({r['member'] for r in records}),maximum_camera_skew_seconds=max(abs(r['offset_seconds']) for r in records),members=records,new_gpu_run=False,new_model_inference=False,reserved_scene_access=False,artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in OUTPUT.iterdir() if p.suffix in ('.png','.mp4','.gif')})
    atomic_json(OUTPUT/'comparison.json',receipt);print(json.dumps({k:v for k,v in receipt.items() if k!='members'},indent=2))


if __name__=='__main__':main()
