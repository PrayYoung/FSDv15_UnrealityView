"""Loopback-only FastAPI cockpit. Launch: uv run python -m app.server"""
from collections import OrderedDict
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import threading
import time
from typing import Annotated,Literal
from uuid import UUID
import numpy as np
from PIL import Image
import torch
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,ConfigDict,Field,field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware
from unrealityview.checkpoint import load_checkpoint
from unrealityview.data.cache import resolve_safe_subpath,load_episode,episode_grid
from unrealityview.data.dataset import stage_uve_tokens
from unrealityview.data.flying_cache import CAMERAS as FLYING_CAMERAS,decode_images,load_scene,unpack_mask
from unrealityview.demo.ego_car import orbit_camera,render_ego_car
from unrealityview.demo.orbit import ego_pose,encode_camera_reference
from unrealityview.device import select_device,synchronize,autocast_for
from unrealityview.geometry import ground_raycast,project_waypoints,ego_waypoints
from unrealityview.models.pretrained_taesd import PretrainedTAESD
from unrealityview.runtime.ring_buffer_engine import UVERingBuffer,RealityViewStreamingEngine
from unrealityview.models.lora import LoRAWeightManager,load_lora

APP_DIR=Path(__file__).resolve().parent
DATA_ROOT=Path(os.environ.get("UNREALITYVIEW_DATA","outputs/real_dataset")).resolve()
CHECKPOINT=Path(os.environ.get("UNREALITYVIEW_CHECKPOINT","outputs/real_train/checkpoint")).resolve()
LORA_DIR=Path(os.environ.get("UNREALITYVIEW_LORA_DIR","outputs/adapters")).resolve()
STYLES_DATA_DIR=Path(os.environ.get("UNREALITYVIEW_STYLES_DATA","outputs/styles")).resolve()
FLYING_CACHE_DIR=Path(os.environ.get("UNREALITYVIEW_FLYING_CACHE",".private/hybrid_p25_cache_links")).resolve()
FLYING_STYLE_DIR=Path(os.environ.get("UNREALITYVIEW_FLYING_STYLE_DIR",".private/flying_style_adapters")).resolve()


def _resolve_default_flying_adapter():
    env_path=os.environ.get("UNREALITYVIEW_FLYING_ADAPTER")
    if env_path:return Path(env_path).resolve()
    state_path=Path(".private/difix_sharp_state.json")
    if state_path.is_file():
        try:
            candidate=Path(json.loads(state_path.read_text())["result_dir"])/"best_val_ema.safetensors"
            if candidate.is_file():return candidate.resolve()
        except (OSError,ValueError,KeyError):pass
    return Path("outputs/flying_train/best_val_ema.safetensors").resolve()


FLYING_ADAPTER_PATH=_resolve_default_flying_adapter()
PORT=int(os.environ.get("UNREALITYVIEW_PORT","8088"))
app=FastAPI(title="UnrealityView",docs_url=None,redoc_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","testserver"])
app.mount("/static",StaticFiles(directory=APP_DIR/"static"),name="static")
_lock=threading.Lock()
_models=None
_episode_cache=OrderedDict()
_sessions=OrderedDict()
_style_manager=None
_adapter_cache={}
_flying_cache=OrderedDict()
_flying_runtime=None
_flying_style_cache={}


class TapGoal(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False,strict=True)
    u:float=Field(ge=0,le=320)
    v:float=Field(ge=0,le=192)


class RenderRequest(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False,strict=True)
    episode:str=Field(min_length=1,max_length=120)
    chunk:int=Field(default=1,ge=1,le=10000)
    nfe:Literal[1,2,4]=1
    source:Literal["model","ground_truth"]="ground_truth"
    rollout:Literal["teacher_forced","closed_loop"]="teacher_forced"
    interleaving:bool=True
    tiled:bool=False
    style:Literal["reality","comic","cyberpunk","hybrid"]="reality"
    style_strength:float=Field(default=1.,ge=0,le=1.5)
    closed_loop:bool=False
    goal:TapGoal|None=None
    session_id:str=Field(pattern=r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
    seed:int=Field(default=42,ge=0,le=2**31-1)

    @field_validator("nfe",mode="before")
    @classmethod
    def integer_nfe(cls,value):
        if type(value) is not int:
            raise ValueError("nfe must be an integer, not a boolean or float")
        return value


class FlyingRenderRequest(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False,strict=True)
    scene:str=Field(min_length=1,max_length=120)
    chunk:int=Field(default=1,ge=1,le=9)
    yaw:float=Field(default=0.,ge=-25.,le=25.)
    ego_overlay:bool=True
    source:Literal["model","teacher","rough"]="teacher"
    style:Literal["reality","comic","ukiyoe"]="reality"
    style_strength:float=Field(default=1.,ge=0.,le=1.)


def flying_style_adapter_path(style):
    if not FLYING_STYLE_DIR.is_dir():return None
    for relative in (f"{style}_lora.safetensors",f"{style}_distill_v2_lora.safetensors",f"{style}_distill_lora.safetensors",f"{style}/{style}_lora.safetensors"):
        path=resolve_safe_subpath(FLYING_STYLE_DIR,relative)
        if path.is_file():return path
    return None


def flying_style_prompt_path(style):
    if not FLYING_STYLE_DIR.is_dir():return None
    for relative in (f"{style}_prompt.safetensors",f"{style}/{style}_prompt.safetensors"):
        path=resolve_safe_subpath(FLYING_STYLE_DIR,relative)
        if path.is_file():return path
    return None


def available_flying_styles():
    return ["reality"]+[style for style in ("comic","ukiyoe") if flying_style_adapter_path(style) is not None]


def flying_scenes_list():
    if not FLYING_CACHE_DIR.is_dir():return []
    selection_path=Path("configs/flying_export_selection.json")
    entries={}
    if selection_path.is_file():
        selection=json.loads(selection_path.read_text())
        for chunk in selection.get("chunks",[]):
            for entry in chunk.get("scenes",[]):
                if entry.get("split") in ("train","val"):
                    entries[entry["sequence"]]=entry
    rows=[]
    for path in sorted(FLYING_CACHE_DIR.iterdir()):
        if not path.is_dir():continue
        seq=path.name
        if entries and seq not in entries:continue
        if not ((path/"manifest.json").is_file() and (path/"cache.safetensors.gz").is_file()):continue
        try:
            meta=json.loads((path/"metadata.json").read_text())
            if meta.get("split") not in ("train","val"):continue
            info=entries.get(seq,{})
            rows.append({"id":seq,"split":meta["split"],"frames":int(len(meta.get("frame_indices",[])) or 68),
                         "fps":10.0,"tags":info.get("tags",[]),"source":"pandaset"})
        except (OSError,ValueError,KeyError):continue
    return rows


@app.middleware("http")
async def local_security(request:Request,call_next):
    origin=request.headers.get("origin")
    if origin and origin not in (f"http://127.0.0.1:{PORT}",f"http://localhost:{PORT}"):
        return JSONResponse({"detail":"Origin not allowed"},status_code=403)
    response=await call_next(request)
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["Content-Security-Policy"]="default-src 'self'; img-src 'self' data:; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'"
    return response


@app.get("/")
def index():
    return FileResponse(APP_DIR/"index.html")


@app.get("/api/health")
def health():
    return {"status":"ok","device":str(select_device()),"checkpoint_available":(CHECKPOINT/"model.safetensors").is_file(),
            "dataset_available":any(DATA_ROOT.glob("*/*/episode.safetensors")),
            "styles_available":available_styles(),
            "flying_scenes_available":bool(flying_scenes_list()),
            "flying_model_available":bool(_flying_runtime is not None or (torch.cuda.is_available() and FLYING_ADAPTER_PATH.is_file())),
            "flying_styles_available":available_flying_styles(),
            "purpose":"Independent research prototype; no vehicle control"}


def adapter_path(style):
    for relative in (f"{style}_lora.safetensors",f"{style}/{style}_lora.safetensors"):
        path=resolve_safe_subpath(LORA_DIR,relative)
        if path.is_file():return path
    return None


def available_styles():
    styles=["reality"]+[style for style in ("comic","cyberpunk") if adapter_path(style) is not None]
    if "comic" in styles and "cyberpunk" in styles:styles.append("hybrid")
    return styles


def apply_style(model,style,strength):
    global _style_manager,_adapter_cache
    if _style_manager is None or _style_manager.model is not model:
        _style_manager=LoRAWeightManager(model);_adapter_cache={}
    requested=[]
    names=[] if style=="reality" or strength==0 else ["comic","cyberpunk"] if style=="hybrid" else [style]
    for name in names:
        path=adapter_path(name)
        if path is None:raise HTTPException(409,f"No trained {name} adapter is installed")
        key=(str(path),path.stat().st_mtime_ns,path.stat().st_size)
        if key not in _adapter_cache:
            try:
                adapter=load_lora(path,expected_base=_style_manager.base_sha256)
                if adapter.style!=name:raise ValueError("Adapter style identity mismatch")
                _adapter_cache={k:v for k,v in _adapter_cache.items() if k[0]!=str(path)}
                _adapter_cache[key]=adapter
            except (ValueError,KeyError,OSError) as error:raise HTTPException(409,f"Incompatible {name} adapter: {error}")
        requested.append((name,_adapter_cache[key],strength*(.55 if style=="hybrid" else 1.)))
    try:metrics=_style_manager.apply_adapters(requested)
    except ValueError as error:raise HTTPException(422,str(error))
    return {"active_style":style if names else "reality","style_strength":strength,
            "lora_size_mb":metrics["adapter_mib"],"lora_merge_ms":metrics["merge_ms"],
            "lora_cache_hit":metrics["cache_hit"]}


@app.get("/api/episodes")
def episodes():
    rows=[]
    for path in sorted(DATA_ROOT.glob("*/*/episode.safetensors")):
        try:
            metadata=json.loads(path.with_name("metadata.json").read_text())
            rows.append({"id":str(path.parent.relative_to(DATA_ROOT)),"frames":metadata["frames"],
                         "source":metadata.get("source","unknown"),"fps":metadata.get("fps",36),
                         "target_view":metadata.get("target_view","elevated_chase")})
        except (OSError,ValueError,KeyError):
            continue
    return {"episodes":rows}


@app.get("/api/assets/{path:path}")
def asset(path:str):
    try: target=resolve_safe_subpath(DATA_ROOT,path)
    except ValueError as e: raise HTTPException(400,str(e))
    if target.suffix.lower() not in (".jpg",".jpeg",".png",".gif") or not target.is_file():
        raise HTTPException(404,"Image not found")
    return FileResponse(target)


@app.get("/api/style-assets/{style}/{path:path}")
def style_asset(style:str,path:str):
    if style not in ("comic","cyberpunk"):raise HTTPException(404,"Style reference not found")
    try:target=resolve_safe_subpath(STYLES_DATA_DIR/style,path)
    except ValueError as error:raise HTTPException(400,str(error))
    if target.suffix!=".png" or not target.is_file():raise HTTPException(404,"Style reference image not found")
    return FileResponse(target)


def image_url(image):
    buf=BytesIO();image.save(buf,format="JPEG",quality=88)
    return "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def video_urls(video):
    array=((video[0].detach().float().cpu().clamp(-1,1)+1)*127.5).round().to(torch.uint8).permute(1,2,3,0).numpy()
    return [image_url(Image.fromarray(frame)) for frame in array]


def get_episode(path):
    key=str(path)
    if key not in _episode_cache:
        _episode_cache[key]=load_episode(path/"episode.safetensors")
        while len(_episode_cache)>2: _episode_cache.popitem(last=False)
    _episode_cache.move_to_end(key)
    return _episode_cache[key]


def get_models():
    global _models
    if _models is None:
        if not (CHECKPOINT/"model.safetensors").is_file():
            raise HTTPException(409,"No trained checkpoint. Load a trained checkpoint or select reference frames.")
        device=select_device()
        model,policy,config=load_checkpoint(CHECKPOINT,device)
        decoder=PretrainedTAESD().to(device).eval()
        model.requires_grad_(False);policy.requires_grad_(False)
        _models=(model,policy,decoder,device,config)
    return _models


@app.post("/api/render")
@torch.no_grad()
def render(req:RenderRequest):
    if req.source!="model" and req.style!="reality" and (req.style=="hybrid" or req.style_strength!=1.):
        raise HTTPException(422,"Style references support comic/cyberpunk at strength 1; hybrid blending applies to model output")
    try: directory=resolve_safe_subpath(DATA_ROOT,req.episode)
    except ValueError as e: raise HTTPException(400,str(e))
    goal=None if req.goal is None else ground_raycast(req.goal.u,req.goal.v)
    if req.goal is not None and goal is None:
        raise HTTPException(422,"Tap a visible road point below the horizon (0–100m ahead)")
    start=req.chunk*8
    cameras=("front_left","front","front_right","rear_left","rear","rear_right")
    if not (directory/"episode.safetensors").is_file():
        raise HTTPException(404,"Episode cache missing; import camera data with prepare_real_data.py first")
    # Serialize model access and each user's closed-loop state. No browser-side
    # hidden state is trusted for model tensors or paths.
    with _lock:
        episode=get_episode(directory)
        if start+8>len(episode["chase_latents"]): raise HTTPException(422,"Chunk exceeds episode length")
        metadata_path=directory/"metadata.json"
        metadata=json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        dataset_source=metadata.get("source","unknown cache")
        fps=float(metadata.get("fps",36))
        target_view=metadata.get("target_view","elevated_chase")
        camera_names=metadata.get("camera_names",("front_left","front","front_right","rear_left","rear","rear_right"))
        times=episode.get("timestamps",torch.arange(len(episode["uve_tokens"]),dtype=torch.float64)/fps)
        completed=episode["camera_timestamps"].max(1).values if "camera_timestamps" in episode else times
        available=episode.get("camera_mask",torch.ones(len(times),6,dtype=torch.bool))[start].tolist()
        if req.goal is not None and target_view!="elevated_chase":
            raise HTTPException(422,"Tap-to-drive raycasting requires an elevated chase target; unavailable in the native-front baseline")
        relative=str(directory.relative_to(DATA_ROOT))
        camera_urls=[f"/api/assets/{relative}/raw/{c}/{start:05d}.jpg" for c in cameras]
        camera_frames=[[f"/api/assets/{relative}/raw/{c}/{start+i:05d}.jpg" for c in cameras] for i in range(8)]
        if req.source=="ground_truth":
            waypoints=ego_waypoints(episode["ego_states"].float(),start).tolist()
            reference_frames=[f"/api/assets/{relative}/raw/chase/{start+i:05d}.jpg" for i in range(8)]
            if req.style!="reality":
                teacher=resolve_safe_subpath(STYLES_DATA_DIR/req.style,relative)
                if not (teacher/"frames"/f"{start:05d}.png").is_file():raise HTTPException(409,"Style reference cache is not installed")
                reference_frames=[f"/api/style-assets/{req.style}/{relative}/frames/{start+i:05d}.png" for i in range(8)]
            return {"frames":reference_frames,
                    "cameras":camera_urls,"camera_frames":camera_frames,"waypoints":waypoints,"projected_waypoints":project_waypoints(waypoints) if target_view=="elevated_chase" else [],
                    "goal_xy":goal,"source":"reference frames" if req.style=="reality" else req.style+" style reference","dataset_source":dataset_source,"trained":False,"frame_start":start,"fps":fps,
                    "target_view":target_view,"camera_names":camera_names,"camera_available":available,
                    "telemetry":{"dit_ms":None,"decode_ms":None,"policy_ms":None,"effective_fps":None,
                                 "active_style":req.style,"style_strength":req.style_strength,"lora_merge_ms":0.,"lora_size_mb":0.,
                                 "psnr_db":None,"sram_mib":None,"uve_stage_frames":[],"stream_mode":"cached ground truth"}}
        model,policy,decoder,device,config=get_models()
        grid=episode_grid(episode,metadata)
        if tuple(getattr(model,"uve_grid",(4,8)))!=grid:raise HTTPException(409,"Checkpoint/cache UVE grid mismatch")
        include_rays=model.config.geometry_conditioning
        style_metrics=apply_style(model,req.style,req.style_strength)
        previous=episode["chase_latents"][start-8:start].permute(1,0,2,3)[None].float().to(device)
        sid=str(req.session_id)
        identity=(req.episode,req.nfe,req.seed,req.interleaving,req.tiled)
        old=_sessions.get(sid)
        if (req.closed_loop or req.rollout=="closed_loop") and req.chunk>1:
            if old is None or old[0]!=identity or old[1] not in (req.chunk-1,req.chunk):
                raise HTTPException(409,"Closed-loop playback must begin at chunk 1 and advance sequentially. Reset playback.")
            previous=old[2 if old[1]==req.chunk-1 else 3].to(device)
        ring=UVERingBuffer()
        first=min(start-1,int(torch.searchsorted(completed,times[start],right=True))-1)
        ring.publish(stage_uve_tokens(episode,first,grid,include_rays)[None].to(device),ts=float(completed[first]),frame_id=first)
        engine=RealityViewStreamingEngine(model,ring)
        stage_current=[float(times[start])]
        newest_frame=[first]
        def stage_hook(stage):
            anchor=min(start+stage*2,len(times)-1)
            latest=int(torch.searchsorted(completed,times[anchor],right=True))-1
            frame=max(newest_frame[0],min(start+stage*2-1,latest))
            newest_frame[0]=frame
            stage_current[0]=max(stage_current[0],float(times[min(start+stage*2,len(times)-1)]))
            if req.interleaving:
                ring.publish(stage_uve_tokens(episode,frame,grid,include_rays)[None].to(device),ts=float(completed[frame]),frame_id=frame)
        generator=torch.Generator(device=device).manual_seed(req.seed+req.chunk)
        noise=torch.randn(previous.shape,device=device,generator=generator)
        synchronize(device);begin=time.perf_counter()
        with autocast_for(device):
            points=policy(episode["uve_tokens"][start][None].float().to(device),None if goal is None else torch.tensor([goal],device=device))
        synchronize(device);policy_ms=(time.perf_counter()-begin)*1000
        begin=time.perf_counter()
        with autocast_for(device):
            latent=engine.sample_chunk(previous,req.nfe,req.interleaving,noise=noise,
                         clock=lambda:stage_current[0],stage_hook=stage_hook)
        synchronize(device);dit_ms=(time.perf_counter()-begin)*1000
        begin=time.perf_counter()
        pixels=(decoder.decode_tiled(latent.float()) if req.tiled else decoder.decode(latent.float()))
        synchronize(device);decode_ms=(time.perf_counter()-begin)*1000
        _sessions[sid]=(identity,req.chunk,latent.detach().cpu().float(),previous.detach().cpu().float())
        _sessions.move_to_end(sid)
        while len(_sessions)>16:_sessions.popitem(last=False)
        reference="real_reference";paths=[directory/"raw/chase"/f"{start+i:05d}.jpg" for i in range(8)]
        active=style_metrics["active_style"]
        if active in ("comic","cyberpunk"):
            styled=resolve_safe_subpath(STYLES_DATA_DIR/active,relative)/"frames"
            paths=[styled/f"{start+i:05d}.png" for i in range(8)]
            reference="style_teacher" if all(path.is_file() for path in paths) else "unavailable"
        elif active=="hybrid":reference="unavailable"
        measured={"psnr_db":None}
        if reference!="unavailable":
            truth=torch.from_numpy(np.stack([np.array(Image.open(path).convert("RGB")) for path in paths])).permute(3,0,1,2)[None].to(device).float()/127.5-1
            from evaluate import pixel_metrics
            measured=pixel_metrics(pixels,truth)
        waypoints=points[0].float().cpu().tolist()
        return {"frames":video_urls(pixels),"cameras":camera_urls,"camera_frames":camera_frames,"waypoints":waypoints,
                "projected_waypoints":project_waypoints(waypoints) if target_view=="elevated_chase" else [],"goal_xy":goal,"source":"Mean-Flow",
                "trained":True,"checkpoint_step":config["step"],"dataset_source":dataset_source,
                "training_data_source":config.get("data_source","unknown"),"frame_start":start,"fps":fps,
                "target_view":target_view,"camera_names":camera_names,"camera_available":available,
                "telemetry":{"dit_ms":dit_ms,"decode_ms":decode_ms,"policy_ms":policy_ms,
                             "effective_fps":8000/max(dit_ms+decode_ms,1e-3),"psnr_db":measured["psnr_db"],
                             "psnr_reference":reference,"psnr_teacher_strength":1. if reference=="style_teacher" else None,
                             "request_compute_ms":dit_ms+decode_ms+policy_ms+style_metrics["lora_merge_ms"],
                             **style_metrics,
                             "sram_mib":decoder.sram_budget_report()["total_mib"],
                             "sram_kind":"analytical INT8 weights + FP16 tile estimate",
                             "uve_stage_frames":[s["frame_id"] for s in engine.last_telemetry["stages"]],
                             "freshness_gain_ms":engine.last_telemetry["freshness_gain_ms"],
                             "stream_mode":"cached replay; staged frame arrivals emulated"}}


def get_flying_scene(directory):
    key=str(directory)
    if key not in _flying_cache:
        import torch.nn.functional as F
        t,meta,_,_=load_scene(directory,recipe_hash=None,verify_rgb=False)
        def rgb(role):
            return torch.from_numpy(np.stack([np.array(im,copy=True) for im in decode_images(t,role+"_rgb_512")])).permute(0,3,1,2).contiguous()
        m=unpack_mask(t["M_512_packed"],512)[:,None];obs=unpack_mask(t["observed_M_512_packed"],512)[:,None]
        scene=dict(
            camera_to_world=t["camera_to_world"],target_to_world=t["target_to_world"],
            camera_intrinsics=t["camera_intrinsics"],target_intrinsics=t["target_intrinsics_512"],
            cameras=t["camera_latents"],mask=F.avg_pool2d(m.float(),8).half(),observed=F.avg_pool2d(obs.float(),8).half(),
            truth=rgb("target"),rough_rgb=rgb("rough"),
        )
        _flying_cache[key]=(scene,meta)
        while len(_flying_cache)>2:_flying_cache.popitem(last=False)
    _flying_cache.move_to_end(key)
    return _flying_cache[key]


def _get_flying_runtime():
    global _flying_runtime
    if _flying_runtime is not None:return _flying_runtime
    if not torch.cuda.is_available():
        raise HTTPException(409,"Flying-view model inference requires a CUDA GPU; select 3DGS+Difix teacher or Raw projection on CPU")
    if not FLYING_ADAPTER_PATH.is_file():
        raise HTTPException(409,"Flying-view Reality adapter checkpoint is not installed")
    import copy,sys
    from diffusers import AutoencoderTiny
    from safetensors.torch import load_file
    from unrealityview.demo.stylizer import single_view_attention  # noqa: F401
    from unrealityview.demo.runtime import pinned_files
    from unrealityview.pipeline2.difix_refiner import Codec,DifixRefiner
    from unrealityview.pipeline2.painter_lora import ConvLinearPainterLoRA
    contract=json.loads(Path("configs/difix_taesd_contract.json").read_text())
    pinned_files(contract)
    sys.path.insert(0,str(Path(".cache/third_party/difix/src").resolve()))
    from pipeline_difix import DifixPipeline
    pipe=DifixPipeline.from_pretrained(contract["model_repo"],revision=contract["model_revision"],
        code_revision=contract["model_revision"],trust_remote_code=True,use_safetensors=True,torch_dtype=torch.bfloat16).to("cuda")
    prompt=pipe.encode_prompt("remove degradation","cuda",1,False)[0].to(torch.bfloat16).detach()
    model=DifixRefiner(pipe.unet,pipe.scheduler,prompt,16,32)
    model.restore_adapter(load_file(str(FLYING_ADAPTER_PATH)))
    model.eval().fuse();model.requires_grad_(False)
    tiny_pin=json.loads(Path("configs/pixart_stateless_pins.json").read_text())["taesd"]
    tiny=AutoencoderTiny.from_pretrained(tiny_pin["repo"],revision=tiny_pin["revision"],use_safetensors=True,torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    pipe.vae.to("cpu");pipe.text_encoder.to("cpu");pipe.vae=None;pipe.text_encoder=None;del pipe;torch.cuda.empty_cache()
    from tools.chase_3dgs.explicit_proof import load_depth
    depth_model,_=load_depth()
    style_manager=ConvLinearPainterLoRA(model,16,32)
    zero_state=style_manager.state()
    _flying_runtime=dict(model=model,codec=Codec(tiny),front_tiny=copy.deepcopy(tiny).eval().requires_grad_(False),
        depth_model=depth_model,style_manager=style_manager,zero_state=zero_state,base_prompt=prompt.clone(),frontends={})
    return _flying_runtime


def _apply_flying_style(rt,style,strength):
    global _flying_style_cache
    begin=time.perf_counter()
    model=rt["model"];sm=rt["style_manager"];base_prompt=rt["base_prompt"]
    if style=="reality" or strength==0:
        sm.restore(rt["zero_state"]);sm.set_scale(0.);model.prompt.copy_(base_prompt)
        return {"active_style":"reality","style_strength":0.,"lora_size_mb":0.,"lora_merge_ms":(time.perf_counter()-begin)*1000}
    path=flying_style_adapter_path(style)
    if path is None:raise HTTPException(409,f"No flying-view {style} adapter installed")
    key=(str(path),path.stat().st_mtime_ns,path.stat().st_size)
    if key not in _flying_style_cache:
        from safetensors.torch import load_file
        raw=load_file(str(path))
        full={k:raw[k] if k in raw else (torch.zeros_like(v) if k.endswith("lora_b") else v.clone()) for k,v in rt["zero_state"].items()}
        ppath=flying_style_prompt_path(style)
        sprompt=load_file(str(ppath))["prompt"] if ppath is not None else None
        _flying_style_cache[key]=(full,sprompt,path.stat().st_size/(1024*1024))
    full_state,sprompt,size_mb=_flying_style_cache[key]
    sm.restore(full_state);sm.set_scale(float(strength))
    if sprompt is not None:
        blended=((1.-float(strength))*base_prompt.float()+float(strength)*sprompt.to(base_prompt.device).float()).to(model.prompt.dtype)
        model.prompt.copy_(blended)
    else:model.prompt.copy_(base_prompt)
    return {"active_style":style,"style_strength":float(strength),"lora_size_mb":size_mb,"lora_merge_ms":(time.perf_counter()-begin)*1000}


@app.get("/api/flying/scenes")
def flying_scenes():
    return {"scenes":flying_scenes_list()}


@app.post("/api/flying/render")
@torch.no_grad()
def flying_render(req:FlyingRenderRequest):
    try:directory=resolve_safe_subpath(FLYING_CACHE_DIR,req.scene)
    except ValueError as e:raise HTTPException(400,str(e))
    if not (directory/"manifest.json").is_file():
        raise HTTPException(404,"Flying scene cache not found")
    with _lock:
        scene,meta=get_flying_scene(directory)
        total=int(len(scene["truth"]))
        start=(req.chunk-1)*8
        if start>=total:raise HTTPException(422,"Chunk exceeds scene length")
        end=min(start+8,total)
        camera_names=("FRONT","FRONT LEFT","FRONT RIGHT","LEFT","RIGHT","BACK")
        if req.source in ("teacher","rough"):
            if abs(req.yaw)>1e-6:
                raise HTTPException(422,"Orbit yaw requires model inference; cached teacher/rough views are fixed at Pose B (0 deg)")
            if req.style!="reality":
                raise HTTPException(422,"Cached teacher/rough views only support reality; select Flying-View Difix model for styles")
            src=scene["truth"] if req.source=="teacher" else scene["rough_rgb"]
            frames=[];t0=time.perf_counter()
            for i in range(start,end):
                img=Image.fromarray(src[i].permute(1,2,0).numpy())
                if req.ego_overlay:
                    ego=ego_pose(scene["camera_to_world"][i,0].numpy())
                    cam=np.linalg.inv(np.linalg.inv(ego)@scene["target_to_world"][i].numpy())
                    img,_=render_ego_car(img,scene["target_intrinsics"][i].numpy(),cam,"reality")
                frames.append(image_url(img))
            overlay_ms=(time.perf_counter()-t0)*1000
            return {"frames":frames,"cameras":[],"camera_frames":[],"waypoints":[],"projected_waypoints":[],
                    "goal_xy":None,"source":"3DGS+Difix Teacher" if req.source=="teacher" else "Raw Camera Projection",
                    "trained":False,"dataset_source":"pandaset","frame_start":start+12,"fps":10.0,
                    "target_view":"elevated_chase","camera_names":camera_names,"camera_available":[True]*6,
                    "telemetry":{"dit_ms":None,"decode_ms":None,"policy_ms":overlay_ms,"frontend_ms":None,"refiner_ms":None,"overlay_ms":overlay_ms,
                                 "effective_fps":None,"active_style":"reality","style_strength":0.,"lora_merge_ms":0.,"lora_size_mb":0.,
                                 "psnr_db":None,"psnr_reference":"unavailable","sram_mib":None,"uve_stage_frames":[],
                                 "yaw_deg":0.,"ego_overlay":req.ego_overlay,"stream_mode":"cached flying-view archive"}}
        rt=_get_flying_runtime()
        style_metrics=_apply_flying_style(rt,req.style,req.style_strength)
        model=rt["model"];codec=rt["codec"];front_tiny=rt["front_tiny"]
        frontends=rt.setdefault("frontends",{})
        if str(directory) not in frontends:
            from unrealityview.demo.depth_benchmark import FastOrbitFrontend
            frontends[str(directory)]=FastOrbitFrontend(front_tiny,scene,rt["depth_model"])
        front=frontends[str(directory)]
        device=next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
        from unrealityview.pipeline2.losses import decoded_rgb_for_loss
        frames=[];camera_frames=[];fe_ms=0.;ref_ms=0.;ov_ms=0.;psnrs=[]
        for i in range(start,end):
            t0=time.perf_counter()
            raw,mask,observed,cam,_=front.render(i,req.yaw)
            if device.type=="cuda":torch.cuda.synchronize()
            fe_ms+=(time.perf_counter()-t0)*1000
            t1=time.perf_counter()
            if device.type=="cuda":
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    ref=encode_camera_reference(codec,scene,i,0)
                    z,_=codec.encode(raw);z=model(z,ref,mask,observed)
                    rgb=decoded_rgb_for_loss(codec.decode(z)).float().clamp(0,1)
            else:
                ref=encode_camera_reference(codec,scene,i,0)
                z,_=codec.encode(raw);z=model(z,ref,mask,observed)
                rgb=decoded_rgb_for_loss(codec.decode(z)).float().clamp(0,1)
            rgb[:,:,:6]=0;rgb[:,:,313:]=0
            if device.type=="cuda":torch.cuda.synchronize()
            ref_ms+=(time.perf_counter()-t1)*1000
            t2=time.perf_counter()
            img=Image.fromarray((rgb[0].detach().cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8))
            if req.ego_overlay:
                img,_=render_ego_car(img,scene["target_intrinsics"][i].numpy(),cam,"reality")
            ov_ms+=(time.perf_counter()-t2)*1000
            frames.append(image_url(img))
            if abs(req.yaw)<1e-6 and req.style=="reality":
                truth=scene["truth"][i:i+1,:,6:313].float()/255.
                mse=float((rgb[:,:,6:313].cpu()-truth).square().mean().clamp_min(1e-12))
                psnrs.append(-10.*np.log10(mse))
            tiny_dtype=next(front_tiny.parameters()).dtype
            cam_dec=decoded_rgb_for_loss(front_tiny.decode(scene["cameras"][i].to(device=device,dtype=tiny_dtype)).sample).float().clamp(0,1)
            camera_frames.append([image_url(Image.fromarray((cam_dec[c].detach().cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8))) for c in range(len(cam_dec))])
        n_frames=max(1,end-start)
        return {"frames":frames,"cameras":camera_frames[0] if camera_frames else [],"camera_frames":camera_frames,
                "waypoints":[],"projected_waypoints":[],"goal_xy":None,"source":"Flying-View Difix+TAESD",
                "trained":True,"checkpoint_step":700,"dataset_source":"pandaset","training_data_source":"OmniRe+Difix 12-scene export",
                "frame_start":start+12,"fps":10.0,"target_view":"elevated_chase","camera_names":camera_names,"camera_available":[True]*6,
                "telemetry":{"dit_ms":ref_ms,"decode_ms":fe_ms,"policy_ms":ov_ms,"frontend_ms":fe_ms,"refiner_ms":ref_ms,"overlay_ms":ov_ms,
                             "effective_fps":(1000.*n_frames)/max(fe_ms+ref_ms+ov_ms,1e-3),
                             "psnr_db":float(np.mean(psnrs)) if psnrs else None,
                             "psnr_reference":"real_reference" if psnrs else "unavailable",
                             **style_metrics,"sram_mib":None,"uve_stage_frames":[],"yaw_deg":req.yaw,
                             "ego_overlay":req.ego_overlay,"stream_mode":"FastOrbitFrontend 9-ts causal splat + 1-step Difix+TAESD"}}


def main():
    global LORA_DIR,STYLES_DATA_DIR,DATA_ROOT,CHECKPOINT,PORT,FLYING_CACHE_DIR,FLYING_ADAPTER_PATH,FLYING_STYLE_DIR
    import argparse
    import uvicorn
    parser=argparse.ArgumentParser(description="UnrealityView local cockpit")
    parser.add_argument("--lora-dir",default=str(LORA_DIR));parser.add_argument("--styles-data-dir",default=str(STYLES_DATA_DIR))
    parser.add_argument("--data",default=str(DATA_ROOT));parser.add_argument("--checkpoint",default=str(CHECKPOINT))
    parser.add_argument("--flying-cache",default=str(FLYING_CACHE_DIR))
    parser.add_argument("--flying-adapter",default=str(FLYING_ADAPTER_PATH))
    parser.add_argument("--flying-style-dir",default=str(FLYING_STYLE_DIR))
    parser.add_argument("--port",type=int,default=PORT)
    args=parser.parse_args()
    if not 1<=args.port<=65535:parser.error("port must be 1–65535")
    DATA_ROOT=Path(args.data).resolve();CHECKPOINT=Path(args.checkpoint).resolve();PORT=args.port
    LORA_DIR=Path(args.lora_dir).resolve();STYLES_DATA_DIR=Path(args.styles_data_dir).resolve()
    FLYING_CACHE_DIR=Path(args.flying_cache).resolve();FLYING_ADAPTER_PATH=Path(args.flying_adapter).resolve();FLYING_STYLE_DIR=Path(args.flying_style_dir).resolve()
    os.environ["UNREALITYVIEW_DATA"]=str(DATA_ROOT);os.environ["UNREALITYVIEW_CHECKPOINT"]=str(CHECKPOINT)
    os.environ["UNREALITYVIEW_PORT"]=str(PORT)
    os.environ["UNREALITYVIEW_LORA_DIR"]=str(LORA_DIR);os.environ["UNREALITYVIEW_STYLES_DATA"]=str(STYLES_DATA_DIR)
    os.environ["UNREALITYVIEW_FLYING_CACHE"]=str(FLYING_CACHE_DIR);os.environ["UNREALITYVIEW_FLYING_ADAPTER"]=str(FLYING_ADAPTER_PATH);os.environ["UNREALITYVIEW_FLYING_STYLE_DIR"]=str(FLYING_STYLE_DIR)
    uvicorn.run("app.server:app",host="127.0.0.1",port=PORT,workers=1)


if __name__=="__main__":main()
