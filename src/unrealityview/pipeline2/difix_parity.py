"""Stage-local parity against the pinned executable pipeline, without changing gates.

Temporary hooks observe the oracle's actual input tensors and outputs. Summaries
are small JSON values; model weights and full intermediate tensors are not saved.
"""
from contextlib import contextmanager
from functools import wraps
import torch


def tensor_difference(a,b):
    if a.shape!=b.shape:return dict(passed=False,shape_a=list(a.shape),shape_b=list(b.shape))
    delta=(a.detach().float()-b.detach().float()).abs()
    return dict(max_abs=float(delta.max()),mean_abs=float(delta.mean()),equal=bool(torch.equal(a,b)),dtype_a=str(a.dtype),dtype_b=str(b.dtype),stride_a=list(a.stride()),stride_b=list(b.stride()))


@contextmanager
def capture(pipe):
    traces=dict(vae_inputs=[],vae_latents=[],vae_rng_after=[],unet_inputs=[],unet_outputs=[],scheduler_outputs=[])
    original_prepare=pipe.prepare_latents;original_step=pipe.scheduler.step
    @wraps(original_prepare)
    def prepare(*args,**kwargs):
        value=original_prepare(*args,**kwargs);traces['vae_latents'].append(value.detach().clone())
        generator=kwargs.get('generator',args[5] if len(args)>5 else None)
        traces['vae_rng_after'].append(generator.get_state().clone() if generator is not None else None)
        return value
    @wraps(original_step)
    def step(*args,**kwargs):
        value=original_step(*args,**kwargs);traces['scheduler_outputs'].append(value[0].detach().clone() if isinstance(value,tuple) else value.prev_sample.detach().clone());return value
    def vae_input(module,args):traces['vae_inputs'].append(args[0].detach().clone())
    def unet_input(module,args,kwargs):
        traces['unet_inputs'].append(dict(latent=args[0].detach().clone(),timestep=torch.as_tensor(args[1]).detach().clone(),prompt=kwargs['encoder_hidden_states'].detach().clone(),prompt_stride=list(kwargs['encoder_hidden_states'].stride())))
    def unet_output(module,args,value):traces['unet_outputs'].append(value[0].detach().clone())
    hooks=[pipe.vae.encoder.conv_in.register_forward_pre_hook(vae_input),pipe.unet.register_forward_pre_hook(unet_input,with_kwargs=True),pipe.unet.register_forward_hook(unet_output)]
    pipe.prepare_latents=prepare;pipe.scheduler.step=step
    try:yield traces
    finally:
        pipe.prepare_latents=original_prepare;pipe.scheduler.step=original_step
        for hook in hooks:hook.remove()


@torch.no_grad()
def pipeline_parity(pipe,model,native,rough,reference,seed=71):
    """Compare RGB->sampledVAE->UNet->DDPM, plus a shared-latent isolation test."""
    device=rough.device
    def generator():return torch.Generator(device=device).manual_seed(seed)
    context=torch.autocast(device.type,dtype=torch.bfloat16,enabled=model.prompt.dtype==torch.bfloat16)
    with context,capture(pipe) as traces:
        oracle=pipe(prompt_embeds=model.prompt,image=rough,ref_image=reference,num_inference_steps=1,timesteps=[199],guidance_scale=0.,height=rough.shape[-2],width=rough.shape[-1],output_type='latent',generator=generator()).images
        # Preserve the exact scheduler RNG state after the oracle's VAE draw.
        # Reencoding the same pair with a new identically seeded generator must
        # consume the same draw before taking the differentiable scheduler step.
        manual_generator=generator()
        z,_=native.encode(torch.cat((rough,reference)),sample=True,generator=manual_generator)
        state_after_encode=manual_generator.get_state()
        ours=model.joint_step(z,generator=manual_generator)[:1]
        shared_generator=generator();shared_generator.set_state(traces['vae_rng_after'][0])
        shared=model.joint_step(traces['vae_latents'][0],generator=shared_generator)[:1]
    stages={
        'normalized_vae_input':tensor_difference(traces['vae_inputs'][0],traces['vae_inputs'][1]),
        'sampled_scaled_vae_latent':tensor_difference(traces['vae_latents'][0],z),
        'unet_prompt':tensor_difference(traces['unet_inputs'][0]['prompt'],traces['unet_inputs'][1]['prompt']),
        'unet_epsilon':tensor_difference(traces['unet_outputs'][0],traces['unet_outputs'][1]),
        'scheduler_target_latent':tensor_difference(oracle,ours),
        'shared_latent_scheduler_target':tensor_difference(oracle,shared),
    }
    difference=stages['scheduler_target_latent']['max_abs']
    first=next((name for name,row in stages.items() if row.get('max_abs',float('inf'))>=.001),None)
    return dict(max_abs=difference,tolerance=.001,passed=difference<.001,space='post_scheduler_target_latent',native_pipeline_posterior='sample',production_posterior='mode',generator_seed=seed,stages=stages,first_stage_above_tolerance=first,vae_rng_state_equal=bool(torch.equal(traces['vae_rng_after'][0],state_after_encode)),prompt_source_strides=[x['prompt_stride'] for x in traces['unet_inputs'][:2]],timesteps=[int(x['timestep']) for x in traces['unet_inputs']],runtime=dict(torch=torch.__version__,device=str(device),dtype=str(model.prompt.dtype)))
