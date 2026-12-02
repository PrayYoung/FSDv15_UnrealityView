"""A single-view SD-Turbo pass, isolated from Difix's global paired attention."""
from contextlib import contextmanager
import torch
from diffusers.models.attention import BasicTransformerBlock
# Import this module before loading the custom Difix model (which monkeypatches
# this global method). SD-Turbo batch1 must retain ordinary single-view attention.
SINGLE_VIEW_FORWARD=BasicTransformerBlock.forward


@contextmanager
def single_view_attention():
    paired=BasicTransformerBlock.forward;BasicTransformerBlock.forward=SINGLE_VIEW_FORWARD
    try:yield
    finally:BasicTransformerBlock.forward=paired


def turbo_step(unet,latent,prompt,noise,alpha_bar,timestep):
    alpha=torch.as_tensor(alpha_bar,device=latent.device,dtype=torch.float32);sigma=torch.sqrt((1-alpha)/alpha)
    sample=latent.float()+sigma*noise.float();scaled=sample/torch.sqrt(sigma*sigma+1)
    with single_view_attention():epsilon=unet(scaled.to(prompt.dtype),timestep,encoder_hidden_states=prompt,return_dict=False)[0]
    # EulerDiscreteScheduler's epsilon-prediction step with next sigma0.
    return (sample-sigma*epsilon.float()).to(epsilon.dtype)
