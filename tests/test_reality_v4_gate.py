import torch
from scripts.benchmark_reality_v4 import visual_gate


def test_new_rgb_gate_does_not_hide_old_latent_failure():
    z=torch.zeros(1,4,2,2);rgb=torch.zeros(1,3,4,4)
    row=visual_gate(z+.2,z,rgb+.003,rgb)
    assert row['visual_gate_passed'] and not row['old_strict_latent_gate_passed']
    assert row['latent_max_abs']>.19 and row['decoded_rgb_psnr_db']>40


def test_visible_difference_fails_gate():
    z=torch.zeros(1,4,2,2);rgb=torch.zeros(1,3,4,4)
    assert not visual_gate(z,z,rgb+.02,rgb)['visual_gate_passed']
