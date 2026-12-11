"""
FLUNG 8B (FlungModel) parity against the reference implementation shipped with the checkpoint (transformers has no
native FLUNG class, so the release's own modeling_flung.py is loaded with trust_remote_code) on real weights
(registry role flung-hf, unquantized bf16).

FLUNG is a flow-matching language model, so the comparison is not a token forward but a denoiser pass: a fixed noisy
state x_t, a noise level t, a flow-map reference level t_ref and a self-conditioning hint are pushed through both
implementations and the resulting logits are compared.

Covers the parts of the architecture that are easy to get wrong: the two-stage gated adaLN modulation
((1 + scale) * LayerNorm(x) + shift, with silu applied *before* the modulation projection), the fused QKV split, the
per-head RMSNorm on Q and K, the rotary embedding (rotating adjacent pairs of the head dimension, not the NeoX half
split), the SwiGLU MLP, and the flow-map time conditioning (the reference level only counts when t != 0). The
mutation test swaps the rotary embedding for a NeoX half split, which has to move the logits.
"""

import pytest
import torch

from testlib.parity import Gate, load_hf, logit_stats, rfn

pytestmark = [pytest.mark.hf, pytest.mark.slow, pytest.mark.model("flung-hf")]

SEQ_LEN = 64
HEAD_DIM = 3584


def _inputs(device):
    """A fixed noisy state, a noise level, a flow-map reference level and the positions"""
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(1, SEQ_LEN, HEAD_DIM, generator = g)
    t = torch.full((1, SEQ_LEN), 0.5, dtype = torch.float32)
    t_ref = torch.full((1, SEQ_LEN), 0.2, dtype = torch.float32)
    pos = torch.arange(SEQ_LEN, dtype = torch.float32).view(1, SEQ_LEN)
    return x.to(device), t.to(device), t_ref.to(device), pos.to(device)


@torch.inference_mode()
def _hf_logits(model_dir, device):
    from transformers import AutoModel
    model = load_hf(AutoModel, model_dir, device = device, dtype = torch.float16, trust_remote_code = True)
    x, t, t_ref, pos = _inputs(device)
    with torch.autocast("cuda", dtype = torch.float16):
        logits, _ = model(x.half(), t, self_cond = None, position_ids = pos, t_ref = t_ref, return_flow = True)
    out = logits.float().cpu()
    del model
    torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def _exl3_logits(model_dir, device):
    from exllamav3 import Config, Model
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    model.load(torch.device(device))
    x, t, t_ref, pos = _inputs(device)
    fl = {
        "x_t": x.half(),
        "t": t,
        "t_ref": t_ref,
        "self_cond": None,
        "positions": pos,
        "kv": None,
        "return_flow": False,
    }
    logits = model.forward(None, {"flung": fl})
    out = logits.float().cpu()
    model.unload()
    torch.cuda.empty_cache()
    return out


def test_logits(model_dir, device):
    ref = _hf_logits(model_dir, device)
    got = _exl3_logits(model_dir, device)
    st = logit_stats(got, ref)
    gate = Gate("FLUNG denoiser vs HF fp16")
    gate.lt("logits rfn", rfn(got, ref), 5e-3)
    gate.gt("argmax", st.argmax, 0.95)
    gate.info("logits", str(st))
    gate.assert_passes()


def test_mutation_rope_style(model_dir, device, monkeypatch):
    """Rotating the head dimension in halves (NeoX) instead of in adjacent pairs has to move the logits"""
    from exllamav3.modules.arch_specific import flung as flung_mod

    def neox_apply_rope(xq, xk, pe):
        """NeoX style: the head dimension is split in halves and the halves are rotated against each other"""
        dtype = xq.dtype
        d = xq.shape[-1] // 2
        cos = pe[..., 0, 0]      # cos of every frequency pair
        sin = pe[..., 0, 1]      # -sin of every frequency pair
        q = xq.to(torch.float32).clone()
        k = xk.to(torch.float32).clone()
        q1, q2 = q[..., :d], q[..., d:]
        k1, k2 = k[..., :d], k[..., d:]
        q[..., :d] = q1 * cos + q2 * sin
        q[..., d:] = -q1 * sin + q2 * cos
        k[..., :d] = k1 * cos + k2 * sin
        k[..., d:] = -k1 * sin + k2 * cos
        return q.to(dtype), k.to(dtype)

    ref = _hf_logits(model_dir, device)
    monkeypatch.setattr(flung_mod, "flung_apply_rope", neox_apply_rope)
    got = _exl3_logits(model_dir, device)
    gate = Gate("FLUNG with a NeoX half-split rotary embedding")
    gate.lt("logits rfn", rfn(got, ref), 5e-3)
    gate.assert_fails()
