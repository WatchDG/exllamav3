"""
Nanbeige 4.3 (NanbeigeForCausalLM) parity against the reference implementation shipped with the checkpoint
(transformers has no native Nanbeige class, so the release's own modeling_nanbeige.py is loaded with
trust_remote_code) on real weights (registry role nanbeige-hf, unquantized bf16).

Covers the parts of the architecture that are easy to get wrong: the loop over the physical layers (22 layers
run twice with shared weights), the model.norm that runs at the end of every pass while skip_loop_final_norm is
False (an inter-pass norm plus the final norm before lm_head), the separate KV cache slot per (layer, pass),
head_dim=128 (not hidden_size / num_attention_heads = 64) with GQA 48/8, and RoPE NeoX with theta=120000000.
The mutation test drops the inter-pass norm, which has to move the logits.

The reference's rotary embedding keeps its frequencies in a non-persistent buffer that transformers 5.x leaves
uninitialized when the checkpoint's own modeling code is loaded (the checkpoint targets transformers 4.51, where
the buffer is built in __init__). Without the frequencies the reference runs without any positional rotation, so
the test rebuilds them from the config's rope_theta before running it.
"""

import types

import pytest
import torch

from testlib.parity import (Gate, LIGHTHOUSE_TEXT, exl3_logits, hf_reference, hf_tokenizer_ids,
                            logits_floor_gate)

pytestmark = [pytest.mark.hf, pytest.mark.slow, pytest.mark.model("nanbeige-hf")]

SEQ_LEN = 256


@pytest.fixture(scope = "module")
def input_ids(model_registry):
    model_dir = model_registry.get("nanbeige-hf").path
    return hf_tokenizer_ids(model_dir, LIGHTHOUSE_TEXT, SEQ_LEN)


def _repair_rope(model):
    """Rebuild the reference's rotary frequencies (rope_theta from the checkpoint's config)"""
    repaired = 0
    for layer in model.model.layers:
        rot = layer.self_attn.rotary_emb
        inv_freq = 1.0 / (rot.base ** (torch.arange(0, rot.dim, 2, dtype = torch.int64).float() / rot.dim))
        rot.inv_freq = inv_freq.to(rot.inv_freq.device)
        repaired += 1
    return repaired


def _reference_class(model_dir):
    """The checkpoint's own model class, with its rotary buffer repaired after loading"""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cls = get_class_from_dynamic_module("modeling_nanbeige.NanbeigeForCausalLM", model_dir)
    original = cls.from_pretrained.__func__

    def from_pretrained(cls_, *args, **kwargs):
        model = original(cls_, *args, **kwargs)
        _repair_rope(model)
        return model

    cls.from_pretrained = classmethod(from_pretrained)
    return cls


def _hf(model_dir, ids, device, attn_impl, dtype):
    return hf_reference(_reference_class(model_dir), model_dir, ids, device, variant = "bundled-rope-fixed",
                        dtype = dtype, attn_impl = attn_impl, trust_remote_code = True)


def _drop_inter_pass_norm(model):
    """configure(): let the residual stream enter the second pass without the norm that ends the first one"""
    from exllamav3.modules import RMSNorm
    original = RMSNorm.forward
    for module, instance, idx in model.fwd_modules:
        if getattr(module, "key", None) != "model.norm" or instance == 0:
            continue

        def forward(self, x, params, out_dtype = None, residual = None, residual_in = None):
            if (params.get("layer_instance") or 0) > 0:
                return x
            return original(self, x, params, out_dtype = out_dtype, residual = residual,
                            residual_in = residual_in)

        module.forward = types.MethodType(forward, module)


def test_logits(model_dir, input_ids, device):
    ref = _hf(model_dir, input_ids, device, "eager", torch.float32)
    floor = _hf(model_dir, input_ids, device, "sdpa", torch.bfloat16)
    got = exl3_logits(model_dir, input_ids, device)
    gate = Gate("Nanbeige vs HF fp32 eager, floor HF bf16 sdpa")
    logits_floor_gate(gate, got, ref["logits"], floor["logits"])
    gate.assert_passes()


def test_mutation_inter_pass_norm(model_dir, input_ids, device):
    ref = _hf(model_dir, input_ids, device, "eager", torch.float32)
    got = exl3_logits(model_dir, input_ids, device, configure = _drop_inter_pass_norm)
    gate = Gate("Nanbeige with the inter-pass norm dropped")
    logits_floor_gate(gate, got, ref["logits"], ref["logits"])
    gate.assert_fails()
