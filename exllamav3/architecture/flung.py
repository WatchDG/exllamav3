from __future__ import annotations
from typing_extensions import override
import torch

from ..model.config import Config, no_default
from ..model.model import Model
from ..modules.arch_specific.flung import (
    FlungEmbedding,
    FlungInput,
    FlungBlock,
    FlungHead,
)


class FlungConfig(Config):
    arch_string = "FlungModel"

    def __init__(
        self,
        directory: str,
        derived_model: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            directory,
            derived_model if derived_model else {"text": FlungModel},
            **kwargs
        )

        # Trunk
        self.d_model = self.read_cfg(int, "d_model", no_default)
        self.depth = self.read_cfg(int, "depth", no_default)
        self.num_heads = self.read_cfg(int, "n_heads", no_default)
        assert self.d_model % self.num_heads == 0, "d_model must be divisible by n_heads"
        self.head_dim = self.d_model // self.num_heads
        assert self.head_dim % 2 == 0, "head_dim must be even"

        # MLP (SwiGLU with a single fused up projection)
        self.mlp_type = self.read_cfg(str, "mlp_type", "swiglu")
        self.swiglu_mult = self.read_cfg(float, "swiglu_mult", 8.0 / 3.0)
        self.mlp_hidden = int(((self.swiglu_mult * self.d_model + 63) // 64) * 64)
        self.mlp_up = 2 * self.mlp_hidden

        # Embedding / representation
        self.rep_mode = self.read_cfg(str, "rep_mode", "embedding")
        self.embed_rep_dim = self.read_cfg(int, "embed_rep_dim", self.d_model)
        self.embed_scale = self.read_cfg(float, "embed_scale", 1.0)
        self.onehot_scale = self.read_cfg(float, "onehot_scale", 1.0)
        self.input_norm = self.read_cfg(str, "input_norm", "none")

        # Conditioning
        self.time_embed_dim = self.read_cfg(int, "time_embed_dim", 256)
        self.self_conditioning = self.read_cfg(bool, "self_conditioning", True)
        self.flow_map = self.read_cfg(bool, "flow_map", True)
        self.rope_theta = self.read_cfg(float, "rope_theta", 10000.0)

        # Base class fields the loader and the converter expect
        self.hidden_size = self.d_model
        self.num_hidden_layers = self.depth
        self.num_q_heads = self.num_heads
        self.num_kv_heads = self.num_heads
        self.max_position_embeddings = self.read_cfg(int, "max_position_embeddings", 16384)
        self.tie_word_embeddings = False


class FlungModel(Model):
    config_class = FlungConfig

    def __init__(
        self,
        config: FlungConfig,
        **kwargs
    ):
        super().__init__(config, **kwargs)

        c = config

        # The embedding table is not part of the forward chain: the chain carries the
        # continuous state. The table is used to turn token ids into a state (calibration) and
        # to compute the clean-state estimate (sampler).
        self.flung_embedding = FlungEmbedding(
            config = config,
            key = "embed_table",
            vocab_size = c.vocab_size,
            hidden_size = c.embed_rep_dim,
            scale = c.embed_scale,
        )
        self.modules += [self.flung_embedding]

        self.flung_input = FlungInput(
            config = config,
            key = "input",
            d_model = c.d_model,
            head_dim = c.head_dim,
            rope_theta = c.rope_theta,
            time_embed_dim = c.time_embed_dim,
            self_conditioning = c.self_conditioning,
        )
        # The input stage rebuilds the clean state of a calibration row from the embedding table
        self.flung_input.embedding = self.flung_embedding
        self.modules += [self.flung_input]

        self.flung_blocks = []
        for idx in range(c.depth):
            block = FlungBlock(
                config = config,
                key = f"blocks.{idx}",
                layer_idx = idx,
                d_model = c.d_model,
                num_heads = c.num_heads,
                head_dim = c.head_dim,
                mlp_hidden = c.mlp_hidden,
                mlp_up = c.mlp_up,
                rope_theta = c.rope_theta,
            )
            if idx == 0:
                self.first_block_idx = len(self.modules)
            self.modules += [block]
            self.flung_blocks.append(block)

        # The time conditioning is shared by every block
        for block in self.flung_blocks:
            block.time_embed = self.flung_input.time_embed
            block.ref_time_embed = self.flung_input.ref_time_embed

        self.flung_head = FlungHead(
            config = config,
            key = "output_head",
            d_model = c.d_model,
            vocab_size = c.vocab_size,
        )
        self.modules += [self.flung_head]

        # No exl3 KV cache: the flow sampler keeps its own per-layer key/value tensors
        self.last_kv_module_idx = None
        self.logit_layer_idx = len(self.modules) - 1

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        fl = params.get("flung")
        if fl is None:
            fl = params["flung"] = {}
        fl.setdefault("head_dim", self.config.head_dim)
        fl.setdefault("rope_theta", self.config.rope_theta)

        x = fl.get("x_t")
        if x is not None:
            return x

        # Calibration path (quantization): synthesize a state from the token ids. The embedding
        # rows are unit-normalized and scaled, which is the model's own representation of a
        # clean sequence.
        x = self.flung_embedding.embed(input_ids)
        fl["x_t"] = x
        if fl.get("t") is None:
            fl["t"] = torch.zeros(input_ids.shape[0], device = x.device, dtype = torch.float32)
        return x

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        # ChatML, as in the checkpoint's chat template
        p = ""
        if system_prompt:
            p += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        p += f"<|im_start|>user\n{prompt}<|im_end|>\n"
        p += "<|im_start|>assistant\n"
        return p
