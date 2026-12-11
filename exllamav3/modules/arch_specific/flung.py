"""
FLUNG-specific modules: the flow-model denoiser.

Reference: `modeling_flung.py` (TextDiT port) shipped with the FLUNG 8B checkpoint.

The block is a two-stage gated adaLN transformer: each sublayer is preceded by a modulated
LayerNorm `(1 + scale) * LN(x) + shift` and its output is gated into the residual stream
`x + gate * out`. The modulation comes from a single linear layer applied to `silu(c)`, where
`c` is the time conditioning. Attention uses a fused QKV projection, per-head RMSNorm on Q and
K, and a rotary embedding that rotates *adjacent* pairs of the head dimension (not the NeoX
half-split). The MLP is a plain SwiGLU with a single fused up projection.
"""

from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F

from ...model.config import Config
from .. import Module, Linear


LN_EPS = 1e-6
RMS_EPS = 1e-6

# Calibration: the fraction of rows that stay clean, the lowest noise level of the sampling grid and the step
# between two grid levels (the reference level sits one step below the current level)
CALIB_CLEAN_FRACTION = 0.25
CALIB_T_MIN = 0.01
CALIB_T_STEP = 0.99 / 64.0


def flung_rope(positions: torch.Tensor, head_dim: int, theta: float) -> torch.Tensor:
    """Rotary frequencies for the given positions.

    :param positions: [B, L] positions, float
    :param head_dim: head dimension (rotated in adjacent pairs)
    :param theta: RoPE theta
    :return: [B, 1, L, head_dim // 2, 2, 2] frequency tensor
    """
    device = positions.device
    scale = torch.arange(0, head_dim, 2, dtype = torch.float64, device = device) / head_dim
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", positions.to(torch.float64), omega)
    out = torch.stack([out.cos(), -out.sin(), out.sin(), out.cos()], dim = -1)
    out = out.reshape(*out.shape[:-1], 2, 2)
    return out.to(torch.float32).unsqueeze(1)


def flung_apply_rope(xq: torch.Tensor, xk: torch.Tensor, pe: torch.Tensor):
    """Apply the rotary embedding to Q and K, rotating adjacent pairs of the head dimension."""
    dtype = xq.dtype
    xq_ = xq.to(torch.float32).reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.to(torch.float32).reshape(*xk.shape[:-1], -1, 1, 2)
    q_out = pe[..., 0] * xq_[..., 0] + pe[..., 1] * xq_[..., 1]
    k_out = pe[..., 0] * xk_[..., 0] + pe[..., 1] * xk_[..., 1]
    return q_out.reshape(*xq.shape).to(dtype), k_out.reshape(*xk.shape).to(dtype)


def flung_row_hash(input_ids: torch.Tensor) -> int:
    """A small deterministic hash of a calibration row, used to pick its noise level and noise."""
    h = int(input_ids.to(torch.int64).sum().item()) & 0xFFFFFFFF
    h = (h * 2654435761) & 0xFFFFFFFF
    return h ^ (h >> 15)


def flung_calib_time(input_ids: torch.Tensor | None):
    """The noise level of a calibration row, and the flow-map reference level that goes with it.

    The sampler denoises a block from t = 1 down to t = 0.01, so the quantized weights have to work on noisy states
    (x_t = (1 - t) * x0 + t * eps) and on the clean states of the prompt and of the committed blocks. The
    calibration rows are spread over that range: a quarter of them stay clean, the rest get a noise level drawn
    from the sampling grid, with a reference level one grid step below.
    """
    if input_ids is None:
        return 0.0, None
    u = (flung_row_hash(input_ids) % 1000003) / 1000003.0
    if u < CALIB_CLEAN_FRACTION:
        return 0.0, None
    v = (u - CALIB_CLEAN_FRACTION) / (1.0 - CALIB_CLEAN_FRACTION)
    t = CALIB_T_MIN + v * (1.0 - CALIB_T_MIN)
    return t, max(t - CALIB_T_STEP, 0.0)


def flung_state(
    params: dict,
    x: torch.Tensor,
    head_dim: int,
    rope_theta: float,
    time_embed = None,
    ref_time_embed = None,
    capture_time_embed: bool = True,
) -> dict:
    """The forward parameters shared by every FLUNG module.

    The noisy state, the time conditioning and the rotary frequencies travel in params["flung"]. The converter's
    calibration harness runs a module on its own, without the model's prepare_inputs(), so the missing entries are
    filled in here: t = 0 (a clean state) and positions 0..L-1.
    """
    fl = params.get("flung")
    if fl is None:
        fl = params["flung"] = {}
    fl.setdefault("head_dim", head_dim)
    fl.setdefault("rope_theta", rope_theta)
    if fl.get("t") is None:
        # A module that runs on its own (the calibration harness) has no noise level yet: take the one the
        # calibration row was assigned
        ids = params.get("input_ids")
        t, t_ref = flung_calib_time(ids)
        fl["t"] = torch.full((x.shape[0],), t, device = x.device, dtype = torch.float32)
        if t_ref is not None and fl.get("t_ref") is None:
            fl["t_ref"] = torch.full((x.shape[0],), t_ref, device = x.device, dtype = torch.float32)
        if ids is not None:
            fl["calib"] = True
    if fl.get("c") is None and time_embed is not None:
        t = fl["t"].to(x.dtype)
        # The time embedding is shared by every block; when a block runs on its own (calibration), its Hessians
        # must not be captured here
        capture = params.pop("capture", None) if not capture_time_embed else None
        try:
            c = time_embed.forward(t, params)
            t_ref = fl.get("t_ref")
            if t_ref is not None:
                c = c + ref_time_embed.forward(t_ref.to(x.dtype), params) * (t != 0).unsqueeze(-1).to(c.dtype)
        finally:
            if capture is not None:
                params["capture"] = capture
        if c.dim() == 2:
            # A per-sequence time conditioning broadcasts over the block's token dimension
            c = c.unsqueeze(1)
        fl["c"] = c
    if fl.get("pe") is None:
        positions = fl.get("positions")
        if positions is None:
            positions = torch.arange(x.shape[1], device = x.device, dtype = torch.float32)
            positions = positions.view(1, x.shape[1]).expand(x.shape[0], x.shape[1])
        else:
            positions = positions.to(torch.float32)
            if positions.dim() == 1:
                positions = positions.view(1, -1)
            elif positions.dim() == 3:
                positions = positions[..., 0]
        fl["pe"] = flung_rope(positions, fl["head_dim"], fl["rope_theta"])
    return fl


class FlungEmbedding(Module):
    """Token embedding table with L2-normalized rows.

    FLUNG keeps the embedding on the unit sphere: a row is normalized on lookup and scaled by
    `embed_scale`. The same normalized table backs the "clean state" estimate
    (`probs @ W_norm`), so it is kept normalized on the device.
    """

    def __init__(
        self,
        config: Config | None,
        key: str,
        vocab_size: int,
        hidden_size: int,
        scale: float = 1.0,
    ):
        super().__init__(config, key, None)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.scale = scale
        self.weight = None
        self.raw_weight = None
        self._numel = vocab_size * hidden_size
        self.caps.update({"prefer_cpu": False, "retain_during_quant": True})

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        w = self.config.stc.get_tensor(
            self.key + ".weight", device, float2half = True, allow_bf16 = True, no_defer = True
        )
        self.raw_weight = w.detach().to("cpu")
        self.weight = F.normalize(w.to(torch.float32), dim = -1).to(torch.float16).contiguous()

    @override
    def unload(self):
        self.device = None
        self.weight = None
        self.raw_weight = None

    @override
    def get_tensors(self):
        # The raw (unnormalized) table is what the checkpoint holds; the normalized copy is
        # rebuilt on load
        if self.raw_weight is None:
            return {}
        return {f"{self.key}.weight": self.raw_weight.contiguous().to(torch.float16)}

    @override
    def weights_numel(self):
        return self._numel

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Normalized embedding rows for token ids."""
        x = F.embedding(ids.to(self.weight.device), self.weight)
        return x * self.scale if self.scale != 1.0 else x

    def clean_state(self, probs: torch.Tensor) -> torch.Tensor:
        """Expected clean state: probs @ normalized embedding, scaled like the lookup path."""
        x = probs.to(torch.float16) @ self.weight
        return x * self.scale if self.scale != 1.0 else x

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        # Token ids become the model's state: the clean state during calibration, a noisy state on the sampling
        # grid. A continuous state (the sampler's x_t) passes through
        if x.is_floating_point():
            return x
        clean = self.embed(x).to(torch.float32)
        ids = params.get("input_ids")
        fl = params.setdefault("flung", {})
        t, t_ref = flung_calib_time(ids)
        if t > 0.0:
            gen = torch.Generator(device = clean.device).manual_seed(flung_row_hash(ids))
            eps = torch.randn(clean.shape, generator = gen, device = clean.device, dtype = torch.float32)
            state = (1.0 - t) * clean + t * eps
        else:
            state = clean
        fl["t"] = torch.full((clean.shape[0],), t, device = clean.device, dtype = torch.float32)
        fl["t_ref"] = None if t_ref is None else torch.full((clean.shape[0],), t_ref, device = clean.device, dtype = torch.float32)
        # The self-conditioning hint is the model's own clean estimate, which the clean state stands in for
        fl["self_cond"] = clean
        return state


class FlungQKNorm(Module):
    """Per-head RMSNorm on Q and K. The checkpoint stores the scale as "<key>.scale"."""

    def __init__(self, config: Config | None, key: str):
        super().__init__(config, key, None)

        self.scale = None
        self._numel = None

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        self.scale = self.config.stc.get_tensor(
            self.key + ".scale", device, float2half = True, allow_bf16 = True, no_defer = True
        )
        self._numel = self.scale.numel()

    @override
    def unload(self):
        self.device = None
        self.scale = None

    @override
    def get_tensors(self):
        if self.scale is None:
            return {}
        return {f"{self.key}.scale": self.scale.contiguous()}

    @override
    def weights_numel(self):
        return self._numel if self._numel is not None else 0

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        dtype = x.dtype
        x = x.to(torch.float32)
        rrms = torch.rsqrt(x.pow(2).mean(dim = -1, keepdim = True) + RMS_EPS)
        # The checkpoint stores the scale in bf16; cast it so it does not promote the result
        return (x * rrms).to(dtype) * self.scale.to(dtype)


class FlungLayerNorm(Module):
    """LayerNorm without affine parameters (eps 1e-6), computed in fp32."""

    def __init__(self, config: Config | None, key: str, eps: float = LN_EPS):
        super().__init__(config, key, None)

        self.eps = eps

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device

    @override
    def get_tensors(self):
        return {}

    @override
    def weights_numel(self):
        return 0

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        dtype = x.dtype
        y = F.layer_norm(x.to(torch.float32), (x.shape[-1],), eps = self.eps)
        return y.to(dtype)


class FlungTimeEmbedding(Module):
    """Sinusoidal time embedding followed by a two-layer MLP."""

    def __init__(
        self,
        config: Config | None,
        key: str,
        d_model: int,
        freq_dim: int = 256,
    ):
        super().__init__(config, key, None)

        self.freq_dim = freq_dim
        # The time embeddings stay in fp16: they are tiny, and the reference-level embedding only runs when a
        # flow-map reference level is given, which the calibration harness never does
        self.in_layer = Linear(
            config = config,
            key = f"{key}.in_layer",
            in_features = freq_dim,
            out_features = d_model,
        )
        self.out_layer = Linear(
            config = config,
            key = f"{key}.out_layer",
            in_features = d_model,
            out_features = d_model,
        )
        self.register_submodule(self.in_layer)
        self.register_submodule(self.out_layer)

    @override
    def optimizer_targets(self):
        return [self.in_layer.optimizer_targets(), self.out_layer.optimizer_targets()]

    def sinusoidal(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(10000.0, device = t.device)) *
            torch.arange(half, device = t.device, dtype = torch.float32) / half
        )
        args = t.to(torch.float32).unsqueeze(-1) * freqs
        emb = torch.cat([args.cos(), args.sin()], dim = -1)
        if self.freq_dim % 2:
            emb = F.pad(emb, (0, 1))
        return emb

    @override
    def forward(self, t: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        # The sinusoidal embedding is computed in fp32 and cast to the activation dtype
        x = self.sinusoidal(t).to(torch.float16)
        x = self.in_layer.forward(x, params)
        x = F.silu(x)
        x = self.out_layer.forward(x, params)
        return x


class FlungInput(Module):
    """Input stage: self-conditioning projection, time conditioning and rotary frequencies.

    The time conditioning and the rotary frequencies are shared by every block, so they are
    computed once here and passed down through the forward parameters.
    """

    def __init__(
        self,
        config: Config | None,
        key: str,
        d_model: int,
        head_dim: int = 64,
        rope_theta: float = 10000.0,
        time_embed_dim: int = 256,
        self_conditioning: bool = True,
    ):
        super().__init__(config, key, None)

        self.d_model = d_model
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.self_conditioning = self_conditioning
        # The embedding table, used to rebuild the clean state of a calibration row
        self.embedding = None
        # The time embeddings stay resident: every block shares them, and the calibration harness runs a block
        # on its own
        self.caps.update({"retain_during_quant": True})
        if self_conditioning:
            self.self_cond_proj = Linear(
                config = config,
                key = "self_cond_proj",
                in_features = d_model * 2,
                out_features = d_model,
                qmap = "input",
            )
            self.register_submodule(self.self_cond_proj)
        else:
            self.self_cond_proj = None
        self.time_embed = FlungTimeEmbedding(
            config = config, key = "time_embed.mlp", d_model = d_model, freq_dim = time_embed_dim
        )
        self.ref_time_embed = FlungTimeEmbedding(
            config = config, key = "ref_time_embed.mlp", d_model = d_model, freq_dim = time_embed_dim
        )
        self.register_submodule(self.time_embed)
        self.register_submodule(self.ref_time_embed)

    @override
    def get_compile_sizes(self, stc):
        # Submodule tensors (self_cond_proj, the two time embeddings) live outside this module key
        # prefix, so they are collected explicitly
        sizes = list(stc.get_tensor_sizes(self.key))
        for m in self.modules:
            sizes += m.get_compile_sizes(stc)
        return sizes

    @override
    def get_compile_tensors(self, stc):
        tensors = stc.get_tensors(self.key, allow_bf16 = True)
        for m in self.modules:
            for k, v in m.get_compile_tensors(stc).items():
                tensors.setdefault(k, v)
        return tensors

    @override
    def optimizer_targets(self):
        t = [self.time_embed.optimizer_targets(), self.ref_time_embed.optimizer_targets()]
        if self.self_cond_proj is not None:
            t.append(self.self_cond_proj.optimizer_targets())
        return t

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        # The residual stream is kept in fp32: FLUNG's residual norm grows past 3e4 by the middle of the
        # trunk, which overflows fp16 (the reference runs the stream in bf16)
        x = x.to(torch.float32)
        fl = flung_state(params, x, self.head_dim, self.rope_theta, self.time_embed, self.ref_time_embed)

        if self.self_conditioning:
            hint = fl.get("self_cond")
            if hint is None and fl.get("calib") and self.embedding is not None:
                # A calibration row: the hint is the clean state of the row, which is what the sampler feeds
                # back as the previous clean estimate
                ids = params.get("input_ids")
                if ids is not None:
                    hint = self.embedding.embed(ids).to(torch.float32)
            if hint is None:
                # The reference falls back to a zero hint and still applies the projection
                hint = torch.zeros_like(x)
            x = self.self_cond_proj.forward(
                torch.cat([x, hint.to(torch.float32)], dim = -1).to(torch.float16), params
            ).to(torch.float32)

        return x


class FlungBlock(Module):
    """One FLUNG block: modulated attention and modulated SwiGLU MLP, both gated."""

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        d_model: int,
        num_heads: int,
        head_dim: int,
        mlp_hidden: int,
        mlp_up: int,
        rope_theta: float = 10000.0,
    ):
        super().__init__(config, key, None)

        self.layer_idx = layer_idx
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        # The time conditioning is shared by every block (the model assigns the shared modules here)
        self.time_embed = None
        self.ref_time_embed = None

        self.mod1 = Linear(
            config = config,
            key = f"{key}.mod1.lin",
            in_features = d_model,
            out_features = 3 * d_model,
            qmap = "block.mod",
        )
        self.mod2 = Linear(
            config = config,
            key = f"{key}.mod2.lin",
            in_features = d_model,
            out_features = 3 * d_model,
            qmap = "block.mod",
        )
        self.qkv = Linear(
            config = config,
            key = f"{key}.attn.qkv",
            in_features = d_model,
            out_features = 3 * d_model,
            qmap = "block.attn.qkv",
        )
        self.attn_proj = Linear(
            config = config,
            key = f"{key}.attn.proj",
            in_features = d_model,
            out_features = d_model,
            qmap = "block.attn.proj",
        )
        self.q_norm = FlungQKNorm(config = config, key = f"{key}.attn.norm.query_norm")
        self.k_norm = FlungQKNorm(config = config, key = f"{key}.attn.norm.key_norm")
        self.mlp_up = Linear(
            config = config,
            key = f"{key}.mlp.0",
            in_features = d_model,
            out_features = mlp_up,
            qmap = "block.mlp.up",
        )
        self.mlp_down = Linear(
            config = config,
            key = f"{key}.mlp.2",
            in_features = mlp_hidden,
            out_features = d_model,
            qmap = "block.mlp.down",
        )
        self.norm1 = FlungLayerNorm(config = config, key = f"{key}.norm1")
        self.norm2 = FlungLayerNorm(config = config, key = f"{key}.norm2")

        for m in (self.mod1, self.mod2, self.qkv, self.attn_proj, self.q_norm, self.k_norm,
                  self.mlp_up, self.mlp_down, self.norm1, self.norm2):
            self.register_submodule(m)

    @override
    def optimizer_targets(self):
        return [m.optimizer_targets() for m in
                (self.mod1, self.mod2, self.qkv, self.attn_proj, self.mlp_up, self.mlp_down)]

    def modulation(self, mod: Linear, c: torch.Tensor, params: dict):
        out = mod.forward(F.silu(c), params)
        return out.chunk(3, dim = -1)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        fl = flung_state(params, x, self.head_dim, self.rope_theta, self.time_embed, self.ref_time_embed,
                        capture_time_embed = False)
        c = fl["c"]
        pe = fl["pe"]
        B, L, D = x.shape

        shift1, scale1, gate1 = self.modulation(self.mod1, c, params)
        h = self.norm1.forward(x, params)
        h = (1 + scale1) * h.to(torch.float32) + shift1.to(torch.float32)
        h = h.to(torch.float16)

        qkv = self.qkv.forward(h, params)
        q, k, v = qkv.chunk(3, dim = -1)
        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm.forward(q, params)
        k = self.k_norm.forward(k, params)
        q, k = flung_apply_rope(q, k, pe)

        past = fl["kv"][self.layer_idx] if fl.get("kv") is not None else None
        if past is not None:
            k_all = torch.cat([past[0], k], dim = 2)
            v_all = torch.cat([past[1], v], dim = 2)
        else:
            k_all, v_all = k, v

        a = F.scaled_dot_product_attention(q, k_all, v_all)
        a = a.transpose(1, 2).reshape(B, L, D)
        a = self.attn_proj.forward(a, params)
        x = x + gate1.to(torch.float32) * a.to(torch.float32)

        shift2, scale2, gate2 = self.modulation(self.mod2, c, params)
        h = self.norm2.forward(x, params)
        h = (1 + scale2) * h.to(torch.float32) + shift2.to(torch.float32)
        h = h.to(torch.float16)

        h = self.mlp_up.forward(h, params)
        a, b = h.chunk(2, dim = -1)
        h = F.silu(a) * b
        h = self.mlp_down.forward(h, params)
        x = x + gate2.to(torch.float32) * h.to(torch.float32)

        if fl.get("append_kv") and fl.get("kv") is not None:
            fl["kv"][self.layer_idx] = (k_all, v_all)

        return x


class FlungHead(Module):
    """Output stage: final LayerNorm, the vocabulary head and the flow-map velocity head.

    The logits come from a second LayerNorm inside the head, exactly like the reference
    (`output_head.norm` after `norm_out`). The velocity residual is read from the state
    after `norm_out`, and is stored in the forward parameters.
    """

    def __init__(
        self,
        config: Config | None,
        key: str,
        d_model: int,
        vocab_size: int,
    ):
        super().__init__(config, key, None)

        self.norm_out = FlungLayerNorm(config = config, key = "norm_out")
        self.head_norm = FlungLayerNorm(config = config, key = "output_head.norm")
        self.proj = Linear(
            config = config,
            key = "output_head.proj",
            in_features = d_model,
            out_features = vocab_size,
            qmap = "block",
            caps = {"logits_output": True},
        )
        # The flow-map velocity head stays in fp16: it only runs when a flow-map reference level is given
        self.flow_head = Linear(
            config = config,
            key = "flow_velocity_head",
            in_features = d_model,
            out_features = d_model,
        )
        for m in (self.norm_out, self.head_norm, self.proj, self.flow_head):
            self.register_submodule(m)

    @override
    def get_compile_sizes(self, stc):
        # The flow velocity head lives outside this module key prefix, so it is collected explicitly
        sizes = list(stc.get_tensor_sizes(self.key))
        for m in self.modules:
            sizes += m.get_compile_sizes(stc)
        return sizes

    @override
    def get_compile_tensors(self, stc):
        tensors = stc.get_tensors(self.key, allow_bf16 = True)
        for m in self.modules:
            for k, v in m.get_compile_tensors(stc).items():
                tensors.setdefault(k, v)
        return tensors

    @override
    def optimizer_targets(self):
        return [self.proj.optimizer_targets(), self.flow_head.optimizer_targets()]

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        fl = params.get("flung") or {}
        h = self.norm_out.forward(x, params)
        if fl.get("return_flow"):
            fl["r"] = self.flow_head.forward(h.to(torch.float16), params)
        h = self.head_norm.forward(h, params)
        return self.proj.forward(h.to(torch.float16), params)
