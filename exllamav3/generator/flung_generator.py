"""
FLUNG flow sampler.

FLUNG is a flow-matching language model: instead of emitting one token at a time it denoises a
block of 128 tokens in parallel, refining them over a time grid from pure noise (t = 1) down to
t = 0.01, and commits the block by argmax. The next block is denoised conditioned on the committed
context, which is kept in a per-layer key/value cache.

This is a direct port of the reference sampler (`generation_flung.py` in the checkpoint): the
block size, the time grid, the SDE backtrack, the flow-map jump and the early-stop rule are the
same. The sampler drives the exl3 model through the regular forward path; the key/value cache is
kept here, since the exl3 cache is built for autoregressive decoding.
"""

from __future__ import annotations
import math
import torch

# Fixed sampler constants (as trained / evaluated)
BLOCK_SIZE = 128          # tokens per semi-AR block
SDE_GAMMA = 5.0           # SDE backtrack strength, fresh noise at every arrival
T_MIN = 0.01              # last grid level
EPS_MIN = 0.001           # floor for t in the velocity and the backtrack cut-off
FLOW_RESIDUAL_SCALE = 1.0 # weight of the flow-map velocity residual in the Euler jump
MAX_CONTEXT = 16384       # prompt + reply tokens
END_OF_TURN = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"


class FlungGenerator:
    """Semi-autoregressive flow decoder for a FLUNG model.

    :param model: an exl3 FlungModel, loaded
    :param tokenizer: exl3 Tokenizer (only needed for chat rendering and decoding)
    :param steps: denoising steps per 128-token block
    :param stable_stop: commit a block once its argmax readout has not changed for n steps (0 = off)
    :param temperature: temperature of the clean-state estimate
    :param top_p: nucleus mass of the clean-state estimate
    :param max_new_tokens: reply budget
    :param seed: seed of the noise stream (None = random)
    """

    def __init__(
        self,
        model,
        tokenizer = None,
        steps: int = 64,
        stable_stop: int = 4,
        temperature: float = 0.3,
        top_p: float = 0.9,
        max_new_tokens: int = 2048,
        seed: int | None = 1973,
        end_id: int = 151645,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.steps = steps
        self.stable_stop = stable_stop
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.end_id = end_id

    # -- helpers ---------------------------------------------------------------------------

    def time_grid(self, device) -> torch.Tensor:
        return torch.linspace(1.0, T_MIN, self.steps + 1, device = device)

    def noise(self, x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        return torch.randn(x.shape, device = x.device, dtype = torch.float32, generator = gen)

    def sde_backtrack(self, x: torch.Tensor, t: float, t_next: float, gen: torch.Generator):
        """Re-noise x_t up to s = 1 - a(1 - t), keeping x_s on the path (1 - s) x0 + s eps."""
        a = min(1.0, max(0.0, 1.0 - SDE_GAMMA * max(0.0, float(t) - float(t_next))))
        s = 1.0 - a * (1.0 - float(t))
        std = math.sqrt(max(0.0, s * s - (a * float(t)) ** 2))
        return a * x + std * self.noise(x, gen), s

    def top_p_mask(self, logits: torch.Tensor, p: float) -> torch.Tensor:
        """Keep the smallest top-ranked set of tokens whose probability mass reaches p."""
        if p >= 1.0:
            return logits
        sorted_logits, sorted_idx = logits.sort(dim = -1, descending = True)
        drop = sorted_logits.softmax(dim = -1).cumsum(dim = -1) > p
        drop[..., 1:] = drop[..., :-1].clone()
        drop[..., 0] = False
        mask = torch.zeros_like(logits, dtype = torch.bool).scatter_(-1, sorted_idx, drop)
        return logits.masked_fill(mask, float("-inf"))

    def clean_estimate(self, logits: torch.Tensor) -> torch.Tensor:
        """x0_hat = E[normalized embedding] under softmax(top_p(logits / temperature))."""
        masked = self.top_p_mask(logits.to(torch.float32) / self.temperature, self.top_p)
        probs = masked.softmax(dim = -1)
        return self.model.flung_embedding.clean_state(probs)

    # -- forward passes -------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        positions: torch.Tensor,
        kv: list,
        self_cond: torch.Tensor | None = None,
        t_ref: torch.Tensor | None = None,
        append_kv: bool = False,
        return_flow: bool = False,
    ) -> torch.Tensor:
        fl = {
            "x_t": x,
            "t": t,
            "t_ref": t_ref,
            "self_cond": self_cond,
            "positions": positions,
            "kv": kv,
            "append_kv": append_kv,
            "return_flow": return_flow,
        }
        params = {"flung": fl}
        logits = self.model.forward(None, params)
        return logits

    def run_clean(self, ids: torch.Tensor, positions: torch.Tensor, kv: list):
        """Forward clean tokens at t = 0 and append their key/values to the cache."""
        clean = self.model.flung_embedding.embed(ids)
        sigma = torch.zeros(ids.shape, device = ids.device, dtype = torch.float32)
        self.forward(
            clean, sigma, positions, kv, self_cond = clean, append_kv = True
        )

    def prefill(self, prompt: torch.Tensor, offset: int) -> list:
        """Cache the prompt chunk by chunk on the 128-token block grid."""
        kv = [None] * self.model.config.depth
        start = 0
        while start < prompt.numel():
            end = min(prompt.numel(), start + BLOCK_SIZE - (offset + start) % BLOCK_SIZE)
            positions = torch.arange(offset + start, offset + end, device = prompt.device)[None]
            self.run_clean(prompt[None, start:end], positions, kv)
            start = end
        return kv

    def sample_block(self, kv: list, positions: torch.Tensor, gen: torch.Generator):
        """Denoise one block from noise. Returns (argmax ids [1, L], forwards used)."""
        emb = self.model.flung_embedding
        x = self.noise(
            torch.empty(
                *positions.shape, emb.hidden_size, device = positions.device
            ), gen
        )
        hint = torch.zeros_like(x)
        ts = self.time_grid(x.device)
        prev_ids, unchanged = None, 0
        for i in range(self.steps):
            t, t_next = ts[i], ts[i + 1]
            if float(t) > EPS_MIN:
                x, t = self.sde_backtrack(x, t, t_next, gen)
            sigma = torch.full(x.shape[:2], float(t), device = x.device, dtype = torch.float32)
            fl = {
                "x_t": x.to(torch.float16),
                "t": sigma,
                "t_ref": torch.full_like(sigma, float(t_next)),
                "self_cond": hint.to(torch.float16),
                "positions": positions,
                "kv": kv,
                "append_kv": False,
                "return_flow": True,
            }
            logits = self.model.forward(None, {"flung": fl})
            r = fl["r"]
            ids = logits.argmax(dim = -1)
            if prev_ids is not None:
                unchanged = unchanged + 1 if bool((ids == prev_ids).all()) else 0
            if i == self.steps - 1:
                return ids, self.steps
            prev_ids = ids
            x0 = hint = self.clean_estimate(logits)
            if float(t_next) > EPS_MIN:
                x = (1.0 - t_next) * x0 + t_next * self.noise(x, gen)
            else:
                x = x + ((x - x0) / t.clamp(min = EPS_MIN) + FLOW_RESIDUAL_SCALE * r.float()) * (t_next - t)
            if self.stable_stop and unchanged >= self.stable_stop:
                return ids, i + 1
        raise AssertionError("unreachable")

    # -- public API ------------------------------------------------------------------------

    def render(self, messages: list[dict[str, str]]) -> torch.Tensor:
        """Prompt ids for the next assistant turn (the checkpoint's ChatML template)."""
        text = self.tokenizer.hf_render_chat_template(messages, add_generation_prompt = True)
        text = text.replace(EMPTY_THINK, "")
        ids = self.tokenizer.encode(text, encode_special_tokens = True)
        if isinstance(ids, torch.Tensor):
            ids = ids.view(-1).tolist()
        else:
            ids = list(ids)
        return torch.tensor(ids, dtype = torch.long)

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor) -> dict:
        """Decode a reply to one rendered prompt (1-D ids)."""
        seed = self.seed
        device = self.model.output_device or torch.device("cuda:0")
        prompt = input_ids.to(device = device, dtype = torch.long).reshape(-1)
        budget = min(self.max_new_tokens, MAX_CONTEXT - prompt.numel())
        if budget <= 0:
            raise ValueError(f"conversation too long for the {MAX_CONTEXT}-token context")
        gen = torch.Generator(device = device).manual_seed(
            seed if seed is not None else int(torch.randint(0, 2 ** 31, (1,)).item())
        )
        pad = -prompt.numel() % BLOCK_SIZE
        blocks, forwards = [], 0
        kv = self.prefill(prompt, pad)
        while (produced := sum(b.numel() for b in blocks)) < budget:
            start = pad + prompt.numel() + produced
            positions = torch.arange(
                start, start + min(BLOCK_SIZE, budget - produced), device = device
            )[None]
            ids, n = self.sample_block(kv, positions, gen)
            blocks.append(ids[0])
            forwards += n
            if bool((ids == self.end_id).any()) or produced + ids.numel() >= budget:
                break
            self.run_clean(ids, positions, kv)
        out = torch.cat(blocks).tolist()
        reply = out[:out.index(self.end_id)] if self.end_id in out else out
        return {
            "ids": out,
            "reply_ids": reply,
            "n_tokens": len(reply),
            "nfe_per_block": forwards / max(1, len(blocks)),
        }

    @torch.inference_mode()
    def generate_chat(self, messages: list[dict[str, str]]) -> dict:
        """Reply to a list of chat messages (the last one from the user)."""
        r = self.generate(self.render(messages))
        reply = torch.tensor(r["reply_ids"], dtype = torch.long)
        text = self.tokenizer.decode(reply, decode_special_tokens = False).strip()
        return {"text": text, **r}
