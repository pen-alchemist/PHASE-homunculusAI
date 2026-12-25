"""Small from-scratch comparison models. Nothing here is used for PHASE inference."""

import torch
from torch import nn
from torch.nn import functional as F

from phase_nn import PHASE_NAMES, LanguageModelConfig, MatterStateConfig, PHASELanguageModel

VARIANTS = (
    "stream",
    "transformer",
    "transformer-deep",
    "gru",
    "hybrid",
    "hybrid-init",
    "uniform",
    "hard",
    "twice",
    "single",
    "adaptive",
    "transport",
    "gated",
    "novelty",
    *(f"no-{name}" for name in PHASE_NAMES),
)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


class RotaryAttention(nn.Module):
    def __init__(self, width, length):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        dim = width // 4
        angles = torch.outer(torch.arange(length), 10000 ** (-torch.arange(0, dim, 2) / dim))
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())

    def rotate(self, x, offset):
        a, b = x.chunk(2, dim=-1)
        cos = self.cos[offset : offset + x.size(2)].to(x.dtype)
        sin = self.sin[offset : offset + x.size(2)].to(x.dtype)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    def forward(self, x, cache=None, offset=0):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, 4, -1).permute(2, 0, 3, 1, 4).unbind()
        q, k = self.rotate(q, offset), self.rotate(k, offset)
        if cache is not None:
            end = offset + length
            cache[0, :, :, offset:end] = k
            cache[1, :, :, offset:end] = v
            k, v = cache[:, :, :, :end].unbind()
        y = F.scaled_dot_product_attention(q, k, v, is_causal=offset == 0)
        return self.out(y.transpose(1, 2).reshape(batch, length, width))


class ReferenceBlock(nn.Module):
    def __init__(self, kind, width, length, hidden):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.mix = (
            RotaryAttention(width, length)
            if kind == "transformer"
            else nn.GRU(width, width, batch_first=True)
        )
        self.ff_norm = nn.RMSNorm(width)
        self.gate = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x, cache=None, offset=0):
        norm = self.norm(x)
        y = self.mix(norm) if cache is None else self.mix(norm, cache, offset)
        x = x + (y[0] if isinstance(y, tuple) else y)
        gate, value = self.gate(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class ReferenceLM(nn.Module):
    def __init__(self, kind, vocab, width, length, layers, hidden):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        nn.init.normal_(self.embed.weight, std=0.1)
        self.blocks = nn.Sequential(
            *(ReferenceBlock(kind, width, length, hidden) for _ in range(layers))
        )
        self.norm = nn.RMSNorm(width)

    def forward(self, tokens):
        x = self.norm(self.blocks(self.embed(tokens)))
        return F.linear(x, self.embed.weight), None, {}

    def cached(self, tokens, cache, offset=0):
        """Transformer prefill or one step using a preallocated KV cache."""
        if offset and tokens.size(1) != 1:
            raise ValueError("incremental decoding expects one token")
        x = self.embed(tokens)
        for layer, kv in zip(self.blocks, cache, strict=True):
            x = layer(x, kv, offset)
        return F.linear(self.norm(x), self.embed.weight)


def build_model(name, vocab, width, length, layers, slots):
    """Match total trainable parameters by adjusting only reference FFN widths."""
    if name not in VARIANTS or width % 8:
        raise ValueError("unknown variant or width not divisible by eight")

    def phase(hidden, backend="stream"):
        cfg = MatterStateConfig(
            d_model=width,
            d_ff=hidden,
            backend=backend,
            memory_slots=slots,
            routing=name if name in ("hard", "uniform") else "learned",
            disabled_phase=name[3:] if name.startswith("no-") else None,
            dynamics_steps=2 if name == "twice" else 1,
            memory_reads=1 if name in ("single", "transport") else 2,
            adaptive_reads=name == "adaptive",
            gated_transport=name in ("transport", "gated"),
            suppress_repeats=name == "novelty",
        )
        return PHASELanguageModel(LanguageModelConfig(vocab, length, layers, cfg))

    if name not in ("transformer", "transformer-deep", "gru", "hybrid", "hybrid-init"):
        return phase(4 * width)
    with torch.random.fork_rng(devices=[]):
        budget = parameter_count(phase(4 * width))
        if name.startswith("hybrid"):
            base = parameter_count(phase(1, "hybrid"))
            slope = layers * (2 * width + 1)
        else:
            if name == "transformer-deep":
                # Extra serial mixing stages for the two-hop control. Hold
                # the original PHASE budget fixed while shrinking the FFNs.
                name = "transformer"
                layers += 1
            base = parameter_count(ReferenceLM(name, vocab, width, length, layers, 1))
            slope = layers * 3 * width
        hidden = max(1, 1 + round((budget - base) / slope))
    if name.startswith("hybrid"):
        model = phase(hidden, "hybrid")
        if name == "hybrid-init":
            nn.init.normal_(model.token_embedding.weight, std=0.1)
            nn.init.normal_(model.position_embedding.weight, std=0.1)
        return model
    return ReferenceLM(name, vocab, width, length, layers, hidden)
