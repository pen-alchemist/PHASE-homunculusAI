import torch
from torch import nn
from torch.nn import functional as F

from .config import MatterStateConfig
from .dynamics import (
    GasOperator,
    LiquidOperator,
    PlasmaOperator,
    SolidOperator,
    _apply_mask,
    _check_inputs,
)
from .stream import BlockState, StreamMixer

PHASE_NAMES = ("solid", "liquid", "gas", "plasma")


class PhaseController(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.router = nn.Linear(d_model, len(PHASE_NAMES))

    def forward(
        self, x: torch.Tensor, routing: str = "learned", disabled: str | None = None
    ) -> torch.Tensor:
        logits = self.router(x)
        if routing == "uniform":
            logits = torch.zeros_like(logits)
        if disabled is not None:
            logits[..., PHASE_NAMES.index(disabled)] = -torch.inf
        weights = F.softmax(logits, dim=-1)
        if routing == "hard":
            chosen = F.one_hot(weights.argmax(-1), 4).to(weights.dtype)
            return chosen + (weights - weights.detach())
        return weights


class MatterStateBlock(nn.Module):
    def __init__(self, config: MatterStateConfig) -> None:
        super().__init__()
        self.config = config
        self.controller = PhaseController(config.d_model)
        if config.backend == "stream":
            self.mixer = StreamMixer(config)
            self.dynamics_norm = nn.LayerNorm(config.d_model)
            self.mlp_norm = nn.LayerNorm(config.d_model)
        else:
            self._init_hybrid(config)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)

    def _init_hybrid(self, config: MatterStateConfig) -> None:
        self.operators = nn.ModuleList(
            [
                SolidOperator(config.d_model),
                LiquidOperator(config.d_model),
                GasOperator(config.d_model, config.gas_temperature),
                PlasmaOperator(config.d_model, config.plasma_top_k),
            ]
        )
        self.dynamics_norm = nn.LayerNorm(config.d_model)
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.mlp_norm = nn.LayerNorm(config.d_model)
        self.attention = nn.MultiheadAttention(
            config.d_model, config.n_heads, dropout=config.dropout, batch_first=True
        )

    def _stream_dynamics(
        self, x: torch.Tensor, mask: torch.Tensor | None, state: BlockState | None
    ) -> tuple[torch.Tensor, torch.Tensor, BlockState]:
        _check_inputs(x, mask)
        cfg = self.config
        if state is not None and len(state) != cfg.dynamics_steps:
            raise ValueError("state must have one entry per dynamics step")
        routes, cache = [], []
        for i in range(cfg.dynamics_steps):
            normalized = self.dynamics_norm(x)
            weights = self.controller(normalized, cfg.routing, cfg.disabled_phase)
            delta, entry = self.mixer(
                normalized, weights, mask, None if state is None else state[i]
            )
            x = _apply_mask(x + self.dropout(delta) / cfg.dynamics_steps, mask)
            routes.append(weights)
            cache.append(entry)
        return x, torch.stack(routes), tuple(cache)

    def forward_chunk(
        self, x: torch.Tensor, state: BlockState | None = None, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], BlockState]:
        if self.config.backend != "stream":
            raise ValueError("forward_chunk requires the stream backend")
        x, weights, cache = self._stream_dynamics(x, mask, state)
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return _apply_mask(x, mask), {"phase_weights": weights}, cache

    def dynamics(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.backend == "stream":
            return self._stream_dynamics(x, mask, None)[:2]
        states = []
        for _ in range(self.config.dynamics_steps):
            weights = self.controller(x)
            updates = [
                operator(x, mask, causal=self.config.causal_attention)
                for operator in self.operators
            ]
            combined = torch.stack(updates, dim=-2)
            update = (weights.unsqueeze(-1) * combined).sum(dim=-2)
            x = x + self.dropout(update) / self.config.dynamics_steps
            if mask is not None:
                x = x * mask.unsqueeze(-1)
            states.append(weights)
        return x, torch.stack(states, dim=0)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.config.backend == "stream":
            return self.forward_chunk(x, mask=mask)[:2]
        dynamic, phase_weights = self.dynamics(self.dynamics_norm(x), mask)
        x = x + dynamic
        normalized = self.attention_norm(x)
        attention_mask = None
        if self.config.causal_attention:
            attention_mask = torch.triu(
                torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device),
                diagonal=1,
            )
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=attention_mask,
            key_padding_mask=None if mask is None else ~mask,
            need_weights=False,
        )
        x = x + self.dropout(attended)
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        if mask is not None:
            # Some attention kernels return NaNs on fully masked query rows.
            x = x.masked_fill(~mask.unsqueeze(-1), 0)
        return x, {"phase_weights": phase_weights}
