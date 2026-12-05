import torch
from torch import nn
from torch.nn import functional as F

from .config import MatterStateConfig
from .dynamics import GasOperator, LiquidOperator, PlasmaOperator, SolidOperator

PHASE_NAMES = ("solid", "liquid", "gas", "plasma")


class PhaseController(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.router = nn.Linear(d_model, len(PHASE_NAMES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.router(x), dim=-1)


class MatterStateBlock(nn.Module):
    def __init__(self, config: MatterStateConfig) -> None:
        super().__init__()
        self.config = config
        self.controller = PhaseController(config.d_model)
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
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)

    def dynamics(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
            x = x * mask.unsqueeze(-1)
        return x, {"phase_weights": phase_weights}
