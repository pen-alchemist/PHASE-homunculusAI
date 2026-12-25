import math

import torch
from torch import nn
from torch.nn import functional as F


def _check_inputs(x: torch.Tensor, mask: torch.Tensor | None) -> None:
    if x.ndim != 3:
        raise ValueError("x must have shape [batch, nodes, features]")
    if mask is not None and (mask.shape != x.shape[:2] or mask.dtype != torch.bool):
        raise ValueError("mask must be a boolean tensor with shape [batch, nodes]")


def _apply_mask(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    return x if mask is None else x * mask.unsqueeze(-1)


def _neighbor_mean(
    x: torch.Tensor, mask: torch.Tensor | None, causal: bool = False
) -> torch.Tensor:
    if mask is None:
        valid = torch.ones(x.shape[:2], dtype=x.dtype, device=x.device)
    else:
        valid = mask.to(x.dtype)
    left = torch.roll(x, 1, dims=1) * torch.roll(valid, 1, dims=1).unsqueeze(-1)
    right = torch.roll(x, -1, dims=1) * torch.roll(valid, -1, dims=1).unsqueeze(-1)
    if causal:
        left_valid = torch.roll(valid, 1, dims=1)
        left = torch.cat((torch.zeros_like(x[:, :1]), left[:, 1:]), dim=1)
        left_valid = torch.cat((torch.zeros_like(valid[:, :1]), left_valid[:, 1:]), dim=1)
        return left / left_valid.clamp_min(1.0).unsqueeze(-1)
    counts = torch.roll(valid, 1, dims=1) + torch.roll(valid, -1, dims=1)
    return (left + right) / counts.clamp_min(1.0).unsqueeze(-1)


class SolidOperator(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.stiffness = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, causal: bool = False
    ) -> torch.Tensor:
        _check_inputs(x, mask)
        update = F.softplus(self.stiffness) * (_neighbor_mean(x, mask, causal) - x)
        return _apply_mask(update, mask)


class LiquidOperator(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.viscosity = nn.Parameter(torch.tensor(-2.0))
        self.force = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, causal: bool = False
    ) -> torch.Tensor:
        _check_inputs(x, mask)
        laplacian = _neighbor_mean(x, mask, causal) - x
        update = F.softplus(self.viscosity) * laplacian + 0.1 * torch.tanh(self.force(x))
        return _apply_mask(update, mask)


class GasOperator(nn.Module):
    def __init__(self, d_model: int, temperature: float = 0.0) -> None:
        super().__init__()
        self.temperature = temperature
        self.diffusivity = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, causal: bool = False
    ) -> torch.Tensor:
        _check_inputs(x, mask)
        update = F.softplus(self.diffusivity) * (_neighbor_mean(x, mask, causal) - x)
        if self.training and self.temperature > 0.0:
            update = update + math.sqrt(2.0 * self.temperature) * torch.randn_like(x)
        return _apply_mask(update, mask)


class PlasmaOperator(nn.Module):
    def __init__(self, d_model: int, top_k: int = 8) -> None:
        super().__init__()
        self.top_k = top_k
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.field = nn.Linear(d_model, d_model, bias=False)
        self.charge = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, causal: bool = False
    ) -> torch.Tensor:
        _check_inputs(x, mask)
        batch, nodes, features = x.shape
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)
        scores = query @ key.transpose(-2, -1) / math.sqrt(features)
        valid = (
            torch.ones((batch, nodes), dtype=torch.bool, device=x.device)
            if mask is None
            else mask
        )
        scores = scores.masked_fill(~valid.unsqueeze(1), torch.finfo(scores.dtype).min)
        if causal:
            future = torch.triu(
                torch.ones(nodes, nodes, dtype=torch.bool, device=x.device), diagonal=1
            )
            scores = scores.masked_fill(future, torch.finfo(scores.dtype).min)
        k = min(self.top_k, nodes)
        selected_scores, indices = torch.topk(scores, k, dim=-1)
        weights = F.softmax(selected_scores, dim=-1)
        # Index real rows directly. Gathering from an expanded [B,T,T,D] view
        # would materialize a gradient of that size in the backward pass.
        rows = torch.arange(batch, device=x.device)[:, None, None]
        selected_values = value[rows, indices]
        interaction = (weights.unsqueeze(-1) * selected_values).sum(dim=2)
        if causal:
            cumulative = torch.cumsum(x * valid.unsqueeze(-1), dim=1)
            counts = torch.cumsum(valid, dim=1).clamp_min(1).unsqueeze(-1)
            pooled = cumulative / counts
        else:
            count = valid.sum(dim=1, keepdim=True).clamp_min(1).unsqueeze(-1)
            pooled = (x * valid.unsqueeze(-1)).sum(dim=1, keepdim=True) / count
        field = torch.tanh(self.field(pooled))
        update = F.softplus(self.charge) * (interaction + field)
        return _apply_mask(update, mask)
