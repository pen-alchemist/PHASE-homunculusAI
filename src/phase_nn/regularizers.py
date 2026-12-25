import torch


def _select(weights: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if weights.shape[-1] != 4:
        raise ValueError("The last dimension must contain four phase probabilities")
    if mask is None:
        return weights
    if mask.dtype != torch.bool or mask.shape != weights.shape[-3:-1]:
        raise ValueError("mask must be boolean and match the batch and node dimensions")
    expanded = mask.expand(weights.shape[:-1])
    return weights[expanded]


def phase_entropy(weights: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    selected = _select(weights, mask)
    if not selected.numel():
        return selected.sum()
    log_probabilities = selected.clamp_min(torch.finfo(weights.dtype).tiny).log()
    return -(selected * log_probabilities).sum(dim=-1).mean()


def phase_balance_loss(weights: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    selected = _select(weights, mask)
    if not selected.numel():
        return selected.sum()
    usage = selected.mean(dim=tuple(range(selected.ndim - 1)))
    return 4.0 * ((usage - 0.25) ** 2).sum()
