"""Causal PHASE dynamics shared by parallel training and incremental inference."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import MatterStateConfig
from .dynamics import _apply_mask


class PhaseState(NamedTuple):
    """Sufficient statistics for one integration step of one layer."""

    history: Tensor  # [batch, 8, width]
    address: Tensor  # [batch, 1, slots]
    memory: Tensor  # [batch, 1, slots, item width + 1], last column stores mass
    field: Tensor  # [batch, 1, 2 * width], numerator then mass


BlockState = tuple[PhaseState, ...]
ModelState = tuple[BlockState, ...]


def _prefix(increments: Tensor, initial: Tensor | None) -> Tensor:
    # Preserve float64 for numerical checks, accumulate half precision in float32.
    dtype = torch.float64 if increments.dtype == torch.float64 else torch.float32
    total = increments.cumsum(dim=1, dtype=dtype)
    return total if initial is None else total + initial


_TILE = 16


def _tiles(x: Tensor) -> Tensor:
    padding = (-x.size(1)) % _TILE
    if padding:
        x = F.pad(x, (0, 0, 0, padding))
    return x.unflatten(1, (-1, _TILE))


def _tiled_solid(
    address: Tensor,
    key: Tensor,
    item: Tensor,
    initial: Tensor | None,
    follow: Tensor | None,
    width: int,
) -> tuple[Tensor, Tensor]:
    # Factor the prefix sum into a carry for each tile and its local terms.
    # This avoids keeping an entire slot bank per token for backpropagation.
    keys, items = _tiles(key).transpose(-1, -2), _tiles(item)
    ends = _prefix(keys @ items, initial)
    start = torch.zeros_like(ends[:, :1]) if initial is None else initial
    carry = torch.cat((start, ends[:, :-1]), dim=1)

    def read(query: Tensor) -> Tensor:
        # The only pairwise object is [B, ceil(T/16), 16, 16].
        raw = query @ carry + (query @ keys).tril() @ items
        return raw[..., :-1] / raw[..., -1:].clamp_min(1e-4)

    result = read(_tiles(address))
    if follow is not None:
        other = read(result[..., width:].square())
        result = torch.lerp(result[..., :width], other[..., :width], _tiles(follow))
    return result.flatten(1, 2)[:, : address.size(1)], ends[:, -1:].clone()


def _solid(
    address: Tensor,
    value: Tensor,
    write: Tensor,
    state: PhaseState | None,
    follow: Tensor | None = None,
    adaptive: bool = False,
    suppress_repeats: bool = False,
) -> tuple[Tensor, Tensor]:
    # Bind each value to the preceding token's address. The same address map
    # retrieves continuations without seeing a future key or constructing T x T.
    first = torch.zeros_like(address[:, :1]) if state is None else state.address
    key = torch.cat((first, address[:, :-1]), dim=1)
    if suppress_repeats:
        # Stop stationary runs from swamping rare transitions. Full strength
        # returns once consecutive address distributions differ by 1/8 in TV.
        novelty = (4 * (address - key).abs().sum(dim=-1, keepdim=True)).clamp_max(1)
        write = write * novelty
    content = value if follow is None else torch.cat((value, address), dim=-1)
    item = torch.cat((content, torch.ones_like(write)), dim=-1)
    initial = None if state is None else state.memory
    dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
    key = key.to(dtype) * write.to(dtype)
    item = item.to(dtype)
    address = address.to(dtype)
    if follow is not None:
        follow = follow.to(dtype)
    # Autocast would downcast the accumulated masses in matmul.
    with torch.autocast(device_type=value.device.type, enabled=False):
        if not adaptive and address.size(1) >= _TILE:
            result, last = _tiled_solid(address, key, item, initial, follow, value.size(-1))
            return result.to(value.dtype), last
        memory = _prefix(key.unsqueeze(-1) * item.unsqueeze(-2), initial)
        read = (address.unsqueeze(-2) @ memory).squeeze(-2)
        result = read[..., :-1] / read[..., -1:].clamp_min(1e-4)
        if follow is not None:
            # Re-address the same prefix using the retrieved continuation's code.
            width = value.size(-1)
            query = result[..., width:].square().unsqueeze(-2)
            first_value = result[..., :width]
            if adaptive:
                # The clipped gate is exactly zero outside its support. Only
                # gather and contract active rows, in both training and eval.
                active = (follow.squeeze(-1) > 0).nonzero(as_tuple=True)
                other = _read_value(query[active], memory[active], width)
                result = first_value.clone()
                result[active] = torch.lerp(
                    first_value[active], other, follow[active].to(other.dtype)
                )
            else:
                other = _read_value(query, memory, width)
                result = torch.lerp(first_value, other, follow.to(other.dtype))
    return result.to(value.dtype), memory[:, -1:].clone()


def _read_value(query: Tensor, memory: Tensor, width: int) -> Tensor:
    second = (query @ memory).squeeze(-2)
    return second[..., :width] / second[..., -1:].clamp_min(1e-4)


def _gas(history: Tensor, length: int) -> Tensor:
    # A sparse causal stencil. Each channel travels one of three distances.
    parts = history.tensor_split(3, dim=-1)
    return torch.cat(
        [part[:, 8 - lag : 8 - lag + length] for lag, part in zip((2, 4, 8), parts, strict=True)],
        dim=-1,
    )


def _plasma(value: Tensor, charge: Tensor, state: PhaseState | None) -> tuple[Tensor, Tensor]:
    # Each channel has its own source strengths. The normalized field cannot
    # grow with sequence length and can carry signals across arbitrary gaps.
    field = _prefix(
        torch.cat((charge * value, charge), dim=-1), None if state is None else state.field
    )
    energy, mass = field.chunk(2, dim=-1)
    return (energy / mass.clamp_min(1e-4)).to(value.dtype), field[:, -1:].clone()


class StreamMixer(nn.Module):
    def __init__(self, config: MatterStateConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        self.sizes = (d, d, d, config.memory_slots, config.memory_reads)
        self.project = nn.Linear(d, sum(self.sizes), bias=False)
        self.output = nn.Linear(d, d, bias=False)

    def forward(
        self,
        x: Tensor,
        weights: Tensor,
        mask: Tensor | None,
        state: PhaseState | None,
    ) -> tuple[Tensor, PhaseState]:
        value, flow, source, code, gates = self.project(x).split(self.sizes, dim=-1)
        value = _apply_mask(value, mask)
        address = _apply_mask(F.softmax(self.config.address_scale * code, dim=-1), mask)
        write = _apply_mask(gates[..., :1].sigmoid(), mask)
        follow = gates[..., 1:].sigmoid() if self.config.memory_reads == 2 else None
        if self.config.adaptive_reads:
            follow = _apply_mask((2 * follow - 0.5).clamp(0, 1), mask)
        solid, memory = _solid(
            address,
            value,
            write,
            state,
            follow,
            self.config.adaptive_reads,
            self.config.suppress_repeats,
        )

        past = (
            value.new_zeros(value.shape[0], 8, value.shape[-1]) if state is None else state.history
        )
        history = torch.cat((past, value), dim=1)
        if self.config.gated_transport:
            liquid = history[:, 7:-1] * (2 * flow.sigmoid())
        else:
            liquid = torch.lerp(history[:, 7:-1], value, flow.sigmoid())
        gas = _gas(history, value.shape[1])
        if self.training and self.config.gas_temperature:
            gas = gas + math.sqrt(2 * self.config.gas_temperature) * torch.randn_like(gas)
        plasma, field = _plasma(value, _apply_mask(source.sigmoid(), mask), state)

        ws, wl, wg, wp = weights.to(value.dtype).split(1, dim=-1)
        mixed = ws * solid + wl * liquid + wg * gas + wp * plasma
        # Clone slices so even a long prefill releases its backing storage in inference.
        cache = PhaseState(history[:, -8:].clone(), address[:, -1:].clone(), memory, field)
        return self.output(mixed), cache
