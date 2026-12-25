import math

import pytest
import torch

from phase_nn import (
    PHASE_NAMES,
    GasOperator,
    MatterStateBlock,
    MatterStateConfig,
    SolidOperator,
    phase_balance_loss,
    phase_entropy,
)
from phase_nn.stream import _gas, _plasma, _solid

pytestmark = pytest.mark.unit


def config(**kwargs):
    return MatterStateConfig(backend="stream", d_model=8, d_ff=16, memory_slots=5, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "other"},
        {"memory_slots": 0},
        {"address_scale": float("inf")},
        {"memory_reads": 3},
        {"memory_reads": 1, "adaptive_reads": True},
        {"disabled_phase": "unknown"},
        {"routing": "other"},
        {"backend": "stream", "causal_attention": False},
        {"routing": "hard"},
    ],
)
def test_bad_stream_config(kwargs):
    with pytest.raises(ValueError):
        MatterStateConfig(**kwargs)


def test_solid_binds_successors_and_follows_two_links():
    # A -> B, B -> C, query A. The zero writes cannot corrupt either link.
    code = torch.eye(3, dtype=torch.double)[[0, 1, 1, 2, 0]].unsqueeze(0)
    value = torch.arange(5, dtype=torch.double).reshape(1, 5, 1)
    write = torch.tensor([0, 1, 0, 1, 0], dtype=torch.double).reshape(1, 5, 1)
    first, _ = _solid(code, value, write, None)
    assert first[0, 0].item() == 0
    assert first[0, -1].item() == 1
    second, _ = _solid(code, value, write, None, torch.ones_like(write))
    assert second[0, -1].item() == 3


def test_stationary_addresses_do_not_erase_a_rare_continuation():
    code = torch.eye(2)[[0, 1, *([0] * 64)]].unsqueeze(0)
    value = code[..., 1:]
    out, _ = _solid(code, value, torch.ones_like(value), None, suppress_repeats=True)
    assert out[0, -1].item() == 1
    baseline, _ = _solid(code, value, torch.ones_like(value), None)
    assert baseline[0, -1].item() < 0.02


@pytest.mark.parametrize("reads", [1, 2])
@pytest.mark.parametrize("length", [16, 17, 48])
def test_tiled_outputs_state_and_gradients_equal_literal_recurrence(length, reads):
    inputs = [
        torch.rand(2, length, n, dtype=torch.double, requires_grad=True)
        for n in (5, 8, 1, 1)[: 2 + reads]
    ]
    code, value, write, *follow = inputs
    actual, bank = _solid(code, value, write, None, *follow)
    outputs = []
    memory = torch.zeros_like(bank[:, 0])
    for i in range(length):
        item = torch.cat(
            [value[:, i], *([code[:, i]] if follow else []), torch.ones_like(write[:, i])], dim=-1
        )
        if i:
            memory = memory + torch.einsum("br,bc->brc", code[:, i - 1] * write[:, i], item)
        raw = torch.einsum("br,brc->bc", code[:, i], memory)
        result = raw[:, :-1] / raw[:, -1:].clamp_min(1e-4)
        if follow:
            second = torch.einsum("br,brc->bc", result[:, 8:].square(), memory)
            result = torch.lerp(
                result[:, :8], second[:, :8] / second[:, -1:].clamp_min(1e-4), follow[0][:, i]
            )
        outputs.append(result)
    expected = torch.stack(outputs, dim=1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(memory, bank[:, 0])
    grad = torch.autograd.grad(actual.square().sum(), inputs)
    ref = torch.autograd.grad(expected.square().sum(), inputs)
    torch.testing.assert_close(grad, ref)


def test_sparse_second_read_matches_dense_for_mixed_and_empty_selection():
    address = torch.rand(2, 18, 4, dtype=torch.double)
    value = torch.randn(2, 18, 8, dtype=torch.double, requires_grad=True)
    write = torch.rand_like(value[..., :1])
    for gate in (torch.zeros_like(write), (write - 0.5).relu()):
        dense, bank = _solid(address, value, write, None, gate)
        sparse, state = _solid(address, value, write, None, gate, True)
        torch.testing.assert_close(dense, sparse)
        torch.testing.assert_close(state, bank)
        torch.testing.assert_close(
            torch.autograd.grad(dense.sum(), value), torch.autograd.grad(sparse.sum(), value)
        )


def test_dispersion_and_field_reference():
    history = torch.arange(10, dtype=torch.float).view(1, 10, 1).expand(1, 10, 6)
    torch.testing.assert_close(_gas(history, 2)[0, 0], torch.tensor([6.0, 6.0, 4.0, 4.0, 0.0, 0.0]))
    value = torch.tensor([[[2.0, 4.0], [6.0, 8.0], [20.0, 40.0]]])
    charge = torch.tensor([[[1.0, 0.0], [1.0, 0.5], [0.0, 0.5]]])
    field, _ = _plasma(value, charge, None)
    torch.testing.assert_close(field, torch.tensor([[[2.0, 0.0], [4.0, 8.0], [4.0, 24.0]]]))


@pytest.mark.parametrize("name", PHASE_NAMES)
def test_phase_ablation_has_exactly_zero_probability(name):
    block = MatterStateBlock(config(disabled_phase=name))
    x = torch.randn(2, 19, 8, requires_grad=True)
    y, weights = block.dynamics(x)
    assert not weights[..., PHASE_NAMES.index(name)].any()
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("routing", ["uniform", "hard"])
def test_routing_controls(routing):
    block = MatterStateBlock(config(routing=routing, gated_transport=True, gas_temperature=0.1))
    # Make the noise observable even if this seed routes no tokens to GAS.
    with torch.no_grad():
        block.controller.router.bias[PHASE_NAMES.index("gas")] = 5
    x = torch.randn(2, 7, 8)
    y, info = block(x)
    w = info["phase_weights"]
    if routing == "uniform":
        assert (w == 0.25).all()
    else:
        assert (w == w.round()).all()
        y.square().sum().backward()
        assert block.controller.router.weight.grad.abs().sum() > 0
    assert not torch.equal(y, block(x)[0])
    block.eval()
    torch.testing.assert_close(block(x)[0], block(x)[0])


def test_empty_regularizers_are_differentiable_and_finite():
    mask = torch.zeros(2, 5, dtype=torch.bool)
    weights = torch.randn(2, 5, 4, requires_grad=True)
    total = phase_balance_loss(weights, mask) + phase_entropy(weights, mask)
    assert total.item() == 0
    total.backward()
    assert not weights.grad.any()


def test_reference_ring_elastic_energy_and_diffusion():
    # On a periodic ring the prototype's update equals minus the exact
    # spring-energy gradient, and a sinusoidal heat mode decays predictably.
    x = torch.randn(3, 16, 2, dtype=torch.double, requires_grad=True)
    solid = SolidOperator(2).double()
    stiffness = torch.nn.functional.softplus(solid.stiffness)
    energy = stiffness * (x - x.roll(1, 1)).square().sum() / 4
    torch.testing.assert_close(solid(x), -torch.autograd.grad(energy, x)[0])
    gas = GasOperator(1).double()
    theta = 2 * math.pi / 16
    wave = (torch.arange(16, dtype=torch.double) * theta).sin().reshape(1, 16, 1)
    dt = torch.nn.functional.softplus(gas.diffusivity)
    expected = (1 + dt * (math.cos(theta) - 1)) * wave
    torch.testing.assert_close(wave + gas(wave), expected)
