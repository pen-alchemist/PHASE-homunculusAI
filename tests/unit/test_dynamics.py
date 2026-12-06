import pytest
import torch
from torch.nn import functional as F

from phase_nn.dynamics import (
    GasOperator,
    LiquidOperator,
    PlasmaOperator,
    SolidOperator,
    _apply_mask,
    _check_inputs,
    _neighbor_mean,
)

pytestmark = pytest.mark.unit


def test_check_inputs_accepts_valid_and_rejects_invalid() -> None:
    x = torch.randn(2, 4, 6)
    mask = torch.ones(2, 4, dtype=torch.bool)
    _check_inputs(x, None)
    _check_inputs(x, mask)

    for bad_x in (torch.randn(6), torch.randn(2, 4), torch.randn(1, 2, 4, 6)):
        with pytest.raises(ValueError, match=r"x must have shape \[batch, nodes, features\]"):
            _check_inputs(bad_x, None)

    with pytest.raises(ValueError, match="mask must be a boolean tensor"):
        _check_inputs(x, torch.ones(2, 5, dtype=torch.bool))

    with pytest.raises(ValueError, match="mask must be a boolean tensor"):
        _check_inputs(x, torch.ones(2, 4, dtype=torch.long))


def test_apply_mask_and_neighbor_mean() -> None:
    x = torch.tensor([[[1.0], [3.0], [7.0], [11.0]]])
    assert torch.equal(_apply_mask(x, None), x)

    mask = torch.tensor([[True, False, True, True]])
    masked = _apply_mask(x, mask)
    assert masked[0, 1, 0].item() == 0.0
    assert masked[0, 2, 0].item() == 7.0

    # Non-causal unmasked: circular neighbors (left + right) / 2
    mean_unmasked = _neighbor_mean(x, mask=None, causal=False)
    expected_unmasked = torch.tensor(
        [[[(11.0 + 3.0) / 2], [(1.0 + 7.0) / 2], [(3.0 + 11.0) / 2], [(7.0 + 1.0) / 2]]]
    )
    assert torch.allclose(mean_unmasked, expected_unmasked)

    # Non-causal masked: node 0 has valid right=False, valid left=node3 (11.0) -> 11.0 / 1.0
    # Node 2 has invalid left (node 1), valid right (node 3: 11.0) -> 11.0 / 1.0
    # Node 3 has valid left (node 2: 7.0) and valid right (node 0: 1.0) -> 4.0
    mean_masked = _neighbor_mean(x, mask=mask, causal=False)
    assert torch.allclose(mean_masked[0, 0], torch.tensor([11.0]))
    assert torch.allclose(mean_masked[0, 2], torch.tensor([11.0]))
    assert torch.allclose(mean_masked[0, 3], torch.tensor([4.0]))

    # Isolated node surrounded by False masks gets 0.0 via clamp_min(1.0)
    isolated_mask = torch.tensor([[False, True, False, False]])
    mean_isolated = _neighbor_mean(x, mask=isolated_mask, causal=False)
    assert mean_isolated[0, 1, 0].item() == 0.0

    # Causal unmasked: node 0 gets 0.0, node i > 0 gets x[i-1]
    causal_unmasked = _neighbor_mean(x, mask=None, causal=True)
    assert torch.allclose(
        causal_unmasked,
        torch.tensor([[[0.0], [1.0], [3.0], [7.0]]]),
    )

    # Causal masked: node 2 left neighbor (node 1) is masked -> 0.0; node 3 gets node 2 -> 7.0
    causal_masked = _neighbor_mean(x, mask=mask, causal=True)
    assert causal_masked[0, 0, 0].item() == 0.0
    assert causal_masked[0, 2, 0].item() == 0.0
    assert causal_masked[0, 3, 0].item() == 7.0


def test_solid_operator_analytical_and_gradients() -> None:
    op = SolidOperator(d_model=4)
    x_const = torch.ones(2, 5, 4) * 3.5
    assert torch.allclose(op(x_const, causal=False), torch.zeros_like(x_const), atol=1e-6)

    x = torch.randn(2, 5, 4, requires_grad=True)
    mask = torch.tensor([[True, True, True, False, True], [True, True, True, True, False]])
    out = op(x, mask=mask, causal=True)
    expected = (
        F.softplus(op.stiffness) * (_neighbor_mean(x, mask, causal=True) - x) * mask.unsqueeze(-1)
    )
    assert torch.allclose(out, expected)
    assert torch.all(out[0, 3] == 0.0)
    assert torch.all(out[1, 4] == 0.0)

    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert op.stiffness.grad is not None and torch.isfinite(op.stiffness.grad).all()


def test_liquid_operator_analytical_mask_and_gradients() -> None:
    op = LiquidOperator(d_model=4)
    x = torch.randn(2, 5, 4, requires_grad=True)
    mask = torch.tensor([[True, True, False, True, True], [True, False, True, True, True]])

    out = op(x, mask=mask, causal=False)
    laplacian = _neighbor_mean(x, mask, causal=False) - x
    expected = (
        F.softplus(op.viscosity) * laplacian + 0.1 * torch.tanh(op.force(x))
    ) * mask.unsqueeze(-1)
    assert torch.allclose(out, expected, atol=1e-6)
    assert torch.all(out[0, 2] == 0.0)
    assert torch.all(out[1, 1] == 0.0)

    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert op.viscosity.grad is not None
    assert op.force.weight.grad is not None


def test_gas_operator_stochastic_and_deterministic_modes() -> None:
    x = torch.randn(2, 5, 4, requires_grad=True)
    mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])

    op_zero = GasOperator(d_model=4, temperature=0.0)
    op_zero.train()
    out_zero_a = op_zero(x, mask=mask, causal=False)
    out_zero_b = op_zero(x, mask=mask, causal=False)
    assert torch.allclose(out_zero_a, out_zero_b)

    op_hot = GasOperator(d_model=4, temperature=0.5)
    with torch.no_grad():
        op_hot.diffusivity.copy_(op_zero.diffusivity)
    op_hot.eval()
    out_eval = op_hot(x, mask=mask, causal=False)
    assert torch.allclose(out_eval, out_zero_a)

    op_hot.train()
    out_train_a = op_hot(x, mask=mask, causal=False)
    out_train_b = op_hot(x, mask=mask, causal=False)
    assert not torch.allclose(out_train_a, out_train_b)
    assert torch.all(out_train_a[0, 3:] == 0.0)

    out_train_a.sum().backward()
    assert x.grad is not None
    assert op_hot.diffusivity.grad is not None


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("top_k", [2, 10])
def test_plasma_operator_sparse_and_dense_modes(causal: bool, top_k: int) -> None:
    op = PlasmaOperator(d_model=6, top_k=top_k)
    x = torch.randn(2, 5, 6, requires_grad=True)
    # Include an all-False row to verify clamp_min(1) prevents division by zero
    mask = torch.tensor(
        [
            [True, True, False, True, True],
            [False, False, False, False, False],
        ]
    )

    out_unmasked = op(x, mask=None, causal=causal)
    assert out_unmasked.shape == x.shape
    assert torch.isfinite(out_unmasked).all()

    out_masked = op(x, mask=mask, causal=causal)
    assert out_masked.shape == x.shape
    assert torch.isfinite(out_masked).all()
    assert torch.all(out_masked[0, 2] == 0.0)
    assert torch.all(out_masked[1] == 0.0)

    out_masked.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for param in op.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
