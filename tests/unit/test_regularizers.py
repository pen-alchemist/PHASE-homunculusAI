import math

import pytest
import torch

from phase_nn import phase_balance_loss, phase_entropy
from phase_nn.regularizers import _select

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "shape",
    [
        (2, 5, 4),
        (3, 2, 5, 4),
        (2, 3, 2, 5, 4),
    ],
)
def test_select_supports_3d_4d_5d_tensors_and_masks(shape: tuple[int, ...]) -> None:
    weights = torch.full(shape, 0.25)
    assert torch.equal(_select(weights, None), weights)

    mask = torch.zeros(shape[-3:-1], dtype=torch.bool)
    mask[:, :2] = True
    selected = _select(weights, mask)
    expected_count = int(mask.sum().item())
    leading = 1
    for dim in shape[:-3]:
        leading *= dim
    assert selected.shape == (leading * expected_count, 4)


def test_select_validation_errors() -> None:
    with pytest.raises(ValueError, match="four phase probabilities"):
        _select(torch.ones(2, 4, 3), None)

    weights = torch.full((2, 3, 4), 0.25)
    with pytest.raises(ValueError, match="mask must be boolean"):
        _select(weights, torch.ones(2, 3, dtype=torch.int64))

    with pytest.raises(ValueError, match="mask must be boolean"):
        _select(weights, torch.ones(2, 4, dtype=torch.bool))


def test_phase_entropy_values_and_stability() -> None:
    uniform = torch.full((2, 4, 4), 0.25)
    assert torch.isclose(phase_entropy(uniform), torch.tensor(math.log(4.0)), atol=1e-6)

    one_hot = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]])
    entropy = phase_entropy(one_hot)
    assert torch.isfinite(entropy)
    assert entropy.item() == pytest.approx(0.0, abs=1e-5)

    # Masked node with collapsed distribution ignored when mask=False
    mixed = torch.tensor(
        [
            [
                [0.25, 0.25, 0.25, 0.25],
                [1.0, 0.0, 0.0, 0.0],
            ]
        ]
    )
    mask = torch.tensor([[True, False]])
    masked_entropy = phase_entropy(mixed, mask=mask)
    assert torch.isclose(masked_entropy, torch.tensor(math.log(4.0)), atol=1e-6)


def test_phase_balance_loss_values_and_masking() -> None:
    uniform = torch.full((2, 4, 4), 0.25)
    assert phase_balance_loss(uniform).item() == pytest.approx(0.0, abs=1e-7)

    # Different nodes specialize to distinct phases; aggregate usage is still balanced
    specialized = torch.tensor(
        [
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ]
    )
    assert phase_balance_loss(specialized).item() == pytest.approx(0.0, abs=1e-7)

    # Total collapse: usage=[1, 0, 0, 0] -> 4 * ((0.75)^2 + 3 * (0.25)^2) = 3.0
    collapsed = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    assert phase_balance_loss(collapsed).item() == pytest.approx(3.0, abs=1e-6)

    # Mask out collapsed padding nodes so only balanced nodes count
    weights = torch.tensor(
        [
            [
                [0.25, 0.25, 0.25, 0.25],
                [1.0, 0.0, 0.0, 0.0],
            ]
        ]
    )
    mask = torch.tensor([[True, False]])
    assert phase_balance_loss(weights, mask=mask).item() == pytest.approx(0.0, abs=1e-7)
