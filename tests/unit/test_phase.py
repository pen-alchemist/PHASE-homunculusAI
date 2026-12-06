import pytest
import torch

from phase_nn import PHASE_NAMES, MatterStateBlock, MatterStateConfig, PhaseController

pytestmark = pytest.mark.unit


def test_phase_names_order() -> None:
    assert PHASE_NAMES == ("solid", "liquid", "gas", "plasma")


def test_phase_controller_outputs_valid_probabilities() -> None:
    controller = PhaseController(d_model=8)
    x = torch.randn(2, 5, 8, requires_grad=True)
    probs = controller(x)

    assert probs.shape == (2, 5, 4)
    assert torch.all((probs > 0.0) & (probs < 1.0))
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2, 5))

    probs.sum().backward()
    assert x.grad is not None
    assert controller.router.weight.grad is not None
    assert controller.router.bias.grad is not None


@pytest.mark.parametrize("dynamics_steps", [1, 3])
@pytest.mark.parametrize("causal", [True, False])
def test_matter_state_block_dynamics_and_forward(
    dynamics_steps: int, causal: bool
) -> None:
    cfg = MatterStateConfig(
        d_model=8,
        n_heads=2,
        d_ff=16,
        dynamics_steps=dynamics_steps,
        plasma_top_k=3,
        dropout=0.0,
        gas_temperature=0.0,
        causal_attention=causal,
    )
    block = MatterStateBlock(cfg)
    x = torch.randn(2, 6, 8, requires_grad=True)

    # Unmasked forward
    out, diagnostics = block(x)
    assert out.shape == x.shape
    assert "phase_weights" in diagnostics
    weights = diagnostics["phase_weights"]
    assert weights.shape == (dynamics_steps, 2, 6, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(dynamics_steps, 2, 6))

    # Masked forward + dynamics masking check
    mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, True, False, False, False],
        ]
    )
    dyn_out, dyn_weights = block.dynamics(x, mask=mask)
    assert dyn_weights.shape == (dynamics_steps, 2, 6, 4)
    assert torch.all(dyn_out[0, 4:] == 0.0)
    assert torch.all(dyn_out[1, 3:] == 0.0)

    out_masked, diag_masked = block(x, mask=mask)
    assert out_masked.shape == x.shape
    assert diag_masked["phase_weights"].shape == (dynamics_steps, 2, 6, 4)
    assert torch.all(out_masked[0, 4:] == 0.0)
    assert torch.all(out_masked[1, 3:] == 0.0)

    out_masked.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
