import math

import pytest
import torch

from phase_nn import MatterStateBlock, MatterStateConfig, phase_balance_loss, phase_entropy

pytestmark = pytest.mark.integration


def test_block_and_regularizers_recover_from_phase_collapse() -> None:
    cfg = MatterStateConfig(
        d_model=8,
        n_heads=2,
        d_ff=16,
        dynamics_steps=2,
        plasma_top_k=3,
        dropout=0.0,
        gas_temperature=0.0,
        causal_attention=True,
    )
    block = MatterStateBlock(cfg)
    with torch.no_grad():
        block.controller.router.bias.copy_(torch.tensor([10.0, -10.0, -10.0, -10.0]))

    x = torch.randn(2, 6, 8)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, True, True, True, False],
        ]
    )

    optimizer = torch.optim.AdamW(block.parameters(), lr=0.2)

    initial_balance = None
    initial_entropy = None
    final_balance = None
    final_entropy = None

    for _ in range(30):
        out, diagnostics = block(x, mask=mask)
        weights = diagnostics["phase_weights"]
        balance = phase_balance_loss(weights, mask=mask)
        entropy = phase_entropy(weights, mask=mask)
        loss = balance + 1e-4 * (out**2).mean()

        if initial_balance is None:
            initial_balance = balance.item()
            initial_entropy = entropy.item()
        final_balance = balance.item()
        final_entropy = entropy.item()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    assert initial_balance is not None and final_balance is not None
    assert initial_entropy is not None and final_entropy is not None
    assert initial_balance > 2.0
    assert final_balance < 0.05
    assert final_entropy > initial_entropy
    assert final_entropy <= math.log(4.0) + 1e-5


def test_block_gradients_reach_all_operators_and_sublayers() -> None:
    cfg = MatterStateConfig(
        d_model=8,
        n_heads=2,
        d_ff=16,
        dynamics_steps=2,
        plasma_top_k=4,
        dropout=0.0,
        gas_temperature=0.0,
        causal_attention=False,
    )
    block = MatterStateBlock(cfg)
    x = torch.randn(2, 5, 8, requires_grad=True)
    out, diagnostics = block(x)
    loss = out.square().mean() + 0.1 * phase_balance_loss(diagnostics["phase_weights"])
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in block.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
