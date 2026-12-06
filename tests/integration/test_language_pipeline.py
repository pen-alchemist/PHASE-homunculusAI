from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from phase_nn import (
    LanguageModelConfig,
    MatterStateConfig,
    PHASELanguageModel,
    phase_balance_loss,
)

pytestmark = pytest.mark.integration


def test_language_model_training_convergence_and_safe_checkpoint(tmp_path: Path) -> None:
    dynamics_cfg = MatterStateConfig(
        d_model=16,
        n_heads=2,
        d_ff=32,
        dynamics_steps=2,
        plasma_top_k=4,
        dropout=0.0,
        gas_temperature=0.0,
        causal_attention=True,
    )
    lm_config = LanguageModelConfig(
        vocab_size=8,
        context_length=12,
        n_layers=2,
        dynamics=dynamics_cfg,
    )
    model = PHASELanguageModel(lm_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-2)

    # Repeating deterministic sequence pattern [0, 1, 2, 3, 4, 5, 6, 7, 0, ...]
    pattern = torch.arange(13, dtype=torch.long) % lm_config.vocab_size
    tokens = pattern[:-1].unsqueeze(0).repeat(4, 1)
    targets = pattern[1:].unsqueeze(0).repeat(4, 1)

    model.train()
    initial_loss = None
    final_loss = None
    for _ in range(40):
        _, task_loss, diagnostics = model(tokens, targets=targets)
        assert task_loss is not None
        balance = phase_balance_loss(diagnostics["phase_weights"])
        total_loss = task_loss + 0.01 * balance
        if initial_loss is None:
            initial_loss = task_loss.item()
        final_loss = task_loss.item()
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    assert initial_loss is not None and final_loss is not None
    assert final_loss < 0.25 * initial_loss

    checkpoint_path = tmp_path / "phase_checkpoint.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": asdict(lm_config),
        },
        checkpoint_path,
    )

    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    rebuilt_dyn = MatterStateConfig(**loaded["config"]["dynamics"])
    rebuilt_cfg = LanguageModelConfig(
        vocab_size=loaded["config"]["vocab_size"],
        context_length=loaded["config"]["context_length"],
        n_layers=loaded["config"]["n_layers"],
        dynamics=rebuilt_dyn,
    )
    restored = PHASELanguageModel(rebuilt_cfg)
    restored.load_state_dict(loaded["model_state"])

    model.eval()
    restored.eval()
    with torch.no_grad():
        logits_a, _, diag_a = model(tokens)
        logits_b, _, diag_b = restored(tokens)

    assert torch.allclose(logits_a, logits_b, atol=1e-6)
    assert torch.allclose(diag_a["phase_weights"], diag_b["phase_weights"], atol=1e-6)
