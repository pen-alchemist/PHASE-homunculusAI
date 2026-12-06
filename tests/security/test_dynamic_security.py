import pickle
import random
from pathlib import Path

import pytest
import torch

from phase_nn import (
    GasOperator,
    LanguageModelConfig,
    LiquidOperator,
    MatterStateBlock,
    MatterStateConfig,
    PHASELanguageModel,
    PlasmaOperator,
    SolidOperator,
    phase_balance_loss,
    phase_entropy,
)

pytestmark = [pytest.mark.security, pytest.mark.security_dynamic]


def _exploit_callback(marker_path: str) -> str:
    Path(marker_path).write_text("EXECUTED", encoding="utf-8")
    return "pwned"


class _MaliciousPicklePayload:
    def __init__(self, marker_path: Path) -> None:
        self.marker_path = marker_path

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (_exploit_callback, (str(self.marker_path),))


def test_weights_only_blocks_malicious_checkpoint_deserialization(tmp_path: Path) -> None:
    marker = tmp_path / "exploit_marker.txt"
    malicious_ckpt = tmp_path / "malicious.pt"
    torch.save(_MaliciousPicklePayload(marker), malicious_ckpt)

    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        torch.load(malicious_ckpt, map_location="cpu", weights_only=True)

    assert not marker.exists()


def test_causal_information_isolation_across_operators_block_and_lm() -> None:
    batch, nodes, d_model = 2, 7, 8
    prefix_end = 3

    operators = [
        SolidOperator(d_model),
        LiquidOperator(d_model),
        GasOperator(d_model, temperature=0.0),
        PlasmaOperator(d_model, top_k=3),
    ]
    x = torch.randn(batch, nodes, d_model, requires_grad=True)
    x_perturbed = x.detach().clone()
    x_perturbed[:, prefix_end + 1 :] = 1e4

    for op in operators:
        op.eval()
        out_base = op(x, causal=True)
        out_pert = op(x_perturbed, causal=True)
        assert torch.allclose(
            out_base[:, : prefix_end + 1], out_pert[:, : prefix_end + 1], atol=1e-5
        )

        if x.grad is not None:
            x.grad.zero_()
        out_base[:, : prefix_end + 1].sum().backward()
        assert x.grad is not None
        assert torch.all(x.grad[:, prefix_end + 1 :] == 0.0)

    cfg = MatterStateConfig(
        d_model=d_model,
        n_heads=2,
        d_ff=16,
        dynamics_steps=2,
        plasma_top_k=3,
        dropout=0.0,
        gas_temperature=0.0,
        causal_attention=True,
    )
    block = MatterStateBlock(cfg)
    block.eval()
    if x.grad is not None:
        x.grad.zero_()
    block_out_base, _ = block(x)
    block_out_pert, _ = block(x_perturbed)
    assert torch.allclose(
        block_out_base[:, : prefix_end + 1],
        block_out_pert[:, : prefix_end + 1],
        atol=1e-5,
    )
    block_out_base[:, : prefix_end + 1].sum().backward()
    assert x.grad is not None
    assert torch.all(x.grad[:, prefix_end + 1 :] == 0.0)

    lm = PHASELanguageModel(
        LanguageModelConfig(vocab_size=12, context_length=nodes, n_layers=2, dynamics=cfg)
    )
    lm.eval()
    tokens_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    tokens_b = torch.tensor([[1, 2, 3, 4, 11, 10, 9]])
    logits_a, _, _ = lm(tokens_a)
    logits_b, _, _ = lm(tokens_b)
    assert torch.allclose(logits_a[:, : prefix_end + 1], logits_b[:, : prefix_end + 1], atol=1e-5)


def test_cross_batch_and_masked_padding_isolation() -> None:
    d_model = 8
    x = torch.randn(2, 6, d_model)
    x_batch_perturbed = x.clone()
    x_batch_perturbed[1] = 1e4

    mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, True, False, False, False],
        ]
    )
    x_mask_perturbed = x.clone()
    x_mask_perturbed[~mask] = 1e4

    cfg = MatterStateConfig(
        d_model=d_model,
        n_heads=2,
        d_ff=16,
        dynamics_steps=2,
        plasma_top_k=3,
        dropout=0.0,
        gas_temperature=0.0,
        causal_attention=False,
    )
    modules = [
        SolidOperator(d_model),
        LiquidOperator(d_model),
        GasOperator(d_model, temperature=0.0),
        PlasmaOperator(d_model, top_k=3),
    ]
    for mod in modules:
        mod.eval()
        base = mod(x, mask=mask, causal=False)
        batch_p = mod(x_batch_perturbed, mask=mask, causal=False)
        mask_p = mod(x_mask_perturbed, mask=mask, causal=False)
        assert torch.allclose(base[0], batch_p[0], atol=1e-5)
        assert torch.allclose(base[mask], mask_p[mask], atol=1e-5)

    block = MatterStateBlock(cfg)
    block.eval()
    b_base, _ = block(x, mask=mask)
    b_batch_p, _ = block(x_batch_perturbed, mask=mask)
    b_mask_p, _ = block(x_mask_perturbed, mask=mask)
    assert torch.allclose(b_base[0], b_batch_p[0], atol=1e-5)
    assert torch.allclose(b_base[mask], b_mask_p[mask], atol=1e-5)


def test_adversarial_fuzzing_and_finite_stability() -> None:
    rng = random.Random(12345)  # noqa: S311
    cfg = MatterStateConfig(
        d_model=8,
        n_heads=2,
        d_ff=16,
        dynamics_steps=2,
        plasma_top_k=4,
        dropout=0.0,
        gas_temperature=0.0,
        causal_attention=True,
    )
    block = MatterStateBlock(cfg)
    lm = PHASELanguageModel(
        LanguageModelConfig(vocab_size=10, context_length=8, n_layers=1, dynamics=cfg)
    )

    for _ in range(15):
        batch = rng.randint(1, 3)
        nodes = rng.randint(1, 8)
        scale = rng.choice([1e-5, 1.0, 1e3])
        x = torch.randn(batch, nodes, cfg.d_model) * scale
        mask = torch.tensor(
            [[rng.choice([True, False]) for _ in range(nodes)] for _ in range(batch)],
            dtype=torch.bool,
        )
        out, diag = block(x, mask=mask)
        assert torch.isfinite(out).all()
        assert torch.isfinite(diag["phase_weights"]).all()
        active_mask = mask if mask.any() else None
        assert torch.isfinite(phase_entropy(diag["phase_weights"], mask=active_mask))
        assert torch.isfinite(phase_balance_loss(diag["phase_weights"], mask=active_mask))

        tokens = torch.randint(0, 10, (batch, nodes), dtype=torch.long)
        logits, loss, _ = lm(tokens, targets=tokens)
        assert torch.isfinite(logits).all()
        assert loss is not None and torch.isfinite(loss)


def test_resource_exhaustion_and_dos_boundaries() -> None:
    # Oversized plasma_top_k is bounded cleanly to actual node count
    op = PlasmaOperator(d_model=8, top_k=100_000)
    x = torch.randn(2, 4, 8)
    out = op(x, causal=True)
    assert out.shape == (2, 4, 8)
    assert torch.isfinite(out).all()

    # Sequence exceeding context_length is rejected immediately before block execution
    cfg = MatterStateConfig(d_model=8, n_heads=2, d_ff=16)
    lm = PHASELanguageModel(
        LanguageModelConfig(vocab_size=8, context_length=4, n_layers=1, dynamics=cfg)
    )
    oversized_tokens = torch.zeros((1, 5), dtype=torch.long)
    with pytest.raises(ValueError, match="exceeds context_length"):
        lm(oversized_tokens)
