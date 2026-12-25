from dataclasses import asdict

import pytest
import torch

from phase_nn import LanguageModelConfig, MatterStateBlock, MatterStateConfig, PHASELanguageModel

pytestmark = pytest.mark.integration


def model(**kwargs):
    config = MatterStateConfig(d_model=16, d_ff=32, backend="stream", memory_slots=8, **kwargs)
    return PHASELanguageModel(LanguageModelConfig(24, 64, 2, config))


@pytest.mark.parametrize(
    "opts",
    [
        {"dynamics_steps": 2},
        {"memory_reads": 1},
        {"adaptive_reads": True},
        {"gated_transport": True},
    ],
)
def test_arbitrary_partitions_do_not_change_logits_or_cache_size(opts):
    net = model(**opts).double().eval()
    x = torch.randint(0, 24, (2, 61))
    with torch.inference_mode():
        expected = net(x)[0]
        state, outputs = None, []
        sizes = []
        for chunk in x.split([1, 16, 5, 21, 1, 17], dim=1):
            logits, state = net.forward_chunk(chunk, state)
            outputs.append(logits)
            sizes.append(
                sum(t.untyped_storage().nbytes() for block in state for step in block for t in step)
            )
        assert len(set(sizes)) == 1
        torch.testing.assert_close(torch.cat(outputs, dim=1), expected, rtol=1e-10, atol=1e-10)
        before = [t.clone() for block in state for step in block for t in step]
        net.forward_chunk(x[:, :1], state)
        torch.testing.assert_close(before, [t for block in state for step in block for t in step])
        torch.testing.assert_close(net.forward_chunk(x)[0], expected)


@pytest.mark.security
@pytest.mark.security_dynamic
def test_prefix_gradient_isolation_across_tiles_batch_and_padding():
    block = model(dynamics_steps=2).blocks[0].double().eval()
    x = torch.randn(3, 47, 16, dtype=torch.double, requires_grad=True)
    mask = torch.rand(3, 47) > 0.2
    mask[0, 18] = True
    mask[2] = False
    y, info = block(x, mask)
    changed = x.detach().clone()
    changed[:, 19:] *= 10000
    changed[1:] = 1234.0
    changed[~mask] = 10000.0
    alt, routes = block(changed, mask)
    assert not y[~mask].any()
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y[0, :19], alt[0, :19])
    torch.testing.assert_close(
        info["phase_weights"][:, 0, :19][..., mask[0, :19], :],
        routes["phase_weights"][:, 0, :19][..., mask[0, :19], :],
    )
    y[0, 18].square().sum().backward()
    assert not x.grad[0, 19:].any()
    assert not x.grad[1:].any()
    assert not x.grad[~mask].any()
    assert x.grad[0, :10].abs().sum() > 0
    assert all(p.grad is not None and p.grad.isfinite().all() for p in block.parameters())
    a, _, state = block.forward_chunk(x[:, :23], mask=mask[:, :23])
    b, _, _ = block.forward_chunk(x[:, 23:], state, mask[:, 23:])
    torch.testing.assert_close(torch.cat([a, b], dim=1), y)


def test_checkpoint_and_cached_generation_past_context(tmp_path):
    net = model().eval()
    path = tmp_path / "model.pt"
    torch.save({"config": asdict(net.config), "state": net.state_dict()}, path)
    checkpoint = torch.load(path, weights_only=True)
    cfg = checkpoint["config"]
    cfg["dynamics"] = MatterStateConfig(**cfg["dynamics"])
    restored = PHASELanguageModel(LanguageModelConfig(**cfg))
    restored.load_state_dict(checkpoint["state"])
    prompt = torch.randint(0, 24, (2, 79))
    output = restored.generate(prompt, 4, top_k=1)
    net.config.context_length = 100
    with torch.no_grad():
        expected = prompt
        for _ in range(4):
            pred = net(expected)[0][:, -1].argmax(-1, keepdim=True)
            expected = torch.cat((expected, pred), dim=1)
    assert torch.equal(output, expected)


def test_autocast_long_sequence_and_gradients():
    net = model()
    x = torch.randint(0, 24, (2, 64))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, state = net.forward_chunk(x)
        assert state[0][0].memory.dtype == torch.float32
        assert state[0][0].field.dtype == torch.float32
        next_logits, _ = net.forward_chunk(x[:, :1], state)
        loss = logits.float().square().mean() + next_logits.float().square().mean()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_stream_api_rejects_bad_state_and_hybrid():
    with pytest.raises(ValueError, match="causal dynamics"):
        LanguageModelConfig(10, dynamics=MatterStateConfig(causal_attention=False))
    net = model()
    x = torch.ones(1, 3, dtype=torch.long)
    with pytest.raises(ValueError, match="per layer"):
        net.forward_chunk(x, ())
    with pytest.raises(ValueError, match="per dynamics step"):
        net.forward_chunk(x, ((), ()))
    hybrid = PHASELanguageModel(LanguageModelConfig(12))
    with pytest.raises(ValueError, match="stream"):
        hybrid.forward_chunk(x)
    with pytest.raises(ValueError, match="stream"):
        hybrid.blocks[0].forward_chunk(torch.randn(1, 3, 64))


@torch.inference_mode()
def test_original_backend_handles_fully_masked_attention_rows():
    block = MatterStateBlock(MatterStateConfig(d_model=8)).eval()
    mask = torch.tensor([[False, False, False], [False, True, True]])
    out, _ = block(torch.randn(2, 3, 8), mask)
    assert torch.isfinite(out).all()
    assert not out[~mask].any()
