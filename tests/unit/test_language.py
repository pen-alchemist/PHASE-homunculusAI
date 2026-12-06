import pytest
import torch

from phase_nn import LanguageModelConfig, PHASELanguageModel

pytestmark = pytest.mark.unit


def test_language_model_weight_tying_and_forward(tiny_lm_config: LanguageModelConfig) -> None:
    model = PHASELanguageModel(tiny_lm_config)
    assert model.lm_head.weight is model.token_embedding.weight

    tokens = torch.randint(0, tiny_lm_config.vocab_size, (2, 6))
    logits, loss, diagnostics = model(tokens)
    assert logits.shape == (2, 6, tiny_lm_config.vocab_size)
    assert loss is None
    assert diagnostics["phase_weights"].shape == (
        tiny_lm_config.n_layers,
        tiny_lm_config.dynamics.dynamics_steps,
        2,
        6,
        4,
    )

    targets = torch.randint(0, tiny_lm_config.vocab_size, (2, 6))
    logits_with_loss, loss_val, _ = model(tokens, targets=targets)
    assert logits_with_loss.shape == logits.shape
    assert loss_val is not None
    assert loss_val.ndim == 0 and torch.isfinite(loss_val)

    loss_val.backward()
    assert model.token_embedding.weight.grad is not None


def test_language_model_forward_validation_errors(tiny_lm_config: LanguageModelConfig) -> None:
    model = PHASELanguageModel(tiny_lm_config)

    with pytest.raises(ValueError, match="integer tensor"):
        model(torch.tensor([1, 2, 3], dtype=torch.long))

    with pytest.raises(ValueError, match="integer tensor"):
        model(torch.ones((2, 4), dtype=torch.float32))

    with pytest.raises(ValueError, match="non-empty"):
        model(torch.empty((0, 4), dtype=torch.long))

    with pytest.raises(ValueError, match="non-empty"):
        model(torch.empty((2, 0), dtype=torch.long))

    with pytest.raises(ValueError, match="exceeds context_length"):
        model(torch.zeros((1, tiny_lm_config.context_length + 1), dtype=torch.long))

    valid_tokens = torch.zeros((2, 4), dtype=torch.long)
    with pytest.raises(ValueError, match="targets must be an integer tensor"):
        model(valid_tokens, targets=torch.zeros((2, 3), dtype=torch.long))

    with pytest.raises(ValueError, match="targets must be an integer tensor"):
        model(valid_tokens, targets=torch.zeros((2, 4), dtype=torch.float32))


def test_language_model_generate_branches(tiny_lm_config: LanguageModelConfig) -> None:
    model = PHASELanguageModel(tiny_lm_config)
    model.train()
    prompt = torch.randint(0, tiny_lm_config.vocab_size, (2, 4))

    # Zero new tokens returns prompt unchanged and switches model to eval mode
    out_zero = model.generate(prompt, max_new_tokens=0)
    assert not model.training
    assert torch.equal(out_zero, prompt)

    # Without top_k
    out_full = model.generate(prompt, max_new_tokens=3, temperature=0.8, top_k=None)
    assert out_full.shape == (2, 7)
    assert torch.equal(out_full[:, :4], prompt)

    # With top_k smaller than vocab_size and growing past context_length
    long_prompt = torch.randint(0, tiny_lm_config.vocab_size, (1, tiny_lm_config.context_length))
    out_cropped = model.generate(long_prompt, max_new_tokens=5, temperature=1.0, top_k=3)
    assert out_cropped.shape == (1, tiny_lm_config.context_length + 5)

    # With top_k larger than vocab_size (min(top_k, vocab_size))
    out_large_k = model.generate(prompt, max_new_tokens=2, temperature=1.0, top_k=999)
    assert out_large_k.shape == (2, 6)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"temperature": 0.0}, "temperature must be positive"),
        ({"temperature": -1.0}, "temperature must be positive"),
        ({"temperature": float("nan")}, "temperature must be positive"),
        ({"temperature": float("inf")}, "temperature must be positive"),
        ({"max_new_tokens": -1}, "max_new_tokens cannot be negative"),
        ({"top_k": 0}, "top_k must be positive"),
        ({"top_k": -3}, "top_k must be positive"),
    ],
)
def test_language_model_generate_validation_errors(
    tiny_lm_config: LanguageModelConfig, kwargs: dict[str, object], match: str
) -> None:
    model = PHASELanguageModel(tiny_lm_config)
    prompt = torch.zeros((1, 3), dtype=torch.long)
    with pytest.raises(ValueError, match=match):
        model.generate(prompt, **kwargs)


def test_language_model_generate_rejects_bad_tokens(tiny_lm_config: LanguageModelConfig) -> None:
    model = PHASELanguageModel(tiny_lm_config)
    for bad_tokens in (
        torch.tensor([1, 2], dtype=torch.long),
        torch.zeros((1, 3), dtype=torch.float32),
        torch.empty((0, 3), dtype=torch.long),
        torch.empty((1, 0), dtype=torch.long),
    ):
        with pytest.raises(ValueError, match="non-empty integer tensor"):
            model.generate(bad_tokens, max_new_tokens=1)
