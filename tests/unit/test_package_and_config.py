import pytest

import phase_nn
from phase_nn import LanguageModelConfig, MatterStateConfig

pytestmark = pytest.mark.unit


def test_package_exports_and_version() -> None:
    assert phase_nn.__version__ == "0.1.0"
    expected_exports = {
        "PHASE_NAMES",
        "GasOperator",
        "LanguageModelConfig",
        "LiquidOperator",
        "MatterStateBlock",
        "MatterStateConfig",
        "PHASELanguageModel",
        "PhaseController",
        "PlasmaOperator",
        "SolidOperator",
        "phase_balance_loss",
        "phase_entropy",
    }
    assert set(phase_nn.__all__) == expected_exports
    for name in phase_nn.__all__:
        assert hasattr(phase_nn, name)


def test_matter_state_config_defaults_and_boundaries() -> None:
    default_cfg = MatterStateConfig()
    assert default_cfg.d_model == 64
    assert default_cfg.n_heads == 4
    assert default_cfg.d_ff == 128
    assert default_cfg.dynamics_steps == 1
    assert default_cfg.plasma_top_k == 8
    assert default_cfg.dropout == 0.0
    assert default_cfg.gas_temperature == 0.0
    assert default_cfg.causal_attention is True

    boundary_cfg = MatterStateConfig(
        d_model=1,
        n_heads=1,
        d_ff=1,
        dynamics_steps=1,
        plasma_top_k=1,
        dropout=0.0,
        gas_temperature=0.0,
        causal_attention=False,
    )
    assert boundary_cfg.d_model == 1
    assert boundary_cfg.causal_attention is False


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"d_model": 0, "n_heads": 1}, "d_model and d_ff must be positive"),
        ({"d_model": -4, "n_heads": 1}, "d_model and d_ff must be positive"),
        ({"d_ff": 0}, "d_model and d_ff must be positive"),
        ({"n_heads": 0}, "n_heads must be positive and divide d_model"),
        ({"d_model": 10, "n_heads": 3}, "n_heads must be positive and divide d_model"),
        ({"dynamics_steps": 0}, "dynamics_steps and plasma_top_k must be positive"),
        ({"plasma_top_k": 0}, "dynamics_steps and plasma_top_k must be positive"),
        ({"dropout": -0.01}, "dropout must be in"),
        ({"dropout": 1.0}, "dropout must be in"),
        ({"dropout": float("nan")}, "dropout must be in"),
        ({"dropout": float("inf")}, "dropout must be in"),
        ({"gas_temperature": -0.1}, "gas_temperature must be non-negative"),
        ({"gas_temperature": float("nan")}, "gas_temperature must be non-negative"),
        ({"gas_temperature": float("inf")}, "gas_temperature must be non-negative"),
    ],
)
def test_matter_state_config_validation_errors(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MatterStateConfig(**kwargs)


def test_language_model_config_defaults_and_validation() -> None:
    cfg = LanguageModelConfig(vocab_size=16)
    assert cfg.vocab_size == 16
    assert cfg.context_length == 64
    assert cfg.n_layers == 2
    assert isinstance(cfg.dynamics, MatterStateConfig)

    custom_dynamics = MatterStateConfig(d_model=16, n_heads=2, d_ff=32)
    custom_cfg = LanguageModelConfig(
        vocab_size=2,
        context_length=1,
        n_layers=1,
        dynamics=custom_dynamics,
    )
    assert custom_cfg.dynamics is custom_dynamics


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 1},
        {"vocab_size": 0},
        {"vocab_size": 8, "context_length": 0},
        {"vocab_size": 8, "n_layers": 0},
    ],
)
def test_language_model_config_validation_errors(kwargs: dict[str, int]) -> None:
    msg = "vocab_size, context_length, and n_layers must be positive"
    with pytest.raises(ValueError, match=msg):
        LanguageModelConfig(**kwargs)
