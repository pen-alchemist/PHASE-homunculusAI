import random

import pytest
import torch

from phase_nn import LanguageModelConfig, MatterStateConfig


@pytest.fixture(autouse=True)
def _deterministic_seed() -> None:
    random.seed(42)
    torch.manual_seed(42)


@pytest.fixture
def tiny_matter_config() -> MatterStateConfig:
    return MatterStateConfig(
        d_model=8,
        n_heads=2,
        d_ff=16,
        dynamics_steps=2,
        plasma_top_k=3,
        dropout=0.0,
        gas_temperature=0.0,
        causal_attention=True,
    )


@pytest.fixture
def tiny_lm_config(tiny_matter_config: MatterStateConfig) -> LanguageModelConfig:
    return LanguageModelConfig(
        vocab_size=12,
        context_length=10,
        n_layers=2,
        dynamics=tiny_matter_config,
    )
