import math
from dataclasses import dataclass


@dataclass
class MatterStateConfig:
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    dynamics_steps: int = 1
    plasma_top_k: int = 8
    dropout: float = 0.0
    gas_temperature: float = 0.0
    causal_attention: bool = True

    def __post_init__(self) -> None:
        if self.d_model < 1 or self.d_ff < 1:
            raise ValueError("d_model and d_ff must be positive")
        if self.n_heads < 1 or self.d_model % self.n_heads:
            raise ValueError("n_heads must be positive and divide d_model")
        if self.dynamics_steps < 1 or self.plasma_top_k < 1:
            raise ValueError("dynamics_steps and plasma_top_k must be positive")
        if not math.isfinite(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not math.isfinite(self.gas_temperature) or self.gas_temperature < 0.0:
            raise ValueError("gas_temperature must be non-negative")
