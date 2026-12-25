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
    backend: str = "hybrid"
    memory_slots: int = 32
    memory_reads: int = 2
    adaptive_reads: bool = False
    gated_transport: bool = False
    suppress_repeats: bool = False
    address_scale: float = 4.0
    routing: str = "learned"
    disabled_phase: str | None = None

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
        if self.backend not in ("hybrid", "stream"):
            raise ValueError("backend must be hybrid or stream")
        if self.memory_slots < 1:
            raise ValueError("memory_slots must be positive")
        if not math.isfinite(self.address_scale) or self.address_scale <= 0:
            raise ValueError("address_scale must be finite and positive")
        if self.memory_reads not in (1, 2):
            raise ValueError("memory_reads must be 1 or 2")
        if self.adaptive_reads and self.memory_reads != 2:
            raise ValueError("adaptive_reads requires memory_reads=2")
        if self.routing not in ("learned", "uniform", "hard"):
            raise ValueError("routing must be learned, uniform or hard")
        if self.disabled_phase not in (None, "solid", "liquid", "gas", "plasma"):
            raise ValueError("unknown disabled_phase")
        if self.backend == "stream" and not self.causal_attention:
            raise ValueError("stream requires causal dynamics")
        if self.backend == "hybrid" and (self.routing != "learned" or self.disabled_phase):
            raise ValueError("routing ablations require the stream backend")
