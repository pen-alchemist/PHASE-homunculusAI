import math
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from .config import MatterStateConfig
from .phase import MatterStateBlock


@dataclass
class LanguageModelConfig:
    vocab_size: int
    context_length: int = 64
    n_layers: int = 2
    dynamics: MatterStateConfig = field(default_factory=MatterStateConfig)

    def __post_init__(self) -> None:
        if self.vocab_size < 2 or self.context_length < 1 or self.n_layers < 1:
            raise ValueError("vocab_size, context_length, and n_layers must be positive")


class PHASELanguageModel(nn.Module):
    def __init__(self, config: LanguageModelConfig) -> None:
        super().__init__()
        self.config = config
        d_model = config.dynamics.d_model
        self.token_embedding = nn.Embedding(config.vocab_size, d_model)
        self.position_embedding = nn.Embedding(config.context_length, d_model)
        self.blocks = nn.ModuleList(
            MatterStateBlock(config.dynamics) for _ in range(config.n_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("tokens must be an integer tensor with shape [batch, sequence]")
        if tokens.shape[0] < 1 or tokens.shape[1] < 1:
            raise ValueError("tokens must be non-empty")
        if tokens.shape[1] > self.config.context_length:
            raise ValueError("Input sequence exceeds context_length")
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        block_weights = []
        for block in self.blocks:
            x, diagnostics = block(x)
            block_weights.append(diagnostics["phase_weights"])
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            if targets.shape != tokens.shape or targets.dtype != torch.long:
                raise ValueError("targets must be an integer tensor with the same shape as tokens")
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        diagnostics = {"phase_weights": torch.stack(block_weights, dim=0)}
        return logits, loss, diagnostics

    @torch.no_grad()
    def generate(
        self,
        tokens: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive")
        if (
            tokens.ndim != 2
            or tokens.dtype != torch.long
            or tokens.shape[0] < 1
            or tokens.shape[1] < 1
        ):
            raise ValueError(
                "tokens must be a non-empty integer tensor with shape [batch, sequence]"
            )
        self.eval()
        for _ in range(max_new_tokens):
            context = tokens[:, -self.config.context_length :]
            logits, _, _ = self(context)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                logits = logits.masked_fill(logits < values[:, [-1]], -torch.inf)
            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            tokens = torch.cat((tokens, next_token), dim=1)
        return tokens
