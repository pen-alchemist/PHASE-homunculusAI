<div align="center">

# PHASE

### Physics-Inspired Adaptive State Engine

**Neural networks that learn when to preserve, flow, explore, and coordinate.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Version](https://img.shields.io/badge/version-0.1.0-6C5CE7?style=flat-square)](pyproject.toml)
[![Status](https://img.shields.io/badge/status-research%20prototype-F0A202?style=flat-square)](DEVELOPMENT_PLAN.md)

</div>

---

PHASE is a physics-inspired neural network architecture whose latent representations can behave like **solid, liquid, gas, or plasma**. A learned controller assigns soft phase weights to every node, allowing different parts of a sequence to use different information dynamics at the same time.

The goal is not to simulate matter literally. Instead, ideas from continuum mechanics and thermodynamics become trainable inductive biases for storing, mixing, exploring, and coordinating information.

> **Research preview.** The new causal `stream` backend uses all four phases without standard self-attention. In three small CPU runs it learned two-hop associative lookup. A GRU still led the byte prediction experiment. See the [experiment report](research/REPORT.md) for controlled comparisons, limitations and reproduction commands.

## The four states

| Phase | Physical inspiration | Computational role | Streaming operator |
| --- | --- | --- | --- |
| **Solid** | Persistent structure | Recall a continuation or follow a chain | Gated writes to addressed slots, up to two reads |
| **Liquid** | Flow | Transport recent context | Per-channel interpolation or gated advection |
| **Gas** | Dispersion | Spread information across time scales | Channel groups delayed by 2, 4 and 8 positions, optional noise |
| **Plasma** | Fields | Coordinate distant tokens | Charge-weighted causal field |

The default controller predicts a soft distribution per token. Each node can combine all four operators.

$$
\alpha_i = \operatorname{softmax}(z_i), \qquad
h_{t+1} = h_t + \frac{1}{T}\sum_{k \in \{S,L,G,P\}} \alpha_{t,k}\,\mathcal{D}_k(h_t)
$$

Here, $\alpha_{t,k}$ contains per-node phase probabilities, $\mathcal{D}_k$ is a phase-specific update, and $T$ is the configured number of dynamics steps.

## How a block works

```mermaid
flowchart LR
    A[Latent nodes] --> B[Layer normalization]
    B --> C[Phase controller]
    B --> D[Solid]
    B --> E[Liquid]
    B --> F[Gas]
    B --> G[Plasma]
    C --> H[Weighted residual update]
    D --> H
    E --> H
    F --> H
    G --> H
    H --> J[Feed-forward network]
    J --> K[Updated latents + phase diagnostics]
```

The diagram shows `stream`. The library keeps `backend="hybrid"` as the default for older configs and checkpoints. Hybrid language models retain the original local operators, dense top-k score construction, positional embeddings and residual attention. The training example defaults to `stream`. Choose `--backend hybrid` for the original example. Both language model backends now require causal dynamics. Standalone hybrid blocks can still run bidirectionally.

## Quick start

### Requirements

- Python 3.10 or newer
- PyTorch 2.6 or newer

### Install

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/pen-alchemist/PHASE-homunculusAI
cd PHASE-homunculusAI
python -m pip install -e .
```

### Train and generate

Run the self-contained example on its built-in corpus:

```bash
python examples/tiny_language_model.py --steps 100 --new-tokens 120
```

The example automatically uses CUDA when available, otherwise CPU. It reports training loss, mean phase usage, generated text, and the change in task loss.

Use your own UTF-8 text and save a checkpoint:

```bash
python examples/tiny_language_model.py \
  --text-file corpus.txt \
  --prompt "Solid " \
  --steps 500 \
  --save artifacts/tiny_phase.pt
```

The corpus must be longer than `context-length + 1`; the default context length is 64 characters.

<details>
<summary>Useful example options</summary>

| Option | Default | Description |
| --- | ---: | --- |
| `--text-file` | built-in corpus | Path to a UTF-8 training corpus |
| `--prompt` | `Solid ` | Prompt used for generation |
| `--steps` | `100` | Number of optimization steps |
| `--batch-size` | `8` | Training batch size |
| `--context-length` | `64` | Maximum sequence length |
| `--d-model` | `64` | Latent feature width |
| `--backend` | `stream` | Streaming or original hybrid blocks |
| `--memory-slots` | `32` | SOLID address dimension |
| `--memory-reads` | `2` | Set to 1 for cheaper one-hop recall |
| `--gated-transport` | off | Use gated previous-token LIQUID transport |
| `--new-tokens` | `120` | Number of characters to sample |
| `--learning-rate` | `3e-3` | AdamW learning rate |
| `--balance-weight` | `0.01` | Weight of the phase-balancing loss |
| `--seed` | `7` | Random seed |
| `--save` | none | Checkpoint output path |

</details>

## Use the dynamics in your own model

`MatterStateBlock` operates on tensors shaped `[batch, nodes, features]` and returns both updated representations and phase diagnostics.

```python
import torch

from phase_nn import MatterStateBlock, MatterStateConfig, PHASE_NAMES

config = MatterStateConfig(
    backend="stream",
    d_model=64,
    n_heads=4,
    d_ff=256,
    dynamics_steps=2,
    plasma_top_k=8,
    gas_temperature=0.0,
    causal_attention=True,
)

block = MatterStateBlock(config)
x = torch.randn(2, 16, 64)
mask = torch.ones(2, 16, dtype=torch.bool)

output, diagnostics = block(x, mask)

print(output.shape)                    # torch.Size([2, 16, 64])
print(diagnostics["phase_weights"].shape)  # torch.Size([2, 2, 16, 4])
print(PHASE_NAMES)                     # ('solid', 'liquid', 'gas', 'plasma')
```

The phase-weight dimensions are `[dynamics_steps, batch, nodes, phases]`. For `PHASELanguageModel`, the dimensions are `[layers, dynamics_steps, batch, nodes, phases]`.

### Stateful language modeling

```python
import torch
from phase_nn import LanguageModelConfig, MatterStateConfig, PHASELanguageModel

cfg = LanguageModelConfig(
    vocab_size=256, context_length=64, n_layers=2,
    dynamics=MatterStateConfig(backend="stream", d_model=32, d_ff=128),
)
model = PHASELanguageModel(cfg).eval()
tokens = torch.randint(0, 256, (1, 200))
state = None
with torch.inference_mode():
    for chunk in tokens.split(cfg.context_length, dim=1):
        logits, state = model.forward_chunk(chunk, state)
```

In stream mode `context_length` limits a single call. Reuse state only for the same document, model and batch order. Start each independent sequence with `None`. Use inference mode to release old computation graphs. The state has fixed size, and retained information can fade as unrelated writes accumulate. `generate` prefills in chunks and then consumes one new token at a time.

The [mathematical specification](research/STREAM.md) describes the recurrence, tiling, optional controls and memory costs.

### Configuration

| Setting | Default | Purpose |
| --- | ---: | --- |
| `d_model` | `64` | Latent feature dimension |
| `n_heads` | `4` | Attention heads; must divide `d_model` |
| `d_ff` | `128` | Hidden width of the feed-forward network |
| `dynamics_steps` | `1` | Iterative phase updates per block |
| `backend` | `hybrid` | Select `stream` for causal stateful PHASE |
| `plasma_top_k` | `8` | Neighbors retained per hybrid plasma interaction |
| `memory_slots` | `32` | Number of stream memory slots |
| `memory_reads` | `2` | One or two reads per step |
| `routing` | `learned` | Soft learned, uniform or hard routing |
| `disabled_phase` | `None` | Remove a phase by name and renormalize |
| `dropout` | `0.0` | Dropout probability |
| `gas_temperature` | `0.0` | Training-time gas noise; zero disables it |
| `causal_attention` | `True` | Prevent access to future nodes |

## Regularize phase usage

Entropy and load-balancing helpers are included to make phase collapse visible and discourage a single operator from dominating:

```python
from phase_nn import phase_balance_loss, phase_entropy

balance = phase_balance_loss(diagnostics["phase_weights"], mask)
entropy = phase_entropy(diagnostics["phase_weights"], mask)

loss = task_loss + 0.01 * balance
```

The balance loss penalizes deviation from uniform average phase usage. It is a training aid, not evidence that equal usage is optimal for every task.

## Project layout

```text
homunculusAI/
├── examples/
│   └── tiny_language_model.py   # Training, sampling, and checkpoint example
├── benchmarks/                  # Matched models, tasks, retention and profiling
├── research/                    # Specifications, report and raw JSONL runs
├── src/phase_nn/
│   ├── config.py                # Dynamics configuration and validation
│   ├── dynamics.py              # Solid, liquid, gas, and plasma operators
│   ├── phase.py                 # Phase controller and residual dynamics block
│   ├── stream.py                # Causal recurrence and tiled prefix computation
│   ├── language.py              # Causal language model and generation
│   └── regularizers.py          # Phase entropy and load balancing
├── tests/
│   ├── unit/                    # Isolated operator, config, block, and LM unit tests
│   ├── integration/             # Block-regularizer and training-checkpoint tests
│   ├── e2e/                     # CLI training and generation workflow tests
│   └── security/                # Static (SAST/secrets) and dynamic security tests
├── DEVELOPMENT_PLAN.md          # Full research and engineering roadmap
└── pyproject.toml
```

## Research direction

The longer-term vision is a shared latent dynamics engine that can support language, images, video, memory, and agentic planning through modality-specific adapters. The immediate priority is much narrower: determine whether phase-conditioned dynamics provide measurable value under controlled comparisons.

- [x] Four differentiable dynamics operators
- [x] Soft per-node phase routing
- [x] Residual attention and feed-forward integration
- [x] Causal language model with tied embeddings and top-k sampling
- [x] Phase diagnostics and regularization helpers
- [x] Mathematical operator tests and synthetic benchmarks
- [x] Small parameter- and wall-time-matched baselines
- [x] Routing and operator ablations
- [x] Conditional memory reads and bounded streaming state
- [ ] Image, video, and agent adapters

See [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) for the mathematical motivation, training strategy, evaluation program, risks, and stop criteria.

## Current limitations

- The language example is intentionally tiny and character-based.
- Dynamics use a fixed number of integration steps.
- Hybrid plasma still materializes dense scores. Streaming SOLID uses a fixed tile size and finite slot capacity.
- The benchmarks cover small synthetic tasks and a single document. No large pretrained weights or modality adapters are included.
- Physical analogies are design inspiration; learned phases may not correspond to interpretable physical behavior.
- Claims of novelty or improvement require literature review and controlled experiments.

## Testing and security

Install optional development tools (`pytest`, `pytest-cov`, `coverage`, `ruff`) and run the test pyramid and local security checks:

```bash
python -m pip install -e ".[dev]"

# Full suite with line and branch coverage
python -m pytest --cov=src/phase_nn --cov=examples --cov-report=term-missing

# Individual test pyramid layers
python -m pytest -m unit
python -m pytest -m integration
python -m pytest -m e2e

# Security autotests (static SAST/secrets/supply-chain + dynamic isolation/fuzzing/deserialization)
python -m pytest -m security
python -m pytest -m security_static
python -m pytest -m security_dynamic

# Static lint & security rules
python -m ruff check .
python -m ruff check --select S src examples
```

The static security tests work locally both **with** installed tools (such as `ruff`, and optionally `bandit` / `pip-audit`) and **without** external security tools via built-in Python AST, regex, Trojan-Source Unicode, and metadata scanners.

## Contributing

Contributions are welcome, especially reproducible experiments, numerical tests, matched baselines, and ablations. Keep changes focused, document assumptions, and report negative results alongside positive ones. The project values evidence over the appeal of the physical metaphor.

---

<div align="center">
<strong>Preserve what matters. Let context flow. Explore widely. Coordinate globally.</strong>
</div>
