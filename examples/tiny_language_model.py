import argparse
import random
from dataclasses import asdict
from pathlib import Path

import torch

from phase_nn import (
    PHASE_NAMES,
    LanguageModelConfig,
    MatterStateConfig,
    PHASELanguageModel,
    phase_balance_loss,
)

DEFAULT_CORPUS = """Solid preserves structure and liquid carries context.
Gas explores possibilities and plasma coordinates distant signals.
A phase is a soft distribution over learned information dynamics.
The model can preserve a fact, explore alternatives, and commit to an answer.
Local interactions mix nearby tokens while sparse fields connect distant tokens.
This small corpus demonstrates training mechanics rather than language competence.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny PHASE character language model")
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--prompt", default="Solid ")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--backend", choices=("stream", "hybrid"), default="stream")
    parser.add_argument("--memory-slots", type=int, default=32)
    parser.add_argument("--memory-reads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--gated-transport", action="store_true")
    parser.add_argument("--new-tokens", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--balance-weight", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.new_tokens < 0:
        raise ValueError("steps and batch-size must be positive; new-tokens cannot be negative")
    if not args.prompt:
        raise ValueError("prompt cannot be empty")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    corpus = args.text_file.read_text(encoding="utf-8") if args.text_file else DEFAULT_CORPUS
    if len(corpus) <= args.context_length + 1:
        raise ValueError("The corpus must be longer than context-length + 1")
    vocabulary = sorted(set(corpus) | set(args.prompt))
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    id_to_token = dict(enumerate(vocabulary))
    data = torch.tensor([token_to_id[token] for token in corpus], dtype=torch.long)

    config = LanguageModelConfig(
        vocab_size=len(vocabulary),
        context_length=args.context_length,
        dynamics=MatterStateConfig(
            d_model=args.d_model,
            n_heads=4,
            d_ff=4 * args.d_model,
            backend=args.backend,
            memory_slots=args.memory_slots,
            memory_reads=args.memory_reads,
            gated_transport=args.gated_transport,
        ),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PHASELanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    print(
        f"device={device} characters={len(corpus)} vocabulary={len(vocabulary)} "
        f"parameters={sum(p.numel() for p in model.parameters()):,}"
    )

    model.train()
    windows = data.unfold(0, args.context_length + 1, 1)
    initial_loss = None
    final_loss = None
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(data) - args.context_length - 1, (args.batch_size,))
        batch = windows[starts].to(device)
        tokens, targets = batch[:, :-1], batch[:, 1:]
        _, task_loss, diagnostics = model(tokens, targets)
        balance_loss = phase_balance_loss(diagnostics["phase_weights"])
        loss = task_loss + args.balance_weight * balance_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        initial_loss = task_loss.item() if initial_loss is None else initial_loss
        final_loss = task_loss.item()
        if step == 1 or step == args.steps or step % 25 == 0:
            print(
                f"step={step:4d} task_loss={task_loss.item():.4f} "
                f"balance_loss={balance_loss.item():.4f}"
            )

    prompt_ids = [token_to_id[token] for token in args.prompt]
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(prompt, max_new_tokens=args.new_tokens, temperature=0.8, top_k=8)
    text = "".join(id_to_token[token] for token in generated[0].tolist())
    usage = diagnostics["phase_weights"].mean(dim=(0, 1, 2, 3)).cpu()
    summary = ", ".join(
        f"{name}:{value:.3f}" for name, value in zip(PHASE_NAMES, usage, strict=True)
    )
    print("phase_usage=" + summary)
    print("--- generated text ---")
    print(text)
    print(f"loss_change={initial_loss - final_loss:+.4f}")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state": model.state_dict(), "config": asdict(config), "vocabulary": vocabulary},
            args.save,
        )
        print(f"saved={args.save}")


if __name__ == "__main__":
    main()
