"""Run from the repository root with python -m benchmarks.train."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import DEFAULT_TEXT, Batches
from .models import VARIANTS, build_model, parameter_count


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=VARIANTS, default=["stream", "transformer"])
    p.add_argument(
        "--task", choices=["recall", "chain", "text", "lag", "majority"], default="recall"
    )
    p.add_argument("--text", type=Path, default=DEFAULT_TEXT)
    p.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--slots", type=int, default=32)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--length", type=int, default=24)
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--steps", type=int, default=300)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--seconds", type=float, help="optional wall time cap on training")
    budget.add_argument(
        "--match-time",
        action="store_true",
        help="train the first model for --steps and match its time per seed",
    )
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", type=Path)
    p.add_argument("--save", type=Path, help="directory for trained PHASE checkpoints")
    args = p.parse_args(argv)
    if min(args.width, args.layers, args.batch, args.steps, args.eval_batches, args.length) < 1:
        p.error("sizes and step counts must be positive")
    return args


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def predict(model, data, split, length, generator, device):
    x, y = data.sample(split, length, generator)
    logits, _, info = model(x.to(device))
    return logits[:, -y.size(1) :].flatten(0, 1), y.to(device).flatten(), info


@torch.inference_mode()
def evaluate(model, data, args, device):
    model.eval()
    generator = torch.Generator().manual_seed(41001 if args.split == "dev" else 51001)
    total = correct = nll = 0
    usage = []
    for _ in range(args.eval_batches):
        logits, targets, info = predict(model, data, args.split, args.length, generator, device)
        total += targets.numel()
        correct += (logits.argmax(-1) == targets).sum().item()
        nll += F.cross_entropy(logits, targets, reduction="sum").item()
        if info:
            usage.append(info["phase_weights"].mean(dim=(0, 1, 2, 3)))
    return {
        "loss": nll / total,
        "acc": correct / total,
        "targets": total,
        "usage": torch.stack(usage).mean(0).tolist() if usage else None,
    }


def train(args, data, name, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(1000 + seed)
    device = torch.device(args.device)
    model = build_model(name, data.vocab, args.width, args.length, args.layers, args.slots).to(
        device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    start = time.perf_counter()
    for step in range(1, args.steps + 1):  # noqa: B007 - completed step count is logged
        optimizer.zero_grad(set_to_none=True)
        logits, targets, _ = predict(model, data, "train", args.length, generator, device)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if args.seconds:
            sync(device)
            if time.perf_counter() - start >= args.seconds:
                break
    sync(device)
    elapsed = time.perf_counter() - start
    metrics = evaluate(model, data, args, device)
    if not math.isfinite(metrics["loss"]):
        raise FloatingPointError("nonfinite evaluation")
    if args.save and hasattr(model, "config"):
        args.save.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(model.config),
                "model_state": model.state_dict(),
                "task": args.task,
                "seed": seed,
                "steps": step,
            },
            args.save / f"{args.task}-{name}-{seed}.pt",
        )
    return {
        "model": name,
        "seed": seed,
        "params": parameter_count(model),
        "steps": step,
        "seconds": elapsed,
        "tokens_s": args.batch * args.length * step / elapsed,
        "cuda_peak": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        **metrics,
    }


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    data = Batches(args)
    config = {
        k: v
        for k, v in vars(args).items()
        if k not in ("models", "seeds", "output", "save", "text", "steps", "seconds", "match_time")
    }
    config["seconds_limit"] = args.seconds
    if args.task == "text":
        config["text_sha256"] = hashlib.sha256(args.text.read_bytes()).hexdigest()
    for seed in args.seeds:
        reference_time = None
        for name in args.models:
            run = argparse.Namespace(**vars(args))
            if reference_time is not None:
                run.steps = args.steps * 10
                run.seconds = reference_time
                config["seconds_limit"] = reference_time
            else:
                config["seconds_limit"] = args.seconds
            result = train(run, data, name, seed)
            if args.match_time and reference_time is None:
                reference_time = result["seconds"]
            line = json.dumps(
                {"torch": str(torch.__version__), **config, **result}, allow_nan=False
            )
            print(line, flush=True)
            if args.output:
                args.output.parent.mkdir(exist_ok=True, parents=True)
                with args.output.open("a", encoding="utf-8") as file:
                    print(line, file=file)


if __name__ == "__main__":
    main()
