"""Evaluate the same synthetic associations with longer delays and distractors."""

import argparse
import json
from pathlib import Path

import torch

from phase_nn import LanguageModelConfig, MatterStateConfig, PHASELanguageModel

from .data import lookup


@torch.inference_mode()
def evaluate(
    path,
    lengths,
    batches,
    batch,
    pairs,
    device,
    distractors=False,
    suppress_repeats=False,
    seed=61001,
    address_scale=None,
):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    cfg = checkpoint["config"]
    if address_scale is not None:
        cfg["dynamics"]["address_scale"] = address_scale
    cfg["dynamics"] = MatterStateConfig(**cfg["dynamics"])
    if suppress_repeats:
        cfg["dynamics"].suppress_repeats = True
    net = PHASELanguageModel(LanguageModelConfig(**cfg))
    net.load_state_dict(checkpoint["model_state"])
    net.to(device).eval()
    task = checkpoint["task"]
    if task not in ("recall", "chain"):
        raise ValueError("use a synthetic lookup checkpoint")
    for length in lengths:
        generator = torch.Generator().manual_seed(seed)
        filler = torch.Generator().manual_seed(seed + 10000)
        correct = 0
        for _ in range(batches):
            hops = 1 if task == "recall" else 2
            x, y = lookup(generator, batch, length, pairs, hops)
            if distractors:
                # Value symbols only, so no additional input or intermediate keys.
                x[:, 2 * hops * pairs : -pairs].random_(16, 24, generator=filler)
            state = None
            # Keep the query intact even when the last prompt chunk is short.
            for chunk in x[:, :-pairs].to(device).split(net.config.context_length, dim=1):
                _, state = net.forward_chunk(chunk, state)
            logits, _ = net.forward_chunk(x[:, -pairs:].to(device), state)
            correct += (logits.argmax(-1).cpu() == y).sum().item()
        yield {
            "task": task,
            "seed": checkpoint["seed"],
            "length": length,
            "targets": batches * batch * pairs,
            "acc": correct / (batches * batch * pairs),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--lengths", nargs="+", type=int, default=[24, 128, 512, 2048])
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--distractors", action="store_true")
    parser.add_argument("--suppress-repeats", action="store_true")
    parser.add_argument("--seed", type=int, default=61001)
    parser.add_argument("--address-scale", type=float)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for path in args.paths:
        for row in evaluate(
            path,
            args.lengths,
            args.batches,
            args.batch,
            args.pairs,
            args.device,
            args.distractors,
            args.suppress_repeats,
            args.seed,
            args.address_scale,
        ):
            if args.address_scale is not None:
                row["address_scale"] = args.address_scale
            if args.suppress_repeats:
                row["suppress_repeats"] = True
            if args.seed != 61001:
                row["data_seed"] = args.seed
            if args.distractors:
                row["distractors"] = True
            print(json.dumps({"checkpoint": path.name, **row}), flush=True)


if __name__ == "__main__":
    main()
