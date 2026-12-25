"""On-demand data with independent train, development and test streams."""

from pathlib import Path

import torch

DEFAULT_TEXT = Path(__file__).resolve().parents[1] / "DEVELOPMENT_PLAN.md"


def lookup(generator, batch, length, pairs, hops):
    """Shuffle each relation independently. No answers in the query suffix."""
    if not 1 <= pairs <= 8 or length < (2 * hops + 1) * pairs:
        raise ValueError("use 1..8 pairs and enough room for facts and queries")

    def permutation(n):
        return torch.rand(batch, n, generator=generator).argsort(dim=1)[:, :pairs]

    keys = permutation(8)
    values = permutation(8) + 16
    if hops == 2:
        mid = permutation(8) + 8
        order = permutation(pairs)
        facts = torch.cat(
            (
                torch.stack((keys, mid), dim=-1),
                torch.stack((mid.gather(1, order), values.gather(1, order)), dim=-1),
            ),
            dim=1,
        )
    else:
        facts = torch.stack((keys, values), dim=-1)
    x = torch.full((batch, length), 24, dtype=torch.long)
    x[:, : 2 * hops * pairs] = facts.flatten(1)
    order = permutation(pairs)
    x[:, -pairs:] = keys.gather(1, order)
    return x, values.gather(1, order)


class Batches:
    def __init__(self, args):
        self.task = args.task
        self.batch = args.batch
        self.pairs = args.pairs
        self.vocab = 256 if self.task == "text" else 25
        if self.task == "text":
            raw = torch.tensor(list(args.text.read_bytes()), dtype=torch.long)
            a, b = len(raw) * 8 // 10, len(raw) * 9 // 10
            self.splits = {"train": raw[:a], "dev": raw[a:b], "test": raw[b:]}

    def sample(self, split, length, generator):
        if self.task == "lag":
            if length <= 8:
                raise ValueError("lag requires at least nine tokens")
            x = torch.randint(8, (self.batch, length), generator=generator)
            return x, x[:, :-8]
        if self.task == "majority":
            if length < 2 or length % 2:
                raise ValueError("majority requires an even length including the query")
            x = torch.randint(2, (self.batch, length), generator=generator)
            x[:, -1] = 24
            return x, (x[:, :-1].sum(1, keepdim=True) >= length // 2).long()
        if self.task != "text":
            return lookup(
                generator, self.batch, length, self.pairs, 1 if self.task == "recall" else 2
            )
        data = self.splits[split]
        if len(data) <= length:
            raise ValueError("text split must be longer than context")
        starts = torch.randint(len(data) - length, (self.batch,), generator=generator)
        windows = data.unfold(0, length + 1, 1)[starts]
        return windows[:, :-1], windows[:, 1:]
