"""Print per-seed aggregates from the benchmark JSONL files, without PyTorch."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        if "checkpoint" in row:
            key = row["task"], row["length"]
        elif "loss" in row:
            key = row["task"], row["model"]
        else:
            raise ValueError("use a training or retention file")
        groups[key].append(row)
    for (task, variant), runs in sorted(groups.items()):
        if len({r["seed"] for r in runs}) != len(runs):
            raise ValueError(f"duplicate seeds for {task} {variant}, use separate output files")
        acc = [100 * r["acc"] for r in runs]
        result = dict(
            task=task,
            variant=variant,
            runs=len(runs),
            accuracy_pct=mean(acc),
            sd_pct=stdev(acc) if len(acc) > 1 else None,
        )
        if "loss" in runs[0]:
            result.update(
                nll=mean(r["loss"] for r in runs),
                median_tokens_s=median(r["tokens_s"] for r in runs),
            )
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    for path in parser.parse_args().paths:
        with path.open(encoding="utf-8") as file:
            for row in summary(map(json.loads, file)):
                print(json.dumps({"source": path.name, **row}))


if __name__ == "__main__":
    main()
