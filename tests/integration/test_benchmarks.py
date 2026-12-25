import json

import pytest
import torch

from benchmarks.data import Batches, lookup
from benchmarks.models import VARIANTS, build_model, parameter_count
from benchmarks.profile import measure, saved_bytes
from benchmarks.retention import evaluate
from benchmarks.train import main, parse_args

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("hops", [1, 2])
def test_shuffled_lookup_targets_can_be_reconstructed_from_prefix(hops):
    x, y = lookup(torch.Generator().manual_seed(7), 16, 24, 4, hops)
    for row, answers in zip(x.tolist(), y.tolist(), strict=True):
        mapping = dict(zip(row[: 8 * hops : 2], row[1 : 8 * hops : 2], strict=True))
        assert len(mapping) == 4 * hops
        for key, label in zip(row[-4:], answers, strict=True):
            for _ in range(hops):
                key = mapping[key]
            assert key == label


@pytest.mark.parametrize("task", ["text", "majority", "lag"])
def test_targets_are_aligned(task):
    dataset = Batches(parse_args(["--task", task]))
    x, y = dataset.sample("train", 24, torch.Generator().manual_seed(0))
    if task == "majority":
        assert (x[:, -1] == 24).all()
        assert torch.equal((x[:, :-1].sum(-1) > 11).long(), y[:, 0])
    elif task == "lag":
        assert torch.equal(y, x[:, :-8])
    else:
        assert torch.equal(y[:, :-1], x[:, 1:])


def test_matching_and_reference_causality():
    models = {n: build_model(n, 25, 32, 24, 2, 32).eval() for n in VARIANTS}
    target = parameter_count(models["stream"])
    x = torch.randint(0, 25, (2, 24))
    for model in models.values():
        assert abs(parameter_count(model) / target - 1) < 0.005
        torch.testing.assert_close(model(x)[0][:, :15], model(x[:, :15])[0], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", ["transformer", "stream"])
def test_profile_checks_cached_last_token(name):
    model = build_model(name, 25, 16, 24, 2, 8)
    x = torch.randint(0, 25, (1, 24))
    assert saved_bytes(model, x) > 0
    stats = measure(model.eval(), name, x, 1)
    assert min(stats.values()) > 0


def test_training_cli_replay_and_gap_evaluation(tmp_path):
    output = tmp_path / "runs.jsonl"
    main(
        [
            "--task",
            "chain",
            "--batch",
            "2",
            "--steps",
            "2",
            "--eval-batches",
            "1",
            "--seeds",
            "11",
            "--output",
            str(output),
            "--save",
            str(tmp_path),
            "--match-time",
        ]
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows[0]["steps"] == 2
    assert rows[1]["seconds_limit"] == rows[0]["seconds"]
    path = tmp_path / "chain-stream-11.pt"
    scores = list(evaluate(path, [24, 128], 2, 2, 4, "cpu"))
    assert [r["targets"] for r in scores] == [16, 16]
