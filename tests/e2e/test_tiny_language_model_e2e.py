import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from examples import tiny_language_model

pytestmark = pytest.mark.e2e


def test_tiny_language_model_default_corpus_e2e(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tiny_language_model.py",
            "--steps",
            "26",
            "--batch-size",
            "2",
            "--context-length",
            "16",
            "--d-model",
            "16",
            "--new-tokens",
            "8",
            "--seed",
            "7",
        ],
    )
    tiny_language_model.main()
    captured = capsys.readouterr().out
    assert "device=" in captured
    assert "step=   1 " in captured
    assert "step=  25 " in captured
    assert "step=  26 " in captured
    assert "phase_usage=" in captured
    assert "--- generated text ---" in captured
    assert "loss_change=" in captured
    assert "saved=" not in captured


def test_tiny_language_model_custom_corpus_and_checkpoint_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(
        "Solid keeps order. Liquid mixes context. Gas explores. Plasma links tokens.\n",
        encoding="utf-8",
    )
    checkpoint_path = tmp_path / "nested" / "model.pt"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tiny_language_model.py",
            "--text-file",
            str(corpus_path),
            "--prompt",
            "Solid ",
            "--steps",
            "3",
            "--batch-size",
            "2",
            "--context-length",
            "16",
            "--d-model",
            "16",
            "--new-tokens",
            "6",
            "--save",
            str(checkpoint_path),
        ],
    )
    tiny_language_model.main()
    captured = capsys.readouterr().out
    assert f"saved={checkpoint_path}" in captured
    assert checkpoint_path.is_file()

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert set(payload.keys()) == {"model_state", "config", "vocabulary"}
    assert isinstance(payload["vocabulary"], list)
    assert payload["config"]["context_length"] == 16


@pytest.mark.parametrize(
    ("extra_args", "match"),
    [
        (["--steps", "0"], "steps and batch-size must be positive"),
        (["--batch-size", "0"], "steps and batch-size must be positive"),
        (["--new-tokens", "-1"], "new-tokens cannot be negative"),
        (["--prompt", ""], "prompt cannot be empty"),
    ],
)
def test_tiny_language_model_cli_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    match: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["tiny_language_model.py", *extra_args])
    with pytest.raises(ValueError, match=match):
        tiny_language_model.main()


def test_tiny_language_model_rejects_short_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    short_corpus = tmp_path / "short.txt"
    short_corpus.write_text("too short", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tiny_language_model.py",
            "--text-file",
            str(short_corpus),
            "--context-length",
            "16",
            "--steps",
            "1",
        ],
    )
    with pytest.raises(ValueError, match="corpus must be longer"):
        tiny_language_model.main()


def test_tiny_language_model_subprocess_smoke() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "examples" / "tiny_language_model.py"
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(script_path),
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--context-length",
            "16",
            "--d-model",
            "16",
            "--new-tokens",
            "4",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "loss_change=" in result.stdout
