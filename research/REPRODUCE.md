# Reproducing the CPU experiments

Run the following from the repository root in an environment with PyTorch. The recorded runs used Python 3.14.10, PyTorch 2.16.0+cpu, NumPy 2.5.5 and one intra-op thread per training process. No external models or datasets are required. The benchmark modules are run from the checkout. Use a fresh output directory because the training runner appends JSON lines.

```sh
python -m pip install -e ".[dev]"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q --cov=src/phase_nn --cov=examples --cov-report=term-missing
python -m ruff check .
python examples/tiny_language_model.py --backend hybrid --steps 100 --new-tokens 40
python examples/tiny_language_model.py --steps 100 --new-tokens 40 --save artifacts/tiny_phase.pt
out=$(mktemp -d)
echo "$out"
```

The measured host was an Intel Core 5 210H. Fixing initial weights and independent data streams makes the step-limited runs reproducible on the same build. Exact floating-point results can differ across devices and releases. Training jobs ran concurrently on the same machine. Timing is sensitive to competing work, power settings and warm-up.

## Primary experiment

```sh
for task in recall chain text; do
  python -m benchmarks.train --task "$task" --split test --seeds 37 47 57 \
    --models stream transformer gru single no-solid no-liquid no-gas no-plasma uniform hard hybrid hybrid-init gated \
    --output "$out/$task.jsonl" --save "$out/checkpoints"
  python -m benchmarks.train --task "$task" --split test --seeds 37 47 57 \
    --models stream transformer --match-time --output "$out/time.jsonl"
done

for task in lag majority; do
  python -m benchmarks.train --task "$task" --split test --seeds 37 47 57 --steps 150 \
    --models stream no-solid no-liquid no-gas no-plasma transformer --output "$out/$task.jsonl"
done

python -m benchmarks.train --task chain --split test --seeds 37 47 57 \
  --models transformer-deep --steps 600 --output "$out/depth.jsonl"
python -m benchmarks.train --task chain --split test --seeds 37 47 57 \
  --models twice adaptive --save "$out/checkpoints" --output "$out/reads.jsonl"
python -m benchmarks.train --task text --split test --seeds 37 47 57 \
  --models transport --save "$out/checkpoints" --output "$out/transport.jsonl"
python -m benchmarks.summarize "$out"/*.jsonl
```

For wall-time pairing, PHASE runs first per seed. The Transformer receives the same training-loop wall time measured after optimizer construction, with a safety cap at ten times the reference steps. The first step crossing the budget is included. This comparison controls elapsed training time on this CPU. It does not match FLOPs. To replay a particular timed result approximately, use the corresponding seed and the logged step count without a time limit.

## Retention and performance

These commands load only locally trained PHASE checkpoints with `weights_only=True`. The two-hop checkpoint is trained at length 24. Longer delays exercise the same inference state without changing its size.

```sh
set -- "$out"/checkpoints/chain-stream-*.pt "$out"/checkpoints/recall-stream-*.pt
python -m benchmarks.retention "$@" > "$out/retention.jsonl"
python -m benchmarks.retention --distractors "$@" > "$out/distractors.jsonl"
python -m benchmarks.retention --suppress-repeats "$@" > "$out/repeats.jsonl"
python -m benchmarks.retention --suppress-repeats --distractors "$@" > "$out/repeats-distractors.jsonl"
python -m benchmarks.retention --address-scale 8 --distractors "$@" > "$out/sharp.jsonl"
for mode in base tuned; do
  opts=""
  if [ "$mode" = tuned ]; then opts="--address-scale 8 --suppress-repeats"; fi
  for gap in blank values; do
    noise=""
    if [ "$gap" = values ]; then noise="--distractors"; fi
    python -m benchmarks.retention $opts $noise --seed 81001 --lengths 24 2048 \
      --batches 12 -- "$@" > "$out/verify-$mode-$gap.jsonl"
  done
done
python -m benchmarks.summarize "$out"/verify-*.jsonl
python -m benchmarks.profile --models stream single transformer > "$out/profile.jsonl"
```

`benchmarks.summarize` accepts the supplied training or retention logs as well. The profiler already reports medians and has its own schema. Each model sees one prompt and one held-out next token for profiling. The reference cache preallocates prompt length plus one position and excludes allocation from prefill time. Both paths check the cached last logit against a full pass before timing. A timed step repeatedly decodes from the same prefix. Sampling and tokenization are excluded.

## Loading a trained model

```python
import torch
from phase_nn import LanguageModelConfig, MatterStateConfig, PHASELanguageModel

payload = torch.load("artifacts/checkpoints/chain-stream-37.pt", weights_only=True, map_location="cpu")
config = payload["config"]
# For the validated long-delay intervention, change these before constructing the model.
config["dynamics"].update(address_scale=8.0, suppress_repeats=True)
config["dynamics"] = MatterStateConfig(**config["dynamics"])
model = PHASELanguageModel(LanguageModelConfig(**config)).eval()
model.load_state_dict(payload["model_state"])
```

Substitute the new output directory for `artifacts` when replaying. Text benchmark checkpoints operate on bytes 0 through 255. The tiny example has a separate character vocabulary in its checkpoint. The synthetic tasks have their own token meanings as defined in [data.py](../benchmarks/data.py).

## Larger hardware

For a separate licensed UTF-8 corpus, use fresh training and development splits before running a reserved test. The following **unmeasured** commands exercise the same implementation on CUDA. Check memory headroom before increasing the batch or sequence length. The runner records peak allocated CUDA bytes for the training and evaluation process. The corpus reader materializes bytes in host RAM.

```sh
python -m benchmarks.train --task text --text corpus.txt --device cuda --split dev \
  --models stream transport transformer gru --seeds 7 17 27 --width 256 --layers 6 \
  --length 1024 --slots 32 --batch 4 --steps 5000 --lr 0.0005 \
  --output "$out/scale.jsonl" --save "$out/scale"
python -m benchmarks.profile --device cuda --width 256 --layers 6 \
  --lengths 256 1024 4096 8192 --models stream single transformer
```

The harness adjusts reference feed-forward widths to approach the same total trainable parameter count. Inspect `params` in the logs because some shapes, especially long hybrid position tables, can exceed the target even with the smallest possible FFN. Use multiple seeds, tune on development data and report throughput separately from quality. No distributed scaling or GPU result is claimed here.
