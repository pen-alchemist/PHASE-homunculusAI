"""Measure single-request prefill, cached decoding and autograd storage."""

import argparse
import json
import statistics
import time

import torch

from .models import build_model, parameter_count
from .train import sync


def saved_bytes(model, tokens):
    """Unique non-parameter storage saved during forward, not process peak RSS."""
    seen = {p.untyped_storage().data_ptr() for p in model.parameters()}
    sizes = []

    def record(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in seen:
            sizes.append(storage.nbytes())
            seen.add(storage.data_ptr())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        model(tokens)
    return sum(sizes)


def elapsed_ms(call, device, repeats):
    for _ in range(3):
        call()
    sync(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        sync(device)
        times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


@torch.inference_mode()
def measure(model, name, tokens, repeats):
    length = tokens.size(1) - 1
    prompt = tokens[:, :length]
    token = tokens[:, length:]
    if name == "transformer":
        state = model.embed.weight.new_empty(
            len(model.blocks), 2, 1, 4, length + 1, model.embed.embedding_dim // 4
        )

        def prefill():
            return model.cached(prompt, state)

        def decode():
            return model.cached(token, state, length)

        cache_bytes = state.nbytes
    else:

        def prefill():
            return model.forward_chunk(prompt)

        _, state = prefill()

        def decode():
            return model.forward_chunk(token, state)[0]

        cache_bytes = sum(
            t.untyped_storage().nbytes() for block in state for step in block for t in step
        )
    prefill()
    torch.testing.assert_close(decode(), model(tokens)[0][:, -1:], rtol=1e-4, atol=2e-5)
    return {
        "cache_bytes": cache_bytes,
        "prefill_ms": elapsed_ms(prefill, tokens.device, repeats),
        "step_ms": elapsed_ms(decode, tokens.device, 5 * repeats),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 128, 512, 2048, 8192])
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["stream", "single", "transformer", "adaptive"],
        default=["stream", "transformer"],
    )
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for length in args.lengths:
        for name in args.models:
            torch.manual_seed(7)
            tokens = torch.randint(0, 25, (1, length + 1), device=args.device)
            model = build_model(name, 25, args.width, length + 1, args.layers, args.slots).to(
                args.device
            )
            saved = saved_bytes(model, tokens[:, :-1])
            stats = measure(model.eval(), name, tokens, args.repeats)
            row = dict(
                model=name,
                length=length,
                params=parameter_count(model),
                saved_bytes=saved,
                device=args.device,
                torch=str(torch.__version__),
                width=args.width,
                layers=args.layers,
                slots=args.slots,
                repeats=args.repeats,
            )
            print(json.dumps({**row, **stats}), flush=True)


if __name__ == "__main__":
    main()
