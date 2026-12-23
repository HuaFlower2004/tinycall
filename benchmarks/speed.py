"""Measure the time per request, on one device, for the first requests of a test file.

    python benchmarks/speed.py --device cuda
    python benchmarks/speed.py --device cpu --threads 8

Needs the adapter that `python benchmarks/run.py curve` leaves in benchmarks/work.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable

import torch
from run import BASE, HERMES, PYTHON, RESULTS, WORK, Arm, make_arm, read_set, save

from tinycall.decode import Runner, decode
from tinycall.model import load_base, load_lora, pick_device


def timed(runner: Callable[[], Runner], arm: Arm, requests: list[str]) -> dict:
    """The first requests are asked twice: kernels, memory and caches are not ready at first."""
    times, passes, tokens = [], [], []
    for number, request in enumerate([*requests[:5], *requests]):
        run = runner()
        started = time.perf_counter()
        answer = decode(run, arm(request))
        if number >= 5:
            times.append((time.perf_counter() - started) * 1000)
            passes.append(answer["passes"])
            tokens.append(answer["tokens"])
    return {
        "median_ms": round(statistics.median(times), 1),
        "p90_ms": round(sorted(times)[int(0.9 * len(times))], 1),
        "passes": round(statistics.mean(passes), 1),
        "tokens": round(statistics.mean(tokens), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--set", default="home")
    parser.add_argument("--requests", type=int, default=50)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    functions, _, tests = read_set(args.set)
    requests = [row.request for row in tests["author"]][: args.requests]
    few = requests[: max(10, args.requests // 5)]  # for what takes long on a CPU
    device = pick_device(args.device)
    model, tokenizer = load_base(BASE, device)

    def measure(syntax, constrained: bool, requests: list[str], jump=True, warm=True) -> dict:
        """A warm runner still has the beginning of the prompt in its cache, a cold one has not."""
        kept = Runner(model)
        arm = make_arm(tokenizer, functions, syntax, constrained, jump)
        return timed((lambda: kept) if warm else (lambda: Runner(model)), arm, requests)

    result = {
        "device": torch.cuda.get_device_name() if device.type == "cuda" else platform.processor(),
        "threads": torch.get_num_threads(),
        "requests": len(requests),
        "untrained, grammar": measure(HERMES, True, few),
        "untrained, free": measure(HERMES, False, few),
        "untrained, grammar, nothing cached": measure(HERMES, True, few, warm=False),
    }
    load_lora(model, WORK / f"{args.set}-all-seed0")
    result |= {
        "trained, grammar": measure(PYTHON, True, requests),
        "trained, grammar, no jumps": measure(PYTHON, True, requests, jump=False),
        "trained, free": measure(PYTHON, False, requests),
    }
    save(RESULTS / f"speed-{args.set}-{device.type}.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
