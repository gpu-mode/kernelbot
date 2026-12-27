"""Stdlib-only POPCORN_FD evaluator for offline local development (no GPU/PyTorch required)."""

import math
import os
import statistics
import sys
import time
from pathlib import Path

from reference import check_implementation, generate_input
from submission import custom_kernel


def _parse_cases(path: Path) -> list[tuple[str, dict[str, int]]]:
    cases = []
    for line in path.read_text().splitlines():
        spec = line.strip()
        if not spec:
            continue
        parsed: dict[str, int] = {}
        for part in spec.split(";"):
            key, _, value = part.partition(":")
            parsed[key.strip()] = int(value.strip())
        cases.append((spec, parsed))
    return cases


def main() -> int:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <mode> <cases_file>", file=sys.stderr)
        return 113

    mode, cases_path = sys.argv[1], Path(sys.argv[2])
    fd_raw = os.environ.get("POPCORN_FD")
    if not fd_raw:
        return 111

    cases = _parse_cases(cases_path)
    seed_offset = int(os.environ.get("POPCORN_SEED", "0"))

    with os.fdopen(int(fd_raw), "w") as out:
        def log(key: str, value: object) -> None:
            out.write(f"{key}: {value}\n")

        if mode == "test":
            log("test-count", len(cases))
            all_passed = True
            for i, (spec, params) in enumerate(cases):
                log(f"test.{i}.spec", spec)
                data = generate_input(params["size"], params["seed"] + seed_offset)
                output = custom_kernel((list(data[0]), list(data[1])))
                ok, err = check_implementation(data, output)
                log(f"test.{i}.status", "pass" if ok else "fail")
                if not ok:
                    log(f"test.{i}.error", err)
                    all_passed = False
            log("check", "pass" if all_passed else "fail")
            return 0 if all_passed else 112

        if mode in ("benchmark", "leaderboard", "profile"):
            log("benchmark-count", len(cases))
            all_passed = True
            repeats = 5
            for i, (spec, params) in enumerate(cases):
                log(f"benchmark.{i}.spec", spec)
                data = generate_input(params["size"], params["seed"] + seed_offset)
                output = custom_kernel((list(data[0]), list(data[1])))
                ok, err = check_implementation(data, output)
                if not ok:
                    log(f"benchmark.{i}.status", "fail")
                    log(f"benchmark.{i}.error", err)
                    all_passed = False
                    continue
                samples_ns: list[int] = []
                for _ in range(repeats):
                    t0 = time.perf_counter_ns()
                    custom_kernel((list(data[0]), list(data[1])))
                    samples_ns.append(max(1, time.perf_counter_ns() - t0))
                mean_ns = statistics.mean(samples_ns)
                err_ns = statistics.stdev(samples_ns) / math.sqrt(len(samples_ns)) if len(samples_ns) > 1 else 0.0
                log(f"benchmark.{i}.status", "pass")
                log(f"benchmark.{i}.mean", f"{mean_ns:.1f}")
                log(f"benchmark.{i}.best", str(min(samples_ns)))
                log(f"benchmark.{i}.worst", str(max(samples_ns)))
                log(f"benchmark.{i}.err", f"{err_ns:.1f}")
            log("check", "pass" if all_passed else "fail")
            return 0 if all_passed else 112

        print(f"invalid mode: {mode}", file=sys.stderr)
        return 113


if __name__ == "__main__":
    sys.exit(main())
