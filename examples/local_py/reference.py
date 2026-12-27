import random


def generate_input(size: int, seed: int) -> tuple[list[float], list[float]]:
    rng = random.Random(seed)
    a = [rng.uniform(-10.0, 10.0) for _ in range(size)]
    b = [rng.uniform(-10.0, 10.0) for _ in range(size)]
    return a, b


def ref_kernel(data: tuple[list[float], list[float]]) -> list[float]:
    a, b = data
    return [x + y for x, y in zip(a, b, strict=True)]


def check_implementation(
    data: tuple[list[float], list[float]], output: list[float]
) -> tuple[bool, str]:
    expected = ref_kernel(data)
    if not isinstance(output, list) or len(output) != len(expected):
        return False, f"expected list of length {len(expected)}, got {type(output).__name__}"
    for idx, (got, exp) in enumerate(zip(output, expected, strict=True)):
        if abs(got - exp) > 1e-6:
            return False, f"mismatch at index {idx}: got {got}, expected {exp}"
    return True, ""
