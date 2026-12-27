#!POPCORN leaderboard local_py-dev
#!POPCORN gpu B200


def custom_kernel(data: tuple[list[float], list[float]]) -> list[float]:
    a, b = data
    return [x + y for x, y in zip(a, b, strict=True)]
