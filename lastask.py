"""Exact lazy evaluation for additive binary feedback models. No dependencies."""
from operator import index


def decide(bias, weights, ask):
    """ask(i) returns -1 or +1. Ties go to +1. All coefficients are integers."""
    center = index(bias)
    w = list(map(index, weights))
    radius = sum(map(abs, w))
    trace = []
    for i in sorted(range(len(w)), key=lambda j: -abs(w[j])):
        if center >= radius or center < -radius:
            break
        answer = index(ask(i))
        if answer not in (-1, 1):
            raise ValueError("expected a binary vote (-1 or +1)")
        trace.append((i, answer))
        center += w[i] * answer
        radius -= abs(w[i])
    return dict(decision=1 if center >= radius else -1,
                lower=center-radius, upper=center+radius, asked=trace)


if __name__ == "__main__":
    print(decide(-1, [2, 8, -3, 1], lambda i: [1, 1, -1, -1][i]))
