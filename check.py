"""Independent exhaustive enumerations of feasible linkages for tiny log pairs."""
from itertools import permutations

import numpy as np

from matching import InfeasibleLinkage, Witness, cost_for_delta, maximize_delta, potentials
from matching import separate_upper, solve_minimum, verify_minimum, worst_regret


def exhaustive():
    rng = np.random.default_rng(104729)
    count = 0
    for trial in range(192):
        n = int(rng.integers(2, 8))
        pred = rng.integers(2, size=(n, 4))
        labels = rng.integers(2, size=n)
        complete = trial % 3 == 0
        allowed = np.ones((n, n), bool) if complete else rng.random((n, n)) < 0.37
        np.fill_diagonal(allowed, True)
        losses = []
        for perm in permutations(range(n)):
            perm = np.array(perm)
            if allowed[np.arange(n), perm].all():
                losses.append((pred != labels[perm, None]).sum(axis=0))
        costs = np.array(losses)
        count += len(costs)
        exact = np.max(costs[:, :, None] - costs[:, None, :], axis=0)
        upper = np.zeros((4, 4), int)
        for j in range(4):
            for k in range(4):
                delta = pred[:, j] - pred[:, k]
                upper[j, k], proof = maximize_delta(delta, labels, allowed, complete)
                assert upper[j, k] == -verify_minimum(-cost_for_delta(delta, labels), allowed, proof)
        np.testing.assert_array_equal(upper, exact)
        np.testing.assert_array_equal(worst_regret(upper),
                                      np.max(costs - costs.min(axis=1, keepdims=True), axis=0))
        assert np.all(upper <= separate_upper(costs.max(axis=0), costs.min(axis=0)))
    return count


def negative_controls():
    # Every vertex has an edge, but the first two rows may only use one column.
    hall_failure = np.array([[1, 0, 0, 0], [1, 0, 0, 0],
                             [0, 1, 1, 1], [0, 1, 1, 1]], dtype=bool)
    try:
        solve_minimum(np.zeros((4, 4), int), hall_failure)
    except InfeasibleLinkage:
        pass
    else:
        raise AssertionError("accepted graph with no admissible bijection")

    cost = np.array([[0, 3], [4, 0]])
    allowed = np.ones((2, 2), dtype=bool)
    try:
        potentials(cost, allowed, np.array([1, 0]))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted nonoptimal assignment")
    valid = potentials(cost, allowed, np.array([0, 1]))
    try:
        verify_minimum(cost, allowed, Witness(valid.match, valid.u + 1, valid.v))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted tampered potentials")
    # The two point estimates choose opposite models when a plausible pairing changes.
    predictions = np.array([[0, 1], [1, 0]])
    labels = np.array([0, 1])
    assert np.argmin((predictions != labels[:, None]).sum(axis=0)) == 0
    assert np.argmin((predictions != labels[::-1, None]).sum(axis=0)) == 1
    assert maximize_delta(predictions[:, 0] - predictions[:, 1], labels, allowed, True)[0] == 2
    assert maximize_delta(predictions[:, 1] - predictions[:, 0], labels, allowed, True)[0] == 2


if __name__ == "__main__":
    count = exhaustive()
    negative_controls()
    print(f"192 matching graphs, {count} feasible bijections exhaustively checked.")
    print("Pairwise endpoints, regret, dual feasibility, and negative controls passed.")
