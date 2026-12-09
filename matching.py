"""Certified finite-batch risk comparisons under ambiguous record linkage."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


class InfeasibleLinkage(ValueError):
    """The admissibility graph has no perfect matching."""


@dataclass(frozen=True)
class Witness:
    match: np.ndarray
    u: np.ndarray
    v: np.ndarray


def cost_for_delta(delta, labels):
    """Difference of binary error counts for row-wise prediction differences."""
    return delta[:, None] * (1 - 2 * labels[None, :])


def solve_minimum(cost, allowed):
    n = len(cost)
    if cost.shape != (n, n) or allowed.shape != (n, n) or n == 0:
        raise ValueError("matching requires a nonempty square cost and admissibility matrix")
    if not np.issubdtype(cost.dtype, np.signedinteger) or allowed.dtype != np.bool_:
        raise ValueError("cost must be signed integer and admissibility must be Boolean")
    bound = max(1, abs(int(cost.min())), abs(int(cost.max())))
    if 4 * n * bound >= 2**50:
        raise ValueError("cost magnitude is too large for exact assignment arithmetic")
    rows, match = linear_sum_assignment(np.where(allowed, cost, 2 * n * bound + 1))
    if not np.all(allowed[rows, match]):
        raise InfeasibleLinkage("no admissible one-to-one alignment")
    return match


def potentials(cost, allowed, match):
    """Recover integer dual potentials from a proposed optimal minimum matching."""
    n = len(match)
    rows_by_column = np.argsort(match)
    difference = cost[rows_by_column] - cost[rows_by_column, np.arange(n), None]
    exists = allowed[rows_by_column]
    # Shortest paths on matched columns. The super-source gives zero initial distances.
    v = np.zeros(n, dtype=np.int64)
    large = 2**60
    for _ in range(n):
        next_v = np.minimum(v, np.where(exists, difference + v[:, None], large).min(axis=0))
        if np.array_equal(next_v, v):
            break
        v = next_v
    else:
        raise ValueError("the proposed matching has a negative improvement cycle")
    u = cost[np.arange(n), match] - v[match]
    return Witness(match, u, v)


def verify_minimum(cost, allowed, witness):
    """Verify feasibility and equality between integer primal and dual objectives."""
    n = len(cost)
    match, u, v = witness.match, witness.u, witness.v
    if any(a.shape != (n,) or not np.issubdtype(a.dtype, np.signedinteger) for a in (match, u, v)):
        raise ValueError("invalid matching or potentials")
    if not np.array_equal(np.sort(match), np.arange(n)):
        raise ValueError("matching is not a permutation")
    if not allowed[np.arange(n), match].all():
        raise ValueError("matching contains a forbidden edge")
    if np.any((u[:, None].astype(object) + v[None, :].astype(object) > cost) & allowed):
        raise ValueError("dual constraint violated")
    primal = sum(map(int, cost[np.arange(n), match]))
    dual = sum(map(int, u)) + sum(map(int, v))
    if primal != dual:
        raise ValueError("feasible solutions have different objectives")
    return primal


def bucket_upper(delta, labels):
    """Exact upper endpoint with no restrictions inside a bucket."""
    positives = int(labels.sum())
    lowest = min(positives, int(np.count_nonzero(delta == -1)))
    highest = max(0, positives - lowest - int(np.count_nonzero(delta == 0)))
    return int(delta.sum()) + 2 * (lowest - highest)


def maximize_delta(delta, labels, allowed, complete=False):
    cost = -cost_for_delta(delta, labels)
    if complete:
        if not allowed.all() or not np.isin(delta, [-1, 0, 1]).all():
            raise ValueError("invalid complete binary bucket")
        row_order = np.argsort(delta, kind="stable")
        column_order = np.argsort(-labels, kind="stable")
        match = np.empty(len(delta), dtype=np.int64)
        match[row_order] = column_order
    else:
        match = solve_minimum(cost, allowed)
    witness = potentials(cost, allowed, match)
    optimum = -verify_minimum(cost, allowed, witness)
    if complete and optimum != bucket_upper(delta, labels):
        raise AssertionError("counting formula disagrees with assignment certificate")
    return optimum, witness


def worst_regret(upper):
    """Upper[j,k] is the sharp upper endpoint of error(j) minus error(k)."""
    return np.max(upper, axis=1)


def separate_upper(maximum_error, minimum_error):
    separate = maximum_error[:, None] - minimum_error[None, :]
    np.fill_diagonal(separate, 0)
    return separate
