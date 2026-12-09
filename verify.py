"""Reconstruct experimental endpoints from stored integer proofs, without a solver."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import MODELS, differences, is_allowed, objectives
from matching import Witness, cost_for_delta, separate_upper, verify_minimum, worst_regret


def verify_task(directory, task):
    with np.load(directory / "replay.npz", allow_pickle=False) as input_file:
        logs = {key: input_file[key] for key in input_file.files}
    p, pred = logs["pointers"], logs["predictions"]
    n, m = pred.shape
    if n != task["test"] or m != len(MODELS) or p[0] != 0 or p[-1] != n or np.any(np.diff(p) <= 0):
        raise ValueError("inconsistent replay index")
    if not np.isin(pred, [0, 1]).all() or not np.isin(logs["labels"], [0, 1]).all():
        raise ValueError("replay predictions and outcomes must be binary")
    comparisons = objectives(pred)
    count = 0
    pairs = np.triu_indices(m, 1)
    for result in task["results"]:
        setting = result["setting"]
        with np.load(directory / f"{setting}-proof.npz", allow_pickle=False) as file:
            witnesses, clock = file["witnesses"], file["clock"]
        block_upper = np.zeros((len(p) - 1, m, m), dtype=np.int64)
        min_error = np.zeros((len(p) - 1, m), dtype=np.int64)
        max_error, oracle, nearest = [min_error.copy() for _ in range(3)]
        edges, ambiguous = 0, 0
        for b, (start, end) in enumerate(zip(p[:-1], p[1:])):
            window = slice(start, end)
            labels, events, outcomes = [logs[k][window] for k in ("labels", "events", "outcomes")]
            models = pred[window]
            allowed = is_allowed(events, outcomes, int(logs["radius"]), setting)
            reference = logs["oracle"][window]
            row = np.arange(end - start)
            if not np.array_equal(np.sort(reference), row) or not np.all(allowed[row, reference]):
                raise ValueError("oracle is not admissible")
            edges += int(allowed.sum())
            ambiguous += int(np.count_nonzero(allowed.sum(axis=1) > 1))
            costs = np.abs(events[:, None] - outcomes[None, :])
            clock_witness = Witness(*clock[:, window])
            verify_minimum(costs, allowed, clock_witness)
            oracle[b] = (models != labels[reference, None]).sum(axis=0)
            nearest[b] = (models != labels[clock_witness.match, None]).sum(axis=0)
            for i, spec in enumerate(comparisons):
                objective = -cost_for_delta(differences(models, spec), labels)
                value = -verify_minimum(objective, allowed, Witness(*witnesses[i, :, window]))
                j, k, sign = spec
                if sign == 0:
                    block_upper[b, j, k] = value
                elif sign > 0:
                    max_error[b, j] = int(labels.sum()) + value
                else:
                    min_error[b, j] = int(labels.sum()) - value
                count += 1
            if np.any(oracle[b, :, None] - oracle[b, None, :] > block_upper[b]):
                raise ValueError("oracle gap outside the matching interval")
        sharp_upper = block_upper.sum(axis=0)
        sep_upper = separate_upper(max_error.sum(axis=0), min_error.sum(axis=0))
        np.testing.assert_array_equal(sharp_upper, result["upper"])
        np.testing.assert_array_equal(sep_upper, result["separate"])
        np.testing.assert_array_equal(oracle.sum(axis=0), result["oracle_errors"])
        np.testing.assert_array_equal(nearest.sum(axis=0), result["nearest_errors"])
        np.testing.assert_array_equal(worst_regret(sharp_upper), result["regret_count"])
        expected_width = 100 * (sharp_upper + sharp_upper.T)[pairs].mean() / n
        expected_sep = 100 * (sep_upper + sep_upper.T)[pairs].mean() / n
        if (edges, ambiguous) != (result["edges"], result["ambiguous"]) or not np.allclose(
                [expected_width, expected_sep], [result["paired_width_pp"], result["separate_width_pp"]]):
            raise ValueError("summary not supported by the witness")
        for group, outcome in zip(np.array_split(np.arange(len(p) - 1), len(result["windows"])), result["windows"]):
            exact = worst_regret(block_upper[group].sum(axis=0))
            separate = worst_regret(separate_upper(max_error[group].sum(axis=0), min_error[group].sum(axis=0)))
            decisions = [int(np.argmin(x)) for x in (exact, separate, nearest[group].sum(axis=0))]
            full = oracle[group].sum(axis=0)
            assert outcome["chosen"] == [MODELS[i] for i in decisions]
            assert outcome["oracle_regret"] == [int(full[i] - full.min()) for i in decisions]
            assert outcome["certified_regret"] == [int(exact[i]) for i in decisions]
    return count


def main(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    counts = [verify_task(directory / task["name"], task) for task in summary["tasks"]]
    print(f"{len(counts)} datasets; {sum(counts)} integer risk certificates accepted without matching optimization.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
