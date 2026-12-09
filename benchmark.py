"""Three temporal classification replays with deliberately degraded linkage metadata."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from matching import maximize_delta, potentials, separate_upper, solve_minimum, verify_minimum, worst_regret


SEED = 20261209
MODELS = ("LR", "HGB", "RF", "ET")
SETTINGS = ("bucket", "loose", "tight")
SOURCES = {
    "taxi": "https://cdn.jsdelivr.net/gh/mwaskom/seaborn-data@master/taxis.csv",
    "bike": "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
    "energy": "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
}


def load_task(name, path):
    if name == "taxi":
        frame = pd.read_csv(path, parse_dates=["pickup", "dropoff"])
        t = frame.pickup
        target = (frame.dropoff - frame.pickup).dt.total_seconds() / 60
        valid = target.between(1, 180)
        x = frame[["passengers", "color", "pickup_zone", "pickup_borough"]].copy()
        key = frame.pickup_borough.fillna("unknown")
        jitter = 10
        absolute_threshold = 15
    elif name == "bike":
        with ZipFile(path) as archive:
            frame = pd.read_csv(archive.open("hour.csv"))
        t = pd.to_datetime(frame.dteday) + pd.to_timedelta(frame.hr, unit="h")
        target = frame.cnt
        valid = target.notna()
        x = frame.drop(columns=["instant", "dteday", "cnt", "casual", "registered"])
        for col in ("season", "weathersit", "weekday"):
            x[col] = x[col].astype(str)
        key = pd.Series("all", index=frame.index)
        jitter = 60
        absolute_threshold = None
    elif name == "energy":
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as archive:
                datafile = next(n for n in archive.namelist() if n.endswith("energydata_complete.csv"))
                frame = pd.read_csv(archive.open(datafile), parse_dates=["date"], nrows=2048)
        else:
            frame = pd.read_csv(path, parse_dates=["date"], nrows=2048)
        if len(frame) != 2048:
            raise ValueError("registered energy fixture must provide the first 2048 rows")
        t, target = frame.date, frame.Appliances
        valid = target.notna()
        x = frame.drop(columns=["date", "Appliances", "lights", "rv1", "rv2"])
        key = pd.Series("all", index=frame.index)
        jitter = 10
        absolute_threshold = None
    else:
        raise ValueError(f"unknown task {name}")
    x["clock_hour"] = t.dt.hour
    x["day_of_week"] = t.dt.dayofweek
    order = t[valid].sort_values(kind="stable").index
    minutes = t.loc[order].to_numpy(dtype="datetime64[m]").astype(np.int64)
    return x.loc[order], target.loc[order].to_numpy(), minutes, key.loc[order].to_numpy(), jitter, absolute_threshold


def fit_predictions(features, target, minutes, absolute_threshold):
    # Choose the boundary by time. Rows with the same timestamp stay on the same side.
    split = int(np.searchsorted(minutes, minutes[len(minutes) * 7 // 10], side="left"))
    threshold = float(np.quantile(target[:split], 0.75)) if absolute_threshold is None else absolute_threshold
    labels = (target >= threshold).astype(np.int64)
    categorical = features.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    train = pd.get_dummies(features.iloc[:split].fillna("unknown"), columns=categorical, dtype=float)
    test = pd.get_dummies(features.iloc[split:].fillna("unknown"), columns=categorical, dtype=float)
    test = test.reindex(columns=train.columns, fill_value=0)
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train)
    test_x = scaler.transform(test)
    models = (
        LogisticRegression(max_iter=600, random_state=SEED),
        HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, random_state=SEED),
        RandomForestClassifier(n_estimators=65, max_depth=12, min_samples_leaf=6,
                               random_state=SEED, n_jobs=1),
        ExtraTreesClassifier(n_estimators=65, max_depth=12, min_samples_leaf=6,
                             random_state=SEED, n_jobs=1),
    )
    predictions = np.column_stack([model.fit(train_x, labels[:split]).predict(test_x)
                                   for model in models]).astype(np.int64)
    return split, threshold, labels[split:], predictions


def make_logs(predictions, truth, minutes, region, radius):
    rng = np.random.default_rng(SEED)
    keys = np.array([f"{t // 360}:{place}" for t, place in zip(minutes, region)])
    idx = np.lexsort((region, minutes // 360))
    last = np.flatnonzero(keys[idx][1:] != keys[idx][:-1]) + 1
    pointers = np.r_[0, last, len(idx)].astype(np.int64)
    predictions, truth, minutes = predictions[idx], truth[idx], minutes[idx]
    outcome_times = np.empty_like(minutes)
    labels = np.empty_like(truth)
    oracle = np.empty_like(truth)
    for start, end in zip(pointers[:-1], pointers[1:]):
        n = end - start
        perm = rng.permutation(n)
        noisy = minutes[start:end] + rng.integers(-radius, radius + 1, size=n)
        outcome_times[start:end] = noisy[perm]
        labels[start:end] = truth[start:end][perm]
        oracle[start:end] = np.argsort(perm)
    # Persist only relative timestamps, predictions, and the label log.
    epoch = int(minutes.min())
    return {"predictions": predictions, "events": minutes - epoch, "outcomes": outcome_times - epoch,
            "labels": labels, "oracle": oracle, "pointers": pointers, "radius": np.array(radius)}


def objectives(predictions):
    m = predictions.shape[1]
    return [(j, k, 0) for j in range(m) for k in range(m) if j != k] + [
        (j, -1, sign) for j in range(m) for sign in (1, -1)]


def differences(predictions, spec):
    j, k, sign = spec
    return predictions[:, j] - predictions[:, k] if sign == 0 else sign * predictions[:, j]


def is_allowed(events, outcomes, radius, setting):
    distance = np.abs(events[:, None] - outcomes[None, :])
    if setting == "bucket":
        return np.ones_like(distance, dtype=bool)
    return distance <= (radius if setting == "tight" else 3 * radius)


def evaluate_setting(logs, setting, output):
    pointers = logs["pointers"]
    pred = logs["predictions"]
    specs = objectives(pred)
    m = pred.shape[1]
    witnesses = np.empty((len(specs), 3, len(pred)), dtype=np.int32)
    clock_witness = np.empty((3, len(pred)), dtype=np.int32)
    block_upper, block_min, block_max, block_nearest, block_oracle = [], [], [], [], []
    edge_count, ambiguous = 0, 0
    for start, end in zip(pointers[:-1], pointers[1:]):
        window = slice(start, end)
        p = pred[window]
        events, outcomes, labels = [logs[k][window] for k in ("events", "outcomes", "labels")]
        allowed = is_allowed(events, outcomes, int(logs["radius"]), setting)
        row = np.arange(len(p))
        if not np.all(allowed[row, logs["oracle"][window]]):
            raise AssertionError("oracle pairing excluded by the replay metadata")
        edge_count += int(allowed.sum())
        ambiguous += int(np.count_nonzero(allowed.sum(axis=1) > 1))
        clock_cost = np.abs(events[:, None] - outcomes[None, :])
        nearest = solve_minimum(clock_cost, allowed)
        clock_proof = potentials(clock_cost, allowed, nearest)
        verify_minimum(clock_cost, allowed, clock_proof)
        clock_witness[:, window] = np.stack((clock_proof.match, clock_proof.u, clock_proof.v))
        nearest_loss = (p != labels[nearest, None]).sum(axis=0)
        true_loss = (p != labels[logs["oracle"][window], None]).sum(axis=0)
        upper = np.zeros((m, m), dtype=np.int64)
        min_error = np.zeros(m, dtype=np.int64)
        max_error = np.zeros(m, dtype=np.int64)
        for i, spec in enumerate(specs):
            result, proof = maximize_delta(differences(p, spec), labels, allowed, complete=setting == "bucket")
            witnesses[i, :, window] = np.stack((proof.match, proof.u, proof.v))
            j, k, sign = spec
            if sign == 0:
                upper[j, k] = result
            elif sign == 1:
                max_error[j] = labels.sum() + result
            else:
                min_error[j] = labels.sum() - result
        if np.any(true_loss[:, None] - true_loss[None, :] > upper):
            raise AssertionError("at least one true risk contrast is outside its sharp interval")
        if np.any(upper > separate_upper(max_error, min_error)):
            raise AssertionError("pairwise upper bound exceeds the separate bound")
        block_upper.append(upper)
        block_min.append(min_error)
        block_max.append(max_error)
        block_nearest.append(nearest_loss)
        block_oracle.append(true_loss)
    np.savez_compressed(output / f"{setting}-proof.npz", witnesses=witnesses, clock=clock_witness)
    pairs = np.triu_indices(m, 1)
    risk_width = sum(block_upper)
    total_sep = separate_upper(sum(block_max), sum(block_min))
    widths = (risk_width + risk_width.T)[pairs]
    separate_widths = (total_sep + total_sep.T)[pairs]
    regrets = worst_regret(risk_width)
    best = int(np.argmin(regrets))
    split = np.array_split(np.arange(len(block_upper)), min(12, len(block_upper)))
    block_upper = np.asarray(block_upper)
    block_min, block_max = np.asarray(block_min), np.asarray(block_max)
    block_oracle, block_nearest = np.asarray(block_oracle), np.asarray(block_nearest)
    subgroups = []
    for group in split:
        exact = worst_regret(block_upper[group].sum(axis=0))
        separate = worst_regret(separate_upper(block_max[group].sum(axis=0), block_min[group].sum(axis=0)))
        chosen = [int(np.argmin(x)) for x in (exact, separate, block_nearest[group].sum(axis=0))]
        actual = block_oracle[group].sum(axis=0)
        subgroups.append({
            "n": int((pointers[group + 1] - pointers[group]).sum()),
            "chosen": [MODELS[i] for i in chosen],
            "oracle_regret": [int(actual[i] - actual.min()) for i in chosen],
            "certified_regret": [int(exact[i]) for i in chosen],
        })
    return {
        "setting": setting, "edges": edge_count, "ambiguous": ambiguous, "upper": risk_width.tolist(),
        "separate": total_sep.tolist(), "paired_width_pp": float(100 * widths.mean() / len(pred)),
        "separate_width_pp": float(100 * separate_widths.mean() / len(pred)),
        "regret_count": regrets.tolist(), "chosen": MODELS[best],
        "oracle_errors": block_oracle.sum(axis=0).tolist(),
        "nearest_errors": block_nearest.sum(axis=0).tolist(), "windows": subgroups,
    }


def run_task(name, path, output):
    x, target, minutes, region, jitter, threshold = load_task(name, path)
    size, threshold, truth, predictions = fit_predictions(x, target, minutes, threshold)
    logs = make_logs(predictions, truth, minutes[size:], region[size:], jitter)
    output.mkdir(exist_ok=True)
    np.savez_compressed(output / "replay.npz", **logs)
    results = [evaluate_setting(logs, setting, output) for setting in SETTINGS]
    return {
        "name": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "training": size, "test": len(truth), "positive": int(truth.sum()), "threshold": threshold,
        "blocks": len(logs["pointers"]) - 1, "jitter_minutes": jitter, "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in SOURCES:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--only", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--output", type=Path, default=Path("linkage-results"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    result = {
        "seed": SEED, "models": MODELS, "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "tasks": [],
    }
    for name in args.only:
        path = getattr(args, name)
        if path is None:
            fixture = Path(__file__).with_name("energy-first-2048.csv.gz")
            if name == "energy" and fixture.is_file():
                path = fixture
            else:
                path = args.output / f"{name}{'.csv' if name == 'taxi' else '.zip'}"
                if not path.exists():
                    urlretrieve(SOURCES[name], path)
        data = run_task(name, path, args.output / name)
        result["tasks"].append(data)
        print(name, data["training"], data["test"], "labels,", data["blocks"], "blocks", flush=True)
        for r in data["results"]:
            print(r["setting"], round(r["paired_width_pp"], 5), round(r["separate_width_pp"], 5),
                  r["chosen"], r["regret_count"], flush=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
