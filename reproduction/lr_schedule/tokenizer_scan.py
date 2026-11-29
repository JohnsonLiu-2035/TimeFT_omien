"""Compare the two raw-token DC Ridge probes across long-term forecasting tasks."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from layers.Embed import PatchEmbedding
from reproduction.lr_schedule.analyze import paired_interval
from reproduction.lr_schedule.tokenizer_test import history_dc, select_ridge, token_map
from reproduction.table5.model import TimeFTEmbedding


LENGTH = 320
TIMEFT_STRIDE = 20
HORIZONS = (80, 96, 192)
SOURCES = {
    "ETTh1": ("dataset/ETT-small/ETTh1.csv", 1),
    "ETTh2": ("dataset/ETT-small/ETTh2.csv", 1),
    "ETTm1": ("dataset/ETT-small/ETTm1.csv", 4),
    "ETTm2": ("dataset/ETT-small/ETTm2.csv", 4),
    "Weather": ("results/attribution/data/weather/weather.csv", None),
    "Electricity": ("dataset/electricity/electricity.csv", None),
    "Traffic": ("dataset/traffic/traffic.csv", None),
}


def load_series(name):
    filename, observations_per_hour = SOURCES[name]
    with Path(filename).open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    frame = pd.read_csv(filename)
    dates = pd.to_datetime(frame.pop("date"))
    # Preserve benchmark row order even when the source repeats a timestamp.
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError(f"Invalid or unordered timestamps in {filename}")

    # Match Dataset_ETT_hour, Dataset_ETT_minute, and Dataset_Custom in the
    # repository. Validation and test start with LENGTH rows of history.
    if observations_per_hour is None:
        train_end, val_end, test_end = int(len(frame) * .7), len(frame) - int(len(frame) * .2), len(frame)
        if frame.columns[-1] != "OT":
            frame = frame.loc[:, [*frame.columns.drop("OT"), "OT"]]
    else:
        train_end, val_end, test_end = (months * 30 * 24 * observations_per_hour for months in (12, 16, 20))
    if test_end > len(frame):
        raise ValueError(f"Too few rows for the benchmark cutoffs in {filename}")

    values = frame.iloc[:test_end].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite values in {filename}")
    scaler = StandardScaler().fit(values[:train_end])
    series = np.ascontiguousarray(scaler.transform(values), dtype=np.float32)
    splits = (series[:train_end], series[train_end - LENGTH:val_end], series[val_end - LENGTH:test_end])
    return splits, filename, checksum


def window_counts(series):
    return {horizon: len(series) - LENGTH - horizon + 1 for horizon in HORIZONS}


def scan_batches(series):
    counts = window_counts(series)
    if min(counts.values()) <= 0:
        raise ValueError(f"Not enough observations for every horizon: {counts}")
    windows = np.lib.stride_tricks.sliding_window_view(series, LENGTH, axis=0).transpose(0, 2, 1)
    sums = np.vstack((np.zeros(series.shape[1]), series.cumsum(axis=0, dtype=np.float64)))
    batch_size = min(256, max(1, 16384 // series.shape[1]))
    previous = 0
    for boundary in sorted(counts.values()):
        active = [horizon for horizon in HORIZONS if counts[horizon] >= boundary]
        for start in range(previous, boundary, batch_size):
            stop = min(boundary, start + batch_size)
            history = torch.from_numpy(windows[start:stop].copy())
            normalized, mean, scale = history_dc(history, LENGTH)
            first, last = start + LENGTH, stop + LENGTH
            future = {h: (sums[first + h:last + h] - sums[first:last]) / h for h in active}
            yield stop, normalized, mean, scale, future
        previous = boundary


def split_moments(series, standardize=False):
    # Share history statistics across horizons up to each horizon's last
    # eligible forecast origin. The target statistics remain horizon-specific.
    endpoints = {count: horizon for horizon, count in window_counts(series).items()}
    gram = np.zeros((LENGTH + 1, LENGTH + 1))
    cross = {h: np.zeros(LENGTH + 1) for h in HORIZONS}
    target_sq = dict.fromkeys(HORIZONS, 0.)
    if standardize:
        feature_gram = np.zeros((LENGTH, LENGTH))
        feature_sum = np.zeros(LENGTH)
    moments = {}
    for stop, x, mean, scale, future in scan_batches(series):
        design = np.column_stack((scale[:, None] * x, scale))
        gram += design.T @ design
        if standardize:
            feature_gram += x.T @ x
            feature_sum += x.sum(0)
        for horizon, values in future.items():
            residual = values.ravel() - mean
            cross[horizon] += design.T @ residual
            target_sq[horizon] += residual @ residual
        if stop in endpoints:
            horizon = endpoints[stop]
            n = stop * series.shape[1]
            covariance = None
            if standardize:
                location = feature_sum / n
                covariance = feature_gram / n - np.outer(location, location)
            moments[horizon] = (gram / n, cross[horizon] / n, target_sq[horizon] / n, covariance)
    return moments


def test_losses(series, weights):
    losses = {horizon: [] for horizon in HORIZONS}
    channels = series.shape[1]
    for _, x, mean, scale, future in scan_batches(series):
        for horizon, values in future.items():
            coefficients = weights[horizon]
            predicted = mean[:, None] + scale[:, None] * (x @ coefficients[:-1] + coefficients[-1])
            error = predicted - values.reshape(-1, 1)
            losses[horizon].append((error.reshape(-1, channels, coefficients.shape[1]) ** 2).mean(1))
    return {horizon: np.concatenate(values) for horizon, values in losses.items()}


def scan_dataset(name, mappings):
    started = perf_counter()
    (train_series, val_series, test_series), path, checksum = load_series(name)
    train, val = split_moments(train_series, standardize=True), split_moments(val_series)
    tuning, coefficients, grid = {}, {}, []
    for horizon in HORIZONS:
        tuning[horizon] = {}
        weights = []
        for tokenizer, mapping in mappings.items():
            selection, weight, _, candidates = select_ridge(train[horizon], val[horizon], mapping, tokenizer)
            tuning[horizon][tokenizer] = selection
            weights.append(weight)
            grid.extend({"dataset": name, "horizon": horizon, **row} for row in candidates)
        coefficients[horizon] = np.column_stack(weights)
    losses = test_losses(test_series, coefficients)
    counts = [window_counts(series) for series in (train_series, val_series, test_series)]
    results = []
    for horizon in HORIZONS:
        patch, timeft = losses[horizon].T
        if len(patch) != counts[2][horizon] or not np.isfinite(losses[horizon]).all():
            raise ValueError(f"Invalid test losses for {name} at H={horizon}")
        gap = timeft - patch
        block = LENGTH + horizon
        lower, upper = paired_interval(gap, np.ones(len(gap), dtype=bool), block=block)
        val_patch = tuning[horizon]["patch20"]["validation_dc_mse"]
        val_timeft = tuning[horizon]["timeft_raw"]["validation_dc_mse"]
        results.append({
            "dataset": name, "horizon": horizon, "val_patch20": val_patch, "val_timeft_raw": val_timeft,
            "test_patch20": patch.mean(), "test_timeft_raw": timeft.mean(),
            "test_gap_timeft_minus_patch20": gap.mean(), "ci95_lower": lower, "ci95_upper": upper,
            "timeft_val_win_test_loss": val_timeft < val_patch and gap.mean() > 0,
            "train_origins": counts[0][horizon], "val_origins": counts[1][horizon], "test_origins": counts[2][horizon],
            "channels": test_series.shape[1], "block": block, "source": path, "sha256": checksum,
            **{f"{model}_{key}": selection[key] for model, selection in tuning[horizon].items()
               for key in ("alpha", "standardized", "alpha_at_boundary")},
        })
    print(f"{name}: {test_series.shape[1]} channels, test origins {counts[2]}, {perf_counter() - started:.1f}s", flush=True)
    return results, grid


def raw_token_maps():
    patch = PatchEmbedding(512, 16, 16, 0, 0)
    timeft = TimeFTEmbedding(SimpleNamespace(seq_len=LENGTH, patch_len=20, stride=TIMEFT_STRIDE,
                                             d_model=512, dropout=0))
    return {
        "patch20": token_map(patch.tokenize, LENGTH, (20, 16))[0],
        "timeft_raw": token_map(timeft.tokenize, LENGTH, (20, 21, 17))[0],
    }


def main(datasets, output, threads):
    torch.set_num_threads(threads)
    mappings = raw_token_maps()
    output.mkdir(parents=True, exist_ok=True)
    results, grid = [], []
    for name in datasets:
        print(f"Scanning {name} at H={HORIZONS}", flush=True)
        rows, candidates = scan_dataset(name, mappings)
        results.extend(rows)
        grid.extend(candidates)
        pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)
        pd.DataFrame(grid).to_csv(output / "ridge_grid.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--output", type=Path, default=Path("results/lr_schedule/tokenizer_scan"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    main(args.datasets, args.output, args.threads)
