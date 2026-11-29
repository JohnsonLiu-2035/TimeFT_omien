"""Fit raw-token Weather DC probes or compare them and PatchTST-20tok to cosine controls."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from reproduction.lr_schedule.analyze import paired_interval, read_json, window_metrics


COSINE = Path("results/lr_schedule/formal/Weather")
OUTPUT = Path("results/lr_schedule/tokenizer_test")
DATA = Path("results/attribution/data")
ALPHAS = np.logspace(-8, 8, 33)


def history_dc(history, length):
    history = history.float()
    mean = history.mean(1, keepdim=True)
    centered = history - mean
    scale = (centered.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
    normalized = (centered / scale).transpose(1, 2).reshape(-1, length)
    return normalized.double().numpy(), mean.flatten().double().numpy(), scale.flatten().double().numpy()


def batch_dc(dataset, length, horizon):
    from torch.utils.data import DataLoader

    for history, target, _, _ in DataLoader(dataset, batch_size=256):
        future = target[:, -horizon:].float().double().mean(1)
        yield (*history_dc(history, length), future.numpy())


def token_map(tokenize, length, expected_shape):
    import torch

    with torch.inference_mode():
        identity = torch.eye(length, dtype=torch.float64)[:, None, :]
        raw = tokenize(identity)
        if raw.shape != (length, 1, *expected_shape):
            raise ValueError(f"Unexpected raw token shape {raw.shape}")
        mapping = raw.reshape(length, -1)
        examples = torch.randn(8, length, dtype=identity.dtype, generator=torch.Generator().manual_seed(2021))
        direct = tokenize(examples[:, None, :]).reshape(len(examples), -1)
        reconstructed = examples @ mapping
        torch.testing.assert_close(direct, reconstructed, atol=1e-12, rtol=1e-12)
        return mapping.numpy(), (direct - reconstructed).abs().max().item()


def moments(batches, length, standardize=False):
    # Multiply by the history scale so that fitting and validation use the
    # same DC MSE as the de-normalized neural forecasts.
    gram = np.zeros((length + 1, length + 1))
    cross = np.zeros(length + 1)
    sum_target_sq = 0.0
    observations = 0
    if standardize:
        feature_gram, feature_sum = np.zeros((length, length)), np.zeros(length)
    for x, mean, scale, future in batches:
        design = np.column_stack((scale[:, None] * x, scale))
        target = future.ravel() - mean
        gram += design.T @ design
        cross += design.T @ target
        sum_target_sq += target @ target
        observations += len(target)
        if standardize:
            feature_gram += x.T @ x
            feature_sum += x.sum(0)
    if not observations:
        raise ValueError("Empty Ridge split")
    covariance = None
    if standardize:
        feature_mean = feature_sum / observations
        covariance = feature_gram / observations - np.outer(feature_mean, feature_mean)
    return gram / observations, cross / observations, sum_target_sq / observations, covariance


def ridge_path(train, mapping, standardized):
    gram, cross, _, covariance = train
    if standardized:
        variances = np.maximum(((covariance @ mapping) * mapping).sum(0), 0)
        scales = np.sqrt(variances)
        mapping = mapping / np.where(scales > 1e-12, scales, 1)

    # If the raw token map is A, Ridge on xA is equivalent to Ridge on xB
    # for BBᵀ = AAᵀ. This preserves the feature penalty with a 320-wide solve.
    values, vectors = np.linalg.eigh(mapping @ mapping.T)
    compressed = vectors * np.sqrt(np.maximum(values, 0))
    intercept_column = gram[:-1, -1]
    intercept_norm = gram[-1, -1]
    centered_gram = gram[:-1, :-1] - np.outer(intercept_column, intercept_column) / intercept_norm
    centered_cross = cross[:-1] - intercept_column * cross[-1] / intercept_norm
    values, vectors = np.linalg.eigh(compressed.T @ centered_gram @ compressed)
    rhs = vectors.T @ (compressed.T @ centered_cross)
    weights = (compressed @ vectors) @ (rhs[:, None] / (np.maximum(values, 0)[:, None] + ALPHAS))
    intercept = (cross[-1] - intercept_column @ weights) / intercept_norm
    return np.vstack((weights, intercept))


def dc_loss(stats, weights):
    gram, cross, target_sq, _ = stats
    return (weights * (gram @ weights)).sum(0) - 2 * (cross @ weights) + target_sq


def ridge_candidates(train, val, mapping, name):
    candidates, grid = [], []
    for standardized in (False, True):
        weights = ridge_path(train, mapping, standardized)
        losses = dc_loss(val, weights)
        if not np.isfinite(losses).all():
            raise ValueError(f"Nonfinite validation loss for {name}")
        index = int(losses.argmin())
        tuning = {"standardized": standardized, "alpha": float(ALPHAS[index]),
                  "validation_dc_mse": float(losses[index]), "alpha_at_boundary": index in (0, len(ALPHAS) - 1)}
        candidates.append((tuning, weights[:, index]))
        grid.extend({"tokenizer": name, "standardized": standardized, "alpha": alpha, "validation_dc_mse": loss}
                    for alpha, loss in zip(ALPHAS, losses))
    return candidates, grid


def select_ridge(train, val, mapping, name):
    candidates, grid = ridge_candidates(train, val, mapping, name)
    best, weights = min(candidates, key=lambda candidate: candidate[0]["validation_dc_mse"])
    return best, weights, [item[0] for item in candidates], grid


def probe(cosine, output, data):
    import torch

    from data_provider.data_factory import data_dict
    from layers.Embed import PatchEmbedding
    from reproduction.table5.model import TimeFTEmbedding
    from reproduction.table5.train import DATASETS

    started = perf_counter()
    torch.set_num_threads(4)
    training = output / "formal/Weather"
    patch_config = read_json(training / "patch20/config.json")
    timeft_config = read_json(cosine / "timeft/config.json")
    baseline_data = read_json(cosine / "data.json")
    key, relative_path, frequency, channels, first_test_row = DATASETS["Weather"]
    path = data / relative_path
    with path.open("rb") as stream:
        data_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if data_sha != baseline_data["sha256"] or data_sha != patch_config["input_sha256"]:
        raise ValueError("Probe dataset differs from the cosine control")

    patch_args = SimpleNamespace(**patch_config)
    timeft_args = SimpleNamespace(**timeft_config)
    length, horizon = patch_args.seq_len, patch_args.pred_len
    splits = {
        name: data_dict[key](args=patch_args, root_path=str(path.parent), data_path=path.name, flag=name,
                             size=[length, patch_args.label_len, horizon], features="M", target="OT",
                             timeenc=1, freq=frequency)
        for name in ("train", "val", "test")
    }
    counts = {name: len(split) for name, split in splits.items()}
    if counts != patch_config["windows"] or counts != timeft_config["windows"]:
        raise ValueError(f"Unexpected probe split sizes {counts}")
    np.testing.assert_array_equal(splits["train"].scaler.mean_, baseline_data["scale_mean"])
    np.testing.assert_array_equal(splits["train"].scaler.scale_, baseline_data["scale_std"])

    patch = PatchEmbedding(patch_args.d_model, patch_args.patch_len, patch_args.stride,
                           patch_args.patch_padding, patch_args.dropout)
    tokenizers = {"patch20": (patch.tokenize, (20, 16)),
                  "timeft": (TimeFTEmbedding(timeft_args).tokenize, (20, 21, 17))}
    train = moments(batch_dc(splits["train"], length, horizon), length, standardize=True)
    val = moments(batch_dc(splits["val"], length, horizon), length)
    rows, selected, fit = [], {}, {}
    for name, (tokenize, shape) in tokenizers.items():
        mapping, max_error = token_map(tokenize, length, shape)
        best, selected[name], options, grid = select_ridge(train, val, mapping, name)
        rows.extend(grid)
        fit[name] = {"raw_token_shape": [shape[0], int(np.prod(shape[1:]))], "features": mapping.shape[1],
                     "linear_map_max_abs_error": max_error,
                     "by_standardization": options, **best}
        print(name, json.dumps(fit[name]), flush=True)

    targets, estimates = [], {name: [] for name in selected}
    for history, mean, scale, future in batch_dc(splits["test"], length, horizon):
        targets.append(future)
        for name, weights in selected.items():
            prediction = mean + scale * (history @ weights[:-1] + weights[-1])
            estimates[name].append(prediction.reshape(-1, channels))
    truth = np.concatenate(targets)
    target_rows = first_test_row + np.arange(counts["test"])
    np.testing.assert_array_equal(np.load(training / "target_row.npy"), target_rows)
    neural_truth = np.load(training / "true.npy", mmap_mode="r")
    np.testing.assert_allclose(truth, neural_truth.mean(1, dtype=np.float64), rtol=0, atol=1e-12)
    np.savez_compressed(output / "ridge_dc.npz", truth=truth, target_row=target_rows,
                        **{name: np.concatenate(values) for name, values in estimates.items()})
    with (output / "ridge_grid.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    details = {"windows": counts, "channels": channels, "alpha_min": float(ALPHAS[0]), "alpha_max": float(ALPHAS[-1]),
               "alpha_count": len(ALPHAS), "input_sha256": data_sha, "models": fit,
               "wall_seconds": perf_counter() - started}
    (output / "ridge_fit.json").write_text(json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compare(cosine, output):
    training = output / "formal/Weather"
    if read_json(cosine / "data.json") != read_json(training / "data.json"):
        raise ValueError("Different scale, source or channel ordering")
    for file in ("target_row.npy", "target_time.npy", "true.npy"):
        np.testing.assert_array_equal(np.load(cosine / file, mmap_mode="r"), np.load(training / file, mmap_mode="r"))

    def contrast(new, old):
        delta = new - old
        return {"difference": float(delta.mean()),
                "interval_95": paired_interval(delta, np.ones(len(delta), dtype=bool)).tolist()}

    truth = np.load(cosine / "true.npy", mmap_mode="r")
    paths = {"patch": cosine / "patch", "timeft": cosine / "timeft", "patch20": training / "patch20"}
    models, dc = {}, {}
    for name, path in paths.items():
        metrics = window_metrics(np.load(path / "pred.npy", mmap_mode="r"), truth)
        dc[name] = metrics["dc"]
        summary = read_json(path / "summary.json")
        epochs = pd.read_csv(path / "epochs.csv")
        rows = epochs.set_index("epoch")
        losses = rows.loc[[1, summary["best_epoch"], summary["epochs"]], ["train_mse", "val_batch_mean_mse"]]
        models[name] = {**{key: float(metrics[key].mean()) for key in ("mse", "dc", "shape")},
                        "best_epoch": summary["best_epoch"], "stop_epoch": summary["epochs"],
                        "train_seconds": summary["train_wall_seconds"],
                        "train_mse_first_best_last": losses["train_mse"].tolist(),
                        "val_mse_first_best_last": losses["val_batch_mean_mse"].tolist()}
        np.testing.assert_allclose(models[name]["mse"], summary["mse"], rtol=0, atol=1e-12)
    neural_pairs = {"timeft_minus_patch": contrast(dc["timeft"], dc["patch"]),
                    "patch20_minus_patch": contrast(dc["patch20"], dc["patch"]),
                    "patch20_minus_timeft": contrast(dc["patch20"], dc["timeft"])}

    fit = read_json(output / "ridge_fit.json")
    with np.load(output / "ridge_dc.npz") as ridge:
        np.testing.assert_array_equal(ridge["target_row"], np.load(cosine / "target_row.npy"))
        np.testing.assert_allclose(ridge["truth"], truth.mean(1, dtype=np.float64), rtol=0, atol=1e-12)
        probe_dc = {name: ((ridge[name] - ridge["truth"]) ** 2).mean(1) for name in ("patch20", "timeft")}
    for name, loss in probe_dc.items():
        fit["models"][name]["test_dc_mse"] = float(loss.mean())
    fit["timeft_minus_patch20"] = contrast(probe_dc["timeft"], probe_dc["patch20"])
    results = {"test_origins": len(truth), "bootstrap_block": 416, "bootstrap_replicates": 2000,
               "neural_models": models, "neural_dc_pairs": neural_pairs, "ridge": fit}
    (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "compare"))
    parser.add_argument("--cosine", type=Path, default=COSINE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    if args.stage == "probe":
        probe(args.cosine, args.output, args.data)
    else:
        compare(args.cosine, args.output)
