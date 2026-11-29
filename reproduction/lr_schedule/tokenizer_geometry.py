"""Test TimeFT column space, discarded imaginary coefficients, and recent mean with Ridge."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from reproduction.lr_schedule.analyze import paired_interval
from reproduction.lr_schedule.tokenizer_scan import (
    HORIZONS,
    LENGTH,
    SOURCES,
    TIMEFT_STRIDE,
    load_series,
    raw_token_maps,
    split_moments,
    test_losses,
    window_counts,
)
from reproduction.lr_schedule.tokenizer_test import ridge_candidates


def column_space(matrix):
    basis, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    cutoff = singular[0] * max(matrix.shape) * np.finfo(matrix.dtype).eps
    rank = int(np.count_nonzero(singular > cutoff))
    geometry = {
        "shape": list(matrix.shape),
        "rank": rank,
        "rank_tolerance": float(cutoff),
        "condition_number": float(singular[0] / singular[-1]) if rank == LENGTH else None,
        "condition_number_nonzero": float(singular[0] / singular[rank - 1]),
        "condition_number_unthresholded": float(singular[0] / singular[-1]) if singular[-1] else None,
    }
    return basis[:, :rank], geometry


def build_maps():
    raw = raw_token_maps()
    # The even-length input's Nyquist bin has no imaginary part.
    band_width = LENGTH // TIMEFT_STRIDE // 2
    bins = list(range(band_width, LENGTH // 2, band_width))
    eye = torch.eye(LENGTH, dtype=torch.float64)
    imag = (torch.fft.rfft(eye, dim=-1).imag[:, bins] / LENGTH).numpy()
    recent = np.zeros(LENGTH)
    recent[-16:] = 1 / 16
    last = np.zeros(LENGTH)
    last[-1] = 1
    restored = np.column_stack((raw["timeft_raw"], imag))
    _, patch_geometry = column_space(raw["patch20"])
    orth, raw_geometry = column_space(raw["timeft_raw"])
    restored_orth, restored_geometry = column_space(restored)
    if raw_geometry["rank"] != LENGTH - len(bins) or restored_geometry["rank"] != LENGTH:
        raise ValueError(f"Unexpected raw or restored rank: {raw_geometry}, {restored_geometry}")
    np.testing.assert_allclose(orth @ (orth.T @ raw["timeft_raw"]), raw["timeft_raw"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(orth.T @ imag, 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(restored_orth @ restored_orth.T, np.eye(LENGTH), atol=1e-12, rtol=0)

    reconstruction = {}
    for name, target in (("x_319", last), ("last16_mean", recent)):
        residual = target - orth @ (orth.T @ target)
        error_sq = float(residual @ residual)
        reconstruction[name] = {
            "residual_l2": float(np.sqrt(error_sq)),
            "squared_error": error_sq,
            "fraction_squared_norm": error_sq / float(target @ target),
        }
    mappings = {
        **raw,
        "timeft_orth": orth,
        "timeft_restore_imag": restored,
        "timeft_restore_imag_orth": restored_orth,
        "timeft_plus_last16": np.column_stack((raw["timeft_raw"], recent)),
    }
    details = {
        "matrices": {"patch20": patch_geometry, "timeft_raw": raw_geometry, "timeft_restore_imag": restored_geometry},
        "imaginary_bins": bins,
        "imaginary_scale": 1 / LENGTH,
        "minimum_linear_reconstruction_error_from_raw": reconstruction,
    }
    return mappings, details


def scan_dataset(name, mappings):
    started = perf_counter()
    (train_series, val_series, test_series), source, sha256 = load_series(name)
    train, val = split_moments(train_series, standardize=True), split_moments(val_series)
    modes = ("validation_selected", "unstandardized")
    keys = [(mode, tokenizer) for mode in modes for tokenizer in mappings]
    settings, weights, grid = {}, {}, []
    for horizon in HORIZONS:
        settings[horizon] = {}
        for tokenizer, mapping in mappings.items():
            candidates, candidates_grid = ridge_candidates(train[horizon], val[horizon], mapping, tokenizer)
            unstandardized = candidates[0]
            selected = min(candidates, key=lambda candidate: candidate[0]["validation_dc_mse"])
            settings[horizon]["validation_selected", tokenizer] = selected
            settings[horizon]["unstandardized", tokenizer] = unstandardized
            grid.extend({"dataset": name, "horizon": horizon, **row} for row in candidates_grid)
        weights[horizon] = np.column_stack([settings[horizon][key][1] for key in keys])
    losses = test_losses(test_series, weights)
    counts = [window_counts(series) for series in (train_series, val_series, test_series)]
    results, contrasts = [], []
    variants = [tokenizer for tokenizer in mappings if tokenizer != "patch20"]
    pairs = [(tokenizer, "patch20") for tokenizer in variants] + [
        ("timeft_orth", "timeft_raw"),
        ("timeft_restore_imag", "timeft_raw"),
        ("timeft_restore_imag_orth", "timeft_orth"),
        ("timeft_plus_last16", "timeft_raw"),
    ]
    for horizon in HORIZONS:
        sample = losses[horizon]
        if len(sample) != counts[2][horizon] or not np.isfinite(sample).all():
            raise ValueError(f"Invalid test losses for {name} at H={horizon}")
        columns = dict(zip(keys, sample.T))
        for mode in modes:
            for tokenizer, mapping in mappings.items():
                key = (mode, tokenizer)
                results.append({
                    "dataset": name, "horizon": horizon, "selection": mode,
                    "tokenizer": tokenizer, "features": mapping.shape[1],
                    **settings[horizon][key][0], "test_dc_mse": columns[key].mean(),
                    "train_origins": counts[0][horizon], "val_origins": counts[1][horizon],
                    "test_origins": counts[2][horizon], "channels": test_series.shape[1],
                    "source": source, "sha256": sha256,
                })
            for tokenizer, reference in pairs:
                key, base = (mode, tokenizer), (mode, reference)
                gap = columns[key] - columns[base]
                block = LENGTH + horizon
                lower, upper = paired_interval(gap, np.ones(len(gap), dtype=bool), block=block)
                contrasts.append({
                    "dataset": name, "horizon": horizon, "selection": mode,
                    "tokenizer": tokenizer, "reference": reference,
                    "val_gap": settings[horizon][key][0]["validation_dc_mse"] - settings[horizon][base][0]["validation_dc_mse"],
                    "test_gap": gap.mean(), "ci95_lower": lower, "ci95_upper": upper, "block": block,
                })
    print(f"{name}: {perf_counter() - started:.1f}s", flush=True)
    return results, contrasts, grid


def main(args):
    torch.set_num_threads(args.threads)
    mappings, geometry = build_maps()
    args.output.mkdir(parents=True, exist_ok=True)
    report = json.dumps(geometry, indent=2, allow_nan=False)
    (args.output / "geometry.json").write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)
    if args.geometry_only:
        return
    results, contrasts, grid = [], [], []
    for name in args.datasets:
        print(f"Scanning {name} at H={HORIZONS}", flush=True)
        rows, pairs, candidates = scan_dataset(name, mappings)
        results.extend(rows)
        contrasts.extend(pairs)
        grid.extend(candidates)
        pd.DataFrame(results).to_csv(args.output / "metrics.csv", index=False)
        pd.DataFrame(contrasts).to_csv(args.output / "contrasts.csv", index=False)
        pd.DataFrame(grid).to_csv(args.output / "ridge_grid.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--output", type=Path, default=Path("results/lr_schedule/tokenizer_geometry"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--geometry-only", action="store_true")
    main(parser.parse_args())
