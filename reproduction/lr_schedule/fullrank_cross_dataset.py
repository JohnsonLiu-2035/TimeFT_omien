"""Check and score the matched TimeFT full-rank runs on three ETT datasets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from reproduction.lr_schedule.analyze import paired_interval, read_json, window_metrics
from reproduction.lr_schedule.fullrank_e2e import geometry


DATASETS = ("ETTh1", "ETTh2", "ETTm2")
OUTPUT = Path("results/lr_schedule/fullrank_cross_dataset")
REUSED = Path("results/lr_schedule/formal/ETTh1")
GPU = "NVIDIA GeForce RTX 3090"


def baseline_root(output, dataset):
    return REUSED if dataset == "ETTh1" else output / "formal" / dataset


def preflight(output, dataset):
    geometry(output / "preflight" / dataset,
             {"timeft_fullrank": (baseline_root(output, dataset), "timeft")})


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(output):
    datasets = {}
    for dataset in DATASETS:
        trained = output / "formal" / dataset
        baseline = baseline_root(output, dataset)
        data = read_json(trained / "data.json")
        if data != read_json(baseline / "data.json"):
            raise ValueError(f"{dataset}: different data or scaling")
        manifest = dict((name, checksum) for checksum, name in
                        (line.split() for line in (trained / "paired-inputs.sha256").read_text("utf-8").splitlines()))
        for name in ("history.npy", "true.npy", "target_row.npy", "target_time.npy"):
            if dataset == "ETTh1" and digest(baseline / name) != manifest[name]:
                raise ValueError(f"{dataset}: {name} differs from the reused control")
            if name != "history.npy" and digest(trained / name) != manifest[name]:
                raise ValueError(f"{dataset}: stored {name} differs from training")
        truth = np.load(trained / "true.npy", mmap_mode="r")
        models, errors, configs = {}, {}, {}
        for variant, root in (("timeft", baseline), ("timeft_fullrank", trained)):
            path = root / variant
            config, summary = read_json(path / "config.json"), read_json(path / "summary.json")
            for key, expected in {"gpu": GPU, "seed": 2021, "lradj": "cosine", "patience": 5,
                                  "tokens": 20, "head_in_features": 10240, "seq_len": 320, "pred_len": 96,
                                  "input_sha256": data["sha256"]}.items():
                if config[key] != expected:
                    raise ValueError(f"{dataset}/{variant}: unexpected {key}={config[key]}")
            metrics = window_metrics(np.load(path / "pred.npy", mmap_mode="r"), truth)
            errors[variant] = metrics
            means = {metric: float(metrics[metric].mean()) for metric in ("mse", "dc", "shape")}
            np.testing.assert_allclose(means["mse"], summary["mse"], atol=1e-12, rtol=0)
            models[variant] = {**means, "best": summary["best_epoch"], "stop": summary["epochs"],
                               "train_seconds": summary["train_wall_seconds"]}
            configs[variant] = config
        diagnostics = read_json(output / "preflight" / dataset / "geometry.json")["timeft_fullrank"]
        if diagnostics["encoder_initial_sha256"] != configs["timeft"]["encoder_initial_sha256"] or any(
            configs["timeft"][key] != configs["timeft_fullrank"][key] for key in ("encoder_initial_sha256", "windows")
        ):
            raise ValueError(f"{dataset}: initialization or splits differ")
        if diagnostics["rank"] != 320 or not np.isclose(diagnostics["imaginary_scale"], .017677669529663688):
            raise ValueError(f"{dataset}: unexpected full-rank tokenizer")
        pairs = {}
        for metric in ("mse", "dc"):
            delta = errors["timeft_fullrank"][metric] - errors["timeft"][metric]
            pairs[metric] = {"difference": float(delta.mean()),
                             "interval_95": paired_interval(delta, np.ones(len(delta), dtype=bool)).tolist()}
        datasets[dataset] = {"reused_timeft": dataset == "ETTh1", "test_origins": len(truth),
                             "geometry": diagnostics, "models": models, "fullrank_minus_timeft": pairs}
    result = {"new_training_runs": 5, "bootstrap_block": 416, "bootstrap_replicates": 2000, "datasets": datasets}
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (output / "metrics.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("geometry", "compare"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.stage == "geometry":
        if args.dataset is None:
            parser.error("geometry requires --dataset")
        preflight(args.output, args.dataset)
    else:
        compare(args.output)
