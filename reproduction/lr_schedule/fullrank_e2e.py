"""Verify full-rank token maps and score the two Weather cosine E2E interventions."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from reproduction.lr_schedule.analyze import paired_interval, read_json, window_metrics


OUTPUT = Path("results/lr_schedule/fullrank_e2e")
COSINE = Path("results/lr_schedule/formal/Weather")
PATCH = Path("results/lr_schedule/tokenizer_test/formal/Weather")
VARIANTS = {"timeft_fullrank": (COSINE, "timeft"), "freq_compact": (PATCH, "patch20")}


def geometry(output, variants=VARIANTS):
    import torch

    from reproduction.lr_schedule.tokenizer_geometry import column_space
    from reproduction.lr_schedule.tokenizer_test import token_map
    from reproduction.table5.model import PairedPatchTST

    torch.set_num_threads(4)
    diagnostics = {}
    for name, (root, control_name) in variants.items():
        config = read_json(root / control_name / "config.json")
        args = SimpleNamespace(**config)
        torch.manual_seed(args.seed)
        baseline = PairedPatchTST(args, control_name)
        torch.manual_seed(args.seed)
        model = PairedPatchTST(args, name)
        digest = hashlib.sha256()
        for parameter in model.encoder.state_dict().values():
            digest.update(parameter.detach().numpy().tobytes())
        if digest.hexdigest() != config["encoder_initial_sha256"]:
            raise ValueError(f"{name}: encoder initialization differs from the control")
        for key, value in model.head.state_dict().items():
            torch.testing.assert_close(value, baseline.head.state_dict()[key], atol=0, rtol=0)
        embedding = model.patch_embedding
        if name == "timeft_fullrank":
            raw, shape = embedding.raw_tokens, (20, 376)
            original = baseline.patch_embedding.projection
            torch.testing.assert_close(embedding.projection.weight[:, :357], original.weight, atol=0, rtol=0)
            torch.testing.assert_close(embedding.projection.bias, original.bias, atol=0, rtol=0)
            if torch.count_nonzero(embedding.projection.weight[:, 357:]):
                raise ValueError("The added projection weights must start at zero")
        else:
            raw, shape = embedding.tokenize, (20, 16)
            torch.testing.assert_close(embedding.value_embedding.weight,
                                       baseline.patch_embedding.value_embedding.weight, atol=0, rtol=0)
        mapping, reconstruction = token_map(raw, args.seq_len, shape)
        _, metrics = column_space(mapping)
        condition = metrics["condition_number"]
        valid_condition = condition is not None and (condition < 3 if name == "timeft_fullrank"
                                                     else np.isclose(condition, 1, atol=1e-12, rtol=0))
        if metrics["rank"] != 320 or not valid_condition or model.head.linear.in_features != 10240:
            raise ValueError(f"{name}: failed geometry check: {metrics}")
        parameters = sum(p.numel() for p in model.parameters())
        expected = config["parameters"] + (19 * args.d_model if name == "timeft_fullrank" else 0)
        if parameters != expected:
            raise ValueError(f"{name}: unexpected parameter count {parameters}, expected {expected}")
        diagnostics[name] = {**metrics, "token_shape": shape, "linear_map_max_abs_error": reconstruction,
                             "encoder_initial_sha256": digest.hexdigest(), "head_width": model.head.linear.in_features,
                             "parameters": parameters}
        if name == "timeft_fullrank":
            diagnostics[name]["imaginary_scale"] = embedding.imag_scale
    output.mkdir(parents=True, exist_ok=True)
    (output / "geometry.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(diagnostics, indent=2), flush=True)


def compare(output):
    trained = output / "formal/Weather"
    manifest = output / "paired-inputs.sha256"
    paired_hashes = {}
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            checksum, name = line.split()
            paired_hashes[name] = checksum
    for name in ("history.npy", "true.npy", "target_row.npy", "target_time.npy"):
        if name not in paired_hashes:
            with (trained / name).open("rb") as stream:
                paired_hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        with (COSINE / name).open("rb") as stream:
            if paired_hashes[name] != hashlib.file_digest(stream, "sha256").hexdigest():
                raise ValueError(f"New runs and cosine controls differ on {name}")
    if read_json(COSINE / "data.json") != read_json(trained / "data.json"):
        raise ValueError("New runs and cosine controls use different data scales")
    truth = np.load(COSINE / "true.npy", mmap_mode="r")
    for name in ("target_row.npy", "true.npy", "target_time.npy"):
        np.testing.assert_array_equal(np.load(COSINE / name, mmap_mode="r"), np.load(PATCH / name, mmap_mode="r"))
    paths = {"patch20": PATCH / "patch20", "timeft": COSINE / "timeft",
             **{name: trained / name for name in VARIANTS}}
    results, losses = {}, {}
    diagnostics = read_json(output / "geometry.json")
    for name, path in paths.items():
        config, summary = read_json(path / "config.json"), read_json(path / "summary.json")
        if name in diagnostics:
            for key in ("parameters", "encoder_initial_sha256"):
                if config[key] != diagnostics[name][key]:
                    raise ValueError(f"{name}: training differs from preflight for {key}")
            if (config["tokens"], config["head_in_features"], config["gpu"]) != (20, 10240, "NVIDIA GeForce RTX 3090"):
                raise ValueError(f"{name}: unexpected training configuration")
        metrics = window_metrics(np.load(path / "pred.npy", mmap_mode="r"), truth)
        losses[name] = metrics["dc"]
        means = {k: float(metrics[k].mean()) for k in ("mse", "dc", "shape")}
        np.testing.assert_allclose(means["mse"], summary["mse"], rtol=0, atol=1e-12)
        epochs = pd.read_csv(path / "epochs.csv").set_index("epoch")
        points = epochs.loc[[1, summary["best_epoch"], summary["epochs"]]]
        results[name] = {**means, "parameters": config["parameters"], "best": summary["best_epoch"],
                         "stop": summary["epochs"], "train_seconds": summary["train_wall_seconds"],
                         "train_loss_first_best_stop": points["train_mse"].tolist(),
                         "val_loss_first_best_stop": points["val_batch_mean_mse"].tolist()}
    contrasts = {}
    for name, control in [(variant, base) for variant in VARIANTS for base in ("timeft", "patch20")] + [
        ("freq_compact", "timeft_fullrank"), ("timeft", "patch20")
    ]:
        delta = losses[name] - losses[control]
        contrasts[f"{name}_minus_{control}"] = {"difference": float(delta.mean()), "interval_95":
                                               paired_interval(delta, np.ones(len(delta), dtype=bool)).tolist()}
    report = {"test_origins": len(truth), "bootstrap_block": 416, "bootstrap_replicates": 2000,
              "geometry": diagnostics, "models": results, "dc_pairs": contrasts}
    document = json.dumps(report, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(document + "\n", encoding="utf-8")
    print(document)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("geometry", "compare"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    (geometry if args.stage == "geometry" else compare)(args.output)
