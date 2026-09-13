# run_experiments.py

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import wandb
import yaml

from torch.utils.data import DataLoader

from .data.dataloader import GPPDataset
from .model.model import GPPModel


# ==============================================================
# Reproducibility
# ==============================================================


def seed_everything(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ==============================================================
# Device
# ==============================================================


def get_device(config):

    if not torch.cuda.is_available():

        return torch.device("cpu")

    gpu = int(config.training.gpu_device)

    return torch.device(f"cuda:{gpu}")


# ==============================================================
# Loss
# ==============================================================


def masked_mse(
    prediction,
    target,
):

    mask = torch.isfinite(target) & torch.isfinite(prediction)

    if not mask.any():

        return torch.tensor(
            0.0,
            device=prediction.device,
            requires_grad=True,
        )

    return ((prediction[mask] - target[mask]) ** 2).mean()


# ==============================================================
# Metrics
# ==============================================================


def compute_metrics(
    predictions,
    targets,
):

    predictions = np.asarray(predictions)

    targets = np.asarray(targets)

    mask = np.isfinite(predictions) & np.isfinite(targets)

    predictions = predictions[mask]

    targets = targets[mask]

    if len(targets) == 0:

        return {
            "rmse": np.nan,
            "mae": np.nan,
            "bias": np.nan,
            "r2": np.nan,
            "n": 0,
        }

    error = predictions - targets

    mse = np.mean(error**2)

    mae = np.mean(np.abs(error))

    bias = np.mean(error)

    ss_res = np.sum(error**2)

    ss_tot = np.sum((targets - targets.mean()) ** 2)

    if ss_tot > 0:

        r2 = 1.0 - ss_res / ss_tot

    else:

        r2 = np.nan

    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(mae),
        "bias": float(bias),
        "r2": float(r2),
        "n": int(len(targets)),
    }


# ==============================================================
# DataLoader
# ==============================================================


def make_loader(
    dataset,
    config,
    shuffle,
):

    return DataLoader(
        dataset,
        batch_size=int(config.training.batch_size),
        shuffle=shuffle,
        num_workers=int(config.training.num_workers),
        pin_memory=True,
        persistent_workers=(int(config.training.num_workers) > 0),
    )


# ==============================================================
# Training
# ==============================================================


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    config,
):

    model.train()

    total_loss = 0.0

    total_samples = 0

    for batch in loader:

        batch = {
            key: (
                value.to(
                    device,
                    non_blocking=True,
                )
                if torch.is_tensor(value)
                else value
            )
            for key, value in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)

        prediction = model(batch)

        target = batch["target"]

        loss = masked_mse(
            prediction,
            target,
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            float(config.training.gradient_clip_val),
        )

        optimizer.step()

        batch_size = target.shape[0]

        total_loss += loss.item() * batch_size

        total_samples += batch_size

    if total_samples == 0:

        return np.nan

    return total_loss / total_samples


# ==============================================================
# Evaluation
# ==============================================================


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
):

    model.eval()

    all_predictions = []

    all_targets = []

    all_sites = []

    all_origins = []

    for batch in loader:

        batch_device = {
            key: (
                value.to(
                    device,
                    non_blocking=True,
                )
                if torch.is_tensor(value)
                else value
            )
            for key, value in batch.items()
        }

        prediction = model(batch_device)

        target = batch_device["target"]

        all_predictions.append(prediction.cpu().numpy())

        all_targets.append(target.cpu().numpy())

        all_sites.append(batch["site_idx"].cpu().numpy())

        all_origins.append(batch["forecast_origin"].cpu().numpy())

    predictions = np.concatenate(
        all_predictions,
        axis=0,
    )

    targets = np.concatenate(
        all_targets,
        axis=0,
    )

    site_indices = np.concatenate(
        all_sites,
        axis=0,
    )

    origins = np.concatenate(
        all_origins,
        axis=0,
    )

    metrics = compute_metrics(
        predictions,
        targets,
    )

    return {
        "metrics": metrics,
        "predictions": predictions,
        "targets": targets,
        "site_indices": site_indices,
        "origins": origins,
    }


# ==============================================================
# Save predictions
# ==============================================================


def save_predictions(
    result,
    output_path,
):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        predictions=result["predictions"],
        targets=result["targets"],
        site_indices=result["site_indices"],
        origins=result["origins"],
    )


# ==============================================================
# Build model
# ==============================================================


def build_model(
    config,
    experiment_name,
    device,
):

    model = GPPModel(
        config,
        experiment_name,
    )

    return model.to(device)


# ==============================================================
# One fold
# ==============================================================


def run_fold(
    config,
    experiment_name,
    fold,
    device,
    output_root,
):

    run_name = f"{experiment_name}" f"_spatial_fold_{fold}"

    run = wandb.init(
        project=str(config.wandb.project),
        name=run_name,
        config={
            "experiment": experiment_name,
            "spatial_fold": fold,
            "n_spatial_folds": int(config.dataset.spatial_cv.n_folds),
            "context_days": int(config.dataset.context_days),
            "prediction_days": int(config.dataset.prediction_days),
            "stride_days": int(config.dataset.stride_days),
            "history_features": list(
                config.experiments[experiment_name].history_features
            ),
        },
        reinit=True,
    )

    # ----------------------------------------------------------
    # Datasets
    # ----------------------------------------------------------

    train_dataset = GPPDataset(
        config=config,
        split="train",
        experiment_name=experiment_name,
        spatial_fold=fold,
    )

    validation_dataset = GPPDataset(
        config=config,
        split="temporal_validation",
        experiment_name=experiment_name,
        spatial_fold=fold,
    )

    temporal_test_dataset = GPPDataset(
        config=config,
        split="temporal_test",
        experiment_name=experiment_name,
        spatial_fold=fold,
    )

    spatial_test_dataset = GPPDataset(
        config=config,
        split="spatial_test",
        experiment_name=experiment_name,
        spatial_fold=fold,
    )

    # ----------------------------------------------------------
    # Loaders
    # ----------------------------------------------------------

    train_loader = make_loader(
        train_dataset,
        config,
        shuffle=True,
    )

    validation_loader = make_loader(
        validation_dataset,
        config,
        shuffle=False,
    )

    temporal_test_loader = make_loader(
        temporal_test_dataset,
        config,
        shuffle=False,
    )

    spatial_test_loader = make_loader(
        spatial_test_dataset,
        config,
        shuffle=False,
    )

    # ----------------------------------------------------------
    # Model
    # ----------------------------------------------------------

    model = build_model(
        config,
        experiment_name,
        device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.training.lr),
        weight_decay=float(config.training.weight_decay),
    )

    # ----------------------------------------------------------
    # Output
    # ----------------------------------------------------------

    fold_dir = Path(output_root) / experiment_name / f"spatial_fold_{fold}"

    fold_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = fold_dir / "best_model.pt"

    # ----------------------------------------------------------
    # Training
    # ----------------------------------------------------------

    best_val_rmse = np.inf

    epochs_without_improvement = 0

    max_epochs = int(config.training.max_epochs)

    patience = int(config.training.patience)

    for epoch in range(
        1,
        max_epochs + 1,
    ):

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            config,
        )

        validation_result = evaluate(
            model,
            validation_loader,
            device,
        )

        val_metrics = validation_result["metrics"]

        val_rmse = val_metrics["rmse"]

        print(
            f"[{experiment_name}] "
            f"fold={fold} "
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.6f} "
            f"val_rmse={val_rmse:.6f}"
        )

        wandb.log(
            {
                "epoch": epoch,
                "train/loss": train_loss,
                "validation/rmse": val_metrics["rmse"],
                "validation/mae": val_metrics["mae"],
                "validation/bias": val_metrics["bias"],
                "validation/r2": val_metrics["r2"],
            },
            step=epoch,
        )

        if val_rmse < best_val_rmse:

            best_val_rmse = val_rmse

            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_rmse": val_rmse,
                    "experiment": experiment_name,
                    "spatial_fold": fold,
                },
                checkpoint_path,
            )

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:

            print("Early stopping.")

            break

    # ----------------------------------------------------------
    # Load best model
    # ----------------------------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    # ----------------------------------------------------------
    # Final temporal test
    # ----------------------------------------------------------

    temporal_result = evaluate(
        model,
        temporal_test_loader,
        device,
    )

    temporal_metrics = temporal_result["metrics"]

    # ----------------------------------------------------------
    # Final spatial test
    # ----------------------------------------------------------

    spatial_result = evaluate(
        model,
        spatial_test_loader,
        device,
    )

    spatial_metrics = spatial_result["metrics"]

    print("\nFINAL RESULTS")

    print(f"experiment={experiment_name}")

    print(f"spatial fold={fold}")

    print("\nTemporal test " "(training sites, 2020-2023):")

    print(
        json.dumps(
            temporal_metrics,
            indent=2,
        )
    )

    print("\nSpatial test " "(held-out sites, all years):")

    print(
        json.dumps(
            spatial_metrics,
            indent=2,
        )
    )

    # ----------------------------------------------------------
    # Save predictions
    # ----------------------------------------------------------

    save_predictions(
        temporal_result,
        fold_dir / "temporal_test_predictions.npz",
    )

    save_predictions(
        spatial_result,
        fold_dir / "spatial_test_predictions.npz",
    )

    # ----------------------------------------------------------
    # W&B final metrics
    # ----------------------------------------------------------

    wandb.log(
        {
            "final/temporal_rmse": temporal_metrics["rmse"],
            "final/temporal_mae": temporal_metrics["mae"],
            "final/temporal_bias": temporal_metrics["bias"],
            "final/temporal_r2": temporal_metrics["r2"],
            "final/spatial_rmse": spatial_metrics["rmse"],
            "final/spatial_mae": spatial_metrics["mae"],
            "final/spatial_bias": spatial_metrics["bias"],
            "final/spatial_r2": spatial_metrics["r2"],
        }
    )

    wandb.finish()

    return {
        "experiment": experiment_name,
        "fold": fold,
        "temporal": temporal_metrics,
        "spatial": spatial_metrics,
    }


# ==============================================================
# Main
# ==============================================================


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    args = parser.parse_args()

    # ----------------------------------------------------------
    # Config
    # ----------------------------------------------------------

    with open(
        args.config,
        "r",
    ) as f:

        config = yaml.safe_load(f)

    # ----------------------------------------------------------
    # Convert dict to attribute-access object
    # ----------------------------------------------------------

    class ConfigDict(dict):

        __getattr__ = dict.__getitem__

        def __setattr__(
            self,
            key,
            value,
        ):

            self[key] = value

    def recursive_config(
        value,
    ):

        if isinstance(
            value,
            dict,
        ):

            return ConfigDict(
                {key: recursive_config(val) for key, val in value.items()}
            )

        if isinstance(
            value,
            list,
        ):

            return [recursive_config(val) for val in value]

        return value

    config = recursive_config(config)

    # ----------------------------------------------------------
    # Seed
    # ----------------------------------------------------------

    seed_everything(int(config.training.seed))

    # ----------------------------------------------------------
    # Device
    # ----------------------------------------------------------

    device = get_device(config)

    print(f"Using device: {device}")

    # ----------------------------------------------------------
    # Output
    # ----------------------------------------------------------

    output_root = config.output.directory

    # ----------------------------------------------------------
    # Spatial CV
    # ----------------------------------------------------------

    n_folds = int(config.dataset.spatial_cv.n_folds)

    # ----------------------------------------------------------
    # Experiments
    # ----------------------------------------------------------

    experiment_names = list(config.experiments.keys())

    all_results = []

    for experiment_name in experiment_names:

        print("\n" + "=" * 80)

        print(f"EXPERIMENT: " f"{experiment_name}")

        print("=" * 80)

        for fold in range(n_folds):

            print("\n" + "#" * 80)

            print(f"EXPERIMENT=" f"{experiment_name} " f"FOLD={fold}")

            print("#" * 80)

            result = run_fold(
                config=config,
                experiment_name=(experiment_name),
                fold=fold,
                device=device,
                output_root=(output_root),
            )

            all_results.append(result)

    # ----------------------------------------------------------
    # Aggregate results
    # ----------------------------------------------------------

    aggregate_dir = Path(output_root) / "aggregate"

    aggregate_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        aggregate_dir / "results.json",
        "w",
    ) as f:

        json.dump(
            all_results,
            f,
            indent=2,
        )

    # ----------------------------------------------------------
    # Print summary
    # ----------------------------------------------------------

    print("\n" + "=" * 80)

    print("AGGREGATED RESULTS")

    print("=" * 80)

    for experiment_name in experiment_names:

        experiment_results = [
            result for result in all_results if result["experiment"] == experiment_name
        ]

        temporal_rmse = [result["temporal"]["rmse"] for result in experiment_results]

        spatial_rmse = [result["spatial"]["rmse"] for result in experiment_results]

        print(f"\n{experiment_name}")

        print("Temporal test " "(2020-2023):")

        print(f"  mean RMSE = " f"{np.nanmean(temporal_rmse):.6f}")

        print(f"  std RMSE  = " f"{np.nanstd(temporal_rmse):.6f}")

        print("Spatial test " "(all years):")

        print(f"  mean RMSE = " f"{np.nanmean(spatial_rmse):.6f}")

        print(f"  std RMSE  = " f"{np.nanstd(spatial_rmse):.6f}")


if __name__ == "__main__":

    main()
