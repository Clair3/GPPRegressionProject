# module.py

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import xarray as xr
from pytorch_lightning import LightningModule
from torchmetrics import R2Score


class QuantileLoss(nn.Module):
    def __init__(self, q=0.5):
        super().__init__()
        self.q = q

    def forward(self, pred, target):
        error = target - pred
        return torch.mean(
            torch.maximum(
                self.q * error,
                (self.q - 1) * error,
            )
        )


class GPPModule(LightningModule):
    """Lightning module for GPP forecasting.

    Assumes two validation/test dataloaders:
        dataloader_idx=0 -> temporal
        dataloader_idx=1 -> spatial

    Designed for single-GPU training/testing.
    """

    SPLITS = ("temporal", "spatial")

    def __init__(self, model, config):
        super().__init__()

        self.model = model
        self.config = config
        self.loss_fn = QuantileLoss(q=0.5)

        self.val_r2 = nn.ModuleDict({split: R2Score() for split in self.SPLITS})

        self.test_r2 = nn.ModuleDict({split: R2Score() for split in self.SPLITS})

        self.test_outputs = {split: [] for split in self.SPLITS}

    def forward(self, batch):
        return self.model(batch)

    # ------------------------------------------------------------------
    # Shared batch processing
    # ------------------------------------------------------------------

    def _step_outputs(self, batch):
        """Run the model and calculate masked loss."""
        predictions = self(batch)
        targets = batch["target"]

        mask = ~torch.isnan(targets)

        if mask.any():
            loss = self.loss_fn(
                predictions[mask],
                targets[mask],
            )
        else:
            # Keep the loss connected to the graph so training_step can
            # safely return it even when a batch contains only NaNs.
            loss = predictions.sum() * 0.0

        return predictions, targets, mask, loss

    @staticmethod
    def _split_name(dataloader_idx):
        try:
            return GPPModule.SPLITS[dataloader_idx]
        except IndexError as exc:
            raise ValueError(
                f"Expected dataloader_idx 0 or 1, got {dataloader_idx}."
            ) from exc

    def _update_r2(self, metrics, split, predictions, targets, mask):
        """Update an R2 metric when the batch contains valid targets."""
        if mask.any():
            metrics[split].update(
                predictions[mask],
                targets[mask],
            )

    def _store_test_batch(self, split, batch, predictions, targets, mask):
        """Store the fields needed to write the test Zarr dataset."""
        self.test_outputs[split].append(
            {
                "predictions": predictions.detach().cpu(),
                "targets": targets.detach().cpu(),
                "mask": mask.detach().cpu(),
                "site_idx": batch["site_idx"].detach().cpu(),
                "forecast_origin": batch["forecast_origin"].detach().cpu(),
                "latitude": batch["latitude"].detach().cpu(),
                "longitude": batch["longitude"].detach().cpu(),
            }
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        _, targets, _, loss = self._step_outputs(batch)

        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            batch_size=targets.shape[0],
        )

        return loss

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        predictions, targets, mask, loss = self._step_outputs(batch)
        split = self._split_name(dataloader_idx)

        self._update_r2(
            self.val_r2,
            split,
            predictions,
            targets,
            mask,
        )

        self.log(
            f"{split}_val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=(split == "temporal"),
            logger=True,
            add_dataloader_idx=False,
            batch_size=targets.shape[0],
        )

    def on_validation_epoch_end(self):
        for split, metric in self.val_r2.items():
            self.log(
                f"{split}_val_r2",
                metric.compute(),
                on_step=False,
                on_epoch=True,
                prog_bar=(split == "temporal"),
                logger=True,
            )
            metric.reset()

    # ------------------------------------------------------------------
    # Test
    # ------------------------------------------------------------------

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        predictions, targets, mask, loss = self._step_outputs(batch)
        split = self._split_name(dataloader_idx)

        self._update_r2(
            self.test_r2,
            split,
            predictions,
            targets,
            mask,
        )

        self._store_test_batch(
            split,
            batch,
            predictions,
            targets,
            mask,
        )

        self.log(
            f"{split}_test_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            add_dataloader_idx=False,
            batch_size=targets.shape[0],
        )

    def on_test_epoch_end(self):
        datamodule = self.trainer.datamodule

        datasets = {
            "temporal": datamodule.temporal_test_dataset,
            "spatial": datamodule.spatial_test_dataset,
        }

        for split, metric in self.test_r2.items():

            self.log(
                f"{split}_test_r2",
                metric.compute(),
                logger=True,
            )

            metric.reset()

            self._save_test_predictions(
                self.test_outputs[split],
                dataset=datasets[split],
                filename=f"{split}_test_predictions.zarr",
            )

        # Prepare for another test run on the same module instance.
        self.test_outputs = {split: [] for split in self.SPLITS}

    # ------------------------------------------------------------------
    # Test prediction writer
    # ------------------------------------------------------------------

    def _save_test_predictions(
        self,
        outputs,
        dataset,
        filename,
    ):
        if not outputs:
            return

        output_dir = Path(self.config.output.directory)
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Concatenate each field once.
        data = {
            key: torch.cat(
                [batch[key] for batch in outputs],
                dim=0,
            ).numpy()
            for key in (
                "predictions",
                "targets",
                "mask",
                "site_idx",
                "forecast_origin",
                "latitude",
                "longitude",
            )
        }

        predictions = data["predictions"]
        n_windows, prediction_length = predictions.shape

        # forecast_origin is an integer index into the dataset time coordinate.
        forecast_origin = data["forecast_origin"].astype(np.int64)

        # Use the specific test dataset corresponding to this split.
        time_values = dataset.time.values

        time_indices = forecast_origin[:, None] + np.arange(prediction_length)[None, :]

        if time_indices.max() >= len(time_values):
            raise IndexError(
                "Forecast dates extend beyond the dataset time coordinate. "
                f"Maximum requested index: {time_indices.max()}, "
                f"available indices: 0..{len(time_values) - 1}."
            )

        forecast_dates = time_values[time_indices]

        ds = xr.Dataset(
            data_vars={
                "predictions": (
                    ("window", "lead_time"),
                    predictions,
                ),
                "targets": (
                    ("window", "lead_time"),
                    data["targets"],
                ),
                "mask": (
                    ("window", "lead_time"),
                    data["mask"],
                ),
                "forecast_date": (
                    ("window", "lead_time"),
                    forecast_dates,
                ),
            },
            coords={
                "window": np.arange(n_windows),
                "lead_time": np.arange(prediction_length),
                "site_idx": (
                    "window",
                    data["site_idx"],
                ),
                "forecast_origin": (
                    "window",
                    forecast_origin,
                ),
                "latitude": (
                    "window",
                    data["latitude"],
                ),
                "longitude": (
                    "window",
                    data["longitude"],
                ),
            },
        )

        output_path = output_dir / filename

        # Remove an existing store so repeated testing does not leave
        # stale data behind.
        if output_path.exists():
            import shutil

            shutil.rmtree(output_path)

        ds.to_zarr(
            output_path,
            mode="w",
        )

        print(f"Saved test predictions to: {output_path}")

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.training.lr,
            weight_decay=self.config.training.weight_decay,
        )

        total_steps = max(
            1,
            self.trainer.estimated_stepping_batches,
        )

        warmup_fraction = self.config.training.get(
            "warmup_fraction",
            0.1,
        )

        warmup_steps = min(
            max(1, int(total_steps * warmup_fraction)),
            total_steps,
        )

        # Warmup for the first warmup_steps, then cosine decay for the
        # remaining optimizer steps.
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps,
        )

        cosine_steps = max(
            1,
            total_steps - warmup_steps,
        )

        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_steps,
        )

        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                warmup_scheduler,
                cosine_scheduler,
            ],
            milestones=[warmup_steps],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
