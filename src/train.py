# train.py

import argparse
import os

import wandb
import yaml

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
)

from data.dataloader import GPPDataModule
from model.model import GPPModel
from module import GPPModule


class ConfigDict(dict):
    """Dictionary with attribute access."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def to_config(value):
    if isinstance(value, dict):
        return ConfigDict({key: to_config(item) for key, item in value.items()})

    if isinstance(value, list):
        return [to_config(item) for item in value]

    return value


def load_config(path):
    with open(path, "r") as f:
        return to_config(yaml.safe_load(f))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    # ---------------------------------------------------------
    # Reproducibility
    # ---------------------------------------------------------

    seed_everything(
        config.training.seed,
        workers=True,
    )

    # ---------------------------------------------------------
    # W&B
    # ---------------------------------------------------------

    wandb.init(
        project=config.wandb.project,
        entity=config.wandb.get("entity", None),
        config=dict(config),
    )

    run_id = wandb.run.id

    print(f"W&B run: {wandb.run.name}")
    print(f"W&B run ID: {run_id}")

    # ---------------------------------------------------------
    # Output directory
    # ---------------------------------------------------------

    base_output_dir = config.output.directory

    output_dir = os.path.join(
        base_output_dir,
        run_id,
    )

    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    print(f"Output directory: {output_dir}")

    # ---------------------------------------------------------
    # Data
    # ---------------------------------------------------------

    datamodule = GPPDataModule(config)

    # ---------------------------------------------------------
    # Model
    # ---------------------------------------------------------

    model = GPPModel(config)

    module = GPPModule(
        model=model,
        config=config,
    )

    # ---------------------------------------------------------
    # Checkpointing
    # ---------------------------------------------------------

    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(output_dir, "checkpoints"),
        filename="best",
        monitor="temporal_val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )

    early_stopping = EarlyStopping(
        monitor="temporal_val_loss",
        mode="min",
        patience=config.training.get("patience", 10),
    )

    lr_monitor = LearningRateMonitor(
        logging_interval="epoch",
    )

    # ---------------------------------------------------------
    # W&B logger
    # ---------------------------------------------------------

    logger = WandbLogger(
        experiment=wandb.run,
        log_model="best",
    )

    # ---------------------------------------------------------
    # Trainer
    # ---------------------------------------------------------
    trainer = Trainer(
        max_epochs=config.training.max_epochs,
        accelerator="gpu",
        devices=[config.training.gpu_device],
        precision=config.training.precision,
        logger=logger,
        callbacks=[
            checkpoint_callback,
            early_stopping,
            lr_monitor,
        ],
        default_root_dir=output_dir,
        val_check_interval=0.5,
        log_every_n_steps=32,
        gradient_clip_val=config.training.get(
            "gradient_clip_val",
            1.0,
        ),
        deterministic=True,
        enable_progress_bar=True,
    )

    # ---------------------------------------------------------
    # Train
    # ---------------------------------------------------------

    trainer.fit(
        module,
        datamodule=datamodule,
    )

    # ---------------------------------------------------------
    # Test best checkpoint
    # ---------------------------------------------------------

    best_checkpoint = checkpoint_callback.best_model_path

    print(f"Best checkpoint: {best_checkpoint}")

    trainer.test(
        model=module,
        datamodule=datamodule,
        ckpt_path=best_checkpoint,
    )

    # ---------------------------------------------------------
    # Finish W&B run
    # ---------------------------------------------------------

    wandb.finish()


if __name__ == "__main__":
    main()
