from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule

from .dataset import GPPDataset


class GPPDataModule(LightningDataModule):

    def __init__(
        self,
        config,
    ):
        super().__init__()

        self.config = config

        self.batch_size = int(config.training.batch_size)

        self.num_workers = int(config.training.num_workers)

    def setup(self, stage=None):

        self.train_dataset = GPPDataset(
            self.config,
            "train",
        )

        self.temporal_validation_dataset = GPPDataset(
            self.config,
            "temporal_validation",
        )

        self.spatial_validation_dataset = GPPDataset(
            self.config,
            "spatial_validation",
        )

        self.temporal_test_dataset = GPPDataset(
            self.config,
            "temporal_test",
        )

        self.spatial_test_dataset = GPPDataset(
            self.config,
            "spatial_test",
        )

    def _loader(
        self,
        dataset,
        shuffle,
    ):

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=(self.num_workers > 0),
        )

    def train_dataloader(self):

        return self._loader(
            self.train_dataset,
            shuffle=True,
        )

    def val_dataloader(self):

        # Lightning supports multiple validation
        # dataloaders.
        return [
            self._loader(
                self.temporal_validation_dataset,
                shuffle=False,
            ),
            self._loader(
                self.spatial_validation_dataset,
                shuffle=False,
            ),
        ]

    def test_dataloader(self):

        return [
            self._loader(
                self.temporal_test_dataset,
                shuffle=False,
            ),
            self._loader(
                self.spatial_test_dataset,
                shuffle=False,
            ),
        ]
