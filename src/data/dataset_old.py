from typing import Any

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import Dataset as TorchDataset


class GPPDataset(TorchDataset):
    """
    Sequence-to-sequence dataset for GPP regression.

    Each sample contains:

        history:
            [context_length, n_features]

        forecast:
            [prediction_length, n_features]

        target:
            [prediction_length]

    The forecast-period features are treated as known inputs.

    Split logic applies only to the target period. The history
    therefore remains continuous across train/validation/test
    boundaries.
    """

    def __init__(
        self,
        config: Any,
        split: str,
    ):
        super().__init__()

        self.config = config
        self.split = split

        dataset_config = config.dataset

        self.dataset_path = str(dataset_config.path)

        self.feature_vars = list(dataset_config.features)
        self.target_var = str(dataset_config.target)

        self.sampling_days = int(dataset_config.sampling_days)
        self.context_days = int(dataset_config.context_days)
        self.prediction_days = int(dataset_config.prediction_days)
        self.stride_days = int(dataset_config.stride_days)

        if split not in dataset_config.splits:
            raise ValueError(
                f"Unknown GPP split '{split}'. "
                f"Available splits: {list(dataset_config.splits.keys())}"
            )

        split_config = dataset_config.splits[split]

        self.site_group = str(split_config.site_group)
        self.split_start = pd.Timestamp(str(split_config.start))
        self.split_end = pd.Timestamp(str(split_config.end))

        self.context_length = self._days_to_steps(self.context_days)
        self.prediction_length = self._days_to_steps(self.prediction_days)
        self.stride = self._days_to_steps(self.stride_days)

        # --------------------------------------------------------
        # Load complete continuous dataset
        # --------------------------------------------------------

        print(f"\nLoading GPP dataset for '{split}':")
        print(f"  {self.dataset_path}")

        self.dataset = xr.open_zarr(self.dataset_path)

        self._validate_dataset()

        # --------------------------------------------------------
        # Time
        # --------------------------------------------------------

        self.time = pd.DatetimeIndex(self.dataset.time.values)
        self.n_time = len(self.time)

        # --------------------------------------------------------
        # Sites
        # --------------------------------------------------------

        self.all_sites = [str(site) for site in self.dataset.site.values]

        self.site_to_index = {site: i for i, site in enumerate(self.all_sites)}

        # --------------------------------------------------------
        # Site groups
        # --------------------------------------------------------

        self.training_sites = self._find_training_sites()
        self.spatial_sites = self._find_spatial_sites()

        if self.site_group == "training":
            self.sites = self.training_sites
        elif self.site_group == "spatial":
            self.sites = self.spatial_sites
        else:
            raise ValueError(f"Unknown site_group: {self.site_group}")

        self.site_indices = [self.site_to_index[site] for site in self.sites]

        # --------------------------------------------------------
        # Coordinates
        # --------------------------------------------------------

        self.latitude = np.asarray(
            self.dataset.tower_lat.values,
            dtype=np.float32,
        )

        self.longitude = np.asarray(
            self.dataset.tower_lon.values,
            dtype=np.float32,
        )

        # --------------------------------------------------------
        # Preload
        # --------------------------------------------------------

        self._preload_data()

        # --------------------------------------------------------
        # Windows
        # --------------------------------------------------------

        self._create_training_pairs()

        print("\nGPPDataset")
        print("----------------------------")
        print(f"split:              {self.split}")
        print(f"site group:         {self.site_group}")
        print(f"sites:              {len(self.sites)}")
        print(f"features:           {len(self.feature_vars)}")
        print(f"context:            {self.context_days} days")
        print(f"prediction:         {self.prediction_days} days")
        print(f"stride:             {self.stride_days} days")
        print(f"valid windows:      " f"{len(self.training_pairs):,}")

    def _days_to_steps(self, days: int) -> int:
        return max(
            1,
            round(days / self.sampling_days),
        )

    def _validate_dataset(self):
        required = self.feature_vars + [self.target_var]

        missing = [var for var in required if var not in self.dataset]

        if missing:
            raise ValueError(f"Missing variables in GPP dataset: {missing}")

        for var in required:
            dims = set(self.dataset[var].dims)

            if not {"site", "time"}.issubset(dims):
                raise ValueError(
                    f"{var} must have dimensions "
                    f"'site' and 'time'. "
                    f"Got {self.dataset[var].dims}"
                )

    # ==========================================================
    # Site groups
    # ==========================================================

    def _find_training_sites(self):
        gpp = self.dataset[self.target_var]

        indices = np.where(self.time.year <= 2017)[0]

        has_gpp = gpp.isel(time=indices).notnull().any(dim="time").compute()

        sites = self.dataset.site.values[has_gpp.values]

        return [str(site) for site in sites]

    def _find_spatial_sites(self):
        gpp = self.dataset[self.target_var]

        before_indices = np.where(self.time < pd.Timestamp("2018-01-01"))[0]

        after_indices = np.where(self.time >= pd.Timestamp("2018-01-01"))[0]

        has_before = gpp.isel(time=before_indices).notnull().any(dim="time").compute()

        has_after = gpp.isel(time=after_indices).notnull().any(dim="time").compute()

        spatial_mask = ~has_before & has_after

        sites = self.dataset.site.values[spatial_mask.values]

        return [str(site) for site in sites]

    # ==========================================================
    # Preload
    # ==========================================================

    def _preload_data(self):

        print("\nPreloading GPP data...")

        feature_arrays = []

        for var in self.feature_vars:

            values = np.asarray(
                self.dataset[var].values,
                dtype=np.float32,
            )

            feature_arrays.append(values)

        features = np.stack(
            feature_arrays,
            axis=-1,
        )

        self.features = torch.from_numpy(features)

        target = np.asarray(
            self.dataset[self.target_var].values,
            dtype=np.float32,
        )

        self.target = torch.from_numpy(target)

        self.doy = torch.from_numpy(self._build_doy())

        print(f"features: {tuple(self.features.shape)}")
        print(f"target:   {tuple(self.target.shape)}")

    def _build_doy(self):

        doy = self.dataset.time.dt.dayofyear.values.copy()
        leap = self.dataset.time.dt.is_leap_year.values

        doy = doy - 1

        doy = np.where(
            leap & (doy >= 59),
            doy - 1,
            doy,
        )

        return doy.astype(np.int64)

    # ==========================================================
    # Window creation
    # ==========================================================

    def _create_training_pairs(self):

        self.training_pairs = []

        first_origin = self.context_length

        last_origin = self.n_time - self.prediction_length

        origins = range(
            first_origin,
            last_origin + 1,
            self.stride,
        )

        allowed_target_indices = set(
            np.where((self.time >= self.split_start) & (self.time <= self.split_end))[
                0
            ].tolist()
        )

        for site_idx in self.site_indices:

            for t0 in origins:

                target_indices = range(
                    t0,
                    t0 + self.prediction_length,
                )

                # Entire target window must be inside split.
                if not all(i in allowed_target_indices for i in target_indices):
                    continue

                history_start = t0 - self.context_length

                target_end = t0 + self.prediction_length

                # Inputs must be complete.
                feature_window = self.features[
                    site_idx,
                    history_start:target_end,
                ]

                if not torch.isfinite(feature_window).all():
                    continue

                # Targets must be complete.
                target = self.target[
                    site_idx,
                    t0:target_end,
                ]

                if not torch.isfinite(target).all():
                    continue

                self.training_pairs.append((site_idx, t0))

    # ==========================================================
    # Dataset interface
    # ==========================================================

    def __len__(self):
        return len(self.training_pairs)

    def __getitem__(self, index):

        site_idx, t0 = self.training_pairs[index]

        history_start = t0 - self.context_length

        target_end = t0 + self.prediction_length

        history = self.features[
            site_idx,
            history_start:t0,
        ]

        forecast = self.features[
            site_idx,
            t0:target_end,
        ]

        target = self.target[
            site_idx,
            t0:target_end,
        ]

        hist_doy = self.doy[history_start:t0]

        forecast_doy = self.doy[t0:target_end]

        return {
            "history": history,
            "forecast": forecast,
            "target": target,
            "hist_doy": hist_doy,
            "forecast_doy": forecast_doy,
            "site_idx": torch.tensor(
                site_idx,
                dtype=torch.long,
            ),
            "forecast_origin": torch.tensor(
                t0,
                dtype=torch.long,
            ),
            "latitude": torch.tensor(
                self.latitude[site_idx],
                dtype=torch.float32,
            ),
            "longitude": torch.tensor(
                self.longitude[site_idx],
                dtype=torch.float32,
            ),
        }
