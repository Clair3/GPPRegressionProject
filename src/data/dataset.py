# dataset.py

from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import xarray as xr

from torch.utils.data import Dataset as TorchDataset


class GPPDataset(TorchDataset):
    """
    GPP sequence-to-sequence dataset.

    Evaluation design
    -----------------

    Temporal test:
        - sites belonging to the training pool
        - target years 2020-2023

    Spatial test:
        - one held-out spatial fold
        - ALL available target years

    Spatial CV:
        - site-level K-fold
        - every eligible site appears in exactly one spatial test fold
        - training sites are all eligible sites not in the current fold

    Eligibility:
        A site is eligible if it has at least one finite GPP
        observation anywhere in the dataset.

    History:
        Configurable through experiments.<name>.history_features.

        Example:
            with_gpp_history:
                GPP_p90 + environmental variables

            no_history:
                no history tensor

    Forecast:
        Always contains the environmental variables listed in
        dataset.features.
    """

    def __init__(
        self,
        config: Any,
        split: str,
        experiment_name: str,
        spatial_fold: Optional[int] = None,
    ):
        super().__init__()

        self.config = config
        self.split = split
        self.experiment_name = experiment_name
        self.spatial_fold = spatial_fold

        dataset_config = config.dataset
        experiment_config = config.experiments[experiment_name]

        self.dataset_path = str(dataset_config.path)

        self.feature_vars = list(dataset_config.features)
        self.target_var = str(dataset_config.target)

        self.history_features = list(experiment_config.history_features)

        self.use_history = bool(experiment_config.use_history)

        self.sampling_days = int(dataset_config.sampling_days)

        self.context_days = int(dataset_config.context_days)

        self.prediction_days = int(dataset_config.prediction_days)

        self.stride_days = int(dataset_config.stride_days)

        self.seed = int(config.training.seed)

        self.n_spatial_folds = int(config.dataset.spatial_cv.n_folds)

        self.spatial_cv_seed = int(config.dataset.spatial_cv.seed)

        # --------------------------------------------------------
        # Validate experiment
        # --------------------------------------------------------

        if not self.use_history and self.history_features:
            raise ValueError("use_history=False but history_features are not empty.")

        if self.use_history and not self.history_features:
            raise ValueError("use_history=True but history_features are empty.")

        if split not in [
            "train",
            "temporal_validation",
            "temporal_test",
            "spatial_test",
        ]:
            raise ValueError(f"Unknown split: {split}")

        if split == "spatial_test":
            if spatial_fold is None:
                raise ValueError("spatial_fold must be provided for spatial_test.")

            if not 0 <= spatial_fold < self.n_spatial_folds:
                raise ValueError(
                    f"spatial_fold must be in " f"[0, {self.n_spatial_folds - 1}]"
                )

        # --------------------------------------------------------
        # Load dataset
        # --------------------------------------------------------

        print(
            f"\nLoading GPP dataset "
            f"for split='{split}', "
            f"experiment='{experiment_name}'"
        )

        if spatial_fold is not None:
            print(f"Spatial fold: {spatial_fold}")

        print(self.dataset_path)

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
        # Eligibility
        # --------------------------------------------------------

        self.eligible_sites = self._find_sites_with_usable_gpp()

        # --------------------------------------------------------
        # Spatial folds
        # --------------------------------------------------------

        self.spatial_folds = self._create_spatial_folds(self.eligible_sites)

        # --------------------------------------------------------
        # Site selection
        # --------------------------------------------------------

        if split in [
            "train",
            "temporal_validation",
            "temporal_test",
        ]:

            if spatial_fold is None:
                # Standard experiment:
                # all eligible sites are in the training pool.
                self.training_sites = self.eligible_sites

            else:
                # This is useful when training one model per
                # spatial fold.
                self.training_sites = [
                    site
                    for site in self.eligible_sites
                    if site not in self.spatial_folds[spatial_fold]
                ]

            self.sites = self.training_sites

        elif split == "spatial_test":

            self.training_sites = [
                site
                for site in self.eligible_sites
                if site not in self.spatial_folds[spatial_fold]
            ]

            self.sites = self.spatial_folds[spatial_fold]

        else:
            raise RuntimeError(f"Unhandled split: {split}")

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
        # Split dates
        # --------------------------------------------------------

        self.split_start, self.split_end = self._get_split_dates(split)

        # --------------------------------------------------------
        # Time lengths
        # --------------------------------------------------------

        self.context_length = self._days_to_steps(self.context_days)

        self.prediction_length = self._days_to_steps(self.prediction_days)

        self.stride = self._days_to_steps(self.stride_days)

        # --------------------------------------------------------
        # Load data
        # --------------------------------------------------------

        self._preload_data()

        # --------------------------------------------------------
        # Create windows
        # --------------------------------------------------------

        self.training_pairs = []

        self._create_training_pairs()

        self._print_summary()

    # ==========================================================
    # Split dates
    # ==========================================================

    def _get_split_dates(self, split):

        split_config = self.config.dataset.splits[split]

        start = split_config.start
        end = split_config.end

        if start is None:
            start = self.time.min()

        else:
            start = pd.Timestamp(str(start))

        if end is None:
            end = self.time.max()

        else:
            end = pd.Timestamp(str(end))

        return start, end

    # ==========================================================
    # Time conversion
    # ==========================================================

    def _days_to_steps(self, days):

        return max(
            1,
            round(days / self.sampling_days),
        )

    # ==========================================================
    # Validation
    # ==========================================================

    def _validate_dataset(self):

        required = (
            list(self.feature_vars) + [self.target_var] + list(self.history_features)
        )

        required = list(dict.fromkeys(required))

        missing = [variable for variable in required if variable not in self.dataset]

        if missing:
            raise ValueError("Missing variables in GPP dataset: " f"{missing}")

        for variable in required:

            dims = set(self.dataset[variable].dims)

            if not {
                "site",
                "time",
            }.issubset(dims):

                raise ValueError(
                    f"{variable} must have dimensions "
                    f"'site' and 'time'. "
                    f"Got "
                    f"{self.dataset[variable].dims}"
                )

    # ==========================================================
    # Eligibility
    # ==========================================================

    def _find_sites_with_usable_gpp(self):
        """
        A site is eligible if it has at least one finite
        GPP observation ANYWHERE in the complete dataset.

        This intentionally does NOT restrict eligibility
        to observations before 2018.
        """

        print("\nFinding sites with usable GPP...")

        gpp = self.dataset[self.target_var]

        has_gpp = np.isfinite(gpp).any(dim="time").compute()

        sites = self.dataset.site.values[has_gpp.values]

        sites = [str(site) for site in sites]

        print(f"Eligible sites: {len(sites)}")

        return sorted(sites)

    # ==========================================================
    # Spatial K-fold
    # ==========================================================

    def _create_spatial_folds(
        self,
        eligible_sites,
    ):

        sites = np.array(
            sorted(eligible_sites),
            dtype=object,
        )

        if len(sites) < self.n_spatial_folds:
            raise ValueError(
                f"Need at least "
                f"{self.n_spatial_folds} eligible sites "
                f"for spatial K-fold CV, but found "
                f"{len(sites)}."
            )

        rng = np.random.default_rng(self.spatial_cv_seed)

        shuffled = sites.copy()

        rng.shuffle(shuffled)

        folds = np.array_split(
            shuffled,
            self.n_spatial_folds,
        )

        spatial_folds = {
            fold_idx: [str(site) for site in fold_sites]
            for fold_idx, fold_sites in enumerate(folds)
        }

        print("\nSpatial K-fold split")
        print("----------------------------")

        print(f"eligible sites: " f"{len(sites)}")

        print(f"number of folds: " f"{self.n_spatial_folds}")

        print(f"seed: " f"{self.spatial_cv_seed}")

        for fold_idx in range(self.n_spatial_folds):

            print(f"fold {fold_idx}: " f"{len(spatial_folds[fold_idx])} sites")

        return spatial_folds

    # ==========================================================
    # Preload
    # ==========================================================

    def _preload_data(self):

        print("\nPreloading GPP data...")

        # --------------------------------------------------------
        # Forecast features
        # --------------------------------------------------------

        forecast_arrays = []

        for variable in self.feature_vars:

            values = np.asarray(
                self.dataset[variable].values,
                dtype=np.float32,
            )

            forecast_arrays.append(values)

        forecast_features = np.stack(
            forecast_arrays,
            axis=-1,
        )

        self.features = torch.from_numpy(forecast_features)

        # --------------------------------------------------------
        # Target
        # --------------------------------------------------------

        target = np.asarray(
            self.dataset[self.target_var].values,
            dtype=np.float32,
        )

        self.target = torch.from_numpy(target)

        # --------------------------------------------------------
        # History
        # --------------------------------------------------------

        if self.use_history:

            history_arrays = []

            for variable in self.history_features:

                if variable == self.target_var:

                    values = np.asarray(
                        self.dataset[variable].values,
                        dtype=np.float32,
                    )

                else:

                    values = np.asarray(
                        self.dataset[variable].values,
                        dtype=np.float32,
                    )

                history_arrays.append(values)

            history_features = np.stack(
                history_arrays,
                axis=-1,
            )

            self.history_features_tensor = torch.from_numpy(history_features)

        else:

            self.history_features_tensor = None

        # --------------------------------------------------------
        # Day of year
        # --------------------------------------------------------

        self.doy = torch.from_numpy(self._build_doy())

        print(f"forecast features: " f"{tuple(self.features.shape)}")

        print(f"target: " f"{tuple(self.target.shape)}")

        if self.history_features_tensor is not None:

            print(f"history features: " f"{tuple(self.history_features_tensor.shape)}")

    # ==========================================================
    # Day of year
    # ==========================================================

    def _build_doy(self):

        doy = self.dataset.time.dt.dayofyear.values.copy()

        leap = self.dataset.time.dt.is_leap_year.values

        doy = doy - 1

        # Remove Feb 29.
        doy = np.where(
            leap & (doy >= 59),
            doy - 1,
            doy,
        )

        return doy.astype(np.int64)

    # ==========================================================
    # Windows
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

                # Entire prediction window must be inside
                # this split.
                if not all(i in allowed_target_indices for i in target_indices):
                    continue

                history_start = t0 - self.context_length

                target_end = t0 + self.prediction_length

                # ------------------------------------------------
                # Forecast input must be complete
                # ------------------------------------------------

                feature_window = self.features[
                    site_idx,
                    t0:target_end,
                ]

                if not torch.isfinite(feature_window).all():

                    continue

                # ------------------------------------------------
                # Historical input
                # ------------------------------------------------

                if self.use_history:

                    history_window = self.history_features_tensor[
                        site_idx,
                        history_start:t0,
                    ]

                    if not torch.isfinite(history_window).all():

                        continue

                # ------------------------------------------------
                # Target
                # ------------------------------------------------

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

        # --------------------------------------------------------
        # History
        # --------------------------------------------------------

        if self.use_history:

            history = self.history_features_tensor[
                site_idx,
                history_start:t0,
            ]

            hist_doy = self.doy[history_start:t0]

        else:

            # Empty sequence with shape:
            # [0, 0]
            #
            # The model does not use it.
            history = torch.empty(
                0,
                0,
                dtype=torch.float32,
            )

            hist_doy = torch.empty(
                0,
                dtype=torch.long,
            )

        # --------------------------------------------------------
        # Forecast
        # --------------------------------------------------------

        forecast = self.features[
            site_idx,
            t0:target_end,
        ]

        # --------------------------------------------------------
        # Target
        # --------------------------------------------------------

        target = self.target[
            site_idx,
            t0:target_end,
        ]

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

    # ==========================================================
    # Summary
    # ==========================================================

    def _print_summary(self):

        print("\nGPPDataset")

        print("----------------------------")

        print(f"experiment:        " f"{self.experiment_name}")

        print(f"split:             " f"{self.split}")

        print(f"spatial fold:      " f"{self.spatial_fold}")

        print(f"eligible sites:    " f"{len(self.eligible_sites)}")

        print(f"training sites:    " f"{len(self.training_sites)}")

        print(f"sites used:        " f"{len(self.sites)}")

        print(f"history:           " f"{self.use_history}")

        print(f"history features:  " f"{self.history_features}")

        print(f"forecast features: " f"{len(self.feature_vars)}")

        print(
            f"target period:     "
            f"{self.split_start.date()} "
            f"to "
            f"{self.split_end.date()}"
        )

        print(f"context:            " f"{self.context_days} days")

        print(f"prediction:         " f"{self.prediction_days} days")

        print(f"stride:             " f"{self.stride_days} days")

        print(f"valid windows:      " f"{len(self.training_pairs):,}")
