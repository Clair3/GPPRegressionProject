from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================

DATASET = (
    "/Net/Groups/BGI/tscratch/crobin/"
    "ContrastiveEarthnetProject/datasets/GPP_dataset/"
    "GPP_weather_daily_normalized.zarr"
)

OUTPUT_DIR = Path(
    "/Net/Groups/BGI/scratch/crobin/PythonProjects/"
    "GPPRegressionProject/dataset_diagnostics"
)

FEATURES = [
    "EVI",
    "LST_Day",
    "P_sum",
    "SW_IN_min",
    "SW_IN_max",
    "TA_min",
    "TA_max",
    "VPD_min",
    "VPD_max",
]

TARGET = "GPP_p90"

VARIABLES = FEATURES + [TARGET]


# ============================================================
# HELPERS
# ============================================================


def finite(x):
    """Return finite values only."""
    x = np.asarray(x)
    return x[np.isfinite(x)]


def describe(x):
    x = finite(x)

    return {
        "n": len(x),
        "mean": np.mean(x),
        "std": np.std(x),
        "p01": np.percentile(x, 1),
        "p05": np.percentile(x, 5),
        "median": np.percentile(x, 50),
        "p95": np.percentile(x, 95),
        "p99": np.percentile(x, 99),
        "min": np.min(x),
        "max": np.max(x),
    }


# ============================================================
# SETUP
# ============================================================

print("=" * 80)
print("GPP DATASET DIAGNOSTICS")
print("=" * 80)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

print(f"\nDataset: {DATASET}")
print(f"Output:  {OUTPUT_DIR}")


# ============================================================
# 1. OPEN + RECHUNK + LOAD
# ============================================================

print("\n" + "=" * 80)
print("1. OPENING DATASET")
print("=" * 80)

print("Opening Zarr...")

ds = xr.open_zarr(DATASET)

print(ds)

print("\nOriginal chunks:")

for var in VARIABLES:
    print(f"  {var:12s}: " f"{ds[var].data.chunks}")

print("\nRechunking for in-memory analysis...")

# One chunk per site dimension and moderately sized
# time chunks. This gives efficient access while loading.
ds = ds[
    VARIABLES
    + [
        "tower_lat",
        "tower_lon",
    ]
].chunk(
    {
        "site": -1,
        "time": 2048,
    }
)

print("Loading dataset into memory...")

ds = ds.load()

print("Dataset loaded.")

time = pd.DatetimeIndex(ds.time.values)
sites = np.asarray(ds.site.values).astype(str)

print(f"\nLoaded: " f"{len(sites)} sites × {len(time)} days")


# ============================================================
# 2. SITE GROUPS
# ============================================================

print("\n" + "=" * 80)
print("2. SITE GROUPS")
print("=" * 80)

gpp = ds[TARGET]

before_mask = time < pd.Timestamp("2018-01-01")
after_mask = ~before_mask

has_before = gpp.isel(time=np.where(before_mask)[0]).notnull().any(dim="time").values

has_after = gpp.isel(time=np.where(after_mask)[0]).notnull().any(dim="time").values

training_mask = has_before
spatial_mask = (~has_before) & has_after

print(f"Training sites: {training_mask.sum()}")
print(f"Spatial sites:  {spatial_mask.sum()}")


# ============================================================
# 3. MISSINGNESS
# ============================================================

print("\n" + "=" * 80)
print("3. MISSINGNESS")
print("=" * 80)

missing_rows = []

for var in VARIABLES:

    x = ds[var].values

    missing_rows.append(
        {
            "variable": var,
            "missing_pct": 100 * np.isnan(x).mean(),
            "inf_pct": 100 * np.isinf(x).mean(),
        }
    )

missing_df = pd.DataFrame(missing_rows)

print(
    missing_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)

missing_df.to_csv(
    OUTPUT_DIR / "missingness.csv",
    index=False,
)


# ============================================================
# 4. GLOBAL STATISTICS
# ============================================================

print("\n" + "=" * 80)
print("4. GLOBAL STATISTICS")
print("=" * 80)

rows = []

for var in VARIABLES:

    row = {
        "variable": var,
    }

    row.update(describe(ds[var].values))

    rows.append(row)

global_df = pd.DataFrame(rows)

print(
    global_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

global_df.to_csv(
    OUTPUT_DIR / "global_statistics.csv",
    index=False,
)


# ============================================================
# 5. TRAIN VS SPATIAL
# ============================================================

print("\n" + "=" * 80)
print("5. TRAINING VS SPATIAL")
print("=" * 80)

rows = []

for var in VARIABLES:

    x = ds[var].values

    train = finite(x[training_mask])

    spatial = finite(x[spatial_mask])

    train_stats = describe(train)
    spatial_stats = describe(spatial)

    pooled_std = np.sqrt((train_stats["std"] ** 2 + spatial_stats["std"] ** 2) / 2)

    rows.append(
        {
            "variable": var,
            "train_mean": train_stats["mean"],
            "spatial_mean": spatial_stats["mean"],
            "train_std": train_stats["std"],
            "spatial_std": spatial_stats["std"],
            "train_p05": train_stats["p05"],
            "spatial_p05": spatial_stats["p05"],
            "train_p95": train_stats["p95"],
            "spatial_p95": spatial_stats["p95"],
            "mean_shift_sd": (spatial_stats["mean"] - train_stats["mean"]) / pooled_std,
        }
    )

distribution_df = pd.DataFrame(rows)

print(
    distribution_df[
        [
            "variable",
            "train_mean",
            "spatial_mean",
            "train_std",
            "spatial_std",
            "mean_shift_sd",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

distribution_df.to_csv(
    OUTPUT_DIR / "train_vs_spatial.csv",
    index=False,
)


# ============================================================
# PLOT 1
# DISTRIBUTIONS
# ============================================================

print("\nCreating Plot 1: distributions...")

fig, axes = plt.subplots(
    5,
    2,
    figsize=(14, 22),
)

rng = np.random.default_rng(42)

for ax, var in zip(
    axes.flat,
    VARIABLES,
):

    train = finite(ds[var].values[training_mask])

    spatial = finite(ds[var].values[spatial_mask])

    # Histograms do not need millions of observations.
    n_plot = 100_000

    if len(train) > n_plot:
        train = rng.choice(
            train,
            n_plot,
            replace=False,
        )

    if len(spatial) > n_plot:
        spatial = rng.choice(
            spatial,
            n_plot,
            replace=False,
        )

    ax.hist(
        train,
        bins=80,
        density=True,
        alpha=0.5,
        label="Training",
    )

    ax.hist(
        spatial,
        bins=80,
        density=True,
        alpha=0.5,
        label="Spatial",
    )

    ax.set_title(var)
    ax.set_xlabel("Normalized value")
    ax.set_ylabel("Density")

    ax.legend()

plt.tight_layout()

fig.savefig(
    OUTPUT_DIR / "01_distributions.png",
    dpi=150,
)

plt.close(fig)


# ============================================================
# 6. GPP AVAILABILITY
# ============================================================

print("\n" + "=" * 80)
print("6. GPP AVAILABILITY")
print("=" * 80)

gpp_array = ds[TARGET].values

availability_rows = []

for group, mask in [
    ("Training", training_mask),
    ("Spatial", spatial_mask),
]:

    for year in range(
        time.year.min(),
        time.year.max() + 1,
    ):

        year_mask = time.year == year

        values = gpp_array[mask][:, year_mask]

        availability_rows.append(
            {
                "group": group,
                "year": year,
                "availability_pct": 100 * np.isfinite(values).mean(),
            }
        )

availability_df = pd.DataFrame(availability_rows)

availability_df.to_csv(
    OUTPUT_DIR / "gpp_availability.csv",
    index=False,
)


# ============================================================
# PLOT 2
# GPP AVAILABILITY
# ============================================================

print("Creating Plot 2: GPP availability...")

fig, ax = plt.subplots(figsize=(12, 5))

for group in [
    "Training",
    "Spatial",
]:

    subset = availability_df[availability_df["group"] == group]

    ax.plot(
        subset["year"],
        subset["availability_pct"],
        marker="o",
        label=group,
    )

ax.set_xlabel("Year")
ax.set_ylabel("GPP availability (%)")
ax.set_title("GPP availability by year")
ax.legend()

plt.tight_layout()

fig.savefig(
    OUTPUT_DIR / "02_gpp_availability.png",
    dpi=150,
)

plt.close(fig)


# ============================================================
# 7. SEASONAL CLIMATOLOGY
# ============================================================

print("\n" + "=" * 80)
print("7. SEASONAL CLIMATOLOGY")
print("=" * 80)

eval_mask = time >= pd.Timestamp("2018-01-01")

eval_time = time[eval_mask]

# Leap-safe day of year.
doy = eval_time.dayofyear.values - 1

leap = eval_time.is_leap_year.values

doy = np.where(
    leap & (doy >= 59),
    doy - 1,
    doy,
)

seasonal = {}

for var in [
    "GPP_p90",
    "EVI",
]:

    x = ds[var].values[
        :,
        eval_mask,
    ]

    for group, mask in [
        ("Training", training_mask),
        ("Spatial", spatial_mask),
    ]:

        x_group = x[mask]

        climatology = np.full(
            365,
            np.nan,
        )

        for d in range(365):

            values = x_group[
                :,
                doy == d,
            ]

            values = values[np.isfinite(values)]

            if len(values) > 0:
                climatology[d] = np.mean(values)

        seasonal[(var, group)] = climatology


# ============================================================
# PLOT 3
# SEASONAL CLIMATOLOGY
# ============================================================

print("Creating Plot 3: seasonal climatology...")

fig, axes = plt.subplots(
    2,
    1,
    figsize=(13, 10),
)

for ax, var in zip(
    axes,
    ["GPP_p90", "EVI"],
):

    ax.plot(
        np.arange(1, 366),
        seasonal[(var, "Training")],
        label="Training",
    )

    ax.plot(
        np.arange(1, 366),
        seasonal[(var, "Spatial")],
        label="Spatial",
    )

    ax.set_xlabel("Day of year")

    ax.set_ylabel("Normalized value")

    ax.set_title(f"{var}: 2018–2023 seasonal climatology")

    ax.legend()

plt.tight_layout()

fig.savefig(
    OUTPUT_DIR / "03_seasonal_climatology.png",
    dpi=150,
)

plt.close(fig)


# ============================================================
# 8. SITE-LEVEL GPP VARIABILITY
# ============================================================

print("\n" + "=" * 80)
print("8. SITE-LEVEL GPP VARIABILITY")
print("=" * 80)

site_rows = []

for i, site in enumerate(sites):

    values = finite(gpp_array[i])

    if len(values) == 0:
        continue

    p05 = np.percentile(
        values,
        5,
    )

    p95 = np.percentile(
        values,
        95,
    )

    site_rows.append(
        {
            "site": site,
            "group": (
                "Training"
                if training_mask[i]
                else "Spatial" if spatial_mask[i] else "Other"
            ),
            "availability_pct": 100 * len(values) / len(time),
            "mean": np.mean(values),
            "std": np.std(values),
            "p05": p05,
            "p95": p95,
            "p95_p05": p95 - p05,
        }
    )

site_df = pd.DataFrame(site_rows)

site_df.to_csv(
    OUTPUT_DIR / "site_gpp_statistics.csv",
    index=False,
)


# ============================================================
# PLOT 4
# SITE MEAN VS VARIABILITY
# ============================================================

print("Creating Plot 4: site variability...")

fig, ax = plt.subplots(figsize=(9, 7))

for group in [
    "Training",
    "Spatial",
]:

    subset = site_df[site_df["group"] == group]

    ax.scatter(
        subset["mean"],
        subset["p95_p05"],
        alpha=0.75,
        label=group,
    )

ax.set_xlabel("Site mean GPP")

ax.set_ylabel("Site P95 − P05")

ax.set_title("Site-level GPP mean vs variability")

ax.legend()

plt.tight_layout()

fig.savefig(
    OUTPUT_DIR / "04_site_variability.png",
    dpi=150,
)

plt.close(fig)


# ============================================================
# 9. SEASONAL AMPLITUDE
# ============================================================

print("\n" + "=" * 80)
print("9. SEASONAL AMPLITUDE")
print("=" * 80)

seasonal_rows = []

for var in [
    "GPP_p90",
    "EVI",
]:

    for group in [
        "Training",
        "Spatial",
    ]:

        values = seasonal[(var, group)]

        valid = np.isfinite(values)

        values = values[valid]

        mean = np.mean(values)

        seasonal_rows.append(
            {
                "variable": var,
                "group": group,
                "seasonal_std": np.std(values),
                "seasonal_p95_abs": np.percentile(
                    np.abs(values - mean),
                    95,
                ),
                "seasonal_range": np.ptp(values),
            }
        )

seasonal_df = pd.DataFrame(seasonal_rows)

print(
    seasonal_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

seasonal_df.to_csv(
    OUTPUT_DIR / "seasonal_amplitude.csv",
    index=False,
)


# ============================================================
# PLOT 5
# SEASONAL AMPLITUDE
# ============================================================

print("Creating Plot 5: seasonal amplitude...")

fig, ax = plt.subplots(figsize=(10, 6))

variables = [
    "GPP_p90",
    "EVI",
]

x = np.arange(len(variables))

width = 0.35

train_values = [
    seasonal_df[
        (seasonal_df["variable"] == var) & (seasonal_df["group"] == "Training")
    ]["seasonal_p95_abs"].iloc[0]
    for var in variables
]

spatial_values = [
    seasonal_df[(seasonal_df["variable"] == var) & (seasonal_df["group"] == "Spatial")][
        "seasonal_p95_abs"
    ].iloc[0]
    for var in variables
]

ax.bar(
    x - width / 2,
    train_values,
    width,
    label="Training",
)

ax.bar(
    x + width / 2,
    spatial_values,
    width,
    label="Spatial",
)

ax.set_xticks(x)
ax.set_xticklabels(variables)

ax.set_ylabel("95th percentile absolute seasonal deviation")

ax.set_title("Seasonal amplitude")

ax.legend()

plt.tight_layout()

fig.savefig(
    OUTPUT_DIR / "05_seasonal_amplitude.png",
    dpi=150,
)

plt.close(fig)


# ============================================================
# 10. COORDINATES
# ============================================================

print("\n" + "=" * 80)
print("10. SITE COORDINATES")
print("=" * 80)

coordinates = pd.DataFrame(
    {
        "site": sites,
        "group": np.where(
            training_mask,
            "Training",
            np.where(
                spatial_mask,
                "Spatial",
                "Other",
            ),
        ),
        "latitude": ds.tower_lat.values,
        "longitude": ds.tower_lon.values,
    }
)

print(
    coordinates.groupby("group")[["latitude", "longitude"]]
    .agg(
        [
            "count",
            "mean",
            "std",
            "min",
            "max",
        ]
    )
    .to_string(float_format=lambda x: f"{x:.3f}")
)

coordinates.to_csv(
    OUTPUT_DIR / "site_coordinates.csv",
    index=False,
)


# ============================================================
# PLOT 6
# SITE LOCATIONS
# ============================================================

print("Creating Plot 6: site locations...")

fig, ax = plt.subplots(figsize=(12, 7))

for group in [
    "Training",
    "Spatial",
]:

    subset = coordinates[coordinates["group"] == group]

    ax.scatter(
        subset["longitude"],
        subset["latitude"],
        s=35,
        alpha=0.8,
        label=group,
    )

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("Training and spatial sites")

ax.set_xlim(-180, 180)
ax.set_ylim(-60, 85)

ax.legend()

plt.tight_layout()

fig.savefig(
    OUTPUT_DIR / "06_site_locations.png",
    dpi=150,
)

plt.close(fig)


# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 80)
print("DIAGNOSTICS COMPLETE")
print("=" * 80)

print(f"\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated plots:")

for path in sorted(OUTPUT_DIR.glob("*.png")):
    print(f"  {path.name}")

print("\nGenerated tables:")

for path in sorted(OUTPUT_DIR.glob("*.csv")):
    print(f"  {path.name}")
