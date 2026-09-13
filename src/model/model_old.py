import torch
import torch.nn as nn

# Use the existing implementations from your pipeline.
# Adjust these imports to the actual location in your project.
from .blocks import (
    build_encoder,
    DayOfYearEncoding,
    MixerBlock,
)


def days_to_steps(days: int, sampling_days: int) -> int:
    return max(1, round(days / sampling_days))


class GPPModel(nn.Module):
    """
    GPP sequence-to-sequence regression model.

    """

    def __init__(self, config):

        super().__init__()

        # ==========================================================
        # GPP configuration
        # ==========================================================

        dataset_config = config.dataset

        n_features = len(dataset_config.features)

        # We explicitly use EVI as the vegetation-like variable.
        #
        # This is not a new YAML structure. It is simply the
        # interpretation of the existing 9-feature list.
        self.evi_idx = 0

        self.weather_indices = list(range(1, n_features))

        veg_dim = 1
        weather_dim = n_features - 1

        context_length = days_to_steps(
            dataset_config.context_days,
            dataset_config.sampling_days,
        )

        prediction_length = days_to_steps(
            dataset_config.prediction_days,
            dataset_config.sampling_days,
        )

        model_config = config.model
        d_model = model_config.d_model

        # ==========================================================
        # Day-of-year encoding
        # ==========================================================

        self.doy_encoding = DayOfYearEncoding()

        # ==========================================================
        # Encoder configuration
        # ==========================================================

        encoder_kwargs = {
            "num_heads": model_config.num_heads,
            "num_layers": model_config.num_layers,
            "dropout": model_config.dropout,
            "use_cls": False,
        }

        # ==========================================================
        # History
        # ==========================================================
        #
        # Existing EVI model:
        #
        # vegetation_history + weather_history
        #
        # GPP:
        #
        # EVI + environmental variables
        #
        # So this remains:
        #
        # 1 + 8 + DOY(2) = 11 input channels.
        # ==========================================================

        climate_dim = veg_dim + weather_dim

        self.hist_encoder = build_encoder(
            name="transformer",
            input_dim=climate_dim + 2,
            sequence_length=context_length,
            d_model=d_model,
            **encoder_kwargs,
        )

        # ==========================================================
        # Future environmental variables
        # ==========================================================
        #
        # Important:
        # We DO NOT give future GPP to the model.
        #
        # Future input is:
        #
        # LST_Day
        # P_sum
        # SW_IN_min
        # SW_IN_max
        # TA_min
        # TA_max
        # VPD_min
        # VPD_max
        #
        # + DOY.
        # ==========================================================

        self.weather_encoder = build_encoder(
            name="transformer",
            input_dim=weather_dim + 2,
            sequence_length=prediction_length,
            d_model=d_model,
            **encoder_kwargs,
        )

        # ==========================================================
        # Cross attention
        # ==========================================================

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=model_config.num_heads,
            dropout=model_config.dropout,
            batch_first=True,
        )

        # ==========================================================
        # Fusion
        # ==========================================================

        self.fusion = nn.Sequential(
            nn.Linear(
                2 * d_model,
                d_model,
            ),
            nn.GELU(),
            nn.Dropout(model_config.dropout),
        )

        # ==========================================================
        # Mixer
        # ==========================================================

        self.mixers = nn.Sequential(
            *[
                MixerBlock(
                    d_model=d_model,
                    dropout=model_config.dropout,
                )
                for _ in range(model_config.mixer_layers)
            ]
        )

        # ==========================================================
        # GPP prediction head
        # ==========================================================
        #
        # EVI model:
        #
        #     Linear(d_model, veg_dim)
        #
        # GPP:
        #
        #     Linear(d_model, 1)
        #
        # because there is one target: GPP_p90.
        # ==========================================================

        self.head = nn.Linear(
            d_model,
            1,
        )

    def _with_doy(
        self,
        x,
        doy,
    ):

        return torch.cat(
            [
                x,
                self.doy_encoding(doy),
            ],
            dim=-1,
        )

    def forward(
        self,
        batch,
    ):

        # ==========================================================
        # Input
        # ==========================================================

        history = batch["history"]

        forecast = batch["forecast"]

        # history:
        # [B, 365, 9]
        #
        # forecast:
        # [B, 30, 9]

        # ==========================================================
        # Split features
        # ==========================================================

        # EVI
        evi_history = history[
            ...,
            self.evi_idx : self.evi_idx + 1,
        ]

        # Environmental variables
        weather_history = history[
            ...,
            self.weather_indices,
        ]

        weather_forecast = forecast[
            ...,
            self.weather_indices,
        ]

        # ==========================================================
        # History
        # ==========================================================

        hist = torch.cat(
            [
                evi_history,
                weather_history,
            ],
            dim=-1,
        )

        hist = self._with_doy(
            hist,
            batch["hist_doy"],
        )

        hist_features = self.hist_encoder(hist)

        # ==========================================================
        # Future environmental variables
        # ==========================================================

        weather = self._with_doy(
            weather_forecast,
            batch["forecast_doy"],
        )

        weather_features = self.weather_encoder(weather)

        # ==========================================================
        # Retrieve relevant history
        # ==========================================================

        history_context, _ = self.cross_attention(
            query=weather_features,
            key=hist_features,
            value=hist_features,
        )

        # ==========================================================
        # Fusion
        # ==========================================================

        x = torch.cat(
            [
                weather_features,
                history_context,
            ],
            dim=-1,
        )

        x = self.fusion(x)

        # ==========================================================
        # Mixer
        # ==========================================================

        x = self.mixers(x)

        # ==========================================================
        # GPP regression
        # ==========================================================

        prediction = self.head(x)

        # [B, prediction_days, 1]
        #
        # Return [B, prediction_days] to match
        # GPPDataset["target"].

        return prediction.squeeze(-1)
