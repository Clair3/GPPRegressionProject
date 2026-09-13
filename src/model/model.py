# model.py

import torch
import torch.nn as nn

from .blocks import (
    build_encoder,
    DayOfYearEncoding,
    MixerBlock,
)


def days_to_steps(
    days: int,
    sampling_days: int,
) -> int:

    return max(
        1,
        round(days / sampling_days),
    )


class GPPModel(nn.Module):
    """
    GPP regression model supporting:

        1. historical GPP + environmental history
        2. no history

    Forecast input always consists of the environmental
    variables for the prediction period.
    """

    def __init__(
        self,
        config,
        experiment_name,
    ):

        super().__init__()

        dataset_config = config.dataset

        experiment_config = config.experiments[experiment_name]

        model_config = config.model

        # --------------------------------------------------------
        # Configuration
        # --------------------------------------------------------

        self.use_history = bool(experiment_config.use_history)

        self.history_features = list(experiment_config.history_features)

        forecast_dim = len(dataset_config.features)

        history_dim = len(self.history_features)

        d_model = int(model_config.d_model)

        context_length = days_to_steps(
            dataset_config.context_days,
            dataset_config.sampling_days,
        )

        prediction_length = days_to_steps(
            dataset_config.prediction_days,
            dataset_config.sampling_days,
        )

        self.doy_encoding = DayOfYearEncoding()

        encoder_kwargs = {
            "num_heads": model_config.num_heads,
            "num_layers": model_config.num_layers,
            "dropout": model_config.dropout,
            "use_cls": False,
        }

        # --------------------------------------------------------
        # Forecast encoder
        # --------------------------------------------------------

        self.weather_encoder = build_encoder(
            name="transformer",
            input_dim=(forecast_dim + 2),
            sequence_length=(prediction_length),
            d_model=d_model,
            **encoder_kwargs,
        )

        # --------------------------------------------------------
        # History encoder
        # --------------------------------------------------------

        if self.use_history:

            self.hist_encoder = build_encoder(
                name="transformer",
                input_dim=(history_dim + 2),
                sequence_length=(context_length),
                d_model=d_model,
                **encoder_kwargs,
            )

            self.cross_attention = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=model_config.num_heads,
                dropout=model_config.dropout,
                batch_first=True,
            )

            self.fusion = nn.Sequential(
                nn.Linear(
                    2 * d_model,
                    d_model,
                ),
                nn.GELU(),
                nn.Dropout(model_config.dropout),
            )

        else:

            self.hist_encoder = None

            self.cross_attention = None

            self.fusion = None

        # --------------------------------------------------------
        # Mixer
        # --------------------------------------------------------

        self.mixers = nn.Sequential(
            *[
                MixerBlock(
                    d_model=d_model,
                    dropout=model_config.dropout,
                )
                for _ in range(model_config.mixer_layers)
            ]
        )

        # --------------------------------------------------------
        # Regression head
        # --------------------------------------------------------

        self.head = nn.Linear(
            d_model,
            1,
        )

    # ==========================================================
    # DOY
    # ==========================================================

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

    # ==========================================================
    # Forward
    # ==========================================================

    def forward(
        self,
        batch,
    ):

        # --------------------------------------------------------
        # Forecast
        # --------------------------------------------------------

        forecast = batch["forecast"]

        forecast = self._with_doy(
            forecast,
            batch["forecast_doy"],
        )

        forecast_features = self.weather_encoder(forecast)

        # --------------------------------------------------------
        # No-history experiment
        # --------------------------------------------------------

        if not self.use_history:

            x = forecast_features

        # --------------------------------------------------------
        # History experiment
        # --------------------------------------------------------

        else:

            history = batch["history"]

            history = self._with_doy(
                history,
                batch["hist_doy"],
            )

            history_features = self.hist_encoder(history)

            history_context, _ = self.cross_attention(
                query=forecast_features,
                key=history_features,
                value=history_features,
            )

            x = torch.cat(
                [
                    forecast_features,
                    history_context,
                ],
                dim=-1,
            )

            x = self.fusion(x)

        # --------------------------------------------------------
        # Mixer
        # --------------------------------------------------------

        x = self.mixers(x)

        # --------------------------------------------------------
        # Prediction
        # --------------------------------------------------------

        prediction = self.head(x)

        return prediction.squeeze(-1)
