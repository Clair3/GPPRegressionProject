import torch
import torch.nn as nn
import math


class DayOfYearEncoding(nn.Module):
    """Stateless: turns integer day-of-year (0-364) into 2 channels (sin, cos)."""

    def __init__(self, period: int = 365):
        super().__init__()
        self.period = period

    def forward(self, doy: torch.Tensor) -> torch.Tensor:
        # doy: [B, T] integer or float day-of-year
        angle = 2 * math.pi * doy.float() / self.period
        return torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)  # [B, T, 2]


class ClassicPositionalEncoding(nn.Module):
    """Classical Positional encoding for transformer"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class MixerBlock(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()

        self.time_norm = nn.LayerNorm(d_model)
        self.feature_norm = nn.LayerNorm(d_model)

        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

        self.feature_mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):

        # temporal mixing
        y = self.time_norm(x)
        y = y.transpose(1, 2)
        y = self.time_mlp(y.transpose(1, 2))
        x = x + y

        # feature mixing
        y = self.feature_norm(x)
        y = self.feature_mlp(y)
        x = x + y

        return x


def build_encoder(
    name,
    input_dim,
    sequence_length,
    d_model,
    **kwargs,
):
    if name == "transformer":
        return TimeSeriesTransformerEncoder(
            input_dim=input_dim,
            sequence_length=sequence_length,
            d_model=d_model,
            num_heads=kwargs["num_heads"],
            num_layers=kwargs["num_layers"],
            dropout=kwargs["dropout"],
            use_cls=kwargs.get("use_cls", False),
        )

    else:
        raise ValueError(f"Unknown encoder: {name}")


class TimeSeriesTransformerEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        sequence_length,
        d_model,
        num_heads,
        num_layers,
        dropout,
        use_cls=False,
    ):
        super().__init__()
        self.use_cls = use_cls

        self.linear_layer = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.positional_encoding = ClassicPositionalEncoding(
            d_model, max_len=sequence_length
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model
        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        nn.init.xavier_uniform_(self.linear_layer.weight)
        if self.linear_layer.bias is not None:
            nn.init.zeros_(self.linear_layer.bias)
        if self.use_cls:
            nn.init.normal_(self.cls_token, mean=0, std=0.02)

    def forward(self, x):
        """
        x: [B, T, input_dim] - input time series
        """
        B, T, _ = x.size()
        # PyTorch transformer expects: True = IGNORE, False = ATTEND
        padding_mask = torch.isnan(x).any(dim=-1)  # [B, T]
        x = torch.nan_to_num(x, nan=0.0)

        x = self.linear_layer(x)  # [B, T, d_model]
        x = self.positional_encoding(x)

        if self.use_cls:
            cls = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls, x], dim=1)
            cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=x.device)
            padding_mask = torch.cat([cls_mask, padding_mask], dim=1)

        return self.transformer(x, src_key_padding_mask=padding_mask)
