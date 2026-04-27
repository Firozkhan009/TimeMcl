from __future__ import annotations

import torch
from torch import nn


class TimeMCL(nn.Module):
    """Small LSTM TimeMCL model with multiple trajectory heads."""

    def __init__(
        self,
        input_size: int,
        prediction_length: int,
        num_heads: int = 8,
        hidden_size: int = 64,
        num_layers: int = 2,
        use_score_heads: bool = True,
    ):
        super().__init__()
        self.prediction_length = prediction_length
        self.num_heads = num_heads
        self.input_size = input_size
        self.use_score_heads = use_score_heads

        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.forecast_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_size),
                    nn.Linear(hidden_size, prediction_length * input_size),
                )
                for _ in range(num_heads)
            ]
        )
        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, num_heads),
        )

    def forward(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, (hidden, _) = self.encoder(context)
        state = hidden[-1]
        forecasts = [head(state) for head in self.forecast_heads]
        forecasts = torch.stack(forecasts, dim=1)
        forecasts = forecasts.view(
            context.shape[0],
            self.num_heads,
            self.prediction_length,
            self.input_size,
        )

        scores = self.score_head(state) if self.use_score_heads else None
        return forecasts, scores

    @torch.no_grad()
    def forecast(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        predictions, scores = self(context)
        if scores is None:
            probabilities = torch.full(
                (context.shape[0], self.num_heads),
                1.0 / self.num_heads,
                device=context.device,
            )
        else:
            probabilities = torch.softmax(scores, dim=1)
        return predictions, probabilities

