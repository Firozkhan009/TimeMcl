from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


@dataclass
class SyntheticConfig:
    context_length: int = 32
    prediction_length: int = 32
    num_series: int = 4096
    num_features: int = 1
    noise_std: float = 0.05
    seed: int = 7


class SyntheticWindowDataset(Dataset):
    """Multimodal windows where identical-looking contexts can branch into futures."""

    def __init__(self, config: SyntheticConfig):
        self.config = config
        generator = torch.Generator().manual_seed(config.seed)
        self.contexts, self.targets = self._make_windows(generator)

    def _make_windows(self, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        total = cfg.context_length + cfg.prediction_length
        grid = torch.linspace(0.0, 1.0, total)

        contexts = []
        targets = []
        for _ in range(cfg.num_series):
            amplitude = torch.empty(1).uniform_(0.7, 1.3, generator=generator)
            phase = torch.empty(1).uniform_(0.0, 2.0 * math.pi, generator=generator)
            trend = torch.empty(1).uniform_(-0.4, 0.4, generator=generator)
            branch = torch.randint(0, 4, (1,), generator=generator).item()

            base = amplitude * torch.sin(2.0 * math.pi * grid + phase)
            base = base + trend * (grid - 0.5)

            future_grid = grid[cfg.context_length :]
            future = base[cfg.context_length :].clone()
            if branch == 0:
                future = future + 0.6 * torch.sin(4.0 * math.pi * future_grid)
            elif branch == 1:
                future = future - 0.6 * torch.sin(4.0 * math.pi * future_grid)
            elif branch == 2:
                future = future + 0.45
            else:
                future = future - 0.45

            noise = cfg.noise_std * torch.randn(total, generator=generator)
            series = base + noise
            context = series[: cfg.context_length]
            target = future + cfg.noise_std * torch.randn(cfg.prediction_length, generator=generator)

            contexts.append(context.unsqueeze(-1))
            targets.append(target.unsqueeze(-1))

        return torch.stack(contexts), torch.stack(targets)

    def __len__(self) -> int:
        return self.contexts.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.contexts[index], self.targets[index]

