from __future__ import annotations

import torch
import torch.nn.functional as F


def trajectory_mse(predictions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return per-head trajectory MSE with shape [batch, heads]."""

    target = target.unsqueeze(1)
    return ((predictions - target) ** 2).mean(dim=(-1, -2))


def _annealed_weights(distances: torch.Tensor, tau: float) -> torch.Tensor:
    tau = max(float(tau), 1e-6)
    return torch.softmax(-distances.detach() / tau, dim=1)


def timemcl_loss(
    predictions: torch.Tensor,
    target: torch.Tensor,
    scores: torch.Tensor | None = None,
    variant: str = "wta",
    epsilon: float = 0.05,
    tau: float = 0.1,
    score_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute WTA-style TimeMCL loss.

    predictions: [batch, heads, prediction_length, features]
    target: [batch, prediction_length, features]
    scores: optional logits with shape [batch, heads]
    """

    distances = trajectory_mse(predictions, target)
    winners = distances.argmin(dim=1)

    if variant == "wta":
        forecast_loss = distances.gather(1, winners[:, None]).mean()
    elif variant == "relaxed":
        num_heads = distances.shape[1]
        weights = torch.full_like(distances, float(epsilon) / max(num_heads - 1, 1))
        weights.scatter_(1, winners[:, None], 1.0 - float(epsilon))
        forecast_loss = (weights * distances).sum(dim=1).mean()
    elif variant == "annealed":
        weights = _annealed_weights(distances, tau=tau)
        forecast_loss = (weights * distances).sum(dim=1).mean()
    else:
        raise ValueError(f"Unknown TimeMCL loss variant: {variant}")

    score_loss = torch.zeros((), device=predictions.device)
    if scores is not None:
        score_loss = F.cross_entropy(scores, winners)

    loss = forecast_loss + score_weight * score_loss
    metrics = {
        "loss": loss.detach(),
        "forecast_loss": forecast_loss.detach(),
        "score_loss": score_loss.detach(),
        "winner_entropy": _winner_entropy(winners, predictions.shape[1]).detach(),
    }
    return loss, metrics


def _winner_entropy(winners: torch.Tensor, num_heads: int) -> torch.Tensor:
    counts = torch.bincount(winners, minlength=num_heads).float()
    probs = counts / counts.sum().clamp_min(1.0)
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum()
    return entropy / torch.log(torch.tensor(float(num_heads), device=winners.device))

