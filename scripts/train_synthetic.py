from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from timemcl import SyntheticWindowDataset, TimeMCL, timemcl_loss
from timemcl.data import SyntheticConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a compact TimeMCL model on synthetic data.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--context-length", type=int, default=32)
    parser.add_argument("--prediction-length", type=int, default=32)
    parser.add_argument("--num-series", type=int, default=4096)
    parser.add_argument("--loss", choices=["wta", "relaxed", "annealed"], default="wta")
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--tau-start", type=float, default=1.0)
    parser.add_argument("--tau-end", type=float, default=0.05)
    parser.add_argument("--score-weight", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SyntheticWindowDataset(
        SyntheticConfig(
            context_length=args.context_length,
            prediction_length=args.prediction_length,
            num_series=args.num_series,
            seed=args.seed,
        )
    )
    train_size = int(0.85 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    model = TimeMCL(
        input_size=1,
        prediction_length=args.prediction_length,
        num_heads=args.num_heads,
        hidden_size=args.hidden_size,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        tau = cosine_anneal(args.tau_start, args.tau_end, epoch - 1, args.epochs)
        train_metrics = run_epoch(model, train_loader, optimizer, device, args, tau)
        val_metrics = run_epoch(model, val_loader, None, device, args, tau)
        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_entropy={val_metrics['winner_entropy']:.3f} "
            f"tau={tau:.4f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_dir / "timemcl_synthetic.pt")
    if args.no_plot:
        print(f"saved model to {args.output_dir.resolve()}")
    else:
        save_forecast_svg(model, val_set, device, args.output_dir / "forecast.svg")
        print(f"saved model and SVG plot to {args.output_dir.resolve()}")


def run_epoch(model, loader, optimizer, device, args, tau: float) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "forecast_loss": 0.0, "score_loss": 0.0, "winner_entropy": 0.0}
    count = 0

    iterator = tqdm(loader, leave=False, disable=True)
    for context, target in iterator:
        context = context.to(device)
        target = target.to(device)

        with torch.set_grad_enabled(training):
            predictions, scores = model(context)
            loss, metrics = timemcl_loss(
                predictions,
                target,
                scores=scores,
                variant=args.loss,
                epsilon=args.epsilon,
                tau=tau,
                score_weight=args.score_weight,
            )
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        batch_size = context.shape[0]
        count += batch_size
        for key in totals:
            totals[key] += float(metrics[key]) * batch_size

    return {key: value / count for key, value in totals.items()}


def cosine_anneal(start: float, end: float, step: int, total_steps: int) -> float:
    if total_steps <= 1:
        return end
    weight = 0.5 * (1.0 + math.cos(math.pi * step / (total_steps - 1)))
    return end + (start - end) * weight


@torch.no_grad()
def save_forecast_svg(model, dataset, device, path: Path) -> None:
    model.eval()
    context, target = dataset[0]
    predictions, probabilities = model.forecast(context.unsqueeze(0).to(device))
    predictions = predictions.squeeze(0).cpu()
    probabilities = probabilities.squeeze(0).cpu()

    context = context.squeeze(-1)
    target = target.squeeze(-1)
    horizon_start = len(context)
    width, height = 960, 380
    pad_left, pad_right, pad_top, pad_bottom = 54, 24, 28, 42
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    all_values = [context, target] + [forecast.squeeze(-1) for forecast in predictions]
    values = torch.cat(all_values)
    y_min = float(values.min()) - 0.1
    y_max = float(values.max()) + 0.1
    total_steps = len(context) + len(target)

    def xy(step: int, value: float) -> tuple[float, float]:
        x = pad_left + plot_w * step / max(total_steps - 1, 1)
        y = pad_top + plot_h * (1.0 - (value - y_min) / max(y_max - y_min, 1e-6))
        return x, y

    def polyline(series: torch.Tensor, start: int, stroke: str, opacity: float = 1.0, dash: str = "") -> str:
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(start + i, float(v)) for i, v in enumerate(series)))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return (
            f'<polyline points="{points}" fill="none" stroke="{stroke}" '
            f'stroke-width="2" opacity="{opacity:.3f}"{dash_attr}/>'
        )

    colors = ["#2f80ed", "#eb5757", "#27ae60", "#9b51e0", "#f2994a", "#00a3a3", "#b83280", "#4f4f4f"]
    horizon_x, _ = xy(horizon_start, y_min)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<rect x="{horizon_x:.1f}" y="{pad_top}" width="{width - pad_right - horizon_x:.1f}" height="{plot_h}" fill="#ffe08a" opacity="0.22"/>',
        f'<line x1="{pad_left}" y1="{pad_top + plot_h}" x2="{width - pad_right}" y2="{pad_top + plot_h}" stroke="#333"/>',
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + plot_h}" stroke="#333"/>',
        '<text x="54" y="22" font-family="Arial" font-size="16" fill="#111">TimeMCL synthetic forecast hypotheses</text>',
        polyline(context, 0, "#111111", 1.0),
        polyline(target, horizon_start, "#111111", 0.9, "6 5"),
    ]
    for head_index, forecast in enumerate(predictions):
        opacity = 0.25 + 0.65 * float(probabilities[head_index])
        svg.append(polyline(forecast.squeeze(-1), horizon_start, colors[head_index % len(colors)], opacity))

    svg.extend(
        [
            f'<text x="{pad_left}" y="{height - 12}" font-family="Arial" font-size="12" fill="#333">context</text>',
            f'<text x="{horizon_x + 8:.1f}" y="{height - 12}" font-family="Arial" font-size="12" fill="#333">prediction window</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    main()
