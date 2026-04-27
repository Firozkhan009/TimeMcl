# TimeMCL Learning Implementation

This repository is a compact, readable implementation of the main idea from:

> Adrien Cortes, Remi Rehm, Victor Letzelter. "Winner-takes-all for Multivariate Probabilistic Time Series Forecasting." ICML 2025. arXiv:2506.05515.

The paper introduces TimeMCL, a probabilistic forecasting method that predicts several plausible futures in one forward pass. It uses Multiple Choice Learning with a Winner-Takes-All loss: each training target updates only the prediction head that is closest to the true future. Over training, the heads behave like a conditional codebook of representative future trajectories.

## What This Implements

- A shared LSTM encoder for context windows.
- Multiple forecast heads, one per hypothesis.
- Optional score heads that learn which hypothesis is likely to win.
- WTA, relaxed WTA, and annealed softmin variants.
- Synthetic multimodal time-series data for fast experiments.
- A training script that saves an SVG forecast visualization.

This is not a full reproduction of the ICML benchmark suite. It is a learning-first implementation that makes the method easy to inspect and modify.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train On Synthetic Data

```bash
python scripts/train_synthetic.py --epochs 30 --num-heads 8 --loss wta
```

Try the relaxed or annealed variants:

```bash
python scripts/train_synthetic.py --loss relaxed --epsilon 0.05
python scripts/train_synthetic.py --loss annealed --tau-start 1.0 --tau-end 0.05
```

Outputs are written to `outputs/`, including an SVG plot of all predicted futures for a held-out context.

## Reading Map

Read the paper in this order:

1. Sections 1 and 4: understand the motivation and training scheme.
2. Section 5.1: connect WTA training to conditional quantization.
3. Section 6: see how TimeMCL is evaluated against probabilistic forecasters.
4. Appendix C: implementation and metric details for full benchmark reproduction.

The key equation in practice is simple:

```text
winner = argmin_k distance(prediction_k, target)
loss = distance(prediction_winner, target)
```

Score heads add a binary classification target saying which head won.

## Next Steps

- Replace the synthetic generator with a real dataset window loader.
- Add multivariate benchmark preprocessing.
- Add CRPS, distortion, RMSE, and total variation metrics.
- Compare against a one-head LSTM and sampling baselines.
