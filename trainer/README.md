# Maxi Yatzy Neural Win-Probability Trainer

Offline PyTorch (CUDA) training pipeline for the 6-dice Maxi Yatzy (2–5 players) Max-Win-Probability bot.

This directory is intentionally excluded from the static file allowlist in `server/index.js`.

## Architecture (Option B+)

1. **Exact Within-Turn Expectimax DP (`maxi_dp.py`)**
   - 462 canonical 6-dice rolls & 462 canonical proper holds, matching `shared/rules.js`.
   - Exact `462 x 462` multinomial hold-to-roll transition matrix batched on GPU.
2. **Stage 1 — Distributional Warm-Start**
   - Shared single-player Sheet Encoder predicting remaining/final score distributions (validated against Maxi Yatzy par `496.63`).
3. **Stage 2 — Multiplayer AlphaZero Self-Play (2–5 Players)**
   - Permutation-invariant opponent encoder + residual win-probability head over the analytical CDF win-probability prior.
   - Exported compact weights for zero-dependency Node.js inference in solo bot play.

## Environment Setup

Uses Python 3.12 (`trainer/.venv/`) with PyTorch CUDA (`cu128`).

## Known flaw in these benchmarks: the 16-roll cap

The training and evaluation loops in this directory stop a turn at 16 rolls (`max_rolls_cap=16`). The real game has no such limit, and saving up rolls is worth points. The exact Max-EV strategy averages 491.95 ±2.33 with the cap and 497.86 ±2.22 without it (theory: 496.63).

Win rates "against Max-EV" measured here were therefore taken against a weakened opponent. Without the cap, CaROLINa v2 is level with Max-EV, TURID is level or slightly behind, and CaROLINa v1 is clearly behind. The main README has the figures. Use `tools/benchmark_bots.js`, which plays by the server's own rules, to compare robots.

## TURID da DESTROYER (`exact/`)

TURID da DESTROYER needs little training, because the expected scores come from the solved game. Only the spread of the remaining score around that mean is learned. To rebuild `server/maxi_shape.bin`:

```sh
npm run build:tables
cd trainer/exact
python -m ziglang cc -O3 -march=native -o make_playouts make_playouts.c   # pip install ziglang, or use any C compiler
./make_playouts <maxi-ev-v1.f32> 16 4700000 1 playouts.bin
../.venv/Scripts/python train_shape.py <maxi-ev-v1.f32> playouts.bin
```

`npm run build:tables` prints where it put the table. The playouts take about a quarter of an hour, the training a few minutes on a GPU. The shipped weights were fitted to 60 million sheets. Playout files take 8 bytes per sheet, so write them outside synchronised folders.
