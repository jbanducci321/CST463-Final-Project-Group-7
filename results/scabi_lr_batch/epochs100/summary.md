# Batch size x learning-rate schedule (100 epochs)

Validation set, mean ± std over seeds 0, 1, 2. Sorted by best whole-CAPTCHA accuracy.
Best = highest validation whole-CAPTCHA accuracy at any epoch. Gap = train minus validation char accuracy at the end.

| Setup | Final char acc | Final captcha acc | Best captcha acc | vs baseline | Best epoch (mean) | Gap | Seed 2 best captcha | Seeds |
|---|---|---|---|---|---|---|---|---|
| Batch 64, cosine LR from 1e-4 | 0.846 ± 0.017 | 0.508 ± 0.042 | **0.513 ± 0.044** | +25.2 pts | 83 | 0.154 | 0.550 | 3/3 |
| Batch 64, cosine LR from 3e-4 | 0.835 ± 0.012 | 0.446 ± 0.021 | **0.452 ± 0.016** | +19.2 pts | 58 | 0.165 | 0.431 | 3/3 |
| Batch 32, cosine LR from 3e-4 | 0.785 ± 0.028 | 0.325 ± 0.072 | **0.333 ± 0.069** | +7.3 pts | 60 | 0.215 | 0.237 | 3/3 |
| Batch 16, cosine LR from 3e-4 | 0.752 ± 0.062 | 0.283 ± 0.118 | **0.298 ± 0.121** | +3.7 pts | 69 | 0.248 | 0.206 | 3/3 |
| Batch 64, flat LR 1e-3 (baseline) | 0.715 ± 0.083 | 0.250 ± 0.121 | **0.260 ± 0.119** | — | 84 | 0.285 | 0.094 | 3/3 |
| Batch 64, cosine LR from 1e-3 | 0.710 ± 0.068 | 0.208 ± 0.102 | **0.235 ± 0.102** | -2.5 pts | 48 | 0.290 | 0.113 | 3/3 |
| Batch 32, flat LR 1e-3 | 0.524 ± 0.204 | 0.100 ± 0.077 | **0.102 ± 0.074** | -15.8 pts | 73 | 0.296 | 0.006 | 3/3 |
| Batch 32, cosine LR from 1e-3 | 0.448 ± 0.225 | 0.075 ± 0.085 | **0.079 ± 0.087** | -18.1 pts | 41 | 0.309 | 0.000 | 3/3 |
| Batch 16, cosine LR from 1e-3 | 0.289 ± 0.172 | 0.031 ± 0.044 | **0.033 ± 0.047** | -22.7 pts | 24 | 0.225 | 0.000 | 3/3 |
| Batch 16, flat LR 1e-3 | 0.263 ± 0.189 | 0.012 ± 0.018 | **0.023 ± 0.032** | -23.8 pts | 19 | 0.191 | 0.000 | 3/3 |
| Batch 64, cosine LR from 3e-3 | 0.283 ± 0.101 | 0.004 ± 0.006 | **0.008 ± 0.008** | -25.2 pts | 56 | 0.218 | 0.000 | 3/3 |
| Batch 32, cosine LR from 3e-3 | 0.140 ± 0.069 | 0.000 ± 0.000 | **0.000 ± 0.000** | -26.0 pts | 1 | 0.054 | 0.000 | 3/3 |
| Batch 16, cosine LR from 3e-3 | 0.095 ± 0.005 | 0.000 ± 0.000 | **0.000 ± 0.000** | -26.0 pts | 1 | 0.019 | 0.000 | 3/3 |

Full per-seed numbers: `summary.txt`. Per-epoch history of every run: `runs.json`.
Plots: `heatmap.png` (mean best captcha accuracy per setup), `curves.png` (validation curves).
