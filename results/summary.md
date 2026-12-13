# Waterbirds results

Finished runs: 55. Selection: best worst-group validation accuracy (over epochs and settings), then test accuracy of that model.
Average = test accuracy weighted by training group proportions, as in the paper.

## Test accuracy of the selected model per arm (mean ± SD over seeds)

| Arm | seeds | Worst-group | Average | Per seed (worst-group) | Selected settings |
|---|---|---|---|---|---|
| ERM | 3 | 71.2 ± 0.3 | 97.2 ± 0.0 | s0: 71.3, s1: 71.4, s2: 70.9 | s0: lr0.001_wd0.0001 @ep10, s1: lr0.001_wd0.0001 @ep142, s2: lr0.001_wd0.0001 @ep35 |
| Class-balanced ERM | 3 | 71.8 ± 0.4 | 97.4 ± 0.1 | s0: 72.1, s1: 71.8, s2: 71.3 | s0: lr0.0001_wd0.1 @ep84, s1: lr0.0001_wd0.1 @ep104, s2: lr0.0001_wd0.1 @ep118 |
| JTT | 3 | 88.1 ± 1.5 | 92.5 ± 0.7 | s0: 86.5, s1: 88.6, s2: 89.3 | s0: lr1e-05_wd1_lam100 @ep23, s1: lr1e-05_wd1_lam100 @ep23, s2: lr1e-05_wd1_lam50 @ep29 |
| Matched random | 3 | 69.4 ± 2.1 | 97.1 ± 0.1 | s0: 71.1, s1: 70.1, s2: 67.1 | s0: lr0.0001_wd0.1_lam100 @ep86, s1: lr0.0001_wd0.1_lam20 @ep99, s2: lr0.0001_wd0.1_lam100 @ep104 |

Paper (Table 1, 300 epochs): ERM 72.6 worst / 97.3 avg; JTT 86.7 worst / 93.3 avg.

## Main hypothesis: does class balancing close more than half of the ERM→JTT gap?

| seed | ERM | CB | JTT | JTT−ERM gap | fraction closed |
|---|---|---|---|---|---|
| 0 | 71.3 | 72.1 | 86.5 | 15.1 | 0.05 |
| 1 | 71.4 | 71.8 | 88.6 | 17.2 | 0.02 |
| 2 | 70.9 | 71.3 | 89.3 | 18.3 | 0.02 |

Fraction of gap closed, from the means: **0.03**  (per seed: 0.05, 0.02, 0.02)
Verdict: **supports H0 (class-balanced ERM closes at most half the gap in every seed)**.

## Mechanism hypothesis: is JTT within ±3 points of matched random upweighting?

| seed | JTT | Matched random | JTT − MR |
|---|---|---|---|
| 0 | 86.5 | 71.1 | +15.4 |
| 1 | 88.6 | 70.1 | +18.5 |
| 2 | 89.3 | 67.1 | +22.1 |

Mean difference +18.7 points (SD 3.4), 90% CI [+13.0, +24.4] (t-interval, 3 paired seeds; a 90% CI inside ±3 is the TOST equivalence test at α = 0.05).
Verdict: **supports H0 (JTT beats matched random by more than 3 points)**.

## Secondary: JTT vs matched random at JTT's setting (lr1e-05_wd1; λ and epoch still selected on validation)

| seed | JTT | Matched random | JTT − MR |
|---|---|---|---|
| 0 | 86.5 | 56.9 | +29.6 |
| 1 | 88.6 | 49.4 | +39.2 |
| 2 | 89.3 | 46.3 | +43.0 |

Mean difference +37.3 points (SD 6.9), 90% CI [+25.6, +48.9] (t-interval, 3 paired seeds; a 90% CI inside ±3 is the TOST equivalence test at α = 0.05).

JTT at this setting: worst-group 88.1 ± 1.5, average 92.5 ± 0.7; selected s0: lr1e-05_wd1_lam100 @ep23, s1: lr1e-05_wd1_lam100 @ep23, s2: lr1e-05_wd1_lam50 @ep29.
Matched random at this setting: worst-group 50.8 ± 5.5, average 95.7 ± 0.1; selected s0: lr1e-05_wd1_lam50 @ep41, s1: lr1e-05_wd1_lam20 @ep69, s2: lr1e-05_wd1_lam20 @ep79.

Per-group test accuracy at this setting (mean over seeds):

| Group | JTT | Matched random |
|---|---|---|
| landbird/land | 93.5 | 99.0 |
| landbird/water | 88.4 | 51.6 |
| waterbird/land | 89.4 | 51.3 |
| waterbird/water | 90.1 | 95.0 |

## Error sets (identification model at epoch T)

Paper Table 3 enrichment: waterbird/land 15.9x, landbird/water 7.0x, waterbird/water 2.4x, landbird/land 0.02x.

| lr | wd | seed | size | landbird/land | landbird/water | waterbird/land | waterbird/water |
|---|---|---|---|---|---|---|---|
| 1e-05 | 1 | 0 | 229 | 8 (0.05x) | 59 (6.71x) | 46 (17.20x) | 116 (2.30x) |
| 1e-05 | 1 | 1 | 240 | 7 (0.04x) | 68 (7.38x) | 49 (17.48x) | 116 (2.19x) |
| 1e-05 | 1 | 2 | 232 | 4 (0.02x) | 71 (7.98x) | 52 (19.19x) | 105 (2.05x) |
| 0.0001 | 0.1 | 0 | 2 | 0 (0.00x) | 0 (0.00x) | 1 (42.81x) | 1 (2.27x) |
| 0.0001 | 0.1 | 1 | 5 | 0 (0.00x) | 2 (10.42x) | 2 (34.25x) | 1 (0.91x) |
| 0.0001 | 0.1 | 2 | 2 | 0 (0.00x) | 0 (0.00x) | 2 (85.62x) | 0 (0.00x) |
| 0.001 | 0.0001 | 0 | 0 | 0 (nanx) | 0 (nanx) | 0 (nanx) | 0 (nanx) |
| 0.001 | 0.0001 | 1 | 0 | 0 (nanx) | 0 (nanx) | 0 (nanx) | 0 (nanx) |
| 0.001 | 0.0001 | 2 | 0 | 0 (nanx) | 0 (nanx) | 0 (nanx) | 0 (nanx) |

## Replication run (JTT, lr 1e-5, wd 1, λ 100, seed 0, 300 epochs)

Selected epoch 23: test worst-group 86.5, average 92.3 (paper: 86.7 / 93.3).
Best epoch within the first 150 epochs: 23: test worst-group 86.5, average 92.3.
The epoch cap did not change the selected model.

## Missing runs

- skipped: results/CUB/main/runs/mr/lr0.001_wd0.0001_lam100/s2
- skipped: results/CUB/main/runs/mr/lr0.001_wd0.0001_lam100/s1
- skipped: results/CUB/main/runs/mr/lr0.001_wd0.0001_lam100/s0
- skipped: results/CUB/main/runs/mr/lr0.001_wd0.0001_lam50/s2
- skipped: results/CUB/main/runs/mr/lr0.001_wd0.0001_lam50/s1
- skipped: results/CUB/main/runs/mr/lr0.001_wd0.0001_lam50/s0
- skipped: results/CUB/main/runs/mr/lr0.001_wd0.0001_lam20/s2
- skipped: results/CUB/main/runs/mr/lr0.001_wd0.0001_lam20/s1
- skipped: results/CUB/main/runs/mr/lr0.001_wd0.0001_lam20/s0
- skipped: results/CUB/main/runs/jtt/lr0.001_wd0.0001_lam100/s2
- skipped: results/CUB/main/runs/jtt/lr0.001_wd0.0001_lam100/s1
- skipped: results/CUB/main/runs/jtt/lr0.001_wd0.0001_lam100/s0
- skipped: results/CUB/main/runs/jtt/lr0.001_wd0.0001_lam50/s2
- skipped: results/CUB/main/runs/jtt/lr0.001_wd0.0001_lam50/s1
- skipped: results/CUB/main/runs/jtt/lr0.001_wd0.0001_lam50/s0
- skipped: results/CUB/main/runs/jtt/lr0.001_wd0.0001_lam20/s2
- skipped: results/CUB/main/runs/jtt/lr0.001_wd0.0001_lam20/s1
- skipped: results/CUB/main/runs/jtt/lr0.001_wd0.0001_lam20/s0

