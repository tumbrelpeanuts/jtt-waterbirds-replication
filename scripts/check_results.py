"""Print per-epoch average and worst-group accuracy for one run.
Usage: python check_results.py <run>/model_outputs"""
import sys, os
import pandas as pd

GROUPS = {0: "landbird/land", 1: "landbird/water", 2: "waterbird/land", 3: "waterbird/water"}
run = sys.argv[1]
for split in ["val", "test"]:
    path = os.path.join(run, f"{split}.csv")
    if not os.path.exists(path):
        print(f"[{split}] no {split}.csv yet"); continue
    df = pd.read_csv(path).groupby("epoch").last()
    acc_cols = [f"avg_acc_group:{g}" for g in GROUPS]
    print(f"\n[{split}]  epoch | avg acc | worst-group acc (group) | all groups")
    for ep, row in df.iterrows():
        accs = row[acc_cols].astype(float)
        worst = accs.idxmin().split(":")[1]
        print(f"  {ep:>4} | {row['avg_acc']:.3f}  | {accs.min():.3f} ({GROUPS[int(worst)]}) | "
              + "  ".join(f"{a:.2f}" for a in accs))
