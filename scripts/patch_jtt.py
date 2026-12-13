"""Small compatibility fixes so the 2021 JTT code runs on modern PyTorch / NumPy.
Run from inside the jtt folder:  python patch_jtt.py   (safe to run more than once)"""
import re, sys
from pathlib import Path

def patch(path, old, new, count_expected=None):
    p = Path(path)
    text = open(p, newline="").read()  # keep original line endings
    if new in text and old not in text:
        print(f"  already patched: {path}")
        return
    n = text.count(old)
    if n == 0:
        sys.exit(f"  ERROR: could not find {old!r} in {path}")
    open(p, "w", newline="").write(text.replace(old, new))
    print(f"  patched {path} ({n}x)")

# 1. np.int was removed from NumPy (breaks CelebA)
patch("data/celebA_dataset.py", "astype(np.int)", "astype(int)")

# 2. PyTorch >= 2.6 refuses to torch.load whole models / pickled data by default
patch("utils.py",
      'torch.load(os.path.join(log_dir, "last_model.pth"))',
      'torch.load(os.path.join(log_dir, "last_model.pth"), weights_only=False)')
patch("data/multinli_dataset.py",
      "torch.load(os.path.join(self.glue_dir, feature_file))",
      "torch.load(os.path.join(self.glue_dir, feature_file), weights_only=False)")

# 3. torchvision deprecated pretrained=True; IMAGENET1K_V1 is the same weights pretrained=True loaded
patch("utils.py", "(pretrained=pretrained)",
      '(weights="IMAGENET1K_V1" if pretrained else None)')

# 4. DataFrame.append was removed in pandas 2 (only used for CivilComments analysis)
patch("civil_comments_analysis.py",
      "results_df = results_df.append(new_results_df)",
      "results_df = pd.concat([results_df, new_results_df])")

# 5. torch._utils._accumulate was removed from PyTorch (imported but never used)
patch("data/folds.py", "from torch._utils import _accumulate",
      "pass  # removed unused import of torch._utils._accumulate")

print("Done.")
