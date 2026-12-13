"""Fallback download of Waterbirds from Hugging Face (salman53/waterbirds) when CodaLab and
Stanford are unreachable. Writes the images and a metadata.csv in the layout the JTT repo expects.
Images are saved byte-for-byte as stored (no re-encoding).
Run from /workspace/jtt:   pip install -q datasets && python get_waterbirds_hf.py
"""
import os, sys
import pandas as pd
from datasets import load_dataset, Image

REPO = sys.argv[1] if len(sys.argv) > 1 else "salman53/waterbirds"
OUT = "cub/data/waterbird_complete95_forest2water2"
SPLITS = {"train": 0, "validation": 1, "test": 2}

if os.path.exists(os.path.join(OUT, "metadata.csv")):
    sys.exit(f"{OUT}/metadata.csv already exists; delete {OUT} first if you want to redo this.")

ds = load_dataset(REPO)
feats = ds["train"].features
lab, plc = feats["label"].names, feats["place"].names
print("label names:", lab, "| place names:", plc)
wb = [i for i, n in enumerate(lab) if "water" in n.lower()]
wa = [i for i, n in enumerate(plc) if "water" in n.lower()]
assert len(lab) == 2 and len(wb) == 1 and len(plc) == 2 and len(wa) == 1, "unexpected label names"

rows = []
for name, split in SPLITS.items():
    d = ds[name].cast_column("image", Image(decode=False))
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    for i, r in enumerate(d):
        b = r["image"]["bytes"]
        ext = ".png" if b[:4] == b"\x89PNG" else ".jpg"
        fn = f"{name}/{i:05d}{ext}"
        with open(os.path.join(OUT, fn), "wb") as f:
            f.write(b)
        rows.append(dict(img_id=len(rows) + 1, img_filename=fn,
                         y=int(r["label"] == wb[0]), split=split,
                         place=int(r["place"] == wa[0]), place_filename=""))
    print(f"{name}: {len(d)} images")

meta = pd.DataFrame(rows)
meta.to_csv(os.path.join(OUT, "metadata.csv"), index=False)
tr = meta[meta.split == 0].groupby(["y", "place"]).size().to_dict()
print("Images per split:", meta.split.value_counts().sort_index().to_dict())
print("Train groups (y,place):", tr, "  expected {(0,0): 3498, (0,1): 184, (1,0): 56, (1,1): 1057}")
