"""Week 10: Split + Baselines — run once then delete."""
import sys
sys.path.insert(0, "src")

from data import split_dataset, save_split, load_image, load_mask
from metrics import iou
from pipeline import baseline_trivial, baseline_simple
import numpy as np

# 1) Split dev/test
print("Splitting dataset...")
split = split_dataset("data/raw/images", "data/raw/masks",
                       dev_ratio=0.7, seed=42)
save_split(split)
print(f"Dev: {len(split['dev'])} images")
print(f"Test: {len(split['test'])} images")
print("Split saved to configs/splits.json")

# 2) Run baselines on first 50 dev images
print("\nRunning baselines...")
scores_trivial = []
scores_simple = []

for img_path, mask_path in split["dev"][:50]:
    try:
        img = load_image(img_path, mode="gray", size=(512, 512))
        gt = load_mask(mask_path, size=(512, 512))
        pred1 = baseline_trivial(img)
        pred2 = baseline_simple(img)
        scores_trivial.append(iou(pred1, gt))
        scores_simple.append(iou(pred2, gt))
    except Exception as e:
        print(f"  Skipped: {e}")

print(f"\nBaseline trivial (T=127): IoU = {np.mean(scores_trivial):.4f}")
print(f"Baseline simple (Otsu+opening): IoU = {np.mean(scores_simple):.4f}")
print("\nDone! Week 10 baselines complete.")
