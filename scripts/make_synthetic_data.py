"""Write a small synthetic CT-like dataset (same file layout as the real one) to test the pipeline.

    python scripts/make_synthetic_data.py            # -> data/raw/synthetic/
    python scripts/train_sr.py --config configs/synthetic.yaml --smoke
"""
import argparse
import os

import numpy as np
from scipy.ndimage import gaussian_filter

import _bootstrap  # noqa: F401
from stfusion.utils import repo_root


def phantom(rng, size=256):
    yy, xx = np.mgrid[:size, :size] / size
    img = np.zeros((size, size), np.float32)
    body = ((xx - 0.5) / 0.45) ** 2 + ((yy - 0.5) / 0.38) ** 2 < 1
    img[body] = 180
    for cx in (0.32, 0.68):  # lungs
        lung = ((xx - cx) / 0.15) ** 2 + ((yy - 0.5) / 0.27) ** 2 < 1
        img[lung] = 40
    texture = gaussian_filter(rng.normal(0, 1, (size, size)), 1.5) * 25
    img = img + texture * (img > 0)
    lesion = np.zeros((size, size), np.float32)
    for _ in range(rng.integers(0, 3)):
        cx, cy, r = rng.uniform(0.25, 0.75), rng.uniform(0.3, 0.7), rng.uniform(0.02, 0.06)
        m = ((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2
        img[m] += 70
        lesion[m] = 1
    for _ in range(25):  # vessels
        cx, cy = rng.uniform(0.2, 0.8, 2)
        img[((xx - cx) ** 2 + (yy - cy) ** 2) < 0.006 ** 2] += 90
    return np.clip(gaussian_filter(img, 0.6), 0, 255).astype(np.float32), lesion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(repo_root(), "data", "raw", "synthetic"))
    ap.add_argument("--n", type=int, default=360)
    ap.add_argument("--batches", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    per = a.n // a.batches
    for b in range(a.batches):
        ims, labs = zip(*[phantom(rng) for _ in range(per)])
        np.save(os.path.join(a.out, f"images_batch_{b}.npy"), np.stack(ims))
        np.save(os.path.join(a.out, f"labels_batch_{b}.npy"), np.stack(labs))
    print(f"wrote {a.batches} x {per} synthetic slices to {a.out}")


if __name__ == "__main__":
    main()
