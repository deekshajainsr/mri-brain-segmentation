"""Make a small FAKE dataset in the same layout, to check that the code runs.

Scores on this data say nothing about real MRI performance.

    python -m brainseg.synthetic --out data/synthetic
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def make_dataset(out, patients=12, slices=8, size=128, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] / size
    for n in range(patients):
        name = f"FAKE_{n:03d}"
        folder = Path(out) / name
        folder.mkdir(parents=True, exist_ok=True)
        cx, cy, radius = rng.uniform(0.35, 0.65), rng.uniform(0.35, 0.65), rng.uniform(0.07, 0.14)
        for s in range(slices):
            brain = ((xx - 0.5) / 0.38) ** 2 + ((yy - 0.5) / 0.45) ** 2 < 1
            r = radius * np.sin(np.pi * s / (slices - 1))  # no lesion on the end slices
            lesion = ((xx - cx) ** 2 + (yy - cy) ** 2 < r**2) & brain
            base = brain * 90.0 + rng.normal(0, 12, (size, size))
            image = np.stack([base, base + lesion * 70, base + lesion * 25], axis=-1)
            Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(folder / f"{name}_{s + 1}.tif")
            Image.fromarray(lesion.astype(np.uint8) * 255).save(folder / f"{name}_{s + 1}_mask.tif")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--patients", type=int, default=12)
    a = p.parse_args()
    make_dataset(a.out, a.patients)
    print(f"Wrote fake data to {a.out}")
