"""Save a picture of the scan, true mask and predicted mask for one patient.

    python -m brainseg.predict --data data/kaggle_3m --patient NAME --checkpoint runs/unet_fold0.pt
"""
import argparse

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import load_patient
from .evaluate import load_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--patient", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="prediction.png")
    a = p.parse_args()
    net, ckpt = load_checkpoint(a.checkpoint)
    images, masks = load_patient(a.data, a.patient, ckpt["size"])
    i = int(masks.sum(axis=(1, 2)).argmax())  # slice with the largest lesion
    with torch.no_grad():
        x = torch.from_numpy(images[i]).permute(2, 0, 1)[None]
        pred = (torch.sigmoid(net(x))[0, 0] > 0.5).numpy()
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.3))
    for axis, title, overlay in zip(axes, ["FLAIR", "Ground truth", "Prediction"], [None, masks[i], pred]):
        axis.imshow(images[i][..., 1], cmap="gray")
        if overlay is not None:
            axis.contour(overlay, levels=[0.5], colors="red") if overlay.any() else None
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(a.out, dpi=150)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
