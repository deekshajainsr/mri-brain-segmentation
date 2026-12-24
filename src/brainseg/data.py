"""Load the LGG MRI dataset and split it by patient.

Expected layout (same as the Kaggle "lgg-mri-segmentation" download):
    root/<patient>/<patient>_<slice>.tif
    root/<patient>/<patient>_<slice>_mask.tif
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def list_patients(root):
    patients = sorted(p.name for p in Path(root).iterdir() if p.is_dir() and any(p.glob("*_mask.tif")))
    if not patients:
        raise FileNotFoundError(f"No patient folders with *_mask.tif files in {root}")
    return patients


def split_patients(patients, folds=5, fold=0, test_fraction=0.15, seed=42):
    """Return (train, val, test) patient lists.

    Whole patients are split, never single slices: neighbouring slices look
    almost the same, so a slice-level split would leak and inflate the score.
    The test patients are the same for every fold.
    """
    if not 0 <= fold < folds:
        raise ValueError(f"fold must be between 0 and {folds - 1}")
    order = np.random.default_rng(seed).permutation(sorted(patients)).tolist()
    n_test = max(1, round(len(order) * test_fraction))
    test, rest = order[:n_test], order[n_test:]
    if len(rest) < folds:
        raise ValueError(f"{len(rest)} patients is too few for {folds} folds")
    val = rest[fold::folds]
    held_out = set(val)
    return [p for p in rest if p not in held_out], val, test


def normalize_volume(volume):
    """Clip extreme outliers, then z-score each channel over the whole volume.

    The clip is only 0.1%: a tighter one (such as 1%) cuts off the bright pixels
    of small lesions, which can fill less than 1% of a volume.
    """
    volume = volume.astype(np.float32)
    low, high = np.percentile(volume, (0.1, 99.9), axis=(0, 1, 2)).astype(np.float32)
    volume = np.clip(volume, low, high)
    return (volume - volume.mean(axis=(0, 1, 2))) / (volume.std(axis=(0, 1, 2)) + 1e-6)


def load_patient(root, patient, size):
    """Return images (slices, H, W, 3) and binary masks (slices, H, W)."""
    mask_paths = sorted(
        (Path(root) / patient).glob("*_mask.tif"),
        key=lambda p: int(p.stem.removesuffix("_mask").rsplit("_", 1)[1]),
    )
    images, masks = [], []
    for mask_path in mask_paths:
        image_path = mask_path.with_name(mask_path.name.replace("_mask.tif", ".tif"))
        with Image.open(image_path) as im:
            images.append(np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR)))
        with Image.open(mask_path) as im:
            masks.append(np.asarray(im.convert("L").resize((size, size), Image.NEAREST)) > 127)
    return normalize_volume(np.stack(images)), np.stack(masks).astype(np.float32)


def load_arrays(root, patients, size):
    """Stack the slices of several patients into channels-last arrays."""
    pairs = [load_patient(root, p, size) for p in patients]
    return np.concatenate([i for i, _ in pairs]), np.concatenate([m for _, m in pairs])


class SliceDataset(Dataset):
    def __init__(self, root, patients, size, augment=False):
        images, masks = load_arrays(root, patients, size)
        self.images = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
        self.masks = torch.from_numpy(masks).unsqueeze(1)
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image, mask = self.images[i], self.masks[i]
        if self.augment:
            image, mask = random_augment(image, mask)
        return image, mask


def random_augment(image, mask):
    """Random flip, small rotation/zoom, and intensity change."""
    if torch.rand(1) < 0.5:
        image, mask = image.flip(-1), mask.flip(-1)
    angle = (torch.rand(1) * 2 - 1).item() * 0.26  # about 15 degrees
    zoom = 1 + (torch.rand(1) * 2 - 1).item() * 0.1
    cos, sin = np.cos(angle) * zoom, np.sin(angle) * zoom
    theta = torch.tensor([[[cos, -sin, 0], [sin, cos, 0]]], dtype=torch.float32)
    grid = torch.nn.functional.affine_grid(theta, (1, *image.shape), align_corners=False)
    warp = torch.nn.functional.grid_sample
    image = warp(image[None], grid, padding_mode="border", align_corners=False)[0]
    mask = warp(mask[None], grid, mode="nearest", align_corners=False)[0]
    return image * (0.9 + 0.2 * torch.rand(1)) + 0.1 * torch.randn(1), mask
