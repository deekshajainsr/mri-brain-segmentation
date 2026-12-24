"""Dice score and training loss."""
import torch
import torch.nn.functional as F


def dice_score(pred, target):
    """Dice for two binary masks. Two empty masks agree, so they score 1."""
    pred, target = pred.bool(), target.bool()
    total = pred.sum().item() + target.sum().item()
    return 1.0 if total == 0 else 2 * (pred & target).sum().item() / total


def dice_bce_loss(logits, target, smooth=1.0):
    """Soft Dice over the batch plus binary cross-entropy.

    Dice handles the small lesion area; cross-entropy keeps gradients stable
    on slices with no lesion.
    """
    prob = torch.sigmoid(logits)
    overlap = (prob * target).sum()
    dice = (2 * overlap + smooth) / (prob.sum() + target.sum() + smooth)
    return 1 - dice + F.binary_cross_entropy_with_logits(logits, target)
