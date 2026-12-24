"""Train one model on one cross-validation fold.

    python -m brainseg.train --data data/kaggle_3m --model unet --fold 0
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import SliceDataset, list_patients, load_patient, split_patients
from .metrics import dice_bce_loss, dice_score
from .models import build_model


def patient_dice(models, volumes, device, threshold=0.5, batch=16):
    """Dice per patient volume; several models are averaged as an ensemble."""
    for model in models:
        model.eval()
    scores = {}
    with torch.no_grad():
        for patient, (images, masks) in volumes.items():
            x = torch.from_numpy(images).permute(0, 3, 1, 2)
            chunks = [
                torch.stack([torch.sigmoid(m(c.to(device))) for m in models]).mean(0).cpu()
                for c in x.split(batch)
            ]
            scores[patient] = dice_score(torch.cat(chunks)[:, 0] > threshold, torch.from_numpy(masks))
    return scores


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def train(data, model="unet", fold=0, folds=5, epochs=40, size=128, width=16, lr=1e-3,
          batch=16, patience=10, seed=42, out="runs", tag=None):
    # The split keeps a fixed default seed so every run shares the same test patients.
    train_ids, val_ids, test_ids = split_patients(list_patients(data), folds, fold)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = DataLoader(SliceDataset(data, train_ids, size, augment=True), batch, shuffle=True)
    val = {p: load_patient(data, p, size) for p in val_ids}

    net = build_model(model, size, width).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = tag or f"{model}_fold{fold}"
    best, best_epoch, history = -1.0, 0, []
    for epoch in range(1, epochs + 1):
        net.train()
        start, losses = time.time(), []
        for images, masks in loader:
            loss = dice_bce_loss(net(images.to(device)), masks.to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        schedule.step()
        score = mean(patient_dice([net], val, device).values())
        history.append({"epoch": epoch, "loss": mean(losses), "val_dice": score})
        print(f"{name} epoch {epoch}: loss {mean(losses):.4f}  val Dice {score:.4f}  "
              f"({time.time() - start:.0f}s)", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            torch.save({"state": net.state_dict(), "model": model, "size": size, "width": width,
                        "val_dice": best, "test_patients": test_ids}, out / f"{name}.pt")
        elif epoch - best_epoch >= patience:
            print("Stopping early: no improvement")
            break
    (out / f"{name}.json").write_text(json.dumps(
        {"best_val_dice": best, "best_epoch": best_epoch, "lr": lr, "width": width,
         "size": size, "history": history}, indent=2))
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--model", choices=["unet", "vit"], default="unet")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--width", type=int, default=16, help="U-Net base channels")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42, help="weights and shuffling; the split is fixed")
    p.add_argument("--out", default="runs")
    print(f"Best val Dice: {train(**vars(p.parse_args())):.4f}")


if __name__ == "__main__":
    main()
