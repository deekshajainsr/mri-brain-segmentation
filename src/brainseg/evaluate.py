"""Score checkpoints on the held-out test patients, alone and as an ensemble.

    python -m brainseg.evaluate --data data/kaggle_3m --checkpoints runs/*.pt
"""
import argparse
import glob
import json
import statistics
from pathlib import Path

import torch

from .data import load_patient
from .models import build_model
from .train import patient_dice


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    net = build_model(ckpt["model"], ckpt["size"], ckpt["width"]).to(device)
    net.load_state_dict(ckpt["state"])
    return net.eval(), ckpt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--out", default="runs/test_results.json")
    a = p.parse_args()
    # PowerShell does not expand wildcards, so do it here.
    paths = sorted({q for pattern in a.checkpoints for q in glob.glob(pattern)})
    if not paths:
        p.error("no checkpoint files matched")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded = [load_checkpoint(q, device) for q in paths]
    sizes = {c["size"] for _, c in loaded}
    tests = {tuple(c["test_patients"]) for _, c in loaded}
    if len(sizes) > 1 or len(tests) > 1:
        p.error("checkpoints must share the same image size and test patients")
    size = sizes.pop()
    volumes = {q: load_patient(a.data, q, size) for q in tests.pop()}

    groups = {Path(q).stem: [net] for q, (net, _) in zip(paths, loaded)}
    if len(loaded) > 1:
        groups["ensemble"] = [net for net, _ in loaded]
    results = {}
    for name, nets in groups.items():
        scores = patient_dice(nets, volumes, device)
        results[name] = {"mean": statistics.mean(scores.values()),
                         "median": statistics.median(scores.values()), "patients": scores}
        print(f"{name:20s} mean Dice {results[name]['mean']:.4f}  median {results[name]['median']:.4f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
