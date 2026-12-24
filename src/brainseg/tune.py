"""Small grid search over learning rate and U-Net width, scored on validation.

    python -m brainseg.tune --data data/kaggle_3m --epochs 10
"""
import argparse
import itertools

from .train import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lrs", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    p.add_argument("--widths", type=int, nargs="+", default=[8, 16])
    p.add_argument("--out", default="runs/tune")
    a = p.parse_args()
    results = [
        (train(a.data, epochs=a.epochs, lr=lr, width=w, out=a.out, tag=f"lr{lr}_w{w}"), lr, w)
        for lr, w in itertools.product(a.lrs, a.widths)
    ]
    for score, lr, w in sorted(results, reverse=True):
        print(f"val Dice {score:.4f}  lr={lr}  width={w}")


if __name__ == "__main__":
    main()
