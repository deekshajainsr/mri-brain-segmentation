"""Rebuild train_on_kaggle.ipynb from the files in src/brainseg.

    python kaggle/build_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "src" / "brainseg"

SETTINGS = '''FOLDS = 5
EPOCHS = 40
TUNE_EPOCHS = 10
SIZE = 128
MODELS = ["unet", "vit"]
RUN_KERAS = True
MAX_HOURS = 9  # start no new training run after this; Kaggle stops sessions at 12 hours
INPUT = "/kaggle/input"'''

HELPERS = '''import glob, json, os, statistics, subprocess, sys, time
from pathlib import Path

START = time.time()
Path("brainseg").mkdir(exist_ok=True)

def run(module, *args):
    """Run one project script, show its output, and stop the notebook if it fails."""
    command = [sys.executable, "-u", "-m", f"brainseg.{module}", *map(str, args)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
    if p.returncode:
        raise RuntimeError(f"brainseg.{module} failed")

def time_left():
    hours = (time.time() - START) / 3600
    if hours > MAX_HOURS:
        print(f"SKIPPED: {hours:.1f} hours used")
    return hours <= MAX_HOURS'''

CHECK = '''import torch
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU T4 x2 in the notebook settings"
print(torch.cuda.get_device_name(0), (torch.ones(2, device="cuda") * 2).sum().item())

found = sorted(glob.glob(f"{INPUT}/**/kaggle_3m", recursive=True), key=len)
assert found, "Dataset missing: use Add Input and add 'Brain MRI segmentation' by mateuszbuda"
DATA = found[0]
from brainseg.data import list_patients
print(DATA, len(list_patients(DATA)), "patients (expected 110)")'''

SMOKE = '''run("synthetic", "--out", "fake")
for model in MODELS:
    run("train", "--data", "fake", "--model", model, "--folds", 3, "--epochs", 1, "--size", 64, "--out", "smoke")
print("Code works. Real training starts next.")'''

TUNE = '''run("tune", "--data", DATA, "--epochs", TUNE_EPOCHS)
tuned = [json.loads(Path(p).read_text()) for p in glob.glob("runs/tune/*.json")]
best = max(tuned, key=lambda r: r["best_val_dice"])
LR, WIDTH = best["lr"], best["width"]
print("Using learning rate", LR, "and width", WIDTH)'''

TRAIN = '''for model in MODELS:
    # The tuning was done on the U-Net; the ViT uses a fixed, smaller learning rate.
    lr = LR if model == "unet" else 3e-4
    for fold in range(FOLDS):
        if time_left():
            run("train", "--data", DATA, "--model", model, "--fold", fold, "--folds", FOLDS,
                "--epochs", EPOCHS, "--size", SIZE, "--width", WIDTH, "--lr", lr)'''

KERAS = '''if RUN_KERAS and time_left():
    run("keras_unet", "--data", DATA, "--fold", 0, "--folds", FOLDS, "--epochs", EPOCHS, "--size", SIZE)'''

RESULTS = '''for model in MODELS:
    scores = [json.loads(Path(p).read_text())["best_val_dice"] for p in sorted(glob.glob(f"runs/{model}_fold*.json"))]
    if scores:
        print(f"{model}: validation Dice {statistics.mean(scores):.4f} over {len(scores)} of {FOLDS} folds")

print("\\nTEST RESULTS (the numbers to report)")
run("evaluate", "--data", DATA, "--checkpoints", "runs/*_fold*.pt")'''

PICTURE = '''from IPython.display import Image, display
results = json.loads(Path("runs/test_results.json").read_text())
checkpoint = sorted(glob.glob("runs/*_fold0.pt"))[0]
scores = results[Path(checkpoint).stem]["patients"]
patient = sorted(scores, key=scores.get)[len(scores) // 2]  # the middle score, not the best one
run("predict", "--data", DATA, "--patient", patient, "--checkpoint", checkpoint, "--out", "runs/example.png")
display(Image("runs/example.png"))

import shutil
shutil.make_archive("results", "zip", "runs")
print("Done. Download results.zip from the Output tab.")'''


def cell(kind, text):
    out = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    return out | ({"execution_count": None, "outputs": []} if kind == "code" else {})


def build():
    cells = [
        cell("markdown", "# MRI brain lesion segmentation: training\n\nBefore running: add the dataset "
             "**Brain MRI segmentation** by *mateuszbuda* with **Add Input**, and set **Accelerator** to **GPU T4 x2**."),
        cell("code", SETTINGS), cell("code", HELPERS),
        cell("markdown", "## Project code"),
    ]
    cells += [cell("code", f"%%writefile brainseg/{p.name}\n{p.read_text(encoding='utf-8')}")
              for p in sorted(SOURCE.glob("*.py"))]
    for title, code in [("Check the GPU and dataset", CHECK), ("Quick test on fake data", SMOKE),
                        ("Tune on validation patients", TUNE), ("Cross-validation training", TRAIN),
                        ("Keras U-Net (validation score only)", KERAS), ("Scores", RESULTS),
                        ("Example picture and download", PICTURE)]:
        cells += [cell("markdown", f"## {title}"), cell("code", code)]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    (HERE / "train_on_kaggle.ipynb").write_text(json.dumps(build(), indent=1), encoding="utf-8", newline="\n")
    print("Wrote train_on_kaggle.ipynb")
