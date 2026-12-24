# MRI Brain Lesion Segmentation

Finds lower-grade glioma lesions in brain MRI slices using a U-Net and a Vision
Transformer (ViT), written in PyTorch, with a Keras U-Net for comparison.

A 3-page summary: [project walkthrough (PDF)](docs/walkthrough.pdf).

## Results

Trained on 110 patients (LGG MRI Segmentation) with 5-fold cross-validation on a
Kaggle T4 GPU. Dice is computed per patient volume. The 16 test patients were not
used for training, tuning or choosing checkpoints.

| Model | Validation Dice (5 folds) | Mean test Dice | Median test Dice |
|---|---|---|---|
| U-Net, average of 5 folds | 0.807 | 0.793 | 0.868 |
| ViT, average of 5 folds | 0.780 | 0.744 | 0.827 |
| **Ensemble of all 10 models** | – | **0.801** | **0.878** |

- The U-Net beat the ViT, which is expected with this little data and no pretraining.
- The median is well above the mean: most patients score high and a few hard ones
  score low.
- The ensemble beat the average single model, but two of the five U-Nets scored
  slightly higher on their own (0.816 and 0.814).
- The Keras U-Net was trained on fold 0 only and reached 0.842 validation Dice,
  against 0.850 for the PyTorch U-Net on the same fold.

![FLAIR scan, true lesion outline and U-Net prediction](docs/example.png)

*A held-out test patient: the FLAIR scan, the true outline and the prediction of
one U-Net (fold 0). This patient was picked for having a middle score, not the
best one. The slice shown is the one with the largest lesion. Scan from the LGG
dataset credited below.*

## How it works

- **Data:** 3-channel slices (pre-contrast, FLAIR, post-contrast), outliers
  clipped and z-scored per patient volume, with flip, rotation, zoom and
  intensity augmentation.
- **Split:** by patient, never by slice. Neighbouring slices are nearly
  identical, so a slice-level split would inflate the score. 15% of patients are
  held out for testing; the rest are used for 5-fold cross-validation.
- **Models:** a 4-level U-Net, and a ViT encoder with a convolutional decoder.
- **Loss:** soft Dice + binary cross-entropy.
- **Metric:** Dice per patient volume, then averaged over patients.
- **Ensemble:** average of the predicted probabilities of several checkpoints.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

Download [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
from Kaggle and place its `kaggle_3m` folder in `data/`. To only check that the
code runs, make fake data with `python -m brainseg.synthetic` and use
`--data data/synthetic --folds 3`.

## Usage

```
python -m brainseg.tune --data data/kaggle_3m
python -m brainseg.train --data data/kaggle_3m --model unet --fold 0
python -m brainseg.train --data data/kaggle_3m --model vit --fold 0
python -m brainseg.evaluate --data data/kaggle_3m --checkpoints runs/*.pt
python -m brainseg.predict --data data/kaggle_3m --patient NAME --checkpoint runs/unet_fold0.pt
```

To train everything on a free Kaggle GPU (about 2 hours), import
[kaggle/train_on_kaggle.ipynb](kaggle/train_on_kaggle.ipynb) and follow its first cell.

Run `train` with `--fold 0` to `--fold 4` for full cross-validation. The Keras
version needs `pip install -e ".[keras]"`, then `python -m brainseg.keras_unet`.

## Limitations

Slices are processed in 2D at 128x128 by default, and the dataset has only 110
patients. This is a learning project and not for clinical use.

## Credits

- Dataset, and the reference project for this task:
  [mateuszbuda/brain-segmentation-pytorch](https://github.com/mateuszbuda/brain-segmentation-pytorch).
  Buda, Saha, Mazurowski, "Association of genomic subtypes of lower-grade gliomas
  with shape features automatically extracted by a deep learning algorithm",
  *Computers in Biology and Medicine*, 2019. The code here is a separate implementation.
- U-Net: Ronneberger et al., 2015. Vision Transformer: Dosovitskiy et al., 2020.
