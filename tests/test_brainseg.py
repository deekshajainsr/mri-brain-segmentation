import numpy as np
import pytest
import torch

from brainseg.data import SliceDataset, list_patients, load_patient, normalize_volume, split_patients
from brainseg.evaluate import load_checkpoint
from brainseg.metrics import dice_bce_loss, dice_score
from brainseg.models import build_model
from brainseg.synthetic import make_dataset
from brainseg.train import train


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    make_dataset(root, patients=8, slices=11, size=64)
    return root


def test_dice_known_values():
    a, b = torch.tensor([1, 1, 0, 0]), torch.tensor([1, 0, 1, 0])
    assert dice_score(a, a) == 1
    assert dice_score(a, b) == 0.5
    assert dice_score(a, 1 - a) == 0
    assert dice_score(torch.zeros(4), torch.zeros(4)) == 1


def test_loss_prefers_the_right_mask():
    target = torch.zeros(1, 1, 8, 8)
    target[..., 2:5, 2:5] = 1
    right = target * 20 - 10
    assert dice_bce_loss(right, target) < 0.01 < dice_bce_loss(-right, target)


def test_folds_have_no_patient_leakage():
    patients = [f"p{i}" for i in range(30)]
    validated, tests = [], set()
    for fold in range(5):
        tr, va, te = split_patients(patients, 5, fold)
        assert sorted(tr + va + te) == sorted(patients)
        validated += va
        tests.add(tuple(te))
    assert len(tests) == 1
    assert len(validated) == len(set(validated)) == 30 - len(tests.pop())


def test_slices_load_in_numeric_order(data):
    # The lesion is widest mid-volume, so 1, 10, 11, 2... ordering would break this.
    _, masks = load_patient(data, list_patients(data)[0], 64)
    areas = masks.sum(axis=(1, 2))
    assert areas[0] == areas[-1] == 0 and areas.argmax() == 5


def test_augmentation_keeps_mask_binary(data):
    ds = SliceDataset(data, list_patients(data)[:1], 64, augment=True)
    image, mask = ds[5]
    assert image.shape == (3, 64, 64) and set(mask.unique().tolist()) <= {0.0, 1.0}


@pytest.mark.parametrize("name", ["unet", "vit"])
def test_model_output_shape(name):
    assert build_model(name, size=64, width=8)(torch.randn(2, 3, 64, 64)).shape == (2, 1, 64, 64)


def test_training_saves_a_loadable_checkpoint(data, tmp_path):
    train(data, epochs=1, folds=3, size=64, width=4, out=tmp_path)
    net, ckpt = load_checkpoint(tmp_path / "unet_fold0.pt")
    assert ckpt["test_patients"] and net(torch.randn(1, 3, 64, 64)).shape == (1, 1, 64, 64)


def test_normalizing_keeps_small_lesions_bright():
    volume = np.random.default_rng(0).normal(90, 12, (8, 64, 64, 3))
    lesion = np.zeros((8, 64, 64), dtype=bool)
    lesion[4, 20:32, 20:32] = True  # 0.4% of the volume
    volume[lesion] += 80
    result = normalize_volume(volume)
    assert result.dtype == np.float32
    assert result[lesion].mean() > result[~lesion].mean() + 4
