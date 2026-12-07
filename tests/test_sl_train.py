import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.ml.dino.action_spec import DinoAction
from src.ml.model.dino_sl_model import DinoSLModel
from src.ml.sl.train import build_class_weights, evaluate, load_checkpoint, seed_everything


def test_seed_everything_is_reproducible():
    seed_everything(7)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    seed_everything(7)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b


def test_class_weights_ignore_missing_class():
    y = torch.tensor([0, 0, 0, 1])
    w = build_class_weights(y, num_classes=3)
    assert w[2] == 0
    assert w[1] > w[0]
    assert torch.isclose(w[:2].mean(), torch.tensor(1.0))


class _ConstModel(torch.nn.Module):
    def __init__(self, cls, n):
        super().__init__()
        self.cls, self.n = cls, n

    def forward(self, x):
        out = torch.zeros(x.shape[0], self.n)
        out[:, self.cls] = 1.0
        return out


def test_evaluate_accuracy():
    x = torch.zeros(4, 1)
    y = torch.tensor([1, 1, 0, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    assert evaluate(_ConstModel(1, 3), loader, "cpu") == 0.75


def test_evaluate_empty_loader():
    loader = DataLoader(TensorDataset(torch.zeros(0, 1), torch.zeros(0).long()), batch_size=2)
    assert evaluate(_ConstModel(0, 3), loader, "cpu") == 0.0


def _model():
    return DinoSLModel(n_actions=len(DinoAction), obs_size=84, in_channels=4)


def test_load_checkpoint_full_model(tmp_path):
    src = _model()
    path = tmp_path / "full.pt"
    torch.save(src.state_dict(), path)
    dst = _model()
    load_checkpoint(dst, str(path), "cpu")
    for k, v in src.state_dict().items():
        assert torch.equal(dst.state_dict()[k], v)


def test_load_checkpoint_legacy_backbone_only(tmp_path):
    src = _model()
    path = tmp_path / "legacy.pt"
    torch.save(src.backbone.state_dict(), path)
    dst = _model()
    load_checkpoint(dst, str(path), "cpu")
    for k, v in src.backbone.state_dict().items():
        assert torch.equal(dst.backbone.state_dict()[k], v)
