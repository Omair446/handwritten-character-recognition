import torch

from hcr.data import prepare_batch, random_affine
from hcr.model import CharNet


def test_forward_shape():
    model = CharNet(num_classes=47).eval()
    assert model(torch.zeros(4, 1, 28, 28)).shape == (4, 47)


def test_model_stays_small():
    model = CharNet(num_classes=47)
    assert sum(p.numel() for p in model.parameters()) < 500_000


def test_prepare_batch_normalizes():
    images = torch.full((2, 28, 28), 255, dtype=torch.uint8)
    batch = prepare_batch(images, mean=0.5, std=0.5)
    assert batch.shape == (2, 1, 28, 28)
    assert torch.allclose(batch, torch.ones_like(batch))


def test_random_affine_keeps_shape_and_range():
    torch.manual_seed(0)
    images = torch.rand(8, 1, 28, 28)
    out = random_affine(images)
    assert out.shape == images.shape
    assert out.min() >= 0 and out.max() <= 1
