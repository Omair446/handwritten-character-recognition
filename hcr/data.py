import torch
import torch.nn.functional as F
from torchvision.datasets import EMNIST

SPLITS = ("balanced", "byclass", "bymerge", "digits", "letters", "mnist")


def load_emnist(root, split="balanced", train=True):
    dataset = EMNIST(root, split=split, train=train, download=True)
    images = dataset.data.transpose(1, 2).contiguous()
    return images, dataset.targets.clone(), list(dataset.classes)


def pixel_stats(images):
    pixels = images.float().div(255)
    return pixels.mean().item(), pixels.std().item()


def random_affine(images, degrees=10.0, translate=0.06, scale=(0.9, 1.12), shear=8.0):
    n = images.size(0)

    def uniform(low, high):
        return torch.empty(n, device=images.device).uniform_(low, high)

    angle = uniform(-degrees, degrees).deg2rad()
    skew = uniform(-shear, shear).deg2rad().tan()
    zoom = uniform(*scale)
    cos, sin = angle.cos() * zoom, angle.sin() * zoom
    shift_x = uniform(-translate, translate) * 2
    shift_y = uniform(-translate, translate) * 2
    theta = torch.stack(
        [
            torch.stack([cos, cos * skew - sin, shift_x], dim=1),
            torch.stack([sin, sin * skew + cos, shift_y], dim=1),
        ],
        dim=1,
    )
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    return F.grid_sample(images, grid, align_corners=False)


def prepare_batch(images, mean, std, augment=False):
    x = images.unsqueeze(1).float().div(255)
    if augment:
        x = random_affine(x)
    return (x - mean) / std
