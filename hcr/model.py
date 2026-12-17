import torch
from torch import nn

from .data import prepare_batch


def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class CharNet(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(1, 32),
            nn.MaxPool2d(2),
            conv_bn(32, 64),
            conv_bn(64, 64),
            nn.MaxPool2d(2),
            conv_bn(64, 128),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = CharNet(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint


@torch.no_grad()
def predict_proba(model, images, mean, std, batch_size=1024):
    device = next(model.parameters()).device
    probs = []
    for start in range(0, len(images), batch_size):
        batch = prepare_batch(images[start : start + batch_size].to(device), mean, std)
        probs.append(model(batch).softmax(dim=1).cpu())
    return torch.cat(probs)
