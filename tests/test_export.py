import numpy as np
import torch

from hcr.export import build_layers, numpy_forward, pack
from hcr.model import CharNet


def trained_looking_model():
    torch.manual_seed(0)
    model = CharNet(num_classes=47)
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.5, 2.0)
            module.weight.data.uniform_(0.5, 1.5)
            module.bias.data.uniform_(-0.2, 0.2)
    return model.eval()


@torch.no_grad()
def test_folded_layers_match_pytorch():
    model = trained_looking_model()
    layers = build_layers(model)
    inputs = torch.randn(3, 1, 28, 28)
    expected = model(inputs).numpy()
    actual = np.stack([numpy_forward(layers, x.numpy()) for x in inputs])
    assert np.abs(expected - actual).max() < 1e-4


def test_pack_offsets_cover_buffer():
    layers = build_layers(trained_looking_model())
    spec, buffer = pack(layers)
    total = sum(entry[key]["length"] for entry in spec for key in ("weight", "bias") if key in entry)
    assert total * 4 == len(buffer)
    assert [entry["type"] for entry in spec] == [
        "conv", "maxpool", "conv", "conv", "maxpool", "conv", "maxpool", "flatten", "dense", "dense",
    ]
