import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn


def fold_batchnorm(conv, bn):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    weight = conv.weight * scale.view(-1, 1, 1, 1)
    bias = bn.bias - bn.running_mean * scale
    if conv.bias is not None:
        bias = bias + conv.bias * scale
    return weight, bias


def as_array(tensor):
    return np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f4")


@torch.no_grad()
def build_layers(model):
    layers = []
    for module in model.modules():
        if list(module.children()):
            continue
        if isinstance(module, nn.Conv2d):
            layers.append(
                {
                    "type": "conv",
                    "in": module.in_channels,
                    "out": module.out_channels,
                    "kernel": module.kernel_size[0],
                    "padding": module.padding[0],
                    "conv": module,
                }
            )
        elif isinstance(module, nn.BatchNorm2d):
            layers[-1]["bn"] = module
        elif isinstance(module, nn.ReLU):
            layers[-1]["relu"] = True
        elif isinstance(module, nn.MaxPool2d):
            layers.append({"type": "maxpool", "size": module.kernel_size})
        elif isinstance(module, nn.Flatten):
            layers.append({"type": "flatten"})
        elif isinstance(module, nn.Linear):
            layers.append(
                {
                    "type": "dense",
                    "in": module.in_features,
                    "out": module.out_features,
                    "weight": as_array(module.weight),
                    "bias": as_array(module.bias),
                }
            )
        elif not isinstance(module, nn.Dropout):
            raise TypeError(f"cannot export {type(module).__name__}")

    for layer in layers:
        if layer["type"] == "conv":
            conv, bn = layer.pop("conv"), layer.pop("bn", None)
            weight, bias = fold_batchnorm(conv, bn) if bn is not None else (conv.weight, conv.bias)
            layer["weight"] = as_array(weight)
            layer["bias"] = as_array(bias if bias is not None else torch.zeros(conv.out_channels))
    return layers


def numpy_forward(layers, x):
    for layer in layers:
        kind = layer["type"]
        if kind == "conv":
            pad = layer["padding"]
            x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
            windows = sliding_window_view(x, (layer["kernel"], layer["kernel"]), axis=(1, 2))
            x = np.einsum("chwij,ocij->ohw", windows, layer["weight"]) + layer["bias"][:, None, None]
        elif kind == "maxpool":
            size = layer["size"]
            channels, height, width = x.shape
            h, w = height // size, width // size
            x = x[:, : h * size, : w * size].reshape(channels, h, size, w, size).max(axis=(2, 4))
        elif kind == "flatten":
            x = x.reshape(-1)
        elif kind == "dense":
            x = layer["weight"] @ x + layer["bias"]
        if layer.get("relu"):
            x = np.maximum(x, 0)
    return x


def pack(layers):
    buffer = bytearray()
    spec = []
    for layer in layers:
        entry = {key: value for key, value in layer.items() if key not in ("weight", "bias")}
        for key in ("weight", "bias"):
            if key in layer:
                data = layer[key].tobytes()
                entry[key] = {"offset": len(buffer), "length": layer[key].size}
                buffer.extend(data)
        spec.append(entry)
    return spec, bytes(buffer)
