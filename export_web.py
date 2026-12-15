import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hcr.export import build_layers, numpy_forward, pack
from hcr.model import load_model
from hcr.preprocess import BOX, SIZE, STROKE


def parse_args():
    parser = argparse.ArgumentParser(description="Export a trained checkpoint for the browser demo.")
    parser.add_argument("--checkpoint", default="checkpoints/charnet_balanced.pt")
    parser.add_argument("--metrics", default="assets/metrics.json")
    parser.add_argument("--out-dir", default="docs/model")
    parser.add_argument("--name", default="charnet")
    return parser.parse_args()


@torch.no_grad()
def max_difference(model, layers, samples=8):
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(samples, 1, SIZE, SIZE, generator=generator)
    expected = model(inputs).numpy()
    actual = np.stack([numpy_forward(layers, x.numpy()) for x in inputs])
    return float(np.abs(expected - actual).max())


def main():
    args = parse_args()
    model, checkpoint = load_model(args.checkpoint)
    layers = build_layers(model)
    error = max_difference(model, layers)
    if error > 1e-3:
        raise SystemExit(f"exported layers disagree with the model (max diff {error:.2e})")

    spec, weights = pack(layers)
    metrics_path = Path(args.metrics)
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "name": args.name,
        "split": checkpoint["split"],
        "classes": checkpoint["classes"],
        "mean": checkpoint["mean"],
        "std": checkpoint["std"],
        "input": {"size": SIZE, "box": BOX, "stroke": STROKE},
        "metrics": {
            "test_accuracy": metrics.get("accuracy"),
            "top3_accuracy": metrics.get("top3_accuracy"),
            "parameters": sum(p.numel() for p in model.parameters()),
        },
        "weights": f"{args.name}.bin",
        "layers": spec,
    }
    (out_dir / f"{args.name}.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / f"{args.name}.bin").write_bytes(weights)
    print(f"wrote {out_dir / args.name}.json and .bin ({len(weights) / 1024:.0f} KB), max diff {error:.1e}")


if __name__ == "__main__":
    main()
