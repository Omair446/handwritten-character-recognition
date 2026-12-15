import argparse

import torch
from PIL import Image

from hcr.model import load_model
from hcr.preprocess import SIZE, to_emnist


def parse_args():
    parser = argparse.ArgumentParser(description="Recognize handwritten characters in image files.")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--checkpoint", default="checkpoints/charnet_balanced.pt")
    parser.add_argument("--top", type=int, default=3)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    model, checkpoint = load_model(args.checkpoint)
    classes = checkpoint["classes"]
    width = max(len(path) for path in args.images)

    for path in args.images:
        pixels = torch.from_numpy(to_emnist(Image.open(path)))
        inputs = ((pixels - checkpoint["mean"]) / checkpoint["std"]).view(1, 1, SIZE, SIZE)
        probs = model(inputs).softmax(dim=1)[0]
        values, indices = probs.topk(min(args.top, len(classes)))
        pairs = zip(values.tolist(), indices.tolist(), strict=True)
        ranked = "   ".join(f"{classes[i]} {p:6.1%}" for p, i in pairs)
        print(f"{path:<{width}}   {ranked}")


if __name__ == "__main__":
    main()
