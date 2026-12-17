import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hcr.benchmark import measure_latency
from hcr.data import load_emnist
from hcr.model import load_model, predict_proba
from hcr.plots import plot_confusion, plot_history, plot_predictions


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint on the EMNIST test set.")
    parser.add_argument("--checkpoint", default="checkpoints/charnet_balanced.pt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--assets", default="assets")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--mistakes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def per_class_scores(matrix, classes):
    true_positive = np.diag(matrix).astype(float)
    precision = true_positive / np.maximum(matrix.sum(axis=0), 1)
    recall = true_positive / np.maximum(matrix.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        name: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for name, p, r, f, s in zip(classes, precision, recall, f1, matrix.sum(axis=1), strict=True)
    }


def top_confusions(matrix, classes, count=10):
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    order = np.argsort(errors, axis=None)[::-1][:count]
    pairs = []
    for flat in order:
        true, pred = np.unravel_index(flat, errors.shape)
        pairs.append(
            {
                "true": classes[true],
                "pred": classes[pred],
                "count": int(errors[true, pred]),
                "rate": round(float(errors[true, pred] / matrix[true].sum()), 4),
            }
        )
    return pairs


def main():
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    model, checkpoint = load_model(checkpoint_path)
    classes = checkpoint["classes"]
    images, labels, _ = load_emnist(args.data_dir, checkpoint["split"], train=False)

    probs = predict_proba(model, images, checkpoint["mean"], checkpoint["std"], args.batch_size)
    preds = probs.argmax(dim=1)
    top3 = probs.topk(3, dim=1).indices
    accuracy = (preds == labels).float().mean().item()
    top3_accuracy = (top3 == labels[:, None]).any(dim=1).float().mean().item()

    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(matrix, (labels.numpy(), preds.numpy()), 1)
    scores = per_class_scores(matrix, classes)
    macro_f1 = float(np.mean([row["f1"] for row in scores.values() if row["support"]]))
    confusions = top_confusions(matrix, classes)

    print(f"test samples   {len(labels):,}")
    print(f"accuracy       {accuracy:.2%}")
    print(f"top-3 accuracy {top3_accuracy:.2%}")
    print(f"macro F1       {macro_f1:.4f}")
    print("\nhardest classes")
    for name, row in sorted(scores.items(), key=lambda item: item[1]["recall"])[:8]:
        if row["support"]:
            print(f"  {name}  recall {row['recall']:.1%}  precision {row['precision']:.1%}")
    print("\nmost common mistakes")
    for pair in confusions:
        print(f"  {pair['true']} -> {pair['pred']}  {pair['count']:4d}  ({pair['rate']:.1%} of {pair['true']})")

    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    latency = [measure_latency(model, device) for device in devices]
    print("\ninference latency")
    for row in latency:
        print(
            f"  {row['device']} ({row['threads']} threads): one image {row['single_ms']:.2f} ms, "
            f"batch of {row['batch_size']} {row['batch_ms']:.1f} ms ({row['images_per_second']:,} images/s)"
        )

    assets = Path(args.assets)
    assets.mkdir(parents=True, exist_ok=True)
    metrics = {
        "split": checkpoint["split"],
        "test_samples": len(labels),
        "accuracy": round(accuracy, 4),
        "top3_accuracy": round(top3_accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "latency": latency,
        "top_confusions": confusions,
        "per_class": scores,
    }
    (assets / "metrics.json").write_text(json.dumps(metrics, indent=2))

    present = [i for i, row in enumerate(scores.values()) if row["support"]]
    plot_confusion(matrix[np.ix_(present, present)], [classes[i] for i in present], assets / "confusion_matrix.png")

    rng = np.random.default_rng(args.seed)
    confidence = probs.max(dim=1).values
    wrong = (preds != labels).nonzero().flatten().numpy()
    picks = rng.choice(len(labels), size=args.samples, replace=False)
    misses = rng.choice(wrong, size=min(args.mistakes, len(wrong)), replace=False)

    def entries(indices):
        return [(images[i].numpy(), int(labels[i]), int(preds[i]), float(confidence[i])) for i in indices]

    plot_predictions(entries(picks), entries(misses), classes, assets / "test_samples.png")

    history_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_history.json")
    if history_path.exists():
        plot_history(json.loads(history_path.read_text()), assets / "training_curves.png")
    print(f"\nsaved metrics and figures to {assets}/")


if __name__ == "__main__":
    main()
