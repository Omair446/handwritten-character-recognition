import argparse
from pathlib import Path

import torch

from hcr.data import load_emnist
from hcr.model import load_model, predict_proba
from hcr.plots import plot_worst

LOOKALIKES = [set("0O"), set("1IL"), set("2Z"), set("5S"), set("9gq"), set("Ff"), set("6b"), set("UV"), set("CL")]


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect the test images the model gets most wrong.")
    parser.add_argument("--checkpoint", default="checkpoints/charnet_balanced.pt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--assets", default="assets")
    return parser.parse_args()


def is_lookalike(a, b):
    return any(a in group and b in group for group in LOOKALIKES)


def main():
    args = parse_args()
    model, checkpoint = load_model(args.checkpoint)
    classes = checkpoint["classes"]
    images, labels, _ = load_emnist(args.data_dir, checkpoint["split"], train=False)
    probs = predict_proba(model, images, checkpoint["mean"], checkpoint["std"])

    preds = probs.argmax(dim=1)
    confidence = probs.max(dim=1).values
    p_true = probs[torch.arange(len(labels)), labels]
    loss = -torch.log(p_true.clamp_min(1e-12))
    true_rank = (probs > p_true[:, None]).sum(dim=1) + 1
    wrong = preds != labels
    worst = torch.argsort(loss, descending=True)[: args.count]

    rows = []
    for rank, index in enumerate(worst.tolist(), 1):
        rows.append(
            {
                "rank": rank,
                "index": index,
                "true": classes[labels[index]],
                "pred": classes[preds[index]],
                "confidence": float(confidence[index]),
                "p_true": float(p_true[index]),
                "true_rank": int(true_rank[index]),
                "loss": float(loss[index]),
            }
        )

    errors = wrong.nonzero().flatten().tolist()
    lookalike_errors = sum(is_lookalike(classes[labels[i]], classes[preds[i]]) for i in errors)
    second_guess = int((true_rank[wrong] == 2).sum())
    summary = [
        f"Test images: {len(labels):,}. Mistakes: {len(errors):,} ({len(errors) / len(labels):.2%}).",
        f"Mistakes between look-alike characters (0/O, 1/I/L, 2/Z, 5/S, 9/g/q, F/f, 6/b, U/V, C/L): "
        f"{lookalike_errors:,} ({lookalike_errors / len(errors):.1%} of all mistakes).",
        f"Mistakes where the true label was the second guess: {second_guess:,} ({second_guess / len(errors):.1%}).",
        f"Average confidence when right: {confidence[~wrong].mean():.1%}. When wrong: {confidence[wrong].mean():.1%}.",
    ]

    assets = Path(args.assets)
    assets.mkdir(parents=True, exist_ok=True)
    plot_worst(
        [(images[r["index"]].numpy(), r) for r in rows],
        assets / "worst_predictions.png",
    )
    table = [
        "| # | Test index | True | Predicted | Confidence | P(true) | True label rank | Loss |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        table.append(
            f"| {r['rank']} | {r['index']} | {r['true']} | {r['pred']} | {r['confidence']:.1%} | "
            f"{r['p_true']:.2%} | {r['true_rank']} | {r['loss']:.2f} |"
        )
    report = [
        f"# Error analysis: the {args.count} worst test predictions",
        "",
        "Ranked by cross-entropy loss, the negative log of the probability the model gave the true label.",
        "",
        *[f"- {line}" for line in summary],
        "",
        "![Worst predictions](worst_predictions.png)",
        "",
        *table,
        "",
    ]
    (assets / "error_analysis.md").write_text("\n".join(report))

    print("\n".join(summary))
    print()
    print("\n".join(table))
    print(f"\nsaved {assets / 'error_analysis.md'} and {assets / 'worst_predictions.png'}")


if __name__ == "__main__":
    main()
