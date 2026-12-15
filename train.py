import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from hcr.data import SPLITS, load_emnist, pixel_stats, prepare_batch
from hcr.model import CharNet


def parse_args():
    parser = argparse.ArgumentParser(description="Train CharNet on EMNIST.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split", default="balanced", choices=SPLITS)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, device, stats, optimizer=None, scheduler=None, augment=False):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            inputs = prepare_batch(images.to(device), *stats, augment=augment and training)
            inputs = inputs.contiguous(memory_format=torch.channels_last)
            labels = labels.to(device)
            logits = model(inputs)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)
    return total_loss / seen, correct / seen


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device()
    output = Path(args.output or f"checkpoints/charnet_{args.split}.pt")
    output.parent.mkdir(parents=True, exist_ok=True)

    images, labels, classes = load_emnist(args.data_dir, args.split, train=True)
    stats = pixel_stats(images)
    dataset = TensorDataset(images, labels)
    val_size = int(len(dataset) * args.val_fraction)
    train_set, val_set = random_split(
        dataset,
        [len(dataset) - val_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=1024)

    model = CharNet(len(classes)).to(device, memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.2,
    )

    params = sum(p.numel() for p in model.parameters())
    print(
        f"device {device} | split {args.split} | train {len(train_set):,} | "
        f"val {len(val_set):,} | classes {len(classes)} | params {params:,}"
    )

    history, best_acc = [], 0.0
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, stats, optimizer, scheduler, not args.no_augment
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, stats)
        elapsed = time.perf_counter() - start
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": scheduler.get_last_lr()[0],
                "seconds": elapsed,
            }
        )

        improved = val_acc > best_acc
        if improved:
            best_acc = val_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": classes,
                    "split": args.split,
                    "mean": stats[0],
                    "std": stats[1],
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "args": vars(args),
                },
                output,
            )

        print(
            f"epoch {epoch:2d}/{args.epochs}  loss {train_loss:.4f}  acc {train_acc:.2%}  "
            f"val_loss {val_loss:.4f}  val_acc {val_acc:.2%}  {elapsed:.0f}s" + ("  *" if improved else "")
        )

    output.with_name(f"{output.stem}_history.json").write_text(json.dumps(history, indent=2))
    print(f"best val_acc {best_acc:.2%} -> {output}")


if __name__ == "__main__":
    main()
