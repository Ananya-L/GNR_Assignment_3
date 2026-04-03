import argparse
import json
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models

from data import DataConfig, build_loaders
from models import resnet18


def build_model(model_name: str, num_classes: int):
    if model_name == "scratch":
        return resnet18(num_classes=num_classes)
    if model_name == "torchvision":
        model = models.resnet18(weights=None, num_classes=num_classes)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        return model
    raise ValueError(f"Unknown model: {model_name}")


def accuracy(logits, targets):
    predictions = logits.argmax(dim=1)
    return (predictions == targets).float().mean().item()


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss = 0.0
    total_acc = 0.0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            batch_acc = accuracy(outputs, targets)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_acc += batch_acc * batch_size
        total_samples += batch_size

    return total_loss / total_samples, total_acc / total_samples


def count_parameters(model):
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def main():
    parser = argparse.ArgumentParser(description="Train ResNet-18 from scratch or torchvision")
    parser.add_argument("--model", choices=["scratch", "torchvision"], default="scratch")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--subset", type=float, default=1.0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--milestones", type=int, nargs="+", default=[30, 60, 80])
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--output", type=str, default="artifacts")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_config = DataConfig(
        batch_size=args.batch_size,
        subset=args.subset,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type == "cuda",
    )
    train_loader, test_loader = build_loaders(data_config)
    model = build_model(args.model, num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.gamma)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }
    epoch_rows = []
    log_lines = []

    best_val_acc = 0.0
    best_val_epoch = 0
    best_val_loss = float("inf")
    best_val_loss_epoch = 0
    best_train_acc = 0.0
    best_train_epoch = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        best_val_acc = max(best_val_acc, val_acc)
        if val_acc >= best_val_acc:
            best_val_epoch = epoch
        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            best_val_loss_epoch = epoch
        if train_acc >= best_train_acc:
            best_train_acc = train_acc
            best_train_epoch = epoch

        epoch_rows.append(
            {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "acc_gap": train_acc - val_acc,
                "loss_gap": train_loss - val_loss,
            }
        )

        log_line = (
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        log_lines.append(log_line)

        print(log_line)

    elapsed = time.time() - start_time
    final_train_loss = history["train_loss"][-1]
    final_train_acc = history["train_acc"][-1]
    final_val_loss = history["val_loss"][-1]
    final_val_acc = history["val_acc"][-1]
    metrics = {
        "model": args.model,
        "epochs": args.epochs,
        "subset": args.subset,
        "best_val_acc": best_val_acc,
        "best_val_epoch": best_val_epoch,
        "best_val_loss": best_val_loss,
        "best_val_loss_epoch": best_val_loss_epoch,
        "best_train_acc": best_train_acc,
        "best_train_epoch": best_train_epoch,
        "final_train_loss": final_train_loss,
        "final_train_acc": final_train_acc,
        "final_val_loss": final_val_loss,
        "final_val_acc": final_val_acc,
        "final_generalization_gap": final_train_acc - final_val_acc,
        "best_val_error": 1.0 - best_val_acc,
        "train_acc_gain": final_train_acc - history["train_acc"][0],
        "val_acc_gain": final_val_acc - history["val_acc"][0],
        "elapsed_seconds": elapsed,
        "num_parameters": count_parameters(model),
        "param_size_mb": (count_parameters(model) * 4) / (1024 * 1024),
        "history": history,
    }

    metrics_path = output_dir / f"{args.model}_metrics.json"
    checkpoint_path = output_dir / f"{args.model}_checkpoint.pth"
    epoch_csv_path = output_dir / f"{args.model}_epoch_metrics.csv"
    log_path = output_dir / f"{args.model}_training.log"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with epoch_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "acc_gap", "loss_gap"])
        writer.writeheader()
        writer.writerows(epoch_rows)

    with log_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    torch.save({"model_state_dict": model.state_dict(), "metrics": metrics}, checkpoint_path)
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved epoch csv to {epoch_csv_path}")
    print(f"Saved training log to {log_path}")
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
