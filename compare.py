import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_metrics(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_histories(scratch_metrics, reference_metrics, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(scratch_metrics["history"]["train_loss"]) + 1))

    fig, axes = plt.subplots(2, 1, figsize=(10, 10))

    axes[0].plot(epochs, scratch_metrics["history"]["train_acc"], label="Scratch train", marker="o")
    axes[0].plot(epochs, scratch_metrics["history"]["val_acc"], label="Scratch val", marker="o")
    axes[0].plot(epochs, reference_metrics["history"]["train_acc"], label="Reference train", marker="o")
    axes[0].plot(epochs, reference_metrics["history"]["val_acc"], label="Reference val", marker="o")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_xticks(epochs)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, scratch_metrics["history"]["train_loss"], label="Scratch train", marker="o")
    axes[1].plot(epochs, scratch_metrics["history"]["val_loss"], label="Scratch val", marker="o")
    axes[1].plot(epochs, reference_metrics["history"]["train_loss"], label="Reference train", marker="o")
    axes[1].plot(epochs, reference_metrics["history"]["val_loss"], label="Reference val", marker="o")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_xticks(epochs)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    figure_path = output_dir / "resnet18_comparison.png"
    fig.savefig(figure_path, dpi=150)
    print(f"Saved comparison figure to {figure_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare scratch and torchvision ResNet-18 metrics")
    parser.add_argument("--scratch", type=str, default="artifacts/scratch_metrics.json")
    parser.add_argument("--reference", type=str, default="artifacts/reference_metrics.json")
    parser.add_argument("--out", type=str, default="artifacts/plots")
    args = parser.parse_args()

    scratch_metrics = load_metrics(Path(args.scratch))
    reference_metrics = load_metrics(Path(args.reference))

    print("Scratch summary:")
    print(f"  params: {scratch_metrics['num_parameters']}")
    print(f"  best val acc: {scratch_metrics['best_val_acc']:.4f}")
    print(f"  elapsed: {scratch_metrics['elapsed_seconds']:.1f}s")

    print("Reference summary:")
    print(f"  params: {reference_metrics['num_parameters']}")
    print(f"  best val acc: {reference_metrics['best_val_acc']:.4f}")
    print(f"  elapsed: {reference_metrics['elapsed_seconds']:.1f}s")

    plot_histories(scratch_metrics, reference_metrics, Path(args.out))


if __name__ == "__main__":
    main()
