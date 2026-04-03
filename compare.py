import argparse
import json
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_metrics(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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


def plot_separate_model_curves(scratch_metrics, reference_metrics, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(scratch_metrics["history"]["train_loss"]) + 1))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(epochs, scratch_metrics["history"]["train_acc"], marker="o", color="tab:blue")
    axes[0, 0].plot(epochs, scratch_metrics["history"]["val_acc"], marker="o", color="tab:orange")
    axes[0, 0].set_title("Scratch Accuracy")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Accuracy")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs, reference_metrics["history"]["train_acc"], marker="o", color="tab:green")
    axes[0, 1].plot(epochs, reference_metrics["history"]["val_acc"], marker="o", color="tab:red")
    axes[0, 1].set_title("Reference Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(epochs, scratch_metrics["history"]["train_loss"], marker="o", color="tab:blue")
    axes[1, 0].plot(epochs, scratch_metrics["history"]["val_loss"], marker="o", color="tab:orange")
    axes[1, 0].set_title("Scratch Loss")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(epochs, reference_metrics["history"]["train_loss"], marker="o", color="tab:green")
    axes[1, 1].plot(epochs, reference_metrics["history"]["val_loss"], marker="o", color="tab:red")
    axes[1, 1].set_title("Reference Loss")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Loss")
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    figure_path = output_dir / "resnet18_separate_curves.png"
    fig.savefig(figure_path, dpi=150)
    print(f"Saved separate comparison figure to {figure_path}")


def plot_summary_bars(scratch_metrics, reference_metrics, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = ["Best Val Acc", "Elapsed Secs", "Params (M)"]
    scratch_values = [
        scratch_metrics["best_val_acc"],
        scratch_metrics["elapsed_seconds"],
        scratch_metrics["num_parameters"] / 1_000_000,
    ]
    reference_values = [
        reference_metrics["best_val_acc"],
        reference_metrics["elapsed_seconds"],
        reference_metrics["num_parameters"] / 1_000_000,
    ]

    x = range(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([i - width / 2 for i in x], scratch_values, width=width, label="Scratch")
    ax.bar([i + width / 2 for i in x], reference_values, width=width, label="Reference")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_title("Summary Comparison")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    figure_path = output_dir / "resnet18_summary_bars.png"
    fig.savefig(figure_path, dpi=150)
    print(f"Saved summary bar figure to {figure_path}")


def plot_validation_gaps(scratch_metrics, reference_metrics, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(scratch_metrics["history"]["val_acc"]) + 1))

    acc_gap = [s - r for s, r in zip(scratch_metrics["history"]["val_acc"], reference_metrics["history"]["val_acc"])]
    loss_gap = [s - r for s, r in zip(scratch_metrics["history"]["val_loss"], reference_metrics["history"]["val_loss"])]

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    axes[0].plot(epochs, acc_gap, marker="o", color="tab:purple")
    axes[0].axhline(0, color="black", linewidth=1, linestyle="--")
    axes[0].set_title("Validation Accuracy Gap (Scratch - Reference)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy Gap")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, loss_gap, marker="o", color="tab:brown")
    axes[1].axhline(0, color="black", linewidth=1, linestyle="--")
    axes[1].set_title("Validation Loss Gap (Scratch - Reference)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss Gap")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    figure_path = output_dir / "resnet18_validation_gaps.png"
    fig.savefig(figure_path, dpi=150)
    print(f"Saved validation gap figure to {figure_path}")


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
    print(f"  best val epoch: {scratch_metrics.get('best_val_epoch', 'n/a')}")
    print(f"  final val acc: {scratch_metrics.get('final_val_acc', scratch_metrics['history']['val_acc'][-1]):.4f}")
    print(f"  final generalization gap: {scratch_metrics.get('final_generalization_gap', 0.0):.4f}")
    print(f"  elapsed: {scratch_metrics['elapsed_seconds']:.1f}s")

    print("Reference summary:")
    print(f"  params: {reference_metrics['num_parameters']}")
    print(f"  best val acc: {reference_metrics['best_val_acc']:.4f}")
    print(f"  best val epoch: {reference_metrics.get('best_val_epoch', 'n/a')}")
    print(f"  final val acc: {reference_metrics.get('final_val_acc', reference_metrics['history']['val_acc'][-1]):.4f}")
    print(f"  final generalization gap: {reference_metrics.get('final_generalization_gap', 0.0):.4f}")
    print(f"  elapsed: {reference_metrics['elapsed_seconds']:.1f}s")

    summary_rows = [
        {
            "metric": "best_val_acc",
            "scratch": scratch_metrics["best_val_acc"],
            "reference": reference_metrics["best_val_acc"],
            "difference_scratch_minus_reference": scratch_metrics["best_val_acc"] - reference_metrics["best_val_acc"],
        },
        {
            "metric": "best_val_error",
            "scratch": scratch_metrics.get("best_val_error", 1.0 - scratch_metrics["best_val_acc"]),
            "reference": reference_metrics.get("best_val_error", 1.0 - reference_metrics["best_val_acc"]),
            "difference_scratch_minus_reference": scratch_metrics.get("best_val_error", 1.0 - scratch_metrics["best_val_acc"]) - reference_metrics.get("best_val_error", 1.0 - reference_metrics["best_val_acc"]),
        },
        {
            "metric": "best_val_epoch",
            "scratch": scratch_metrics.get("best_val_epoch", len(scratch_metrics["history"]["val_acc"])),
            "reference": reference_metrics.get("best_val_epoch", len(reference_metrics["history"]["val_acc"])),
            "difference_scratch_minus_reference": scratch_metrics.get("best_val_epoch", len(scratch_metrics["history"]["val_acc"])) - reference_metrics.get("best_val_epoch", len(reference_metrics["history"]["val_acc"])),
        },
        {
            "metric": "best_val_loss",
            "scratch": scratch_metrics.get("best_val_loss", min(scratch_metrics["history"]["val_loss"])),
            "reference": reference_metrics.get("best_val_loss", min(reference_metrics["history"]["val_loss"])),
            "difference_scratch_minus_reference": scratch_metrics.get("best_val_loss", min(scratch_metrics["history"]["val_loss"])) - reference_metrics.get("best_val_loss", min(reference_metrics["history"]["val_loss"])),
        },
        {
            "metric": "elapsed_seconds",
            "scratch": scratch_metrics["elapsed_seconds"],
            "reference": reference_metrics["elapsed_seconds"],
            "difference_scratch_minus_reference": scratch_metrics["elapsed_seconds"] - reference_metrics["elapsed_seconds"],
        },
        {
            "metric": "num_parameters",
            "scratch": scratch_metrics["num_parameters"],
            "reference": reference_metrics["num_parameters"],
            "difference_scratch_minus_reference": scratch_metrics["num_parameters"] - reference_metrics["num_parameters"],
        },
        {
            "metric": "final_val_acc",
            "scratch": scratch_metrics.get("final_val_acc", scratch_metrics["history"]["val_acc"][-1]),
            "reference": reference_metrics.get("final_val_acc", reference_metrics["history"]["val_acc"][-1]),
            "difference_scratch_minus_reference": scratch_metrics.get("final_val_acc", scratch_metrics["history"]["val_acc"][-1]) - reference_metrics.get("final_val_acc", reference_metrics["history"]["val_acc"][-1]),
        },
        {
            "metric": "final_val_loss",
            "scratch": scratch_metrics.get("final_val_loss", scratch_metrics["history"]["val_loss"][-1]),
            "reference": reference_metrics.get("final_val_loss", reference_metrics["history"]["val_loss"][-1]),
            "difference_scratch_minus_reference": scratch_metrics.get("final_val_loss", scratch_metrics["history"]["val_loss"][-1]) - reference_metrics.get("final_val_loss", reference_metrics["history"]["val_loss"][-1]),
        },
        {
            "metric": "final_generalization_gap",
            "scratch": scratch_metrics.get("final_generalization_gap", scratch_metrics["history"]["train_acc"][-1] - scratch_metrics["history"]["val_acc"][-1]),
            "reference": reference_metrics.get("final_generalization_gap", reference_metrics["history"]["train_acc"][-1] - reference_metrics["history"]["val_acc"][-1]),
            "difference_scratch_minus_reference": scratch_metrics.get("final_generalization_gap", scratch_metrics["history"]["train_acc"][-1] - scratch_metrics["history"]["val_acc"][-1]) - reference_metrics.get("final_generalization_gap", reference_metrics["history"]["train_acc"][-1] - reference_metrics["history"]["val_acc"][-1]),
        },
    ]

    epoch_rows = []
    for epoch_index, (scratch_train_loss, scratch_train_acc, scratch_val_loss, scratch_val_acc, ref_train_loss, ref_train_acc, ref_val_loss, ref_val_acc) in enumerate(
        zip(
            scratch_metrics["history"]["train_loss"],
            scratch_metrics["history"]["train_acc"],
            scratch_metrics["history"]["val_loss"],
            scratch_metrics["history"]["val_acc"],
            reference_metrics["history"]["train_loss"],
            reference_metrics["history"]["train_acc"],
            reference_metrics["history"]["val_loss"],
            reference_metrics["history"]["val_acc"],
        ),
        start=1,
    ):
        epoch_rows.append(
            {
                "epoch": epoch_index,
                "scratch_train_loss": scratch_train_loss,
                "scratch_train_acc": scratch_train_acc,
                "scratch_val_loss": scratch_val_loss,
                "scratch_val_acc": scratch_val_acc,
                "reference_train_loss": ref_train_loss,
                "reference_train_acc": ref_train_acc,
                "reference_val_loss": ref_val_loss,
                "reference_val_acc": ref_val_acc,
                "scratch_val_minus_reference_val_acc": scratch_val_acc - ref_val_acc,
                "scratch_val_minus_reference_val_loss": scratch_val_loss - ref_val_loss,
                "scratch_acc_gap": scratch_train_acc - scratch_val_acc,
                "reference_acc_gap": ref_train_acc - ref_val_acc,
            }
        )

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "summary_comparison.csv", ["metric", "scratch", "reference", "difference_scratch_minus_reference"], summary_rows)
    write_csv(
        output_dir / "epoch_comparison.csv",
        [
            "epoch",
            "scratch_train_loss",
            "scratch_train_acc",
            "scratch_val_loss",
            "scratch_val_acc",
            "reference_train_loss",
            "reference_train_acc",
            "reference_val_loss",
            "reference_val_acc",
            "scratch_val_minus_reference_val_acc",
            "scratch_val_minus_reference_val_loss",
            "scratch_acc_gap",
            "reference_acc_gap",
        ],
        epoch_rows,
    )

    markdown_path = output_dir / "comparison_table.md"
    with markdown_path.open("w", encoding="utf-8") as f:
        f.write("| Metric | Scratch | Reference | Difference |\n")
        f.write("| --- | ---: | ---: | ---: |\n")
        for row in summary_rows:
            f.write(f"| {row['metric']} | {row['scratch']:.6f} | {row['reference']:.6f} | {row['difference_scratch_minus_reference']:.6f} |\n")

        f.write("\n| Epoch | Scratch Val Acc | Reference Val Acc | Scratch Val Loss | Reference Val Loss | Scratch Acc Gap | Reference Acc Gap |\n")
        f.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in epoch_rows:
            f.write(
                f"| {row['epoch']} | {row['scratch_val_acc']:.6f} | {row['reference_val_acc']:.6f} | {row['scratch_val_loss']:.6f} | {row['reference_val_loss']:.6f} | {row['scratch_acc_gap']:.6f} | {row['reference_acc_gap']:.6f} |\n"
            )

    plot_histories(scratch_metrics, reference_metrics, Path(args.out))
    plot_separate_model_curves(scratch_metrics, reference_metrics, Path(args.out))
    plot_summary_bars(scratch_metrics, reference_metrics, Path(args.out))
    plot_validation_gaps(scratch_metrics, reference_metrics, Path(args.out))
    print(f"Saved summary csv to {output_dir / 'summary_comparison.csv'}")
    print(f"Saved epoch csv to {output_dir / 'epoch_comparison.csv'}")
    print(f"Saved markdown table to {markdown_path}")


if __name__ == "__main__":
    main()
