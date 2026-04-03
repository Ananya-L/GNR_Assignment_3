import argparse
import subprocess
import sys
from pathlib import Path


def run_command(command):
    print(" ".join(command))
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description="Run scratch training plus a local reference baseline for debugging")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--subset", type=float, default=1.0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=str, default="artifacts")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    python = sys.executable

    run_command(
        [
            python,
            "train.py",
            "--model",
            "scratch",
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--subset",
            str(args.subset),
            "--device",
            args.device,
            "--output",
            str(output_dir),
        ]
    )

    run_command(
        [
            python,
            "train.py",
            "--model",
            "torchvision",
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--subset",
            str(args.subset),
            "--device",
            args.device,
            "--output",
            str(output_dir),
        ]
    )

    run_command(
        [
            python,
            "compare.py",
            "--scratch",
            str(output_dir / "scratch_metrics.json"),
            "--reference",
            str((output_dir / "reference_metrics.json") if (output_dir / "reference_metrics.json").exists() else (output_dir / "torchvision_metrics.json")),
            "--out",
            str(output_dir / "plots"),
        ]
    )


if __name__ == "__main__":
    main()
