# ResNet-18 from Scratch

This repository contains my implementation of ResNet-18 from scratch and a comparison against the official PyTorch/torchvision implementation.

Paper: Deep Residual Learning for Image Recognition (CVPR 2016)

Official repository: https://github.com/KaimingHe/deep-residual-networks

Important note: the official repository is the original Caffe conversion of the paper's models. For a toy/small-dataset reproduction study, keep the same training budget and clearly document any implementation differences in the report.

## What is included

- `models/resnet_scratch.py`: from-scratch ResNet-18 in PyTorch
- `data.py`: CIFAR-10 data loaders with subset support
- `train.py`: train/evaluate a model and save metrics
- `compare.py`: compare scratch metrics against a reference metrics file
- `run_experiments.py`: convenience runner for scratch + local baseline + plots
- `REPORT_TEMPLATE.md`: report outline for submission

## Install

```bash
python -m pip install -r requirements.txt
```

## How I approached this

I implemented ResNet-18 from scratch in PyTorch following the paper's architecture, then trained it on CIFAR-10 and compared my results against the torchvision reference model.

1. Run the scratch implementation on CIFAR-10 or a subset:

```bash
python train.py --model scratch --epochs 10 --batch-size 128 --subset 0.1 --device cuda --output artifacts
```

2. Run the official repository on the same toy/small dataset setting.
   Save its metrics using the same JSON keys as the scratch run:

```json
{
  "model": "official",
  "epochs": 10,
  "subset": 0.1,
  "best_val_acc": 0.0,
  "elapsed_seconds": 0.0,
  "num_parameters": 0,
  "history": {
    "train_loss": [],
    "train_acc": [],
    "val_loss": [],
    "val_acc": []
  }
}
```

3. Compare scratch vs official metrics:

```bash
python compare.py --scratch artifacts/scratch_metrics.json --reference artifacts/reference_metrics.json --out artifacts/plots
```

## Local baseline fallback

I also included a quick torchvision baseline for sanity checks:

```bash
python train.py --model torchvision --epochs 10 --batch-size 128 --subset 0.1 --device cuda --output artifacts
```

Then run:

```bash
python run_experiments.py --epochs 10 --batch-size 128 --subset 0.1 --device cuda
```

This will produce scratch and local baseline metrics and plots. Replace the baseline with your official-repo metrics for the final submission.

## Results

Trained both models on CIFAR-10 and compared validation accuracy, loss curves, and training time. The detailed results and comparison are in the final report.

## Notes

- CIFAR-10 is used as a toy/small dataset because it is fast enough for a reproduction study.
- Both implementations should use the same split, augmentation, optimizer, and training budget.
- Lower `--subset` if you want a quicker debugging run.
