# Improved Experiment Summary

Configuration:

- epochs: 3
- batch size: 64
- subset: 0.05
- device: cpu
- dataset: CIFAR-10

## Key Results

| Model                |   Params | Best Val Acc | Time (s) |
| -------------------- | -------: | -----------: | -------: |
| Scratch ResNet-18    | 11173962 |       0.1480 |    386.6 |
| Torchvision baseline | 11173962 |       0.1440 |    347.0 |

## Epoch-wise snapshot

Scratch:

- Epoch 1: train_acc 0.1008, val_acc 0.0880, train_loss 4.0369, val_loss 2.3157
- Epoch 2: train_acc 0.1140, val_acc 0.0860, train_loss 2.2964, val_loss 2.3062
- Epoch 3: train_acc 0.1316, val_acc 0.1480, train_loss 2.2917, val_loss 2.2797

Reference baseline:

- Epoch 1: train_acc 0.0956, val_acc 0.1440, train_loss 4.2692, val_loss 2.6964
- Epoch 2: train_acc 0.1064, val_acc 0.1100, train_loss 2.3214, val_loss 2.2942
- Epoch 3: train_acc 0.1060, val_acc 0.1140, train_loss 2.3045, val_loss 2.3100

## Generated files

- scratch metrics: artifacts_improved/scratch_metrics.json
- baseline metrics: artifacts_improved/torchvision_metrics.json
- comparison plot: artifacts_improved/plots/resnet18_comparison.png

## Interpretation

This run is better than the one-epoch smoke test and produces meaningful trend lines. Accuracy is still low overall because the dataset fraction is only 5% and the training budget is only 3 epochs.
