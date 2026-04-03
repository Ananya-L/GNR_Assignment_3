from dataclasses import dataclass
from typing import Tuple

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset


@dataclass
class DataConfig:
    batch_size: int = 128
    subset: float = 1.0
    num_workers: int = 2
    pin_memory: bool = False
    data_root: str = "./data"


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def build_transforms():
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return train_transform, eval_transform


def _maybe_subset(dataset, subset_fraction: float):
    if subset_fraction >= 1.0:
        return dataset
    if subset_fraction <= 0.0:
        raise ValueError("subset must be greater than 0")
    subset_size = max(1, int(len(dataset) * subset_fraction))
    indices = list(range(subset_size))
    return Subset(dataset, indices)


def build_loaders(config: DataConfig) -> Tuple[DataLoader, DataLoader]:
    train_transform, eval_transform = build_transforms()

    train_dataset = torchvision.datasets.CIFAR10(
        root=config.data_root,
        train=True,
        download=True,
        transform=train_transform,
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=config.data_root,
        train=False,
        download=True,
        transform=eval_transform,
    )

    train_dataset = _maybe_subset(train_dataset, config.subset)
    test_dataset = _maybe_subset(test_dataset, config.subset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    return train_loader, test_loader
