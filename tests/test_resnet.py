import torch

from models import BasicBlock, resnet18


def test_resnet18_output_shape():
    model = resnet18(num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    y = model(x)
    assert y.shape == (4, 10)


def test_basicblock_identity_shape():
    block = BasicBlock(64, 64)
    x = torch.randn(2, 64, 32, 32)
    y = block(x)
    assert y.shape == x.shape
