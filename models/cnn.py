import torch
from torch import nn
from einarch.nn.conv import EinConv2d
from einarch.nn.linear import EinLinear

class EinCNN(nn.Module):
    """
    A simple Convolutional Neural Network built with explicit einsum-based convolutions.
    """
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            EinConv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            EinConv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # Using a fixed input size assumption like 28x28 for an example like MNIST.
        # After 2x MaxPool2d(2), the spatial dims become 7x7.
        self.classifier = nn.Sequential(
            EinLinear(32 * 7 * 7, 128),
            nn.ReLU(),
            EinLinear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        x = self.features(x)
        x = x.reshape(x.size(0), -1)  # Flatten the tensor spatial dimensions
        return self.classifier(x)
