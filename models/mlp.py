import torch
from torch import nn
from einarch.nn.linear import EinLinear

class EinMLP(nn.Module):
    """
    A Multi-Layer Perceptron built strictly with EinLinear (einsum-based linear layers).
    """
    def __init__(self, input_dim: int, hidden_dims: list, output_dim: int):
        super().__init__()
        layers = []
        in_d = input_dim
        for h_d in hidden_dims:
            layers.append(EinLinear(in_d, h_d))
            layers.append(nn.ReLU())
            in_d = h_d
        
        layers.append(EinLinear(in_d, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
