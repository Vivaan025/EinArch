import torch
from torch import nn

class EinLayerNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        # For simplicity, implementing 1D layernorm over the last dimension
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., D]
        d = self.normalized_shape
        
        # Calculate mean using einsum
        mean = torch.einsum('...i->...', x) / d
        
        diff = x - mean.unsqueeze(-1)
        
        # Calculate variance using einsum: var = E[(x - mean)^2]
        var = torch.einsum('...i,...i->...', diff, diff) / d
        
        std = torch.sqrt(var + self.eps).unsqueeze(-1)
        
        # Normalize
        out = diff / std
        
        # Scale and shift using einsum for weight application
        return torch.einsum('...i,i->...i', out, self.weight) + self.bias
