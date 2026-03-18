import math
import torch
import torch.nn.functional as F
from torch import nn

class EinConv2d(nn.Module):
    """
    Implementation of 2D Convolution using torch.einsum and F.unfold.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.randn(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, H, W = x.shape
        H_out = (H + 2 * self.padding - self.kernel_size) // self.stride + 1
        W_out = (W + 2 * self.padding - self.kernel_size) // self.stride + 1
        
        # Unfold extracts sliding local blocks from a batched input tensor
        # Shape: [B, C_in * kernel_size * kernel_size, L] where L = H_out * W_out
        x_unf = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding)
        
        # Reshape for einsum: [B, C_in, kernel_size, kernel_size, L]
        x_unf = x_unf.reshape(B, C_in, self.kernel_size, self.kernel_size, -1)
        
        # Einsum performs the dot product over C_in and spatial kernel dimensions
        out = torch.einsum('bcklj, ockl -> boj', x_unf, self.weight)
        
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1)
        
        return out.reshape(B, self.out_channels, H_out, W_out)
