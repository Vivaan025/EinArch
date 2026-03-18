import torch
import torch.nn.functional as F
from torch import nn

class EinAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Combined QKV projection for efficiency
        self.qkv_proj = nn.Parameter(torch.randn(3, n_heads, self.d_k, d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # 1. Project to Q, K, V in one shot
        # x: [B, S, D], qkv_proj: [3, H, dk, D] -> [3, B, H, S, dk]
        qkv = torch.einsum('bsd, nhkd -> nbhsk', x, self.qkv_proj)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 2. Scaled Dot-Product Attention
        # [B, H, Si, dk] x [B, H, Sj, dk] -> [B, H, Si, Sj]
        scores = torch.einsum('bhik, bhjk -> bhij', q, k) / (self.d_k ** 0.5)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)

        # 3. Apply Attention to Values
        # [B, H, Si, Sj] x [B, H, Sj, dk] -> [B, H, Si, dk]
        out = torch.einsum('bhij, bhjk -> bhik', attn, v)

        # 4. Final Merge Heads: [B, H, S, dk] -> [B, S, D]
        return torch.einsum('bhsk -> bshk', out).flatten(2)