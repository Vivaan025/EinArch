import torch
from torch import nn
from einarch.nn.attention import EinAttention
from einarch.nn.linear import EinLinear
from einarch.nn.norm import EinLayerNorm

class EinFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = EinLinear(d_model, d_ff)
        self.w2 = EinLinear(d_ff, d_model)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.activation(self.w1(x)))

class EinTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = EinLayerNorm(d_model)
        self.attn = EinAttention(d_model, n_heads)
        self.norm2 = EinLayerNorm(d_model)
        self.ffn = EinFeedForward(d_model, d_ff)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Pre-LN implementation
        attn_out = self.attn(self.norm1(x), mask)
        x = x + attn_out
        
        ffn_out = self.ffn(self.norm2(x))
        x = x + ffn_out
        
        return x

class EinTransformer(nn.Module):
    """
    A Transformer tailored strictly with einsum primitives!
    Uses EinAttention, EinLinear and EinLayerNorm.
    """
    def __init__(self, num_layers: int, d_model: int, n_heads: int, d_ff: int, vocab_size: int, max_seq_len: int = 512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, d_model))
        
        self.blocks = nn.ModuleList([
            EinTransformerBlock(d_model, n_heads, d_ff) for _ in range(num_layers)
        ])
        
        self.norm_f = EinLayerNorm(d_model)
        self.lm_head = EinLinear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B, T = idx.shape
        # Positional Encoding + Token Embeddings
        x = self.embedding(idx) + self.pos_embedding[:, :T, :]
        
        # Pass through the sequence of blocks
        for block in self.blocks:
            x = block(x, mask)
            
        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits
