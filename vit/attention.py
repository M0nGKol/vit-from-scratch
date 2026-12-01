"""Multi-head self-attention — the same block as in "Attention Is All You Need" (§3.2).

ViT uses it unchanged: softmax(Q K^T / sqrt(d_k)) V, with h heads run in parallel.
ViT applies no mask, because every patch may look at every other patch.
"""

import math
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, heads, attn_dropout=0.0, proj_dropout=0.0):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        self.heads, self.d_k = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)          # W^Q, W^K, W^V packed together
        self.proj = nn.Linear(dim, dim)             # W^O
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.proj_dropout = nn.Dropout(proj_dropout)
        self.attn = None                            # last attention weights (B, h, N, N), for plots

    def forward(self, x):                           # x: (B, N, dim)
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.heads, self.d_k).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]            # each (B, h, N, d_k)

        attn = (q @ k.transpose(-2, -1) / math.sqrt(self.d_k)).softmax(dim=-1)
        self.attn = attn.detach()
        out = self.attn_dropout(attn) @ v           # (B, h, N, d_k)

        out = out.transpose(1, 2).reshape(B, N, D)  # concatenate heads
        return self.proj_dropout(self.proj(out))
