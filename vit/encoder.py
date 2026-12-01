import torch.nn as nn

from .attention import MultiHeadSelfAttention


class MLP(nn.Module):

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    def __init__(self, dim, heads, mlp_dim, dropout=0.0, attn_dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, heads, attn_dropout, proj_dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_dim, dropout)

    def forward(self, z):
        z = z + self.attn(self.norm1(z))   
        z = z + self.mlp(self.norm2(z)) 
        return z


class Encoder(nn.Module):

    def __init__(self, dim, depth, heads, mlp_dim, dropout=0.0, attn_dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            [EncoderBlock(dim, heads, mlp_dim, dropout, attn_dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, z):
        for block in self.blocks:
            z = block(z)
        return self.norm(z)

    def attention_maps(self):
        return [block.attn.attn for block in self.blocks]
