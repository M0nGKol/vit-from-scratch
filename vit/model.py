import torch
import torch.nn as nn

from .encoder import Encoder


def patchify(images, patch_size):
    B, C, H, W = images.shape
    P = patch_size
    assert H % P == 0 and W % P == 0, "image size must be divisible by patch size"
    x = images.unfold(2, P, P).unfold(3, P, P)           # (B, C, H/P, W/P, P, P)
    x = x.permute(0, 2, 3, 1, 4, 5)                      # (B, H/P, W/P, C, P, P)
    return x.reshape(B, (H // P) * (W // P), C * P * P)


class PatchEmbedding(nn.Module):

    def __init__(self, patch_size, in_channels, dim):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(patch_size * patch_size * in_channels, dim)

    def forward(self, images):
        return self.proj(patchify(images, self.patch_size))   # (B, N, dim)


class ViT(nn.Module):
    def __init__(self, image_size=28, patch_size=7, in_channels=1, num_classes=10,
                 dim=64, depth=6, heads=4, mlp_dim=128, dropout=0.1, attn_dropout=0.0):
        super().__init__()
        self.patch_size = patch_size
        self.grid = image_size // patch_size
        num_patches = self.grid ** 2

        self.patch_embed = PatchEmbedding(patch_size, in_channels, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))                  # x_class
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))    # E_pos (learned, 1-D)
        self.dropout = nn.Dropout(dropout)                                     # after adding E_pos
        self.encoder = Encoder(dim, depth, heads, mlp_dim, dropout, attn_dropout)
        self.head = nn.Linear(dim, num_classes)   # fine-tuning head: one linear layer

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head.weight)          # as in the official code

    def forward(self, images):
        B = images.size(0)
        x = self.patch_embed(images)                              # (B, N, dim)
        cls = self.cls_token.expand(B, -1, -1)                    # (B, 1, dim)
        z = torch.cat([cls, x], dim=1) + self.pos_embed           # Eq. 1 -> (B, N+1, dim)
        z = self.encoder(self.dropout(z))                         # Eq. 2–3, plus the final LN
        return self.head(z[:, 0])                                 # Eq. 4: classify from the [CLS] token

    def attention_maps(self):
        return self.encoder.attention_maps()
