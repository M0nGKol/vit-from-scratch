import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vit import SmallCNN, ViT, patchify  # noqa: E402
from vit.plots import attention_rollout  # noqa: E402


def test_patchify_shape_and_order():
    img = torch.arange(28 * 28, dtype=torch.float).view(1, 1, 28, 28)
    p = patchify(img, 7)
    assert p.shape == (1, 16, 49)
    # first patch = top-left 7x7 block, second patch = the block to its right
    assert torch.equal(p[0, 0], img[0, 0, :7, :7].flatten())
    assert torch.equal(p[0, 1], img[0, 0, :7, 7:14].flatten())
    assert torch.equal(p[0, 4], img[0, 0, 7:14, :7].flatten())


def test_linear_patch_embedding_equals_conv():
    """Linear on flattened patches == Conv2d(kernel=P, stride=P) with the same weights."""
    vit = ViT()
    conv = nn.Conv2d(1, 64, kernel_size=7, stride=7)
    conv.weight.data = vit.patch_embed.proj.weight.data.view(64, 1, 7, 7)
    conv.bias.data = vit.patch_embed.proj.bias.data
    x = torch.randn(2, 1, 28, 28)
    a = vit.patch_embed(x)
    b = conv(x).flatten(2).transpose(1, 2)
    assert torch.allclose(a, b, atol=1e-5)


def test_vit_forward_shape():
    vit = ViT()
    assert vit(torch.randn(3, 1, 28, 28)).shape == (3, 10)


def test_sequence_length_includes_cls():
    vit = ViT(patch_size=4)                      # 7x7 = 49 patches
    vit(torch.randn(2, 1, 28, 28))
    maps = vit.attention_maps()
    assert len(maps) == 6
    assert maps[0].shape == (2, 4, 50, 50)       # 49 patches + 1 [CLS]


def test_attention_rows_sum_to_one_and_rollout():
    vit = ViT()
    vit.eval()
    vit(torch.randn(2, 1, 28, 28))
    for a in vit.attention_maps():
        assert torch.allclose(a.sum(-1), torch.ones_like(a.sum(-1)), atol=1e-5)
    r = attention_rollout(vit.attention_maps())
    assert r.shape == (2, 17, 17)
    assert torch.allclose(r.sum(-1), torch.ones(2, 17), atol=1e-4)


def test_cnn_forward_shape():
    assert SmallCNN()(torch.randn(3, 1, 28, 28)).shape == (3, 10)
