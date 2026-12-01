# Vision Transformer (ViT) from scratch on MNIST

A from-scratch PyTorch implementation of the Vision Transformer from
[*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*](https://arxiv.org/abs/2010.11929)
(Dosovitskiy et al., 2020), trained to classify handwritten digits 0–9 from MNIST.

Everything is built from `nn.Linear`, `nn.LayerNorm` and `nn.Embedding`-style parameters.
There's no `nn.TransformerEncoder`, `nn.MultiheadAttention` or `timm`.

![How an image becomes tokens](outputs/vit_patches.png)

## Results

| Model | Params | Training images | Epochs | Test accuracy |
|---|---|---|---|---|
| **ViT** (patch 7, dim 64, depth 6, 4 heads) | 206k | 60,000 (all) | 10 | **98.28%** |
| CNN baseline (4 conv layers) | 66k | 60,000 (all) | 10 | **99.33%** |
| **ViT** | 206k | 1,000 | 50 | **54.86%** |
| CNN baseline | 66k | 1,000 | 50 | **96.68%** |

All runs used the same augmentation, optimizer and schedule, on a CPU with seed 0.

**What this shows:** this is the paper's main point at a small scale. A CNN has
built-in assumptions about images: nearby pixels matter together, and a pattern
means the same thing wherever it appears. A ViT has to learn those from data.
With all 60,000 images the ViT gets close to the CNN. With only 1,000 images it
falls far behind (55% vs 97%). The paper shows the opposite at very large scale:
pre-trained on 300M images, ViT beats the best CNNs.

### Training curves

![ViT training curves](outputs/vit_curves.png)

Train accuracy is below test accuracy because augmentation and dropout are
active during training and off during testing.

### What the model learned

**Attention rollout:** which patches the `[CLS]` token draws information from,
combined across all 6 layers (the method the paper uses for its Fig. 6). The
model focuses on the strokes of the digit and ignores the empty background.

![Attention rollout](outputs/vit_attention.png)

**Position embeddings:** each small map shows how similar one patch's position
embedding is to every other position's. The model was only given a 1-D sequence,
but it learned the 2-D layout: positions in the same row look alike. This matches
the paper's Fig. 7 (centre).

![Position embedding similarity](outputs/vit_position_embeddings.png)

![Predictions](outputs/vit_predictions.png)

## Quick start

```bash
pip install -r requirements.txt

python -m pytest tests -q                     # 6 checks, a few seconds
python train_mnist.py                         # ViT on all of MNIST (~8 min on CPU, 10 epochs)
python train_mnist.py --model cnn             # CNN baseline
python train_mnist.py --train-size 1000 --epochs 50 --warmup-epochs 5   # small-data test
```

MNIST downloads automatically to `data/` on the first run. Each run writes a
checkpoint, a metrics JSON and plots to `outputs/`.

Useful options: `--patch-size 4` (49 patches instead of 16), `--dim`, `--depth`,
`--heads`, `--mlp-dim`, `--no-augment`, `--device cuda`.

## Project layout

```
vit-from-scratch/
├── vit/
│   ├── attention.py   # multi-head self-attention (same as the original Transformer)
│   ├── encoder.py     # pre-norm encoder block with a GELU MLP (paper Eq. 2–3)
│   ├── model.py       # patchify, patch embedding, [CLS], position embeddings, ViT (Eq. 1, 4)
│   ├── cnn.py         # small CNN baseline for comparison
│   └── plots.py       # patches, predictions, attention rollout, position embeddings, curves
├── train_mnist.py     # training script (ViT or CNN)
├── tests/test_vit.py  # shape and correctness checks
├── outputs/           # results and plots from the runs above
└── requirements.txt
```

## Paper → code map

ViT is the Transformer **encoder** from *Attention Is All You Need*, with
images turned into a sequence of tokens. Paper equations:

```
z_0  = [x_class ; x_p^1 E ; ... ; x_p^N E] + E_pos      (1)  patches -> tokens
z'_l = MSA(LN(z_{l-1})) + z_{l-1}                       (2)  attention block
z_l  = MLP(LN(z'_l)) + z'_l                             (3)  MLP block
y    = LN(z_L^0)                                        (4)  read out the [CLS] token
```

| Paper | What it is | Code |
|---|---|---|
| Eq. 1, x_p | Cut the image into P×P patches and flatten each | `model.patchify` |
| Eq. 1, E | Linear projection of each flattened patch to D dims | `model.PatchEmbedding` |
| Eq. 1, x_class | A learned `[CLS]` token placed in front of the patches | `ViT.cls_token` |
| Eq. 1, E_pos | Learned 1-D position embeddings, one per token | `ViT.pos_embed` |
| Eq. 2 | Pre-norm multi-head self-attention + residual | `encoder.EncoderBlock`, `attention.MultiHeadSelfAttention` |
| Eq. 3 | Pre-norm MLP (Linear → GELU → Linear) + residual | `encoder.MLP` |
| Eq. 4 | Final LayerNorm, take token 0 | `encoder.Encoder.norm`, `ViT.forward` |
| §3.1 | Classification head (one linear layer when fine-tuning) | `ViT.head` |
| App. D.8 | Attention rollout | `plots.attention_rollout` |

### What's new compared with the original Transformer

- **Patch embedding:** an image becomes a sequence of tokens. A 28×28 digit with
  7×7 patches gives 16 tokens, plus `[CLS]` makes 17.
- **`[CLS]` token:** a learned vector that collects information from all
  patches through attention. Only its final output goes to the classifier.
- **Learned position embeddings** instead of fixed sin/cos.
- **Pre-norm** (LayerNorm before each block) instead of post-norm.
- **GELU** instead of ReLU in the MLP.
- **Encoder only:** no decoder and no masks, because every patch can see every other patch.

## Differences from the paper

| | Paper (ViT-Base) | This repo (MNIST) |
|---|---|---|
| Image / patch size | 224×224, 16×16 → 196 patches | 28×28, 7×7 → 16 patches |
| Hidden size D / layers / heads / MLP | 768 / 12 / 12 / 3072 | 64 / 6 / 4 / 128 |
| Parameters | 86M | 206k |
| Training | Pre-train on ImageNet-21k or JFT-300M, then fine-tune | Train from scratch on MNIST |
| Optimizer | Adam (pre-training), SGD (fine-tuning) | AdamW, warmup + cosine decay |

The linear patch embedding is mathematically the same as
`Conv2d(kernel=P, stride=P)`, which is how most libraries implement it.
`tests/test_vit.py` checks this.

## Ideas for next steps

1. Try `--patch-size 4` (49 tokens) and compare accuracy and speed with patch size 7.
2. Add stronger augmentation (RandAugment, Mixup) and see how much it closes the small-data gap.
3. Swap MNIST for Khmer character or word images.
4. Use this encoder as the image half of **TrOCR**, the next paper on the list.

## Reference

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T.,
Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021).
*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR.
[arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
