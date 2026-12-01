import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from vit import SmallCNN, ViT
from vit.plots import (MNIST_MEAN, MNIST_STD, plot_attention, plot_curves, plot_patches,
                       plot_position_similarity, plot_predictions)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["vit", "cnn"], default="vit")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--train-size", type=int, default=None, help="use only this many training images")
    p.add_argument("--no-augment", action="store_true", help="turn off data augmentation")
    # ViT size
    p.add_argument("--patch-size", type=int, default=7, help="must divide 28: 4, 7, 14")
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--mlp-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    # misc
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="outputs")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def get_data(args):
    normalize = transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
    if args.no_augment:
        train_tf = transforms.Compose([transforms.ToTensor(), normalize])
    else:
        # ViT has no built-in sense of locality, so small shifts/rotations help it a lot.
        train_tf = transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(), normalize,
        ])
    test_tf = transforms.Compose([transforms.ToTensor(), normalize])

    train_set = datasets.MNIST(args.data, train=True, download=True, transform=train_tf)
    test_set = datasets.MNIST(args.data, train=False, download=True, transform=test_tf)
    if args.train_size:
        g = torch.Generator().manual_seed(args.seed)
        train_set = Subset(train_set, torch.randperm(len(train_set), generator=g)[: args.train_size].tolist())

    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, num_workers=args.workers, drop_last=False)
    test_loader = DataLoader(test_set, 512, shuffle=False, num_workers=args.workers)
    return train_loader, test_loader


def build_model(args):
    if args.model == "cnn":
        return SmallCNN(dropout=args.dropout)
    return ViT(image_size=28, patch_size=args.patch_size, in_channels=1, num_classes=10,
               dim=args.dim, depth=args.depth, heads=args.heads, mlp_dim=args.mlp_dim,
               dropout=args.dropout)


def warmup_cosine(total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return f


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(-1) == y).sum().item()
        total += y.numel()
    return correct / total


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    tag = args.model + (f"_n{args.train_size}" if args.train_size else "")

    train_loader, test_loader = get_data(args)
    model = build_model(args).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {args.model}   params: {n_params:,}   train images: {len(train_loader.dataset):,}"
          f"   device: {args.device}")

    # No weight decay on biases, LayerNorm/BatchNorm, the class token or position embeddings.
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "pos_embed" in name or "cls_token" in name else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    total = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, warmup_cosine(total, int(args.warmup_epochs * len(train_loader))))
    criterion = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(args.device), y.to(args.device)
            logits = model(x)
            loss = criterion(logits, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(-1) == y).sum().item()
            seen += y.size(0)
        test_acc = evaluate(model, test_loader, args.device)
        history.append({"epoch": epoch, "train_loss": loss_sum / seen,
                        "train_acc": correct / seen, "test_acc": test_acc})
        print(f"epoch {epoch:2d}  loss {loss_sum / seen:.4f}  train acc {correct / seen:.2%}"
              f"  test acc {test_acc:.2%}  ({time.time() - t0:.0f}s)")

    torch.save({"args": vars(args), "state_dict": model.state_dict()}, os.path.join(args.out, f"{tag}.pt"))
    with open(os.path.join(args.out, f"{tag}_metrics.json"), "w") as f:
        json.dump({"args": vars(args), "params": n_params, "history": history,
                   "final_test_acc": history[-1]["test_acc"]}, f, indent=2)
    plot_curves(history, os.path.join(args.out, f"{tag}_curves.png"), f"{tag} on MNIST")

    if args.model == "vit":
        images, labels = next(iter(test_loader))
        images = images.to(args.device)
        plot_patches(images[0], args.patch_size, os.path.join(args.out, f"{tag}_patches.png"))
        plot_predictions(model, images, labels, os.path.join(args.out, f"{tag}_predictions.png"))
        plot_attention(model, images, os.path.join(args.out, f"{tag}_attention.png"))
        plot_position_similarity(model, os.path.join(args.out, f"{tag}_position_embeddings.png"))

    print(f"\nfinal test accuracy: {history[-1]['test_acc']:.2%}   (saved to {args.out}/)")


if __name__ == "__main__":
    main()
