import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import torch  
import torch.nn.functional as F  

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081


def _show(img):
    return (img[0] * MNIST_STD + MNIST_MEAN).clamp(0, 1).cpu()


def plot_patches(image, patch_size, path):
    img = _show(image)
    H = img.shape[0]
    g = H // patch_size
    fig = plt.figure(figsize=(12, 3.2))
    ax = fig.add_axes([0.02, 0.08, 0.22, 0.84])
    ax.imshow(img, cmap="gray")
    for i in range(1, g):
        ax.axhline(i * patch_size - 0.5, color="tab:orange", lw=1.5)
        ax.axvline(i * patch_size - 0.5, color="tab:orange", lw=1.5)
    ax.set_title(f"{H}x{H} image, {patch_size}x{patch_size} patches")
    ax.axis("off")

    n = g * g
    width = 0.72 / (n + 1)
    cls_ax = fig.add_axes([0.27, 0.3, width * 0.9, 0.4])
    cls_ax.imshow(torch.full((patch_size, patch_size), 0.75), cmap="Blues", vmin=0, vmax=1)
    cls_ax.text((patch_size - 1) / 2, (patch_size - 1) / 2, "CLS", ha="center", va="center",
                fontsize=7, weight="bold", color="white")
    cls_ax.set_xlabel("0", fontsize=7)
    cls_ax.set_xticks([]), cls_ax.set_yticks([])
    for k in range(n):
        r, c = divmod(k, g)
        patch = img[r * patch_size:(r + 1) * patch_size, c * patch_size:(c + 1) * patch_size]
        pax = fig.add_axes([0.27 + (k + 1) * width, 0.3, width * 0.9, 0.4])
        pax.imshow(patch, cmap="gray", vmin=0, vmax=1)
        pax.set_xticks([]), pax.set_yticks([])
        pax.set_xlabel(str(k + 1), fontsize=7)
    fig.text(0.27, 0.82, f"Sequence of {n + 1} tokens: [CLS] + {n} patches "
             "(each flattened, projected, plus a position embedding)", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_predictions(model, images, labels, path, n=16):
    model.eval()
    preds = model(images[:n]).argmax(-1).cpu()
    cols = 8
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(cols * 1.4, 1.7 * ((n + cols - 1) // cols)))
    for ax, img, p, t in zip(axes.flat, images[:n], preds, labels[:n]):
        ax.imshow(_show(img), cmap="gray")
        ok = p.item() == t.item()
        ax.set_title(f"pred {p.item()}" + ("" if ok else f" (true {t.item()})"),
                     color="black" if ok else "tab:red", fontsize=9)
        ax.axis("off")
    fig.suptitle("ViT predictions on MNIST test images")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def attention_rollout(attn_maps):
    result = None
    for a in attn_maps:
        a = a.mean(dim=1)                                   # average over heads
        a = a + torch.eye(a.size(-1), device=a.device)      # residual connection
        a = a / a.sum(dim=-1, keepdim=True)
        result = a if result is None else a @ result
    return result


@torch.no_grad()
def plot_attention(model, images, path, n=8):

    model.eval()
    model(images[:n])
    rollout = attention_rollout(model.attention_maps())    # (n, N+1, N+1)
    g = model.grid
    cls_to_patches = rollout[:, 0, 1:].reshape(n, 1, g, g)
    H = images.shape[-1]
    heat = F.interpolate(cls_to_patches, size=(H, H), mode="bilinear", align_corners=False)
    heat = heat / heat.amax(dim=(2, 3), keepdim=True)

    fig, axes = plt.subplots(2, n, figsize=(n * 1.5, 3.3))
    for i in range(n):
        axes[0, i].imshow(_show(images[i]), cmap="gray")
        axes[1, i].imshow(_show(images[i]), cmap="gray")
        axes[1, i].imshow(heat[i, 0].cpu(), cmap="inferno", alpha=0.6)
        axes[0, i].axis("off"), axes[1, i].axis("off")
    axes[0, 0].set_title("input", fontsize=9, loc="left")
    axes[1, 0].set_title("attention rollout", fontsize=9, loc="left")
    fig.suptitle("Which patches the [CLS] token attends to (brighter = more)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_position_similarity(model, path):
    pos = model.pos_embed[0, 1:]                          # drop the [CLS] position
    pos = F.normalize(pos, dim=-1)
    sim = (pos @ pos.T).cpu()                             # (N, N)
    g = model.grid
    fig, axes = plt.subplots(g, g, figsize=(g * 1.3, g * 1.3))
    for k, ax in enumerate(axes.flat):
        im = ax.imshow(sim[k].reshape(g, g), cmap="viridis", vmin=-1, vmax=1)
        ax.set_xticks([]), ax.set_yticks([])
    for r in range(g):
        axes[r, 0].set_ylabel(str(r + 1), fontsize=8)
    for c in range(g):
        axes[-1, c].set_xlabel(str(c + 1), fontsize=8)
    fig.supxlabel("input patch column"), fig.supylabel("input patch row")
    fig.suptitle("Position embedding similarity")
    fig.colorbar(im, ax=axes, shrink=0.8, label="cosine similarity")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_curves(history, path, title):
    epochs = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    a1.plot(epochs, [h["train_loss"] for h in history], marker="o")
    a1.set_xlabel("epoch"), a1.set_ylabel("train loss"), a1.set_title("Training loss")
    a2.plot(epochs, [100 * h["train_acc"] for h in history], marker="o", label="train")
    a2.plot(epochs, [100 * h["test_acc"] for h in history], marker="o", label="test")
    a2.set_xlabel("epoch"), a2.set_ylabel("accuracy (%)"), a2.set_title("Accuracy"), a2.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
