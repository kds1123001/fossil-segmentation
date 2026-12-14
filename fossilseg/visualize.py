import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_orthogonal_slices(vol, mask=None, pred=None, out_path="slices.png"):
    ref = mask if (mask is not None and mask.sum() > 0) else (pred if (pred is not None and pred.sum() > 0) else None)
    if ref is not None:
        coords = np.argwhere(ref > 0)
        cz, cy, cx = coords.mean(axis=0).astype(int)
    else:
        cz, cy, cx = [s // 2 for s in vol.shape]

    slices = [
        ("Axial (Z)", vol[cz, :, :], mask[cz, :, :] if mask is not None else None, pred[cz, :, :] if pred is not None else None),
        ("Coronal (Y)", vol[:, cy, :], mask[:, cy, :] if mask is not None else None, pred[:, cy, :] if pred is not None else None),
        ("Sagittal (X)", vol[:, :, cx], mask[:, :, cx] if mask is not None else None, pred[:, :, cx] if pred is not None else None),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), dpi=140)
    for ax, (title, img, gt_s, pr_s) in zip(axes, slices):
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        if gt_s is not None and gt_s.any():
            ax.contour(gt_s, levels=[0.5], colors=["lime"], linewidths=1.3)
        if pr_s is not None and pr_s.any():
            ax.contour(pr_s, levels=[0.5], colors=["red"], linestyles="--", linewidths=1.3)
        ax.set_title(title)
        ax.axis("off")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.suptitle("Green: Ground Truth | Red Dashed: Prediction", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)