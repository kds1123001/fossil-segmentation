import argparse
import glob
import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from fossilseg.dataset import PatchDataset
from fossilseg.infer import sliding_window_infer
from fossilseg.losses import DiceCELoss, dice_score
from fossilseg.model import UNet3D


def evaluate(model, val_dir, patch_size, device):
    vol_paths = sorted(glob.glob(os.path.join(val_dir, "vol_*.npy")))
    mask_paths = sorted(glob.glob(os.path.join(val_dir, "mask_*.npy")))
    scores = []
    for vp, mp in zip(vol_paths, mask_paths):
        vol = np.load(vp)
        gt = np.load(mp).astype(bool)
        pred, _ = sliding_window_infer(model, vol, patch_size=patch_size, overlap=0.5, device=device)
        scores.append(dice_score(pred.astype(bool), gt))
    return float(np.mean(scores)) if scores else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_dir", required=True)
    p.add_argument("--val_dir", required=True)
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--patch_size", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--steps_per_epoch", type=int, default=250)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base_ch", type=int, default=16)
    p.add_argument("--val_every", type=int, default=5)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"training on device: {device}")

    samples_per_epoch = args.steps_per_epoch * args.batch_size
    train_ds = PatchDataset(
        args.train_dir,
        patch_size=args.patch_size,
        samples_per_epoch=samples_per_epoch,
        fossil_bias=0.7,
        train=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = UNet3D(base_ch=args.base_ch).to(device)
    criterion = DiceCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_dice = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for vol_t, mask_t in train_loader:
            vol_t = vol_t.to(device)
            mask_t = mask_t.to(device)
            optimizer.zero_grad()
            logits = model(vol_t)
            loss = criterion(logits, mask_t)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        avg_loss = running_loss / max(1, len(train_loader))

        if epoch % args.val_every == 0 or epoch == 1 or epoch == args.epochs:
            val_dice = evaluate(model, args.val_dir, args.patch_size, device)
            print(f"epoch {epoch:03d}/{args.epochs:03d} | loss: {avg_loss:.4f} | val_dice: {val_dice:.4f}")
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
        else:
            print(f"epoch {epoch:03d}/{args.epochs:03d} | loss: {avg_loss:.4f}")

        torch.save(model.state_dict(), os.path.join(args.out_dir, "last.pt"))


if __name__ == "__main__":
    main()