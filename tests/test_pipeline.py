import os
import subprocess
import sys
import numpy as np
import torch

from fossilseg.synth import generate_dataset
from fossilseg.dataset import PatchDataset
from fossilseg.model import UNet3D
from fossilseg.losses import DiceCELoss, dice_score
from fossilseg.infer import sliding_window_infer
from fossilseg.mesh import mask_to_mesh, write_obj
from fossilseg.visualize import plot_orthogonal_slices


def test_synth_and_dataset(tmp_path):
    data_dir = tmp_path / "train"
    n = generate_dataset(2, str(data_dir), shape=(32, 32, 32), seed0=0)
    assert n == 2
    assert (data_dir / "vol_0000.npy").exists()
    assert (data_dir / "mask_0000.npy").exists()

    ds = PatchDataset(str(data_dir), patch_size=32, samples_per_epoch=4, train=True)
    vol_t, mask_t = ds[0]
    assert vol_t.shape == (1, 32, 32, 32)
    assert mask_t.shape == (32, 32, 32)


def test_model_loss_and_infer(tmp_path):
    net = UNet3D(base_ch=4)
    criterion = DiceCELoss()
    x = torch.randn(2, 1, 32, 32, 32)
    y = torch.randint(0, 2, (2, 32, 32, 32))
    logits = net(x)
    assert logits.shape == (2, 2, 32, 32, 32)
    loss = criterion(logits, y)
    loss.backward()
    assert torch.isfinite(loss)

    vol = np.random.rand(32, 32, 32).astype(np.float32)
    pred, probs = sliding_window_infer(net, vol, patch_size=32, overlap=0.5, device="cpu")
    assert pred.shape == (32, 32, 32)
    assert probs.shape == (2, 32, 32, 32)
    assert 0.0 <= dice_score(pred.astype(bool), pred.astype(bool)) <= 1.0


def test_mesh_and_visualize(tmp_path):
    vol = np.random.rand(32, 32, 32).astype(np.float32)
    mask = np.zeros((32, 32, 32), dtype=np.uint8)
    mask[8:32, 8:32, 8:32] = 1

    img_path = tmp_path / "slices.png"
    plot_orthogonal_slices(vol, mask=mask, pred=mask, out_path=str(img_path))
    assert img_path.exists() and img_path.stat().st_size > 0

    verts, faces, normals = mask_to_mesh(mask)
    obj_path = tmp_path / "fossil.obj"
    write_obj(str(obj_path), verts, faces, normals)
    assert obj_path.exists() and obj_path.stat().st_size > 0


def test_cli_end_to_end(tmp_path):
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    ckpt_dir = tmp_path / "ckpts"
    pred_dir = tmp_path / "preds"
    env = {**os.environ, "PYTHONPATH": "."}

    subprocess.run([sys.executable, "scripts/generate_data.py", "--out_dir", str(train_dir), "--n", "2", "--shape", "32", "32", "32"], check=True, env=env)
    subprocess.run([sys.executable, "scripts/generate_data.py", "--out_dir", str(val_dir), "--n", "1", "--shape", "32", "32", "32", "--seed0", "99"], check=True, env=env)
    subprocess.run([
        sys.executable, "-m", "fossilseg.train",
        "--train_dir", str(train_dir), "--val_dir", str(val_dir),
        "--out_dir", str(ckpt_dir), "--patch_size", "32",
        "--batch_size", "1", "--epochs", "1", "--steps_per_epoch", "2", "--base_ch", "4"
    ], check=True, env=env)
    subprocess.run([
        sys.executable, "scripts/predict.py",
        "--checkpoint", str(ckpt_dir / "best.pt"),
        "--volume", str(val_dir / "vol_0000.npy"),
        "--mask", str(val_dir / "mask_0000.npy"),
        "--out_dir", str(pred_dir), "--patch_size", "32", "--base_ch", "4", "--mesh"
    ], check=True, env=env)

    assert (pred_dir / "vol_0000_pred.npy").exists()
    assert (pred_dir / "vol_0000_slices.png").exists()
    assert (pred_dir / "vol_0000_mesh.obj").exists()