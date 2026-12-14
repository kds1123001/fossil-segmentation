import os
import numpy as np
from scipy.ndimage import gaussian_filter


def _perlin_style_noise(shape, rng, octaves=(4, 8, 16), weights=(0.5, 0.35, 0.15)):
    vol = np.zeros(shape, dtype=np.float32)
    for freq, w in zip(octaves, weights):
        grid_shape = [max(2, s // freq) for s in shape]
        coarse = rng.normal(0.0, 1.0, size=grid_shape).astype(np.float32)
        # Upsample smoothly via zoom-like repeat + gaussian smoothing
        up = coarse
        for axis, target in enumerate(shape):
            reps = int(np.ceil(target / up.shape[axis]))
            up = np.repeat(up, reps, axis=axis)
        up = up[: shape[0], : shape[1], : shape[2]]
        up = gaussian_filter(up, sigma=max(1.0, freq / 3.0))
        up = (up - up.mean()) / (up.std() + 1e-6)
        vol += w * up
    return (vol - vol.mean()) / (vol.std() + 1e-6)


def _generate_fossil_mask(shape, rng):
    mask = np.zeros(shape, dtype=bool)
    zz, yy, xx = np.indices(shape, dtype=np.float32)
    kind = rng.choice(["tube", "spiral", "blob"])
    margin = 14
    cz = rng.uniform(margin, shape[0] - margin)
    cy = rng.uniform(margin, shape[1] - margin)
    cx = rng.uniform(margin, shape[2] - margin)

    if kind == "blob":
        n_lobes = rng.randint(2, 5)
        for _ in range(n_lobes):
            dz = cz + rng.uniform(-8, 8)
            dy = cy + rng.uniform(-8, 8)
            dx = cx + rng.uniform(-8, 8)
            rz, ry, rx = rng.uniform(4.5, 9.5, size=3)
            ell = ((zz - dz) / rz) ** 2 + ((yy - dy) / ry) ** 2 + ((xx - dx) / rx) ** 2
            mask |= ell <= 1.0

    elif kind == "tube":
        n_pts = 45
        t = np.linspace(0, 1, n_pts)
        p0 = np.array([rng.uniform(12, shape[0] - 12), rng.uniform(12, shape[1] - 12), rng.uniform(12, shape[2] - 12)])
        p2 = np.array([rng.uniform(12, shape[0] - 12), rng.uniform(12, shape[1] - 12), rng.uniform(12, shape[2] - 12)])
        p1 = 0.5 * (p0 + p2) + rng.uniform(-18, 18, size=3)
        radius = rng.uniform(2.5, 4.5)
        for ti in t:
            pt = (1 - ti) ** 2 * p0 + 2 * (1 - ti) * ti * p1 + ti ** 2 * p2
            d2 = (zz - pt[0]) ** 2 + (yy - pt[1]) ** 2 + (xx - pt[2]) ** 2
            mask |= d2 <= radius ** 2

    else:  # spiral / ammonite-like coil
        turns = rng.uniform(1.6, 2.6)
        theta = np.linspace(0.2 * np.pi, 2 * np.pi * turns, 80)
        max_r = min(shape[1], shape[2]) * 0.24
        for th in theta:
            frac = th / theta[-1]
            r = 3.0 + frac * max_r
            tube_r = 1.8 + 2.4 * frac
            pz = cz + (frac - 0.5) * 8.0
            py = cy + r * np.sin(th)
            px = cx + r * np.cos(th)
            d2 = (zz - pz) ** 2 + (yy - py) ** 2 + (xx - px) ** 2
            mask |= d2 <= tube_r ** 2

    # Ensure fossil occupies ~1-3% of volume
    if mask.sum() < 150:
        d2 = (zz - shape[0] / 2) ** 2 + (yy - shape[1] / 2) ** 2 + (xx - shape[2] / 2) ** 2
        mask |= d2 <= 6.5 ** 2
    return mask.astype(np.uint8)


def generate_volume(shape=(96, 96, 96), seed=0):
    rng = np.random.RandomState(seed)
    mask = _generate_fossil_mask(shape, rng)

    # Rock matrix: coarse Perlin-style background + high-frequency grainy texture
    rock_macro = _perlin_style_noise(shape, rng, octaves=(6, 12, 24), weights=(0.55, 0.30, 0.15))
    rock_grain = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    rock = 0.50 + 0.08 * rock_macro + 0.075 * rock_grain

    # Fossil: overlapping mean intensity, smoother local texture
    fossil_macro = _perlin_style_noise(shape, rng, octaves=(8, 16), weights=(0.65, 0.35))
    fossil_fine = gaussian_filter(rng.normal(0.0, 1.0, size=shape).astype(np.float32), sigma=1.4)
    fossil_mean = 0.52 + rng.uniform(-0.025, 0.025)
    fossil = fossil_mean + 0.06 * fossil_macro + 0.015 * fossil_fine

    # Partial-volume boundary blending
    alpha = gaussian_filter(mask.astype(np.float32), sigma=1.1)
    vol = (1.0 - alpha) * rock + alpha * fossil

    # Micro-CT ring artifacts in XY plane
    yy, xx = np.indices((shape[1], shape[2]), dtype=np.float32)
    ry = shape[1] / 2.0 + rng.uniform(-4, 4)
    rx = shape[2] / 2.0 + rng.uniform(-4, 4)
    rad = np.sqrt((yy - ry) ** 2 + (xx - rx) ** 2)
    rings = 0.015 * np.sin(rad * rng.uniform(0.7, 1.3) + rng.uniform(0, 2 * np.pi))
    vol += rings[None, :, :]

    # Thin low-density cracks
    for _ in range(rng.randint(1, 3)):
        z0 = rng.randint(5, shape[0] - 5)
        slope_y = rng.uniform(-0.3, 0.3)
        zz, yy3, _ = np.indices(shape, dtype=np.float32)
        crack = np.abs((zz - z0) - slope_y * (yy3 - shape[1] / 2.0)) < 0.7
        vol[crack] -= rng.uniform(0.08, 0.14)

    # Detector speckle noise
    vol += rng.normal(0.0, 0.012, size=shape).astype(np.float32)
    vol = np.clip(vol, 0.0, 1.0).astype(np.float32)
    return vol, mask


def generate_dataset(n, out_dir, shape=(96, 96, 96), seed0=0):
    os.makedirs(out_dir, exist_ok=True)
    for i in range(n):
        vol, mask = generate_volume(shape=shape, seed=seed0 + i)
        np.save(os.path.join(out_dir, f"vol_{i:04d}.npy"), vol)
        np.save(os.path.join(out_dir, f"mask_{i:04d}.npy"), mask)
    return n