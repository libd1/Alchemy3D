"""Vertex HSV MeanShift → NN to source verts → face majority."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import mode
from sklearn.cluster import MeanShift, estimate_bandwidth


def voxel_to_glb_verts(verts: np.ndarray) -> np.ndarray:
    """o_voxel.to_glb frame: voxel/Blender ``(x, y, z)`` → GLB ``(x, z, -y)``."""
    v = np.asarray(verts, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f'expected (N, 3) verts, got {v.shape}')
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)


def _rgb_to_hsv(colors: np.ndarray, hue_weight: float = 2.0) -> np.ndarray:
    rgb = np.clip(np.asarray(colors, dtype=np.float64), 0.0, 1.0)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    mx, mn = rgb.max(axis=1), rgb.min(axis=1)
    diff = mx - mn
    s = np.where(mx > 1e-8, diff / np.maximum(mx, 1e-8), 0.0)
    h = np.zeros_like(mx)
    mask = diff > 1e-8
    rc = np.zeros_like(mx)
    gc = np.zeros_like(mx)
    bc = np.zeros_like(mx)
    rc[mask] = (mx[mask] - r[mask]) / diff[mask]
    gc[mask] = (mx[mask] - g[mask]) / diff[mask]
    bc[mask] = (mx[mask] - b[mask]) / diff[mask]
    rm = mask & (r == mx)
    gm = mask & (g == mx) & ~rm
    bm = mask & (b == mx) & ~rm & ~gm
    h[rm] = bc[rm] - gc[rm]
    h[gm] = 2.0 + rc[gm] - bc[gm]
    h[bm] = 4.0 + gc[bm] - rc[bm]
    ang = 2.0 * np.pi * ((h / 6.0) % 1.0)
    return np.stack([hue_weight * np.cos(ang), hue_weight * np.sin(ang), s, mx], axis=1)


def color2label(
    source_vertices,
    source_faces,
    output_vertices,
    output_rgb,
    hue_weight: float = 2.0,
    bandwidth_quantile: float = 0.12,
    seed: int = 42,
    align_output_to_glb: bool = True,
) -> np.ndarray:
    feat = _rgb_to_hsv(output_rgb, hue_weight=hue_weight)
    n = feat.shape[0]
    rng = np.random.RandomState(seed)
    sample_n = min(2000, n)
    sample_idx = rng.choice(n, size=sample_n, replace=False) if n > sample_n else np.arange(n)
    bandwidth = estimate_bandwidth(
        feat[sample_idx], quantile=bandwidth_quantile, n_samples=min(500, sample_n), random_state=seed,
    )
    if not np.isfinite(bandwidth) or bandwidth <= 1e-6:
        bandwidth = 0.2
    ms = MeanShift(bandwidth=float(bandwidth), bin_seeding=True)
    if n <= 2000:
        vertex_labels = np.asarray(ms.fit_predict(feat), dtype=np.int64)
    else:
        fit_idx = rng.choice(n, size=2000, replace=False)
        ms.fit(feat[fit_idx])
        _, vertex_labels = cKDTree(ms.cluster_centers_).query(feat, k=1)
        vertex_labels = np.asarray(vertex_labels, dtype=np.int64)
    out_v = np.asarray(output_vertices)
    if align_output_to_glb:
        out_v = voxel_to_glb_verts(out_v)
    _, nn = cKDTree(out_v).query(np.asarray(source_vertices), k=1)
    face_labels = mode(vertex_labels[nn][np.asarray(source_faces)], axis=1, keepdims=False).mode
    return np.asarray(face_labels, dtype=np.int64).reshape(-1)
