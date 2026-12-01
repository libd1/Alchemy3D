"""Narrow-band dual-contouring remesh at the decoder resolution."""
from __future__ import annotations

from typing import Any, Dict


def remesh(remeshing, vertices, faces, center, scale_extent: float, resolution: int, band, project_back,
           bvh, stats: Dict[str, Any] = None):
    """Run ``remeshing.remesh_narrow_band_dc`` and return ``(vertices, faces)``.

    The domain is padded by 3*band voxels: ``scale = (resolution + 3*band) / resolution * extent``.
    """
    scale = (resolution + 3 * band) / resolution * scale_extent
    out = remeshing.remesh_narrow_band_dc(vertices, faces, center=center, scale=scale, resolution=resolution,
                                          band=band, project_back=project_back, verbose=False, bvh=bvh)
    if stats is not None:
        stats.update({"remesh_resolution": int(resolution), "remesh_faces": int(out[1].shape[0])})
    return out
