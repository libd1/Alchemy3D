"""Textured-mesh export: GPU simplify, BVH, UV atlas, and texture bake."""
from typing import Optional

import numpy as np
import torch

from .bake import (
    bake_and_finalize, fixed_bake_launch_config, geometry_finish, geometry_gpu_phase, geometry_uv_phase,
)
from .bvh import bvh_class
from .simplify import mesh_module


def grid_size_from_voxel(voxel_size, aabb) -> int:
    """Voxel-grid resolution covering ``aabb`` at ``voxel_size``."""
    if torch.is_tensor(voxel_size):
        voxel_size = float(voxel_size.detach().reshape(-1)[0].item())
    else:
        voxel_size = float(np.asarray(voxel_size).reshape(-1)[0])
    if voxel_size <= 0:
        raise ValueError(f'voxel_size must be positive, got {voxel_size}')
    side = float((np.asarray(aabb, dtype=np.float64)[1] - np.asarray(aabb, dtype=np.float64)[0]).max())
    return int(round(side / voxel_size))


def mesh2glb_fast(
    mesh,
    aabb,
    verbose: bool = False,
    decimation_target: int = 1_000_000,
    texture_size: int = 4096,
    output_path: Optional[str] = None,
    timings: Optional[dict] = None,
):
    """Build a textured mesh: GPU simplify, BVH, UV atlas, and texture bake.

    Returns a trimesh. Writes ``output_path`` when it is set.
    """
    mesh.simplify(16_777_216, verbose=verbose)
    grid_size = grid_size_from_voxel(mesh.voxel_size, aabb)
    attr_volume = mesh.attrs if torch.is_tensor(mesh.attrs) else torch.as_tensor(mesh.attrs)
    coords = mesh.coords if torch.is_tensor(mesh.coords) else torch.as_tensor(mesh.coords)
    attr_volume = attr_volume.cuda()
    coords = coords.cuda()

    mesh_timings = {}
    with fixed_bake_launch_config():
        gpu_ctx = geometry_gpu_phase(
            mesh.vertices, mesh.faces, grid_size, int(decimation_target), int(texture_size),
            mesh_module=mesh_module(), bvh_cls=bvh_class(), timings=mesh_timings, aabb=aabb,
        )
        uv = geometry_uv_phase(gpu_ctx, mesh_timings)
        geom = geometry_finish(gpu_ctx, uv, mesh_timings)
        glb, bake_timings = bake_and_finalize(
            geom, attr_volume=attr_volume, coords=coords, attr_layout=mesh.layout,
        )
    norm = getattr(mesh, 'norm', None)
    if norm:
        # Invert the source normalization (Blender Z-up space); glb vertices are Y-up.
        v = np.asarray(glb.vertices, dtype=np.float64)
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
        loc = np.asarray(norm.get('location', [0.0, 0.0, 0.0]), dtype=np.float64)
        v = (v / norm['scale'] + norm['center'] - norm['offset'] - loc) / norm['scene_scale'] + loc
        glb.vertices = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)
    if output_path is not None:
        from .glb import export_glb
        export_glb(glb, output_path, lean=True, rotation=None)
    if timings is not None:
        timings['mesh'] = mesh_timings
        timings['bake'] = bake_timings
    if verbose:
        print(f'mesh2glb_fast: {len(glb.faces)} faces, texture {texture_size}, timings {mesh_timings} {bake_timings}')
    return glb
