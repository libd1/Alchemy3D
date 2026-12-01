"""GPU mesh simplification on the installed cumesh package."""
from __future__ import annotations

import cumesh
import torch

# The round loop stays on the device and the host polls a done flag.
FAST_SIMPLIFY_KWARGS = dict(
    sync_free=True, max_rounds=4096, sync_every=4,
    compact_edge_bits=True, ratio_thresh=5e-2, escalation_factor=20.0,
    fuse_round_kernels=True, use_cuda_graph=False,
)


def mesh_module():
    """The installed ``cumesh`` module."""
    return cumesh


def simplify(mesh, target_faces: int) -> None:
    """Simplify ``mesh`` to at most ``target_faces`` faces."""
    target_faces = int(target_faces)
    try:
        torch.cuda.empty_cache()
        if mesh.num_faces > 2_000_000 > target_faces:
            mesh.simplify(2_000_000, verbose=False, options={}, sync_free=False)
        mesh.simplify(target_faces, verbose=False, options={}, **FAST_SIMPLIFY_KWARGS)
    except TypeError as error:
        raise ImportError("GPU simplification needs the patched cumesh; run bash setup.sh --fast-cumesh") from error
