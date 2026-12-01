"""Triangle BVH used by narrow-band remeshing and by the texture bake."""
from __future__ import annotations

import cumesh


def bvh_class():
    """``cumesh.cuBVH`` with the on-device builder."""

    def build(vertices, faces):
        try:
            return cumesh.cuBVH(vertices, faces, build_mode="gpu")
        except TypeError as error:
            raise ImportError("GPU BVH needs the patched cumesh; run bash setup.sh --fast-cumesh") from error

    return build
