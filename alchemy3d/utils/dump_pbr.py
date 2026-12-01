"""Blender dump_pbr ingest matching TRELLIS.2 data_toolkit / voxelize_pbr_worker."""
import copy
import os
import pickle
import tempfile
from subprocess import call

import numpy as np
import torch

BLENDER_PATH = os.environ.get('BLENDER_PATH', None)
assert BLENDER_PATH is not None, "Please set environment variable BLENDER_PATH."

def dump_pbr(mesh, blender_path: str = None, gpu_id=None, quiet: bool = True):
    blender = blender_path or BLENDER_PATH
    script = os.path.abspath(os.path.join(os.path.dirname(__file__), 'blender', 'dump_pbr.py'))
    with tempfile.TemporaryDirectory(prefix='alchemy3d_pbr_dump_') as tmp:
        if isinstance(mesh, str):
            obj = os.path.abspath(os.path.expanduser(mesh))
        else:
            obj = os.path.join(tmp, 'mesh.glb')
            mesh.export(obj)
        out = os.path.join(tmp, 'dump.pickle')
        log_path = os.path.join(tmp, 'blender.log')
        args = [blender, '-b', '-P', script, '--', '--object', obj, '--output_path', out]
        if obj.endswith('.blend'):
            args.insert(1, obj)
        env = os.environ.copy()
        if gpu_id is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        with open(log_path, 'w') as logf:
            rc = call(args, stdout=logf if quiet else None, stderr=logf if quiet else None, env=env)
        if not os.path.isfile(out):
            tail = ''
            if os.path.isfile(log_path):
                with open(log_path, 'r', errors='replace') as f:
                    tail = f.read()[-4000:]
            raise RuntimeError(
                f'Blender dump_pbr failed for {obj} (exit={rc}). Log tail:\n{tail}'
            )
        with open(out, 'rb') as f:
            dump = pickle.load(f)

    dump = copy.deepcopy(dump)
    for mat in dump['materials']:
        if mat.get('alphaTexture') is not None and mat.get('alphaMode') == 'OPAQUE':
            mat['alphaMode'] = 'BLEND'
    dump['materials'].append({
        'baseColorFactor': [0.8, 0.8, 0.8], 'alphaFactor': 1.0,
        'metallicFactor': 0.0, 'roughnessFactor': 0.5,
        'alphaMode': 'OPAQUE', 'alphaCutoff': 0.5,
        'baseColorTexture': None, 'alphaTexture': None,
        'metallicTexture': None, 'roughnessTexture': None,
    })
    dump['objects'] = [
        o for o in dump['objects']
        if np.asarray(o['vertices']).size and np.asarray(o['faces']).size
    ]
    if not dump['objects']:
        raise RuntimeError(f'Blender dump_pbr produced no mesh objects for {obj}')
    verts = torch.from_numpy(
        np.concatenate([np.asarray(o['vertices']) for o in dump['objects']], 0)
    ).float()
    center = (verts.min(0)[0] + verts.max(0)[0]) / 2
    scale = 0.99999 / (verts.max(0)[0] - verts.min(0)[0]).max().clamp_min(1e-8)
    scene_norm = dump.get('norm') or {}
    dump['norm'] = {
        'scene_scale': float(scene_norm.get('scene_scale', 1.0)),
        'offset': [float(v) for v in scene_norm.get('offset', [0.0, 0.0, 0.0])],
        'location': [float(v) for v in scene_norm.get('location', [0.0, 0.0, 0.0])],
        'center': [float(v) for v in center],
        'scale': float(scale),
    }
    default_mat = len(dump['materials']) - 1
    all_v, all_f, offset = [], [], 0
    for obj in dump['objects']:
        v = (torch.from_numpy(np.asarray(obj['vertices'])).float() - center) * scale
        obj['vertices'] = v.numpy()
        mat_ids = np.asarray(obj['mat_ids']).copy()
        mat_ids[mat_ids == -1] = default_mat
        obj['mat_ids'] = mat_ids
        f = np.asarray(obj['faces'], dtype=np.int64)
        all_v.append(obj['vertices'].astype(np.float32))
        all_f.append(f + offset)
        offset += obj['vertices'].shape[0]
    return dump, torch.from_numpy(np.concatenate(all_v)), torch.from_numpy(np.concatenate(all_f))
