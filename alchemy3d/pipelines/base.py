from typing import *
import torch
import torch.nn as nn
from .. import models 
import o_voxel
import os
import json
from ..modules.sparse import SparseTensor, sparse_cat
from ..utils.dump_pbr import dump_pbr
class Pipeline:
    """
    A base class for pipelines.
    """

    def __init__(
        self,
        models: dict[str, nn.Module] = None,
    ):
        if models is None:
            return
        self.models = models
        for model in self.models.values():
            model.eval()

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, config_file: str = "pipeline.json") -> "Pipeline": 
        """
        Load a pretrained model.
        """
        config_name = config_file
        is_local = os.path.exists(f"{model_name_or_path}/{config_file}")

        if is_local:
            config_file = f"{model_name_or_path}/{config_file}"
        else:
            from ..utils.hub import hub_download
            config_file = hub_download(model_name_or_path, config_file)

        with open(config_file, 'r') as f:
            config = json.load(f)

        if cls is Pipeline:
            import alchemy3d.pipelines as _pipelines
            return getattr(_pipelines, config['name']).from_pretrained(model_name_or_path, config_name)

        args = config['args']

        _models = {}
        for k, v in args['models'].items():
            if k.endswith('_lora') or not v:
                continue
            local = os.path.join(model_name_or_path, v)
            if os.path.exists(f"{local}.json"):
                path = local
            elif v.startswith('ckpts/') or '/' not in v:
                path = f"{model_name_or_path}/{v}"
            else:
                path = v
            _models[k] = models.from_pretrained(path)

        new_pipeline = cls(_models)
        new_pipeline._pretrained_args = args
        return new_pipeline

    def __getattr__(self, name):
        models = self.__dict__.get('models')
        if models is not None and name in models:
            return models[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def device(self) -> torch.device:
        if hasattr(self, '_device'):
            return self._device
        for model in self.models.values():
            if hasattr(model, 'device'):
                return model.device
        for model in self.models.values():
            if hasattr(model, 'parameters'):
                return next(model.parameters()).device
        raise RuntimeError("No device found.")

    def to(self, device: torch.device) -> None:
        for model in self.models.values():
            model.to(device)
        self._device = device

    def cuda(self) -> None:
        self.to(torch.device("cuda"))

    def cpu(self) -> None:
        self.to(torch.device("cpu"))
    
    @torch.no_grad()
    def encode(self, input: str | List[str], encode_ss: bool = True):
        """
        Encode list of meshes into latents. 
        Sparse Structure Latents encoding is optional. 
        """
        assert getattr(self, 'shape_slat_encoder', None) is not None, 'shape_slat_encoder is required'
        assert getattr(self, 'tex_slat_encoder', None) is not None, 'tex_slat_encoder is required'
        if encode_ss:
            assert getattr(self, 'sparse_structure_encoder', None) is not None, 'sparse_structure_encoder is required'

        res, ss_res, aabb = 512, 64, [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]
        inputs = input if isinstance(input, list) else [input]
        dev = str(self.device)
        gpu_id = (int(dev.split(':')[1]) if ':' in dev else 0) if 'cuda' in dev else None

        shape_parts, guide_parts, tex_parts, ss_list, norms = [], [], [], [], []
        for inp in inputs:
            pbr_dump, vertices, faces = dump_pbr(inp, gpu_id=gpu_id)
            norms.append(pbr_dump['norm'])
            voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
                vertices, faces, grid_size=res, aabb=aabb,
                face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2, timing=False,
            )
            dual_local = (dual_vertices * res - voxel_indices).clamp(0, 1).float()
            pbr_coords, pbr_attr = o_voxel.convert.blender_dump_to_volumetric_attr(
                pbr_dump, grid_size=res, aabb=aabb, mip_level_offset=0, verbose=False, timing=False,
            )
            tex_feats = torch.concat(
                [pbr_attr[k] for k in ('base_color', 'metallic', 'roughness', 'alpha')], dim=-1
            ).float() / 255.0 * 2 - 1

            shape_coords = torch.cat(
                [torch.zeros_like(voxel_indices[:, :1]), voxel_indices], dim=-1
            ).int()
            shape_vertices = SparseTensor(dual_local, shape_coords)
            shape_parts.append(shape_vertices)
            guide_parts.append(shape_vertices.replace(intersected.bool()))
            tex_parts.append(SparseTensor(
                tex_feats,
                torch.cat([torch.zeros_like(pbr_coords[:, :1]), pbr_coords], dim=-1).int(),
            ))
            if encode_ss:
                ss_coords = torch.div(voxel_indices.long(), res // ss_res, rounding_mode='floor')
                ss = torch.zeros(1, 1, ss_res, ss_res, ss_res)
                ss[:, :, ss_coords[:, 0], ss_coords[:, 1], ss_coords[:, 2]] = 1.0
                ss_list.append(ss)

        out = {
            'norm': norms,
            'shape_slat': self.shape_slat_encoder(
                sparse_cat(shape_parts, dim=0).to(self.device),
                sparse_cat(guide_parts, dim=0).to(self.device),
                sample_posterior=False,
            ),
            'tex_slat': self.tex_slat_encoder(
                sparse_cat(tex_parts, dim=0).to(self.device),
                sample_posterior=False,
            ),
        }
        if encode_ss:
            out['ss_latent'] = self.sparse_structure_encoder(
                torch.cat(ss_list, dim=0).to(self.device), sample_posterior=False,
            )
        return out 

    
