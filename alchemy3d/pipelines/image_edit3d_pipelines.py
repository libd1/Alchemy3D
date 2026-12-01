from typing import *
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import imageio
from PIL import Image
from safetensors.torch import load_file
from .base import Pipeline
from .mixins.image_condition import ImageConditionedMixin
from .mixins.lora import LoraMixin
from .. import models, samplers
from ..modules.sparse import SparseTensor
from ..representations import MeshWithVoxel
from ..renderers import EnvMap
from ..utils.render_utils import render_video_compare


class Alchemy3DPipeline(ImageConditionedMixin, Pipeline):
    @classmethod
    def from_pretrained(cls, model_name_or_path: str, config_file: str = "pipeline.json"):
        pipeline = super().from_pretrained(model_name_or_path, config_file)
        args = pipeline._pretrained_args
        pipeline.sparse_structure_sampler = getattr(samplers, args['sparse_structure_sampler']['name'])(**args['sparse_structure_sampler']['args'])
        pipeline.sparse_structure_sampler_params = args['sparse_structure_sampler']['params']
        pipeline.shape_slat_sampler = getattr(samplers, args['shape_slat_sampler']['name'])(**args['shape_slat_sampler']['args'])
        pipeline.shape_slat_sampler_params = args['shape_slat_sampler']['params']
        pipeline.tex_slat_sampler = getattr(samplers, args['tex_slat_sampler']['name'])(**args['tex_slat_sampler']['args'])
        pipeline.tex_slat_sampler_params = args['tex_slat_sampler']['params']

        pipeline.shape_slat_normalization = args['shape_slat_normalization']
        pipeline.tex_slat_normalization = args['tex_slat_normalization']

        pipeline.pbr_attr_layout = {
            'base_color': slice(0, 3),
            'metallic': slice(3, 4),
            'roughness': slice(4, 5),
            'alpha': slice(5, 6),
        }
        pipeline._device = 'cpu'

        return pipeline

    def sample_sparse_structure(
        self,
        cond: dict,
        source: torch.Tensor,
        resolution: int = 64,
        sampler_params: dict = {},
        verbose: bool = False 
    ) -> torch.Tensor:
        flow_model = self.models['sparse_structure_flow_model']
        noise = torch.randn_like(source)
        x = noise.view(*noise.shape[:2], -1).permute(0, 2, 1).contiguous()
        src = source.view(*source.shape[:2], -1).permute(0, 2, 1).contiguous()
        params = {**self.sparse_structure_sampler_params, **sampler_params}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = self.sparse_structure_sampler.sample(
                flow_model, x, **cond, source=src, **params,
                verbose=verbose, tqdm_desc='Sampling sparse structure',
            ).samples
        z = z.permute(0, 2, 1).reshape_as(source)
        decoded = self.models['sparse_structure_decoder'](z) > 0
        if decoded.shape[2] != resolution:
            ratio = decoded.shape[2] // resolution
            decoded = F.max_pool3d(decoded.float(), ratio, ratio, 0) > 0.5
        return torch.argwhere(decoded)[:, [0, 2, 3, 4]].int()

    def sample_shape_slat(
        self,
        cond: dict,
        coords: torch.Tensor,
        source: SparseTensor,
        sampler_params: dict = {},
        verbose: bool = False
    ) -> SparseTensor:
        flow_model = self.models['shape_slat_flow_model']
        mean = torch.tensor(self.shape_slat_normalization['mean'], device=self.device).reshape(1, -1)
        std = torch.tensor(self.shape_slat_normalization['std'], device=self.device).reshape(1, -1)
        source = source.replace((source.feats - mean) / std)
        noise = SparseTensor(
            feats=torch.randn(coords.shape[0], flow_model.out_channels, device=self.device),
            coords=coords.to(self.device),
        )
        params = {**self.shape_slat_sampler_params, **sampler_params}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            slat = self.shape_slat_sampler.sample(
                flow_model, noise, **cond, source=source, **params,
                verbose=verbose, tqdm_desc='Sampling shape SLat',
            ).samples
        return slat.replace(slat.feats.float() * std + mean)

    def sample_tex_slat(
        self,
        cond: dict,
        shape_slat: SparseTensor,
        source_shape: SparseTensor,
        source_tex: SparseTensor,
        sampler_params: dict = {},
        verbose: bool = False
    ) -> SparseTensor:
        flow_model = self.models['tex_slat_flow_model']
        mean_s = torch.tensor(self.shape_slat_normalization['mean'], device=self.device).reshape(1, -1)
        std_s = torch.tensor(self.shape_slat_normalization['std'], device=self.device).reshape(1, -1)
        mean_t = torch.tensor(self.tex_slat_normalization['mean'], device=self.device).reshape(1, -1)
        std_t = torch.tensor(self.tex_slat_normalization['std'], device=self.device).reshape(1, -1)
        tgt_shape = shape_slat.replace((shape_slat.feats - mean_s) / std_s)
        src_shape = source_shape.replace((source_shape.feats - mean_s) / std_s)
        src_tex = source_tex.replace((source_tex.feats - mean_t) / std_t)
        noise = tgt_shape.replace(
            torch.randn(tgt_shape.coords.shape[0], flow_model.out_channels, device=self.device)
        )
        params = {**self.tex_slat_sampler_params, **sampler_params}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            slat = self.tex_slat_sampler.sample(
                flow_model, noise, **cond, source=src_tex,
                concat_cond_tgt=tgt_shape, concat_cond_src=src_shape, **params,
                verbose=verbose, tqdm_desc='Sampling texture SLat',
            ).samples
        return slat.replace(slat.feats.float() * std_t + mean_t)

    def decode_shape_slat(self, slat: SparseTensor, resolution: int = 512):
        decoder = self.models['shape_slat_decoder']
        decoder.set_resolution(resolution)
        return decoder(slat, return_subs=True)

    def decode_tex_slat(self, slat: SparseTensor, subs: List[SparseTensor]):
        return self.models['tex_slat_decoder'](slat, guide_subs=subs) * 0.5 + 0.5

    @torch.no_grad()
    def decode_latent(self, shape_slat: SparseTensor, tex_slat: SparseTensor, resolution: int = 512):
        shape_slat = SparseTensor(feats=shape_slat.feats.clone(), coords=shape_slat.coords.clone())
        tex_slat = SparseTensor(feats=tex_slat.feats.clone(), coords=tex_slat.coords.clone())
        meshes, subs = self.decode_shape_slat(shape_slat, resolution)
        tex_voxels = self.decode_tex_slat(tex_slat, subs)
        out = []
        for i, m in enumerate(meshes):
            try:
                m.fill_holes()
            except Exception:
                pass
            v = tex_voxels[i]
            out.append(MeshWithVoxel(
                m.vertices, m.faces,
                origin=[-0.5, -0.5, -0.5],
                voxel_size=1 / resolution,
                coords=v.coords[:, 1:],
                attrs=v.feats,
                voxel_shape=torch.Size([*v.shape, *v.spatial_shape]),
                layout=self.pbr_attr_layout,
            ))
        return out

    @torch.no_grad()
    def run(
        self,
        source,
        image,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        shape_slat_sampler_params: dict = {},
        tex_slat_sampler_params: dict = {},
        resolution: int = 512,
        verbose: bool = False, 
        comparison_video: str | List[str] = None,
    ):
        if not isinstance(source, list):
            source = [source]
        if isinstance(image, (str, Image.Image)):
            image = [image]
        image = [Image.open(i).convert('RGBA') if isinstance(i, str) else i for i in image]
        torch.manual_seed(seed)
        start = time.time()
        cond = self.encode_cond(image)
        pbr = getattr(self, 'pbr_image_cond_model', None)
        tex_cond = self.encode_cond(image, pbr) if pbr is not None else cond
        print(f'Encoding condition images took {time.time() - start}s')
        start = time.time()
        pack = self.encode(source)
        print(f'Encoding source assets took {time.time() - start}s')
        start = time.time()
        coords = self.sample_sparse_structure(
            cond, pack['ss_latent'], resolution=resolution // 16,
            sampler_params=sparse_structure_sampler_params, verbose=verbose
        )
        print(f'Sampling sparse structure took {time.time() - start}s')
        torch.manual_seed(seed + 1)
        start = time.time() 
        shape_slat = self.sample_shape_slat(
            cond, coords, pack['shape_slat'], sampler_params=shape_slat_sampler_params, verbose=verbose
        )
        print(f'Sampling shape SLat took {time.time() - start}s')
        torch.manual_seed(seed + 2)
        start = time.time()
        tex_slat = self.sample_tex_slat(
            tex_cond, shape_slat, pack['shape_slat'], pack['tex_slat'],
            sampler_params=tex_slat_sampler_params, verbose=verbose
        )
        print(f'Sampling texture SLat took {time.time() - start}s')
        start = time.time()
        meshes = self.decode_latent(shape_slat, tex_slat, resolution)
        print(f'Decoding latent took {time.time() - start}s')
        for m, n in zip(meshes, pack['norm']):
            m.norm = n
        if comparison_video:
            if getattr(self, 'envmap', None) is None:
                self.envmap = EnvMap(torch.ones(256, 512, 3, device='cuda') * 0.5)
            paths = comparison_video if isinstance(comparison_video, list) else [comparison_video]
            src_meshes = self.decode_latent(pack['shape_slat'], pack['tex_slat'], resolution)
            for i, path in enumerate(paths):
                rets = render_video_compare(
                    src_meshes[i], meshes[i], resolution=512, num_frames=120, envmap=self.envmap, verbose=verbose
                )
                frames = rets['shaded'] if 'shaded' in rets else rets[next(iter(rets))]
                h = frames[0].shape[0]
                panel = np.array(image[i].convert('RGB').resize((h, h), Image.BILINEAR))
                video = [np.concatenate([panel, f], axis=1) for f in frames]
                os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
                imageio.mimsave(path, video, fps=15)
        return meshes

class Alchemy3DFluxPipeline(Alchemy3DPipeline):
    @classmethod
    def from_pretrained(cls, model_name_or_path: str, config_file: str = "pipeline.json"):
        pipeline = super().from_pretrained(model_name_or_path, config_file)
        cfg = pipeline._pretrained_args['pbr_image_cond_model']
        proj_cfg = cfg['cond_projection']
        proj = getattr(models, proj_cfg['model']['name'])(**proj_cfg['model']['args'])
        proj.load_state_dict(load_file(os.path.join(model_name_or_path, proj_cfg['checkpoint'])))
        pipeline.pbr_image_cond_model = getattr(models, cfg['name'])(**cfg['args'], cond_projection=proj)
        return pipeline

class Alchemy3DTurboPipeline(LoraMixin, Alchemy3DPipeline):
    @classmethod
    def from_pretrained(cls, model_name_or_path: str, config_file: str = "pipeline.json"):
        pipeline = super().from_pretrained(model_name_or_path, config_file)
        pipeline.load_lora(pipeline._pretrained_args, model_name_or_path)
        return pipeline

    def encode_cond(self, image, encoder=None):
        out = super().encode_cond(image, encoder)
        # CFG was fused into turbo model
        out.pop('neg_cond', None)
        return out