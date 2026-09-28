from typing import *
import os
import time
import numpy as np
import trimesh
import torch
import imageio
from PIL import Image

from .image_edit3d_pipelines import Alchemy3DPipeline
from .mixins.lora import LoraMixin
from .. import samplers
from ..renderers import EnvMap
from ..utils.color2label import color2label as _color2label
from ..utils.render_utils import render_video_compare


def _source_verts_faces(mesh):
    if isinstance(mesh, str):
        mesh = trimesh.load(mesh, force='mesh', process=False)
    if isinstance(mesh, trimesh.Trimesh):
        return np.asarray(mesh.vertices), np.asarray(mesh.faces)
    return mesh.vertices.detach().cpu().numpy(), mesh.faces.detach().cpu().numpy()


class Alchemy3DSegmentPipeline(LoraMixin, Alchemy3DPipeline):
    @classmethod
    def from_pretrained(cls, model_name_or_path: str, config_file: str = "pipeline.json"):
        pipeline = super(Alchemy3DPipeline, cls).from_pretrained(model_name_or_path, config_file)
        args = pipeline._pretrained_args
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
        pipeline.load_lora(args, model_name_or_path)
        return pipeline

    def color2label(self, source_mesh, output_mesh, **kwargs):
        src_v, src_f = _source_verts_faces(source_mesh)
        sl = output_mesh.layout.get('base_color', slice(0, 3))
        # PBR volume lives in voxel/Blender frame; sample with untransformed verts.
        rgb = output_mesh.query_vertex_attrs()[:, sl].detach().float().cpu().numpy()
        out_v = output_mesh.vertices.detach().cpu().numpy()
        # color2label remaps voxel verts to GLB (x, z, -y) immediately before NN.
        kwargs.setdefault('align_output_to_glb', True)
        return _color2label(src_v, src_f, out_v, rgb, **kwargs)

    @torch.no_grad()
    def run(
        self,
        source,
        image,
        seed: int = 42,
        tex_slat_sampler_params: dict = {},
        resolution: int = 512,
        verbose: bool = False,
        return_label: bool = True,
        color2label_kwargs: dict = {},
        comparison_video: str | List[str] = None,
    ):
        if not isinstance(source, list):
            source = [source]
        if isinstance(image, (str, Image.Image)):
            image = [image]
        if image and not isinstance(image[0], (list, tuple)):
            image = [[im] for im in image]
        image = [
            [Image.open(im).convert('RGBA') if isinstance(im, str) else im for im in views]
            for views in image
        ]
        torch.manual_seed(seed)
        start = time.time()
        pbr = getattr(self, 'pbr_image_cond_model', None)
        tex_cond = self.encode_cond(image, pbr) if pbr is not None else self.encode_cond(image)
        print(f'Encoding condition images took {time.time() - start}s')
        start = time.time()
        pack = self.encode(source, encode_ss=False)
        print(f'Encoding source assets took {time.time() - start}s')
        torch.manual_seed(seed + 2)
        start = time.time()
        tex_slat = self.sample_tex_slat(
            tex_cond, pack['shape_slat'], pack['shape_slat'], pack['tex_slat'],
            sampler_params=tex_slat_sampler_params, verbose=verbose,
        )
        print(f'Sampling texture SLat took {time.time() - start}s')
        start = time.time()
        meshes = self.decode_latent(pack['shape_slat'], tex_slat, resolution)
        print(f'Decoding latent took {time.time() - start}s')
        if comparison_video:
            if getattr(self, 'envmap', None) is None:
                self.envmap = EnvMap(torch.ones(256, 512, 3, device='cuda') * 0.5)
            paths = comparison_video if isinstance(comparison_video, list) else [comparison_video]
            src_meshes = self.decode_latent(pack['shape_slat'], pack['tex_slat'], resolution)
            for i, path in enumerate(paths):
                rets = render_video_compare(
                    src_meshes[i], meshes[i], resolution=512, num_frames=120,
                    envmap=self.envmap, verbose=verbose,
                )
                frames = rets['shaded'] if 'shaded' in rets else rets[next(iter(rets))]
                h = frames[0].shape[0]
                strip = np.concatenate([np.array(im.convert('RGB')) for im in image[i]], axis=1)
                panel = np.array(Image.fromarray(strip).resize(
                    (int(strip.shape[1] * h / strip.shape[0]), h), Image.BILINEAR,
                ))
                video = [np.concatenate([panel, f], axis=1) for f in frames]
                os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
                imageio.mimsave(path, video, fps=15)
        if return_label:
            labels = [self.color2label(src, out, **color2label_kwargs) for src, out in zip(source, meshes)]
            return meshes, labels
        return meshes
