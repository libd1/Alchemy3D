from typing import *
import os
import time
import numpy as np
import torch
import imageio
from PIL import Image
from .base import Pipeline
from .image_edit3d_pipelines import Alchemy3DPipeline
from .mixins.text_condition import TextConditionedMixin
from .. import samplers
from ..renderers import EnvMap
from ..utils.render_utils import render_video_compare


class Alchemy3DInstructPipeline(TextConditionedMixin, Alchemy3DPipeline):
    @classmethod
    def from_pretrained(cls, model_name_or_path: str, config_file: str = "pipeline.json"):
        pipeline = Pipeline.from_pretrained.__func__(cls, model_name_or_path, config_file)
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
        cls._load_text_cond(pipeline, model_name_or_path)
        return pipeline

    @staticmethod
    def _instruction_panel(text: str, size: int = 512) -> Image.Image:
        from PIL import ImageDraw, ImageFont
        panel = Image.new('RGB', (size, size), (255, 255, 255))
        draw = ImageDraw.Draw(panel)
        try:
            font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
        except OSError:
            font = ImageFont.load_default()
        margin, max_w, lines, cur = 16, size - 32, [], ''
        for word in text.split():
            test = f'{cur} {word}'.strip()
            if draw.textbbox((0, 0), test, font=font)[2] <= max_w:
                cur = test
            else:
                if cur:
                    lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        draw.multiline_text((margin, margin), '\n'.join(lines), fill=(0, 0, 0), font=font, spacing=6)
        return panel

    @torch.no_grad()
    def run(
        self,
        source,
        instruction,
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
        if isinstance(instruction, str):
            instruction = [instruction]
        torch.manual_seed(seed)
        start = time.time()
        ss_cond = self.encode_cond(instruction, 'ss')
        shape_cond = self.encode_cond(instruction, 'shape')
        tex_cond = self.encode_cond(instruction, 'tex')
        print(f'Encoding instructions took {time.time() - start}s')
        start = time.time()
        pack = self.encode(source)
        print(f'Encoding source assets took {time.time() - start}s')
        start = time.time()
        coords = self.sample_sparse_structure(
            ss_cond, pack['ss_latent'], resolution=resolution // 16,
            sampler_params=sparse_structure_sampler_params, verbose=verbose,
        )
        print(f'Sampling sparse structure took {time.time() - start}s')
        torch.manual_seed(seed + 1)
        start = time.time()
        shape_slat = self.sample_shape_slat(
            shape_cond, coords, pack['shape_slat'],
            sampler_params=shape_slat_sampler_params, verbose=verbose,
        )
        print(f'Sampling shape SLat took {time.time() - start}s')
        torch.manual_seed(seed + 2)
        start = time.time()
        tex_slat = self.sample_tex_slat(
            tex_cond, shape_slat, pack['shape_slat'], pack['tex_slat'],
            sampler_params=tex_slat_sampler_params, verbose=verbose,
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
                    src_meshes[i], meshes[i], resolution=512, num_frames=120,
                    envmap=self.envmap, verbose=verbose,
                )
                frames = rets['shaded'] if 'shaded' in rets else rets[next(iter(rets))]
                h = frames[0].shape[0]
                panel = np.array(self._instruction_panel(instruction[i], size=h))
                video = [np.concatenate([panel, f], axis=1) for f in frames]
                os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
                imageio.mimsave(path, video, fps=15)
        return meshes
