from typing import *
import numpy as np
import torch
from PIL import Image
from .. import rembg
from ... import modules


class ImageConditionedMixin:
    @classmethod
    def from_pretrained(cls, model_name_or_path: str, config_file: str = "pipeline.json"):
        pipeline = super().from_pretrained(model_name_or_path, config_file)
        args = pipeline._pretrained_args
        img_cfg = args['image_cond_model']
        pipeline.image_cond_model = getattr(modules, img_cfg['name'])(**img_cfg.get('args', {}))
        rembg_cfg = args['rembg_model']
        pipeline.rembg_model = getattr(rembg, rembg_cfg['name'])(**rembg_cfg.get('args', {}))
        return pipeline

    def preprocess_image(self, input: Image.Image) -> Image.Image:
        has_alpha = False
        if input.mode == 'RGBA':
            alpha = np.array(input)[:, :, 3]
            if not np.all(alpha == 255):
                has_alpha = True
        max_size = max(input.size)
        scale = min(1, 1024 / max_size)
        if scale < 1:
            input = input.resize((int(input.width * scale), int(input.height * scale)), Image.Resampling.LANCZOS)
        output = input if has_alpha else self.rembg_model(input.convert('RGB'))
        output_np = np.array(output)
        alpha = output_np[:, :, 3]
        bbox = np.argwhere(alpha > 0.8 * 255)
        bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
        center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        size = int(max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
        bbox = center[0] - size // 2, center[1] - size // 2, center[0] + size // 2, center[1] + size // 2
        output = np.array(output.crop(bbox)).astype(np.float32) / 255
        output = output[:, :, :3] * output[:, :, 3:4]
        return Image.fromarray((output * 255).astype(np.uint8))

    def encode_cond(self, image, encoder=None) -> dict:
        encoder = encoder or self.image_cond_model
        if isinstance(image, Image.Image):
            image = [image]
        views = image if isinstance(image[0], (list, tuple)) else [[im] for im in image]
        n_views = [len(v) for v in views]
        feats = encoder([self.preprocess_image(im) for v in views for im in v])
        tokens = [p.reshape(-1, p.shape[-1]) for p in torch.split(feats, n_views, dim=0)]
        if len(set(n_views)) == 1:
            cond = torch.stack(tokens, dim=0)
            return {'cond': cond, 'neg_cond': torch.zeros_like(cond)}
        return {'cond': tokens, 'neg_cond': [torch.zeros_like(t) for t in tokens]}
