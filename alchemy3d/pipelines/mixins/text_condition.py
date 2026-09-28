import os
from typing import *
import torch
from safetensors.torch import load_file
from ... import models


class TextConditionedMixin:
    @classmethod
    def from_pretrained(cls, model_name_or_path: str, config_file: str = "pipeline.json"):
        pipeline = super().from_pretrained(model_name_or_path, config_file)
        cls._load_text_cond(pipeline, model_name_or_path)
        return pipeline

    @staticmethod
    def _load_text_cond(pipeline, model_name_or_path: str):
        args = pipeline._pretrained_args
        cfg = args['text_cond_model']
        pipeline.text_cond_model = getattr(models, cfg['name'])(**cfg.get('args', {}))
        pipeline.cond_projection = {}
        pipeline.text_cond_modes = {}
        for stage, key in (('ss', 'ss_text_cond'), ('shape', 'shape_text_cond'), ('tex', 'tex_text_cond')):
            spec = args[key]
            pipeline.text_cond_modes[stage] = spec['mode']
            proj_cfg = spec['cond_projection']
            proj = getattr(models, proj_cfg['model']['name'])(**proj_cfg['model']['args'])
            ckpt = proj_cfg['checkpoint']
            path = ckpt if os.path.isfile(ckpt) else os.path.join(model_name_or_path, ckpt)
            if not os.path.isfile(path):
                from ...utils.hub import hub_download
                path = hub_download(model_name_or_path, ckpt)
            proj.load_state_dict(load_file(path))
            pipeline.cond_projection[stage] = proj

    def to(self, device):
        super().to(device)
        self.text_cond_model.to(device)
        for proj in self.cond_projection.values():
            proj.to(device)

    def encode_cond(self, text: str | List[str], stage: str = 'ss') -> dict:
        if isinstance(text, str):
            text = [text]
        self.text_cond_model.mode = self.text_cond_modes[stage]
        embeds, mask = self.text_cond_model.encode_text(text, image=None)
        proj = self.cond_projection[stage]
        cond = proj(embeds.to(dtype=proj.text_proj.weight.dtype), text_mask=mask)
        return {
            'cond': cond,
            'neg_cond': {'context': torch.zeros_like(cond['context']), 'mask': cond['mask']},
        }
