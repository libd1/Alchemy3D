import torch 
from typing import * 
from torch import nn
from PIL import Image 
from ..modules import (
    Flux2Extractor,
    QwenExtractor,
    DinoV3FeatureExtractor,
    CLIPTextExtractor
)
class TextProjection(nn.Module):
    def __init__(self, txt_dim=2048, embedding_dim=1024):
        super().__init__()
        self.text_proj = nn.Linear(txt_dim, embedding_dim)
        self.text_norm = nn.LayerNorm(embedding_dim, elementwise_affine=True)

    def forward(self, text_embeds, text_mask=None):
        """
        text_embeds: (B, L_txt, txt_dim)
        text_mask: optional (B, L_txt) bool key-padding mask.
        Returns {'context': (B, L_txt, D), 'mask': (B, L_txt)} when text_mask
        is provided, else the projected tensor (backward compatible).
        """
        text_embeds = self.text_norm(self.text_proj(text_embeds))
        if text_mask is None:
            return text_embeds
        return {'context': text_embeds, 'mask': text_mask}

class ImageProjection(nn.Module):
    def __init__(self, img_dim=1024, embedding_dim=1024):
        super().__init__()
        self.image_proj = nn.Linear(img_dim, embedding_dim) 
        self.image_norm = nn.LayerNorm(embedding_dim, elementwise_affine=True)

    def forward(self, image_embeds):
        image_embeds = self.image_norm(self.image_proj(image_embeds))
        return image_embeds

class TextImageProjection(nn.Module):
    def __init__(self, txt_dim=2048, img_dim=1024, embedding_dim=1024):
        super().__init__()
        self.text_proj = TextProjection(txt_dim, embedding_dim)
        self.image_proj = ImageProjection(img_dim, embedding_dim)

    def forward(self, text_embeds, image_embeds, text_mask=None):
        """
        text_embeds: (B, L_txt, txt_dim)
        image_embeds: (B, L_img, img_dim)
        text_mask: optional (B, L_txt) bool key-padding mask for text tokens.
            Image tokens are always valid (no padding), so the combined context
            mask is [ones(B, L_img); text_mask] concatenated along dim=1.
        Returns {'context': (B, L_img+L_txt, D), 'mask': (B, L_img+L_txt)} when
        text_mask is provided, else the context tensor (backward compatible).
        """
        text_embeds = self.text_proj(text_embeds)
        image_embeds = self.image_proj(image_embeds)
        context = torch.cat([image_embeds, text_embeds], dim=1)
        if text_mask is None:
            return context
        B, L_img, _ = image_embeds.shape
        img_mask = torch.ones(B, L_img, device=image_embeds.device, dtype=text_mask.dtype)
        mask = torch.cat([img_mask, text_mask], dim=1)
        return {'context': context, 'mask': mask}


class TextEncoder(nn.Module):
    def __init__(
            self, 
            text_model: str = 'Qwen/Qwen3-VL-2B-Instruct',
            cond_projection: Optional[nn.Module] = None,
            mode: str = 'ss_generation'
        ):
        super().__init__()
        if 'Qwen' in text_model:
            self.text_encoder = QwenExtractor(model_name=text_model)
            self.txt_dim = 2048 
        elif 'clip' in text_model:
            self.text_encoder = CLIPTextExtractor(model_name=text_model)
            self.txt_dim = 768 
        else:
            raise ValueError(f'Unsupported text model: {text_model}')
        self.mode = mode
        if cond_projection is not None:
            self.cond_projection = cond_projection
        else:
            self.cond_projection = None
        
    def to(self, device):
        super().to(device)
        self.text_encoder.to(device)
        if self.cond_projection is not None:
            self.cond_projection.to(device)
        return self
    
    def cuda(self):
        super().cuda()
        self.text_encoder.cuda()
        if self.cond_projection is not None:
            self.cond_projection.cuda()
    
    @torch.no_grad()
    def encode_text(self, text: List[Optional[str]], image: Optional[Union[torch.Tensor, List[Optional[Image.Image]]]] = None, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (text_embeds, text_mask):
        - text_embeds: batched (B, L_max, txt_dim) padded to the batch-max
          language-token length (not a global fixed length).
        - text_mask: (B, L_max) bool key-padding mask, 1=real token 0=pad.
        Samples with `text[i] == None` get zero rows and an all-False mask.
        """
        B = len(text)
        dtype = next(self.text_encoder.model.parameters()).dtype
        text_indices = [i for i, txt in enumerate(text) if txt is not None]

        if not text_indices:
            # No text in the batch: 1-token zero placeholder + all-False mask.
            text_embeds = torch.zeros((B, 1, self.txt_dim), device="cuda", dtype=dtype)
            text_mask = torch.zeros((B, 1), device="cuda", dtype=torch.bool)
            return text_embeds, text_mask

        valid_texts = [text[i] for i in text_indices]
        if image is None:
            valid_images = [None] * len(text_indices)
        elif isinstance(image, torch.Tensor):
            valid_images = image[text_indices]
        else:
            valid_images = [image[i] for i in text_indices]
        out = self.text_encoder(image=valid_images, text=valid_texts, mode=self.mode, **kwargs)
        # QwenExtractor returns (embeds, mask); CLIP returns embeds only.
        if isinstance(out, tuple):
            valid_text_embeds, valid_text_mask = out
        else:
            valid_text_embeds = out
            valid_text_mask = torch.ones(
                out.shape[:2], device=out.device, dtype=torch.bool,
            )

        L_max = valid_text_embeds.shape[1]
        text_embeds = torch.zeros((B, L_max, self.txt_dim), device="cuda", dtype=dtype)
        text_mask = torch.zeros((B, L_max), device="cuda", dtype=torch.bool)
        for i, idx in enumerate(text_indices):
            text_embeds[idx] = valid_text_embeds[i]
            text_mask[idx] = valid_text_mask[i]

        return text_embeds, text_mask

    def __call__(self, text: List[Optional[str]], image: Optional[Union[torch.Tensor, List[Optional[Image.Image]]]] = None, **kwargs):
        text_embeds, text_mask = self.encode_text(text, image, **kwargs)
        if self.cond_projection is not None:
            text_embeds = self.cond_projection(text_embeds)
        return text_embeds, text_mask

class ImageEncoder(nn.Module):
    def __init__(
            self, 
            image_model: str = 'black-forest-labs/FLUX.2-dev',
            image_size: int = 512, 
            cond_projection: Optional[nn.Module] = None,
        ):
        super().__init__()
        if 'FLUX.2' in image_model:
            self.image_encoder = Flux2Extractor(model_name=image_model, image_size=image_size)
            self.img_dim = 128 
        elif 'dinov3' in image_model:
            self.image_encoder = DinoV3FeatureExtractor(model_name=image_model, image_size=image_size)
            self.img_dim = 1024
        else:
            raise ValueError(f'Unsupported image model: {image_model}')
        
        if cond_projection is not None:
            self.cond_projection = cond_projection
        else:
            self.cond_projection = None

    def to(self, device):
        super().to(device)
        self.image_encoder.to(device)
        if self.cond_projection is not None:
            self.cond_projection.to(device)
        return self
    
    def cuda(self):
        super().cuda()
        self.image_encoder.cuda()
        if self.cond_projection is not None:
            self.cond_projection.cuda()
    
    @torch.no_grad()
    def encode_image(self, image: Union[torch.Tensor, List[Optional[Image.Image]]]) -> torch.Tensor:
        B = len(image)
        dtype=next(self.image_encoder.model.parameters()).dtype

        img_indices = [i for i, img in enumerate(image) if img is not None]
        image_embeds = torch.zeros(
            (B, self.image_encoder.length, self.img_dim),
            device="cuda",
            dtype=dtype
        )

        if img_indices:
            valid_images = [image[i] for i in img_indices]
            if isinstance(valid_images[0], Image.Image):
                image_features = self.image_encoder(valid_images)
            else:
                image_features = self.image_encoder(image=torch.stack(valid_images, dim=0))
            for i, idx in enumerate(img_indices):
                image_embeds[idx] = image_features[i]
        
        return image_embeds 
            
    def __call__(self, image: Union[torch.Tensor, List[Optional[Image.Image]]], **kwargs):
        image_embeds = self.encode_image(image)
        if self.cond_projection is not None:
            image_embeds = self.cond_projection(image_embeds)
        return image_embeds


class TextImageEncoder(nn.Module):
    def __init__(
            self, 
            text_model: str = 'Qwen/Qwen3-VL-2B-Instruct',
            image_model: str = 'black-forest-labs/FLUX.2-dev',
            image_size: int = 512, 
            embedding_dim: int = 1024, 
            cond_projection: Optional[nn.Module] = None,
            mode: str = 'ss_generation'
        ):
        super().__init__()
        self.text_encoder = TextEncoder(text_model=text_model, mode=mode)
        self.image_encoder = ImageEncoder(image_model=image_model, image_size=image_size)
        if cond_projection is not None:
            self.cond_projection = cond_projection
        else:
            self.cond_projection = TextImageProjection(self.text_encoder.txt_dim, self.image_encoder.img_dim, embedding_dim)
    
    def to(self, device):
        super().to(device)
        self.text_encoder.to(device)
        self.image_encoder.to(device)
        self.cond_projection.to(device)
        return self
    
    def cuda(self):
        super().cuda()
        self.text_encoder.cuda()
        self.image_encoder.cuda()
        self.cond_projection.cuda()
        
    
    def __call__(self, text: List[Optional[str]], image: Union[torch.Tensor, List[Optional[Image.Image]]], **kwargs):
        text_embeds, text_mask = self.text_encoder(text=text, image=image, **kwargs)
        image_embeds = self.image_encoder(image=image, **kwargs)
        return self.cond_projection(text_embeds, image_embeds, text_mask=text_mask)
