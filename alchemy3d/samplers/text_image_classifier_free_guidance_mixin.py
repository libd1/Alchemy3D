from typing import *
import torch


class TextImageClassifierFreeGuidanceSamplerMixin:
    """
    A mixin class for samplers that apply dual-modality (Text + Image) classifier-free guidance.
    Uses the multi-guidance formula:
    v_final = v_uncond + s_text * (v_text_only - v_uncond) + s_image * (v_image_only - v_uncond)
    Optional joint guidance:
    v_final += s_joint * (v_both - v_text_only - v_image_only + v_uncond)
    """

    def _inference_model(
        self, 
        model, 
        x_t, 
        t, 
        cond, 
        neg_cond, 
        guidance_strength: float = 3.0, 
        cond_text: Optional[Any] = None,
        cond_image: Optional[Any] = None,
        text_guidance_strength: Optional[float] = None,
        image_guidance_strength: Optional[float] = None,
        joint_guidance_strength: Optional[float] = None,
        guidance_rescale: float = 0.0, 
        **kwargs
    ):
        """
        Multimodal CFG inference.
        
        Args:
            cond: Encoded 'both' features (text & image).
            neg_cond: Encoded 'null' features.
            cond_text: Encoded 'text-only' features.
            cond_image: Encoded 'image-only' features.
            text_guidance_strength (st): Scale for text condition.
            image_guidance_strength (si): Scale for image condition.
            joint_guidance_strength (sj): Scale for the synergetic effect of both. 
                                        If None, defaults to min(st, si).
        """
        st = text_guidance_strength if text_guidance_strength is not None else guidance_strength
        si = image_guidance_strength if image_guidance_strength is not None else guidance_strength
        sj = joint_guidance_strength if joint_guidance_strength is not None else min(st, si)

        # 1. Unconditional prediction (Always needed for CFG)
        v_uncond = super()._inference_model(model, x_t, t, neg_cond, **kwargs)
        
        # Optimization: If all scales are equal, we only need v_cond and v_uncond
        if st == si == sj:
            if st == 1.0:
                # No guidance, but we still need a prediction. Usually we'd use v_both.
                return super()._inference_model(model, x_t, t, cond, **kwargs)
            v_cond = super()._inference_model(model, x_t, t, cond, **kwargs)
            return v_uncond + st * (v_cond - v_uncond)

        # General case (3 or 4 passes)
        v_text = super()._inference_model(model, x_t, t, cond_text, **kwargs) if st != 0 else v_uncond
        v_image = super()._inference_model(model, x_t, t, cond_image, **kwargs) if si != 0 else v_uncond
        v_cond = super()._inference_model(model, x_t, t, cond, **kwargs) if sj != 0 else (v_text + v_image - v_uncond)

        # Unified guidance formula
        v_cfg = v_uncond + \
                st * (v_text - v_uncond) + \
                si * (v_image - v_uncond) + \
                sj * (v_cond - v_text - v_image + v_uncond)
        
        # CFG rescale
        if guidance_rescale > 0:
            # Use v_both as the "positive" reference for rescaling
            v_pos = v_cond
            x_0_pos = self._pred_to_xstart(x_t, t, v_pos)
            x_0_cfg = self._pred_to_xstart(x_t, t, v_cfg)
            std_pos = x_0_pos.std(dim=list(range(1, x_0_pos.ndim)), keepdim=True)
            std_cfg = x_0_cfg.std(dim=list(range(1, x_0_cfg.ndim)), keepdim=True)
            x_0_rescaled = x_0_cfg * (std_pos / std_cfg)
            x_0 = guidance_rescale * x_0_rescaled + (1 - guidance_rescale) * x_0_cfg
            v_cfg = self._xstart_to_pred(x_t, t, x_0)

        return v_cfg
