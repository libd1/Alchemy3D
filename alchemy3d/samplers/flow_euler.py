from typing import *
import torch
import numpy as np
from tqdm import tqdm
from easydict import EasyDict as edict
from .base import Sampler
from .classifier_free_guidance_mixin import ClassifierFreeGuidanceSamplerMixin
from .text_image_classifier_free_guidance_mixin import TextImageClassifierFreeGuidanceSamplerMixin
from .guidance_interval_mixin import GuidanceIntervalSamplerMixin


class FlowEulerSampler(Sampler):
    """
    Generate samples from a flow-matching model using Euler sampling.

    Args:
        sigma_min: The minimum scale of noise in flow.
    """
    def __init__(
        self,
        sigma_min: float,
    ):
        self.sigma_min = sigma_min

    def _eps_to_xstart(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (x_t - (self.sigma_min + (1 - self.sigma_min) * t) * eps) / (1 - t)

    def _xstart_to_eps(self, x_t, t, x_0):
        assert x_t.shape == x_0.shape
        return (x_t - (1 - t) * x_0) / (self.sigma_min + (1 - self.sigma_min) * t)

    def _v_to_xstart_eps(self, x_t, t, v):
        assert x_t.shape == v.shape
        eps = (1 - t) * v + x_t
        x_0 = (1 - self.sigma_min) * x_t - (self.sigma_min + (1 - self.sigma_min) * t) * v
        return x_0, eps
    
    def _pred_to_xstart(self, x_t, t, pred):
        return (1 - self.sigma_min) * x_t - (self.sigma_min + (1 - self.sigma_min) * t) * pred

    def _xstart_to_pred(self, x_t, t, x_0):
        return ((1 - self.sigma_min) * x_t - x_0) / (self.sigma_min + (1 - self.sigma_min) * t)

    def _inference_model(self, model, x_t, t, cond=None, t_prev=None, **kwargs):
        # ``t_prev`` is the Euler endpoint (step size). Vanilla FM ignores it;
        # FlowMapEulerSamplerMixin consumes it and converts to ``r``.
        t = torch.tensor([1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
        # Wrap cond in a dictionary if it's not already one, and filter kwargs
        # This prevents text/image from being passed through kwargs
        if not isinstance(cond, dict):
            cond_dict = {'cond': cond}
        elif 'context' in cond and 'mask' in cond:
            # cond is a cross-attention payload dict {'context', 'mask'} produced
            # by the text-image projection; wrap it so it reaches the model as the
            # `cond` argument rather than being splatted as kwargs.
            cond_dict = {'cond': cond}
        else:
            cond_dict = cond
        #NOTE: **cond_dict or cond_dict?
        return model(x_t, t, **cond_dict, **kwargs)

    def _get_model_prediction(self, model, x_t, t, cond=None, **kwargs):
        pred_v = self._inference_model(model, x_t, t, cond, **kwargs)
        pred_x_0, pred_eps = self._v_to_xstart_eps(x_t=x_t, t=t, v=pred_v)
        return pred_x_0, pred_eps, pred_v

    @torch.no_grad()
    def sample_once(
        self,
        model,
        x_t,
        t: float,
        t_prev: float,
        cond: Optional[Any] = None,
        **kwargs
    ):
        """
        Sample x_{t-1} from the model using Euler method.
        
        Args:
            model: The model to sample from.
            x_t: The [N x C x ...] tensor of noisy inputs at time t.
            t: The current timestep.
            t_prev: The previous timestep.
            cond: conditional information.
            **kwargs: Additional arguments for model inference.

        Returns:
            a dict containing the following
            - 'pred_x_prev': x_{t-1}.
            - 'pred_x_0': a prediction of x_0.
        """
        pred_x_0, pred_eps, pred_v = self._get_model_prediction(
            model, x_t, t, cond, t_prev=t_prev, **kwargs,
        )
        pred_x_prev = x_t - (t - t_prev) * pred_v
        return edict({"pred_x_prev": pred_x_prev, "pred_x_0": pred_x_0})

    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond: Optional[Any] = None,
        steps: int = 50,
        rescale_t: float = 1.0,
        verbose: bool = True,
        tqdm_desc: str = "Sampling",
        **kwargs
    ):
        """
        Generate samples from the model using Euler method.
        """
        sample = noise
        t_seq = np.linspace(1, 0, steps + 1)
        t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
        t_seq = t_seq.tolist()
        t_pairs = list((t_seq[i], t_seq[i + 1]) for i in range(steps))
        ret = edict({"samples": None, "pred_x_t": [], "pred_x_0": []})
        for t, t_prev in tqdm(t_pairs, desc=tqdm_desc, disable=not verbose):
            out = self.sample_once(model, sample, t, t_prev, cond, **kwargs)
            sample = out.pred_x_prev
            ret.pred_x_t.append(out.pred_x_prev)
            ret.pred_x_0.append(out.pred_x_0)
        ret.samples = sample
        return ret

class FlowEulerEditSampler(FlowEulerSampler):
    def _inference_model(self, model, x_t, t, cond=None, t_prev=None, **kwargs):
        t = torch.tensor([1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
        # Match FlowEulerSampler: wrap {'context','mask'} payloads so they reach
        # the model as the `cond` argument instead of being splatted as kwargs.
        if not isinstance(cond, dict):
            cond_dict = {'cond': cond}
        elif 'context' in cond and 'mask' in cond:
            cond_dict = {'cond': cond}
        else:
            cond_dict = cond
        source = kwargs.pop('source')
        input = torch.cat([x_t, source], dim=1)
        pred = model(input, t, **cond_dict, **kwargs)
        pred = pred[:, :x_t.shape[1], :]
        return pred


class FlowEulerSparseEditSampler(FlowEulerSampler):
    """
    Edit sampler for sparse structured latents.

    Source and target generally have different coordinates, so we concatenate
    them as a token sequence [noisy_target; source] (mirroring the dense
    stage-1 edit path), then keep only the target-token predictions.
    """
    @staticmethod
    def _sparse_token_cat(a, b):
        assert a.shape[0] == b.shape[0], "source/target batch sizes must match"
        coords_list, feats_list, layout = [], [], []
        start = 0
        for i in range(a.shape[0]):
            a_coords = a.coords[a.layout[i]].clone()
            b_coords = b.coords[b.layout[i]].clone()
            a_coords[:, 0] = i
            b_coords[:, 0] = i
            coords_list.append(torch.cat([a_coords, b_coords], dim=0))
            feats_list.append(torch.cat([a.feats[a.layout[i]], b.feats[b.layout[i]]], dim=0))
            n = a_coords.shape[0] + b_coords.shape[0]
            layout.append(slice(start, start + n))
            start += n
        # Local import avoids a hard dependency cycle with modules.sparse.
        from ..modules import sparse as sp
        out = sp.SparseTensor(
            coords=torch.cat(coords_list, dim=0),
            feats=torch.cat(feats_list, dim=0),
        )
        out._shape = torch.Size([a.shape[0], *a.feats.shape[1:]])
        out.register_spatial_cache('layout', layout)
        return out

    @staticmethod
    def _sparse_token_prefix(x, ref):
        """Keep the first ref-token-count tokens from each batch item of x."""
        coords_list, feats_list, layout = [], [], []
        start = 0
        for i in range(ref.shape[0]):
            n = ref.layout[i].stop - ref.layout[i].start
            s = x.layout[i].start
            coords = x.coords[s:s + n].clone()
            coords[:, 0] = i
            coords_list.append(coords)
            feats_list.append(x.feats[s:s + n])
            layout.append(slice(start, start + n))
            start += n
        from ..modules import sparse as sp
        out = sp.SparseTensor(
            coords=torch.cat(coords_list, dim=0),
            feats=torch.cat(feats_list, dim=0),
        )
        out._shape = torch.Size([ref.shape[0], *ref.feats.shape[1:]])
        out.register_spatial_cache('layout', layout)
        return out

    def _inference_model(self, model, x_t, t, cond=None, t_prev=None, **kwargs):
        t = torch.tensor([1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
        if not isinstance(cond, dict):
            cond_dict = {'cond': cond}
        elif 'context' in cond and 'mask' in cond:
            cond_dict = {'cond': cond}
        else:
            cond_dict = cond
        source = kwargs.pop('source')
        # Stage-3 shape latents: same naming as training (concat_cond_src/tgt).
        # Fall back to generation-style `concat_cond` (= target shape) if only
        # that is provided together with concat_cond_src.
        concat_cond_src = kwargs.pop('concat_cond_src', None)
        concat_cond_tgt = kwargs.pop('concat_cond_tgt', kwargs.pop('concat_cond', None))
        x_in = self._sparse_token_cat(x_t, source)
        model_kwargs = dict(kwargs)
        if concat_cond_tgt is not None or concat_cond_src is not None:
            assert concat_cond_tgt is not None and concat_cond_src is not None, \
                "concat_cond_src and concat_cond_tgt must be provided together"
            model_kwargs['concat_cond'] = self._sparse_token_cat(concat_cond_tgt, concat_cond_src)
        from ..modules import sparse as sp
        if concat_cond_src is not None:
            model_kwargs['rfe_source'] = sp.sparse_cat([source, concat_cond_src], dim=-1)
        else:
            model_kwargs['rfe_source'] = source
        pred = model(x_in, t, **cond_dict, **model_kwargs)
        return self._sparse_token_prefix(pred, x_t)


class FlowEulerCfgSampler(ClassifierFreeGuidanceSamplerMixin, FlowEulerSampler):
    """
    Generate samples from a flow-matching model using Euler sampling with classifier-free guidance.
    """
    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        verbose: bool = True,
        **kwargs
    ):
        """
        Generate samples from the model using Euler method.
        
        Args:
            model: The model to sample from.
            noise: The initial noise tensor.
            cond: conditional information.
            neg_cond: negative conditional information.
            steps: The number of steps to sample.
            rescale_t: The rescale factor for t.
            guidance_strength: The strength of classifier-free guidance.
            verbose: If True, show a progress bar.
            **kwargs: Additional arguments for model_inference.

        Returns:
            a dict containing the following
            - 'samples': the model samples.
            - 'pred_x_t': a list of prediction of x_t.
            - 'pred_x_0': a list of prediction of x_0.
        """
        return super().sample(model, noise, cond, steps, rescale_t, verbose, neg_cond=neg_cond, guidance_strength=guidance_strength, **kwargs)

class FlowEulerEditCfgSampler(ClassifierFreeGuidanceSamplerMixin, FlowEulerEditSampler):
    """
    Generate samples from a flow-matching model using Euler sampling with classifier-free guidance for editing.
    """
    pass


class FlowEulerSparseEditCfgSampler(ClassifierFreeGuidanceSamplerMixin, FlowEulerSparseEditSampler):
    """
    Sparse structured-latent edit sampler with classifier-free guidance.
    """
    pass


class FlowEulerSparseEditTextImageCfgSampler(TextImageClassifierFreeGuidanceSamplerMixin, FlowEulerSparseEditSampler):
    """
    Sparse structured-latent edit sampler with dual-modality classifier-free guidance.
    """
    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        cond_text=None,
        cond_image=None,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        text_guidance_strength: Optional[float] = None,
        image_guidance_strength: Optional[float] = None,
        joint_guidance_strength: Optional[float] = None,
        verbose: bool = True,
        **kwargs
    ):
        return super().sample(
            model, noise, cond, steps, rescale_t, verbose,
            neg_cond=neg_cond,
            cond_text=cond_text,
            cond_image=cond_image,
            guidance_strength=guidance_strength,
            text_guidance_strength=text_guidance_strength,
            image_guidance_strength=image_guidance_strength,
            joint_guidance_strength=joint_guidance_strength,
            **kwargs
        )


class FlowEulerTextImageCfgSampler(TextImageClassifierFreeGuidanceSamplerMixin, FlowEulerSampler):
    """
    Generate samples from a flow-matching model using Euler sampling with dual-modality classifier-free guidance.
    """
    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        cond_text=None,
        cond_image=None,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        text_guidance_strength: Optional[float] = None,
        image_guidance_strength: Optional[float] = None,
        joint_guidance_strength: Optional[float] = None,
        verbose: bool = True,
        **kwargs
    ):
        """
        Generate samples from the model using Euler method with Multi-modality CFG.
        """
        return super().sample(
            model, noise, cond, steps, rescale_t, verbose, 
            neg_cond=neg_cond, 
            cond_text=cond_text,
            cond_image=cond_image,
            guidance_strength=guidance_strength, 
            text_guidance_strength=text_guidance_strength,
            image_guidance_strength=image_guidance_strength,
            joint_guidance_strength=joint_guidance_strength,
            **kwargs
        )


class FlowEulerGuidanceIntervalSampler(GuidanceIntervalSamplerMixin, ClassifierFreeGuidanceSamplerMixin, FlowEulerSampler):
    """
    Generate samples from a flow-matching model using Euler sampling with classifier-free guidance and interval.
    """
    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        guidance_interval: Tuple[float, float] = (0.0, 1.0),
        verbose: bool = True,
        **kwargs
    ):
        """
        Generate samples from the model using Euler method.
        
        Args:
            model: The model to sample from.
            noise: The initial noise tensor.
            cond: conditional information.
            neg_cond: negative conditional information.
            steps: The number of steps to sample.
            rescale_t: The rescale factor for t.
            guidance_strength: The strength of classifier-free guidance.
            guidance_interval: The interval for classifier-free guidance.
            verbose: If True, show a progress bar.
            **kwargs: Additional arguments for model_inference.

        Returns:
            a dict containing the following
            - 'samples': the model samples.
            - 'pred_x_t': a list of prediction of x_t.
            - 'pred_x_0': a list of prediction of x_0.
        """
        return super().sample(model, noise, cond, steps, rescale_t, verbose, neg_cond=neg_cond, guidance_strength=guidance_strength, guidance_interval=guidance_interval, **kwargs)


class FlowEulerEditGuidanceIntervalSampler(
    GuidanceIntervalSamplerMixin, ClassifierFreeGuidanceSamplerMixin, FlowEulerEditSampler
):
    """Dense edit sampler with CFG + guidance interval."""

    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        guidance_interval: Tuple[float, float] = (0.0, 1.0),
        verbose: bool = True,
        **kwargs
    ):
        return super().sample(
            model, noise, cond, steps, rescale_t, verbose,
            neg_cond=neg_cond,
            guidance_strength=guidance_strength,
            guidance_interval=guidance_interval,
            **kwargs,
        )


class FlowEulerSparseEditGuidanceIntervalSampler(
    GuidanceIntervalSamplerMixin, ClassifierFreeGuidanceSamplerMixin, FlowEulerSparseEditSampler
):
    """Sparse edit sampler with CFG + guidance interval."""

    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        guidance_interval: Tuple[float, float] = (0.0, 1.0),
        verbose: bool = True,
        **kwargs
    ):
        return super().sample(
            model, noise, cond, steps, rescale_t, verbose,
            neg_cond=neg_cond,
            guidance_strength=guidance_strength,
            guidance_interval=guidance_interval,
            **kwargs,
        )


class FlowMapEulerSamplerMixin:
    """
    Inject flow-map endpoint r = t_prev into model forward.

    With r = t_prev, the model predicts average velocity u(x_t, t, r) for the
    jump x_r = x_t - (t - r) * u, matching MeanFlow / AnyFlow inference.
    If t_prev is omitted, falls back to r = t (instantaneous velocity).
    """

    def _inference_model(self, model, x_t, t, cond=None, t_prev=None, **kwargs):
        r = t if t_prev is None else t_prev
        device = x_t.device
        bsz = x_t.shape[0]
        kwargs = dict(kwargs)
        kwargs['r'] = torch.tensor([1000 * r] * bsz, device=device, dtype=torch.float32)
        return super()._inference_model(model, x_t, t, cond, **kwargs)


class FlowMapEulerSampler(FlowMapEulerSamplerMixin, FlowEulerSampler):
    """Flow-map Euler sampler (dense, unconditional / plain cond)."""
    pass


class FlowMapEulerCfgSampler(ClassifierFreeGuidanceSamplerMixin, FlowMapEulerSampler):
    """
    Flow-map Euler sampler with classifier-free guidance.
    """
    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        verbose: bool = True,
        **kwargs
    ):
        return super().sample(
            model, noise, cond, steps, rescale_t, verbose,
            neg_cond=neg_cond, guidance_strength=guidance_strength, **kwargs,
        )


class FlowMapEulerEditSampler(FlowMapEulerSamplerMixin, FlowEulerEditSampler):
    """Flow-map Euler sampler for dense edit models."""
    pass


class FlowMapEulerEditCfgSampler(ClassifierFreeGuidanceSamplerMixin, FlowMapEulerEditSampler):
    """
    Flow-map Euler sampler for dense edit models with CFG.
    """
    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        verbose: bool = True,
        **kwargs
    ):
        return super().sample(
            model, noise, cond, steps, rescale_t, verbose,
            neg_cond=neg_cond, guidance_strength=guidance_strength, **kwargs,
        )


class FlowMapEulerSparseEditSampler(FlowMapEulerSamplerMixin, FlowEulerSparseEditSampler):
    """Flow-map Euler sampler for sparse edit models."""
    pass


class FlowMapEulerSparseEditCfgSampler(
    ClassifierFreeGuidanceSamplerMixin, FlowMapEulerSparseEditSampler
):
    """
    Flow-map Euler sampler for sparse edit models with CFG.
    """
    pass


class FlowMapEulerSparseEditTextImageCfgSampler(
    TextImageClassifierFreeGuidanceSamplerMixin, FlowMapEulerSparseEditSampler
):
    """
    Flow-map Euler sampler for sparse edit models with dual text/image CFG.
    """
    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        cond_text=None,
        cond_image=None,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        text_guidance_strength: Optional[float] = None,
        image_guidance_strength: Optional[float] = None,
        joint_guidance_strength: Optional[float] = None,
        verbose: bool = True,
        **kwargs
    ):
        return super().sample(
            model, noise, cond, steps, rescale_t, verbose,
            neg_cond=neg_cond,
            cond_text=cond_text,
            cond_image=cond_image,
            guidance_strength=guidance_strength,
            text_guidance_strength=text_guidance_strength,
            image_guidance_strength=image_guidance_strength,
            joint_guidance_strength=joint_guidance_strength,
            **kwargs
        )


class FlowMapEulerEditGuidanceIntervalSampler(
    GuidanceIntervalSamplerMixin, ClassifierFreeGuidanceSamplerMixin, FlowMapEulerEditSampler
):
    """Flow-map dense edit sampler with CFG + guidance interval."""

    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        guidance_interval: Tuple[float, float] = (0.0, 1.0),
        verbose: bool = True,
        **kwargs
    ):
        return super().sample(
            model, noise, cond, steps, rescale_t, verbose,
            neg_cond=neg_cond,
            guidance_strength=guidance_strength,
            guidance_interval=guidance_interval,
            **kwargs,
        )


class FlowMapEulerSparseEditGuidanceIntervalSampler(
    GuidanceIntervalSamplerMixin, ClassifierFreeGuidanceSamplerMixin, FlowMapEulerSparseEditSampler
):
    """Flow-map sparse edit sampler with CFG + guidance interval."""

    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        guidance_interval: Tuple[float, float] = (0.0, 1.0),
        verbose: bool = True,
        **kwargs
    ):
        return super().sample(
            model, noise, cond, steps, rescale_t, verbose,
            neg_cond=neg_cond,
            guidance_strength=guidance_strength,
            guidance_interval=guidance_interval,
            **kwargs,
        )
