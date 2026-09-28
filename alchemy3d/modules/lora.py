"""
LoRA wrappers for dense ``nn.Linear`` and sparse ``SparseLinear``.
"""

from __future__ import annotations

from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "LoRALinear",
    "LoRASparseLinear",
    "is_lora_layer",
    "wrap_linear",
    "adapt_ckpt",
]


def is_sparse_linear(module: nn.Module) -> bool:
    return isinstance(module, nn.Linear) and type(module).__name__ == "SparseLinear"


def is_lora_layer(module: nn.Module) -> bool:
    return isinstance(module, (LoRALinear, LoRASparseLinear))


class _LoRABase(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float = None,
        dropout: float = 0.0,
        adapter_name: str = "default",
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")

        self.base_layer = base_layer
        self.rank = rank
        self.alpha = float(alpha if alpha is not None else rank)
        self.scaling = self.alpha / self.rank
        self.adapter_name = adapter_name
        self.merged = False
        self.enabled = True

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Linear(base_layer.in_features, rank, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(rank, base_layer.out_features, bias=False, device=device, dtype=dtype)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)
        self.base_layer.requires_grad_(False)

    def get_delta_weight(self) -> torch.Tensor:
        return (self.lora_B.weight @ self.lora_A.weight) * self.scaling

    def merge(self) -> None:
        if self.merged:
            return
        with torch.no_grad():
            self.base_layer.weight.add_(self.get_delta_weight().to(self.base_layer.weight.dtype))
        self.merged = True

    def unmerge(self) -> None:
        if not self.merged:
            return
        with torch.no_grad():
            self.base_layer.weight.sub_(self.get_delta_weight().to(self.base_layer.weight.dtype))
        self.merged = False

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def _lora_delta(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling


class LoRALinear(_LoRABase):
    """LoRA wrapper around a dense ``nn.Linear``."""

    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float = None,
                 dropout: float = 0.0, adapter_name: str = "default"):
        if is_sparse_linear(base_layer):
            raise TypeError("Use LoRASparseLinear for SparseLinear modules")
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base_layer)}")
        super().__init__(base_layer, rank, alpha=alpha, dropout=dropout, adapter_name=adapter_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Detach base weights so the only grad path is LoRA (frozen-base safe).
        bias = None if self.base_layer.bias is None else self.base_layer.bias.detach()
        result = F.linear(x, self.base_layer.weight.detach(), bias)
        if self.enabled and not self.merged:
            result = result + self._lora_delta(x)
        return result


class LoRASparseLinear(_LoRABase):
    """LoRA wrapper around ``SparseLinear`` (``VarLenTensor`` I/O)."""

    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float = None,
                 dropout: float = 0.0, adapter_name: str = "default"):
        if not is_sparse_linear(base_layer):
            raise TypeError(f"LoRASparseLinear expects SparseLinear, got {type(base_layer)}")
        super().__init__(base_layer, rank, alpha=alpha, dropout=dropout, adapter_name=adapter_name)

    def forward(self, input):
        result = self.base_layer(input)
        if self.enabled and not self.merged:
            result = result.replace(result.feats + self._lora_delta(input.feats))
        return result


def wrap_linear(
    module: nn.Linear,
    rank: int,
    alpha: float = None,
    dropout: float = 0.0,
    adapter_name: str = "default",
) -> Union[LoRALinear, LoRASparseLinear]:
    if is_sparse_linear(module):
        return LoRASparseLinear(module, rank, alpha=alpha, dropout=dropout, adapter_name=adapter_name)
    elif isinstance(module, nn.Linear):
        return LoRALinear(module, rank, alpha=alpha, dropout=dropout, adapter_name=adapter_name)
    else:
        raise TypeError(f"Cannot wrap module of type {type(module)} with LoRA")


def adapt_ckpt(ckpt: dict, model_sd: dict) -> dict:
    """Match ckpt keys to a model; map ``*.weight`` → ``*.base_layer.weight`` for LoRA."""
    out = {}
    for k, v in ckpt.items():
        if k in model_sd and v.shape == model_sd[k].shape:
            out[k] = v
        elif k.endswith((".weight", ".bias")):
            stem, suf = k.rsplit(".", 1)
            alt = f"{stem}.base_layer.{suf}"
            if alt in model_sd and v.shape == model_sd[alt].shape:
                out[alt] = v
    return out
