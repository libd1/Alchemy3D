"""
LoRA on dense and sparse linear layers.
"""
import torch 
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    LoRA around a linear layer.
    """

    def __init__(self, base_layer, rank, alpha=None, dropout=0.0, adapter_name="default"):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"LoRA expects a linear layer, got {type(base_layer)}")

        self.base_layer = base_layer
        self.rank = rank
        self.alpha = float(alpha if alpha is not None else rank)
        self.scaling = self.alpha / self.rank
        self.adapter_name = adapter_name
        self.merged = False
        self.enabled = True
        self.sparse = type(base_layer).__name__ == "SparseLinear"

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Linear(base_layer.in_features, rank, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(rank, base_layer.out_features, bias=False, device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)
        self.base_layer.requires_grad_(False)

    def merge(self):
        if self.merged:
            return
        delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        with torch.no_grad():
            self.base_layer.weight.add_(delta.to(self.base_layer.weight.dtype))
        self.merged = True

    def unmerge(self):
        if not self.merged:
            return
        delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        with torch.no_grad():
            self.base_layer.weight.sub_(delta.to(self.base_layer.weight.dtype))
        self.merged = False

    def forward(self, x):
        if self.sparse:
            result = self.base_layer(x)
            if self.enabled and not self.merged:
                delta = self.lora_B(self.lora_A(self.lora_dropout(x.feats))) * self.scaling
                result = result.replace(result.feats + delta)
            return result
        bias = None if self.base_layer.bias is None else self.base_layer.bias.detach()
        result = F.linear(x, self.base_layer.weight.detach(), bias)
        if self.enabled and not self.merged:
            result = result + self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return result


def is_lora_layer(module):
    return isinstance(module, LoRALinear)


def wrap_linear(module, rank, alpha=None, dropout=0.0, adapter_name="default"):
    if isinstance(module, nn.Linear):
        return LoRALinear(module, rank, alpha=alpha, dropout=dropout, adapter_name=adapter_name)
    raise TypeError(f"Cannot wrap module of type {type(module)} with LoRA")


def adapt_ckpt(ckpt, model_sd):
    """
    Remap a checkpoint onto a LoRA-wrapped model.
    """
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
