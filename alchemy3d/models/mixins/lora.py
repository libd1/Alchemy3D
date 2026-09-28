"""
Diffusers-inspired LoRA mixin for AnyEdit3D flow models.

Target modules via a single ``modules`` field: regex patterns on module names,
or ``"all"`` for every linear / SparseLinear.
"""

from __future__ import annotations

import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from ...modules.lora import is_lora_layer, wrap_linear


# Default: attention projections only (common edit/style LoRA).
_DEFAULT_MODULES = [r"(^|\.)(to_qkv|to_q|to_kv|to_out)$"]


class LoraModelMixin:
    """Inject / save / load / fuse LoRA adapters on linear layers."""

    def add_lora_adapter(
        self: nn.Module,
        rank: int = 16,
        alpha: float = None,
        dropout: float = 0.0,
        adapter_name: str = "default",
        freeze_base: bool = True,
        modules: Union[str, Sequence[str]] = None,
    ) -> List[str]:
        """
        Wrap matching ``nn.Linear`` / ``SparseLinear`` modules with LoRA.

        ``modules``: regex pattern(s) on fully-qualified module names, or
        ``"all"`` to wrap every linear. Defaults to attention projections.

        Example configs::

            {"rank": 16, "modules": ["to_qkv|to_q|to_kv|to_out"]}

            {"rank": 128, "modules": [
                "to_qkv|to_q|to_kv|to_out",
                r"\\.mlp\\.[02]$",
                "adaLN_modulation",
                "input_layer|out_layer"
            ]}

            {"rank": 64, "modules": "all"}
        """
        if not hasattr(self, "_lora_adapters"):
            self._lora_adapters = {}
        if not hasattr(self, "_lora_original_modules"):
            self._lora_original_modules = {}
        if adapter_name in self._lora_adapters:
            raise ValueError(f"LoRA adapter '{adapter_name}' already exists")

        patterns = self._normalize_modules(modules)

        wrapped = []
        for full_name, module in list(self.named_modules()):
            if is_lora_layer(module) or not isinstance(module, nn.Linear):
                continue
            if not self._module_matches(full_name, patterns):
                continue
            parent_name, attr = full_name.rsplit(".", 1) if "." in full_name else ("", full_name)
            parent = self.get_submodule(parent_name) if parent_name else self
            setattr(parent, attr, wrap_linear(
                module, rank, alpha=alpha, dropout=dropout, adapter_name=adapter_name
            ))
            self._lora_original_modules[full_name] = module
            wrapped.append(full_name)

        if not wrapped:
            raise ValueError(f"No linear modules matched modules={patterns!r}")

        self._lora_adapters[adapter_name] = wrapped
        if freeze_base:
            for name, param in self.named_parameters():
                param.requires_grad = (".lora_A." in name or ".lora_B." in name)
        return wrapped

    @staticmethod
    def _normalize_modules(modules: Union[str, Sequence[str], None]) -> Union[str, List[str]]:
        if modules is None:
            return list(_DEFAULT_MODULES)
        if isinstance(modules, str):
            return modules if modules == "all" else [modules]
        patterns = list(modules)
        if patterns == ["all"]:
            return "all"
        return patterns

    @staticmethod
    def _module_matches(name: str, patterns: Union[str, Sequence[str]]) -> bool:
        if patterns == "all":
            return True
        return any(re.search(p, name) for p in patterns)

    def _iter_lora_layers(self: nn.Module, adapter_name: Optional[str] = None) -> Iterable[tuple]:
        for full_name, module in self.named_modules():
            if is_lora_layer(module) and (adapter_name is None or module.adapter_name == adapter_name):
                yield full_name, module

    def set_lora_enabled(self: nn.Module, enabled: bool, adapter_name: Optional[str] = None) -> None:
        for _, module in self._iter_lora_layers(adapter_name):
            module.set_enabled(enabled)

    def fuse_lora(self: nn.Module, adapter_name: Optional[str] = None) -> None:
        for _, module in self._iter_lora_layers(adapter_name):
            module.merge()

    def unfuse_lora(self: nn.Module, adapter_name: Optional[str] = None) -> None:
        for _, module in self._iter_lora_layers(adapter_name):
            module.unmerge()

    def lora_state_dict(self: nn.Module, adapter_name: Optional[str] = "default") -> Dict[str, torch.Tensor]:
        state = {}
        for full_name, module in self._iter_lora_layers(adapter_name):
            state[f"{full_name}.lora_A.weight"] = module.lora_A.weight.detach().cpu()
            state[f"{full_name}.lora_B.weight"] = module.lora_B.weight.detach().cpu()
        return state

    def save_lora_weights(self: nn.Module, path: str, adapter_name: str = "default") -> None:
        state = self.lora_state_dict(adapter_name=adapter_name)
        if not state:
            raise RuntimeError(f"No LoRA weights found for adapter '{adapter_name}'")
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if path.endswith(".safetensors"):
            from safetensors.torch import save_file
            save_file(state, path)
        else:
            torch.save(state, path)

    def load_lora_weights(
        self: nn.Module,
        path_or_dict: Union[str, Dict[str, torch.Tensor]],
        adapter_name: str = "default",
        strict: bool = True,
    ) -> None:
        if isinstance(path_or_dict, str):
            if path_or_dict.endswith(".safetensors"):
                from safetensors.torch import load_file
                state = load_file(path_or_dict)
            else:
                state = torch.load(path_or_dict, map_location="cpu", weights_only=True)
        else:
            state = dict(path_or_dict)

        if not hasattr(self, "_lora_adapters") or adapter_name not in self._lora_adapters:
            module_paths, rank = set(), None
            for key, value in state.items():
                if key.endswith(".lora_A.weight"):
                    module_paths.add(key[: -len(".lora_A.weight")])
                    rank = value.shape[0]
                elif key.endswith(".lora_B.weight"):
                    module_paths.add(key[: -len(".lora_B.weight")])
            if rank is None or not module_paths:
                raise ValueError("Could not infer LoRA config from checkpoint keys")
            modules = [f"^{re.escape(p)}$" for p in sorted(module_paths)]
            self.add_lora_adapter(rank=rank, modules=modules, adapter_name=adapter_name)

        expected = set(self.lora_state_dict(adapter_name=adapter_name).keys())
        loaded = set(state.keys())
        missing, unexpected = sorted(expected - loaded), sorted(loaded - expected)
        params = dict(self.named_parameters())
        for key in expected & loaded:
            with torch.no_grad():
                params[key].copy_(state[key].to(dtype=params[key].dtype, device=params[key].device))
        if strict and (missing or unexpected):
            raise RuntimeError(f"Error loading LoRA weights: missing={missing}, unexpected={unexpected}")

    def unload_lora(self: nn.Module, adapter_name: Optional[str] = None) -> None:
        if not hasattr(self, "_lora_adapters"):
            return
        names = list(self._lora_adapters) if adapter_name is None else [adapter_name]
        for name in names:
            if name not in self._lora_adapters:
                continue
            for full_name in self._lora_adapters[name]:
                module = self.get_submodule(full_name)
                if is_lora_layer(module) and module.merged:
                    module.unmerge()
                original = self._lora_original_modules.pop(full_name, None)
                if original is None and is_lora_layer(module):
                    original = module.base_layer
                if original is None:
                    continue
                parent_name, attr = full_name.rsplit(".", 1) if "." in full_name else ("", full_name)
                parent = self.get_submodule(parent_name) if parent_name else self
                setattr(parent, attr, original)
            del self._lora_adapters[name]
