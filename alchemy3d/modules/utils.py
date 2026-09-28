import torch
import torch.nn as nn
from ..modules import sparse as sp

MIX_PRECISION_MODULES = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
    nn.Linear,
    sp.SparseConv3d,
    sp.SparseInverseConv3d,
    sp.SparseLinear,
)


def convert_module_to_f16(l):
    """
    Convert primitive modules to float16.
    """
    if isinstance(l, MIX_PRECISION_MODULES):
        for p in l.parameters():
            p.data = p.data.half()


def convert_module_to_f32(l):
    """
    Convert primitive modules to float32, undoing convert_module_to_f16().
    """
    if isinstance(l, MIX_PRECISION_MODULES):
        for p in l.parameters():
            p.data = p.data.float()


def convert_module_to(l, dtype):
    """
    Convert primitive modules to the given dtype.
    """
    if isinstance(l, MIX_PRECISION_MODULES):
        for p in l.parameters():
            p.data = p.data.to(dtype)


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def scale_module(module, scale):
    """
    Scale the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().mul_(scale)
    return module


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def manual_cast(tensor, dtype):
    """
    Cast if autocast is not enabled.
    """
    if not torch.is_autocast_enabled():
        return tensor.type(dtype)
    return tensor


def str_to_dtype(dtype_str: str):
    return {
        'f16': torch.float16,
        'fp16': torch.float16,
        'float16': torch.float16,
        'bf16': torch.bfloat16,
        'bfloat16': torch.bfloat16,
        'f32': torch.float32,
        'fp32': torch.float32,
        'float32': torch.float32,
    }[dtype_str]


QWEN_VISION_PLACEHOLDER = "Picture 1: <|vision_start|><|image_pad|><|vision_end|>"
# QwenImageEdit-style schema: describe visible image features, then explain text/instruction.
# Adapted for 3D stages; ending targets asset description (not pixel generation).

QWEN_PROMPT_TEMPLATE = {
    'ss_generation': (
        "<|im_start|>system\n"
        "Describe the key features of the reference image relevant to sparse structure "
        "(overall form, major parts, connectivity, symmetry, open/closed surfaces, coarse layout), "
        "then explain how the user's text description specifies the target 3D asset, including "
        "holistic and unseen details beyond this single view. "
        "Describe the target asset that meets the text while maintaining consistency with the "
        "reference image where appropriate."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{QWEN_VISION_PLACEHOLDER}\nText: {{}}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    
    'ss_generation_text': (
        "<|im_start|>system\n"
        "Describe the target 3D asset from the user's text, focusing on sparse structure: "
        "overall form, major parts, connectivity, symmetry, open/closed surfaces, and coarse layout."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Text: {}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),

    'ss_editing': (
        "<|im_start|>system\n"
        "Describe the key features of the reference image relevant to sparse structure "
        "(overall form, major parts, connectivity, added/removed/replaced parts), "
        "then explain how the user's instruction should alter or modify the 3D asset. "
        "The image may show the asset being edited or a visual reference element mentioned in the instruction—infer its role from the instruction. "
        "Describe the edited sparse structure that meets the instruction while maintaining consistency with the "
        "reference image where appropriate. Preserve unchanged sparse structure when the edit is appearance-only."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{QWEN_VISION_PLACEHOLDER}\nInstruction: {{}}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    
    'ss_editing_text': (
        "<|im_start|>system\n"
        "Describe how the user's instruction should alter the sparse structure of the 3D asset "
        "(overall form, major parts, connectivity, added/removed/replaced parts). "
        "Preserve unchanged sparse structure when the edit is appearance-only."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Instruction: {}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),

    # === Shape / Geometry ===
    'shape_generation': (
        "<|im_start|>system\n"
        "Describe the key features of the reference image relevant to geometry "
        "(curvature, edge sharpness, surface details, protrusions, indentations, thickness, fine topology), "
        "then explain how the user's text description specifies the target 3D asset, including "
        "holistic and unseen details beyond this single view. "
        "Describe the target geometry that meets the text while maintaining consistency with the "
        "reference image where appropriate."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{QWEN_VISION_PLACEHOLDER}\nText: {{}}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    
    'shape_generation_text': ( 
        "<|im_start|>system\n"
        "Describe the target 3D asset from the user's text, focusing on geometry: "
        "curvature, edges, surface complexity, proportions, protrusions, indentations, and fine features."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Text: {}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),

    'shape_editing': ( 
        "<|im_start|>system\n"
        "Describe the key features of the reference image relevant to geometry "
        "(curvature, edges, surface details, protrusions, indentations, thickness, fine topology), "
        "then explain how the user's instruction should alter or modify the geometry of the 3D asset. "
        "The image may show the asset being edited or a visual reference element mentioned in the instruction—infer its role from the instruction. "
        "Describe the edited geometry that meets the instruction while maintaining consistency with the "
        "reference image where appropriate. Preserve unchanged geometry when the edit is appearance-only."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{QWEN_VISION_PLACEHOLDER}\nInstruction: {{}}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    
    'shape_editing_text': (
        "<|im_start|>system\n"
        "Describe how the user's instruction should alter the geometry of the 3D asset "
        "(curvature, edges, surface details, protrusions, indentations, added/removed/replaced parts). "
        "Preserve unchanged geometry when the edit is appearance-only."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Instruction: {}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),

    # === Texture / PBR Stage ===
    'texture_generation': (
        "<|im_start|>system\n"
        "Describe the key features of the reference image relevant to surface appearance "
        "(base color/albedo, roughness, metallicness, specular response, patterns, wear, material type), "
        "then explain how the user's text description specifies the target materials, including "
        "holistic and unseen details beyond this single view. "
        "Describe the target appearance that meets the text while maintaining consistency with the "
        "reference image where appropriate."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{QWEN_VISION_PLACEHOLDER}\nText: {{}}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    
    'texture_generation_text': (
        "<|im_start|>system\n"
        "Describe the target surface appearance of the 3D asset from the user's text, focusing on "
        "PBR materials: base color, roughness, metallicness, specular response, patterns, wear, and material type."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Text: {}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),

    'texture_editing': (
        "<|im_start|>system\n"
        "Describe the key features of the reference image relevant to surface appearance "
        "(base color/albedo, roughness, metallicness, specular response, patterns, wear, material type), "
        "then explain how the user's instruction should alter or modify the materials of the 3D asset. "
        "The image may show the asset being edited or a visual reference element mentioned in the instruction—infer its role from the instruction. "
        "Describe the edited appearance that meets the instruction while maintaining consistency with the "
        "reference image where appropriate."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{QWEN_VISION_PLACEHOLDER}\nInstruction: {{}}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),

    'texture_editing_text': (
        "<|im_start|>system\n"
        "Describe how the user's instruction should alter the surface appearance of the 3D asset "
        "(base color, roughness, metallicness, specular response, patterns, wear, and material type)."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Instruction: {}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
}