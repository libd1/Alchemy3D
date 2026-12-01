import argparse, sys, os, math, io
from typing import *
import bpy
import bmesh
from mathutils import Vector, Matrix
import numpy as np
from PIL import Image
import pickle


"""=============== BLENDER ==============="""

IMPORT_FUNCTIONS: Dict[str, Callable] = {
    "obj": bpy.ops.wm.obj_import,
    "glb": bpy.ops.import_scene.gltf,
    "gltf": bpy.ops.import_scene.gltf,
    "usd": bpy.ops.wm.usd_import,
    "fbx": bpy.ops.import_scene.fbx,
    "stl": bpy.ops.wm.stl_import,
    "usda": bpy.ops.import_scene.usda,
    "dae": bpy.ops.wm.collada_import,
    "ply": bpy.ops.wm.ply_import,
    "abc": bpy.ops.wm.alembic_import,
    "blend": bpy.ops.wm.append,
}


def init_scene() -> None:
    """Resets the scene to a clean state.

    Returns:
        None
    """
    # delete everything
    for obj in bpy.data.objects:
        bpy.data.objects.remove(obj, do_unlink=True)

    # delete all the materials
    for material in bpy.data.materials:
        bpy.data.materials.remove(material, do_unlink=True)

    # delete all the textures
    for texture in bpy.data.textures:
        bpy.data.textures.remove(texture, do_unlink=True)

    # delete all the images
    for image in bpy.data.images:
        bpy.data.images.remove(image, do_unlink=True)


def load_object(object_path: str) -> None:
    """Loads a model with a supported file extension into the scene.

    Args:
        object_path (str): Path to the model file.

    Raises:
        ValueError: If the file extension is not supported.

    Returns:
        None
    """
    file_extension = object_path.split(".")[-1].lower()
    if file_extension is None:
        raise ValueError(f"Unsupported file type: {object_path}")

    if file_extension == "usdz":
        # install usdz io package
        dirname = os.path.dirname(os.path.realpath(__file__))
        usdz_package = os.path.join(dirname, "io_scene_usdz.zip")
        bpy.ops.preferences.addon_install(filepath=usdz_package)
        # enable it
        addon_name = "io_scene_usdz"
        bpy.ops.preferences.addon_enable(module=addon_name)
        # import the usdz
        from io_scene_usdz.import_usdz import import_usdz

        import_usdz(context, filepath=object_path, materials=True, animations=True)
        return None

    # load from existing import functions
    import_function = IMPORT_FUNCTIONS[file_extension]

    print(f"Loading object from {object_path}")
    if file_extension == "blend":
        import_function(directory=object_path, link=False)
    elif file_extension in {"glb", "gltf"}:
        # merge_vertices=False: keep COLOR_0 / sharp seams intact (True averages vertex colors).
        import_function(filepath=object_path, merge_vertices=False, import_shading='NORMALS', bone_heuristic='TEMPERANCE')
    else:
        import_function(filepath=object_path)
        
        
def delete_invisible_objects() -> None:
    """Deletes all invisible objects in the scene.

    Returns:
        None
    """
    to_remove = []
    for obj in bpy.context.scene.objects:
        if obj.hide_viewport or obj.hide_render:
            obj.hide_viewport = False
            obj.hide_render = False
            obj.hide_select = False
            to_remove.append(obj)
    for obj in to_remove:
        bpy.data.objects.remove(obj, do_unlink=True)

    # Delete invisible collections
    invisible_collections = [col for col in bpy.data.collections if col.hide_viewport]
    for col in invisible_collections:
        bpy.data.collections.remove(col)
      

def scene_bbox() -> Tuple[Vector, Vector]:
    """Returns the bounding box of the scene.

    Taken from Shap-E rendering script
    (https://github.com/openai/shap-e/blob/main/shap_e/rendering/blender/blender_script.py#L68-L82)

    Returns:
        Tuple[Vector, Vector]: The minimum and maximum coordinates of the bounding box.
    """
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False
    scene_meshes = [obj for obj in bpy.context.scene.objects.values() if isinstance(obj.data, bpy.types.Mesh)]
    for obj in scene_meshes:
        found = True
        for coord in obj.bound_box:
            coord = Vector(coord)
            coord = obj.matrix_world @ coord
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no objects in scene to compute bounding box for")
    return Vector(bbox_min), Vector(bbox_max)


def normalize_scene() -> Tuple[float, Vector, Vector]:
    """Normalizes the scene by scaling and translating it to fit in a unit cube centered
    at the origin.

    Mostly taken from the Point-E / Shap-E rendering script
    (https://github.com/openai/point-e/blob/main/point_e/evals/scripts/blender_script.py#L97-L112),
    but fix for multiple root objects: (see bug report here:
    https://github.com/openai/shap-e/pull/60).

    Returns:
        Tuple[float, Vector]: The scale factor and the offset applied to the scene.
    """
    scene_root_objects = [obj for obj in bpy.context.scene.objects.values() if not obj.parent]
    if len(scene_root_objects) > 1:
        # create an empty object to be used as a parent for all root objects
        scene = bpy.data.objects.new("ParentEmpty", None)
        bpy.context.scene.collection.objects.link(scene)

        # parent all root objects to the empty object
        for obj in scene_root_objects:
            obj.parent = scene
    else:
        scene = scene_root_objects[0]

    # Scale is applied around the object origin and does not move its location.
    location = scene.matrix_world.translation.copy()
    bbox_min, bbox_max = scene_bbox()
    scale = 1 / max(bbox_max - bbox_min)
    scene.scale = scene.scale * scale

    # Apply scale to matrix_world.
    bpy.context.view_layer.update()
    bbox_min, bbox_max = scene_bbox()
    offset = -(bbox_min + bbox_max) / 2
    scene.matrix_world.translation += offset
    
    return scale, offset, location


# =============== NODE TREE PARSING ===============

def extract_image(tex_node, channels):
        image = tex_node.image
        pixels = np.array(image.pixels[:])
        data = pixels.reshape(image.size[1], image.size[0], -1)
        data = data[..., channels]

        if data.dtype != np.uint8:
            data = np.clip(data, 0.0, 1.0)
            data = (data * 255).astype(np.uint8)

        if len(data.shape) == 2:  # Single channel
            pil_image = Image.fromarray(data, mode='L')
        elif data.shape[2] == 3:
            pil_image = Image.fromarray(data, mode='RGB')
        elif data.shape[2] == 4:
            pil_image = Image.fromarray(data, mode='RGBA')
        else:
            raise ValueError("Unsupported channel shape for image")

        buffer = io.BytesIO()
        pil_image.save(buffer, format='PNG')
        png_bytes = buffer.getvalue()

        return {
            'image': png_bytes,
            'interpolation': tex_node.interpolation,
            'extension': _normalize_extension(tex_node.extension),
        }


def try_extract_image(link, expected_channel='RGB'):
    """
    Tries to extract an image from a texture node link.
    Supported sub tree modes:
      - RGB:
        TEX_IMAGE ->
      - R, G, B:
        TEX_IMAGE -> SEPARATE_COLOR ->
      - A:
        TEX_IMAGE ->
    """
    assert expected_channel in ['RGB', 'R', 'G', 'B', 'A'], "Unsupported channel"

    if expected_channel == 'RGB':
        assert link.from_node.type == 'TEX_IMAGE', "Material is not supported"
        assert link.from_socket.name == 'Color', "Material is not supported"
        tex_node = link.from_node
        return extract_image(tex_node, [0, 1, 2])

    if expected_channel in ['R', 'G', 'B']:
        socket_name = {
            'R': 'Red',
            'G': 'Green',
            'B': 'Blue',
        }[expected_channel]
        assert link.from_node.type == 'SEPARATE_COLOR' and link.from_node.mode == 'RGB', \
            f"Material is not supported, {link.from_node.type}, {link.from_node.mode}"
        assert link.from_socket.name == socket_name, "Material is not supported"
        sep_node = link.from_node
        assert sep_node.inputs[0].is_linked and sep_node.inputs[0].links[0].from_node.type == 'TEX_IMAGE', \
            "Material is not supported"
        assert sep_node.inputs[0].links[0].from_socket.name == 'Color', "Material is not supported"
        tex_node = sep_node.inputs[0].links[0].from_node
        channel_index = {
            'R': 0,
            'G': 1,
            'B': 2,
        }[expected_channel]
        return extract_image(tex_node, channel_index)

    if expected_channel == 'A':
        assert link.from_node.type == 'TEX_IMAGE', "Material is not supported"
        assert link.from_socket.name == 'Alpha', "Material is not supported"
        tex_node = link.from_node
        return extract_image(tex_node, 3)


def try_extract_factor(link, mode='color'):
    """
    Tries to extract a factor from a math node link.
    Supported sub tree modes:
      - color:
       ANY -> MIX(MULTIPLY) ->
      - scalar:
       ANY -> MATH(MULTIPLY) ->
    """
    assert mode in ['color','scalar'], "Unsupported mode"

    if mode == 'color':
        if link.from_node.type == 'MIX':
            mix_node = link.from_node
            assert mix_node.data_type == 'RGBA' and mix_node.blend_type == 'MULTIPLY', f"Material is not supported, {mix_node.data_type}, {mix_node.blend_type}"
            assert not mix_node.inputs['Factor'].is_linked and mix_node.inputs['Factor'].default_value == 1.0, \
                "Material is not supported"
            if mix_node.inputs['A'].is_linked:
                assert not mix_node.inputs['B'].is_linked, "Material is not supported"
                return (list(mix_node.inputs['B'].default_value)[:3], mix_node.inputs['A'].links[0])
            else:
                assert not mix_node.inputs['A'].is_linked, "Material is not supported"
                assert mix_node.inputs['B'].is_linked, "Material is not supported"
                return (list(mix_node.inputs['A'].default_value)[:3], mix_node.inputs['B'].links[0])
        return ([1.0, 1.0, 1.0], link)

    if mode =='scalar':
        if link.from_node.type == 'MATH':
            math_node = link.from_node
            assert math_node.operation == 'MULTIPLY', "Material is not supported"
            assert math_node.inputs[0].is_linked, "Material is not supported"
            assert not math_node.inputs[1].is_linked, "Material is not supported"
            return (math_node.inputs[1].default_value, math_node.inputs[0].links[0])
        return (1.0, link)


def try_extract_image_with_factor(link, expected_channel='RGB'):
    """
    Tries to extract an image and a factor from a texture node link.
    """
    factor, link = try_extract_factor(link, 'color' if expected_channel in ['RGB'] else 'scalar')
    image = try_extract_image(link, expected_channel)
    return (factor, image)


def _find_tex_image_node(link):
    """Resolve TEX_IMAGE from a Principled input link (optionally through MIX / SEPARATE_COLOR)."""
    if link is None:
        return None
    node = link.from_node
    if node.type == 'TEX_IMAGE':
        return node
    if node.type == 'SEPARATE_COLOR' and node.inputs[0].is_linked:
        src = node.inputs[0].links[0].from_node
        if src.type == 'TEX_IMAGE':
            return src
    if node.type == 'MIX' and node.data_type == 'RGBA' and node.blend_type == 'MULTIPLY':
        for sock in ('A', 'B'):
            if node.inputs[sock].is_linked and node.inputs[sock].links[0].from_node.type == 'TEX_IMAGE':
                return node.inputs[sock].links[0].from_node
    return None


def get_uv_mapping_from_tex(tex_node):
    """
    Read constant Mapping→UVMap ahead of a TEX_IMAGE (from KHR_texture_transform).

    Returns ((sx, sy, lx, ly), uv_map_name) or (None, uv_map_name).
    Only POINT mappings with unlinked loc/scale and zero rotation are handled.
    """
    if tex_node is None or not tex_node.inputs['Vector'].is_linked:
        return None, None
    vec_node = tex_node.inputs['Vector'].links[0].from_node
    uv_map_name = None
    mapping = None
    if vec_node.type == 'MAPPING':
        mapping = vec_node
        if mapping.inputs['Vector'].is_linked:
            uv_node = mapping.inputs['Vector'].links[0].from_node
            if uv_node.type == 'UVMAP':
                uv_map_name = uv_node.uv_map or None
    elif vec_node.type == 'UVMAP':
        uv_map_name = vec_node.uv_map or None
        return None, uv_map_name
    else:
        return None, None

    if mapping is None:
        return None, uv_map_name
    if any(mapping.inputs[k].is_linked for k in ('Location', 'Rotation', 'Scale')):
        return None, uv_map_name
    rot = mapping.inputs['Rotation'].default_value
    if abs(rot[0]) + abs(rot[1]) + abs(rot[2]) > 1e-6:
        return None, uv_map_name
    sx, sy = float(mapping.inputs['Scale'].default_value[0]), float(mapping.inputs['Scale'].default_value[1])
    lx, ly = float(mapping.inputs['Location'].default_value[0]), float(mapping.inputs['Location'].default_value[1])
    if abs(sx - 1.0) < 1e-5 and abs(sy - 1.0) < 1e-5 and abs(lx) < 1e-5 and abs(ly) < 1e-5:
        return None, uv_map_name
    return (sx, sy, lx, ly), uv_map_name


def find_principled_node(mat):
    """Find Principled BSDF by type (name may differ after glTF import)."""
    if mat is None or not getattr(mat, 'use_nodes', False) or mat.node_tree is None:
        return None
    for node in mat.node_tree.nodes:
        if node.type == 'BSDF_PRINCIPLED':
            return node
    return mat.node_tree.nodes.get('Principled BSDF')


def default_material_pack():
    return {
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
        "alphaFactor": 1.0,
        "metallicFactor": 0.0,
        "roughnessFactor": 0.5,
        "alphaMode": "OPAQUE",
        "alphaCutoff": 0.5,
        "baseColorTexture": None,
        "alphaTexture": None,
        "metallicTexture": None,
        "roughnessTexture": None,
    }


def _first_tex_image(mat):
    if mat is None or not getattr(mat, 'use_nodes', False) or mat.node_tree is None:
        return None
    for node in mat.node_tree.nodes:
        if node.type == 'TEX_IMAGE' and node.image is not None:
            return node
    return None


def fallback_material_pack(mat):
    """Best-effort pack when the strict Principled graph parser fails."""
    pack = default_material_pack()
    principled = find_principled_node(mat)
    if principled is not None:
        try:
            pack["baseColorFactor"] = list(principled.inputs['Base Color'].default_value)
            pack["alphaFactor"] = float(principled.inputs['Alpha'].default_value)
            pack["metallicFactor"] = float(principled.inputs['Metallic'].default_value)
            pack["roughnessFactor"] = float(principled.inputs['Roughness'].default_value)
            if pack["alphaFactor"] < 1.0:
                pack["alphaMode"] = "BLEND"
        except Exception:
            pass
        # Prefer any TEX_IMAGE reachable from Base Color / Emission.
        for sock in ('Base Color', 'Emission Color', 'Emission'):
            try:
                inp = principled.inputs.get(sock)
                if inp is None or not inp.is_linked:
                    continue
                tex = _find_tex_image_node(inp.links[0])
                if tex is not None and tex.image is not None:
                    pack["baseColorTexture"] = extract_image(tex, [0, 1, 2])
                    break
            except Exception:
                continue
        promote_emission_to_albedo(pack, principled)
    if pack["baseColorTexture"] is None:
        tex = _first_tex_image(mat)
        if tex is not None:
            try:
                pack["baseColorTexture"] = extract_image(tex, [0, 1, 2])
            except Exception:
                pass
    if pack["baseColorTexture"] is None and mat is not None:
        try:
            c = list(mat.diffuse_color)
            pack["baseColorFactor"] = c[:4] if len(c) >= 4 else c[:3] + [1.0]
        except Exception:
            pass
    return encode_untextured_albedo_factor(pack)


def get_material_uv_mapping(mat):
    """UV transform / layer used by base-color (fallback: metallic/roughness) textures."""
    principled = find_principled_node(mat)
    if principled is None:
        return None, None
    for sock in ('Base Color', 'Emission Color', 'Emission', 'Metallic', 'Roughness', 'Alpha'):
        inp = principled.inputs.get(sock)
        if inp is None or not inp.is_linked:
            continue
        link = inp.links[0]
        if sock == 'Base Color' and link.from_node.type == 'RGB':
            continue
        try:
            _, link = try_extract_factor(link, 'color' if sock in ('Base Color', 'Emission Color', 'Emission') else 'scalar')
        except Exception:
            link = inp.links[0]
        tex = _find_tex_image_node(link)
        transform, uv_map_name = get_uv_mapping_from_tex(tex)
        if transform is not None or uv_map_name is not None:
            return transform, uv_map_name
    return None, None


def apply_uv_transform(uvs, transform):
    """Bake Mapping POINT transform: uv' = uv * scale + location."""
    if transform is None:
        return uvs
    sx, sy, lx, ly = transform
    out = np.asarray(uvs, dtype=np.float32).copy()
    out[..., 0] = out[..., 0] * sx + lx
    out[..., 1] = out[..., 1] * sy + ly
    return out


def material_uses_vertex_color(mat) -> bool:
    """True if Principled Base Color is driven by a Color Attribute / VERTEX_COLOR node."""
    principled = find_principled_node(mat)
    if principled is None or not principled.inputs['Base Color'].is_linked:
        return False
    stack = [principled.inputs['Base Color'].links[0].from_node]
    seen = set()
    while stack:
        node = stack.pop()
        if node is None or node.as_pointer() in seen:
            continue
        seen.add(node.as_pointer())
        if node.type in ('VERTEX_COLOR', 'ATTRIBUTE'):
            return True
        for inp in node.inputs:
            if inp.is_linked:
                stack.append(inp.links[0].from_node)
    return False


def get_vertex_color_multiply_factor(mat) -> list:
    """
    RGB factor multiplied with vertex/color-attribute before Base Color.

    glTF COLOR_0 + baseColorFactor becomes MIX(MULTIPLY, VERTEX_COLOR, factor) in Blender.
    """
    default = [1.0, 1.0, 1.0]
    principled = find_principled_node(mat)
    if principled is None or not principled.inputs['Base Color'].is_linked:
        return default
    node = principled.inputs['Base Color'].links[0].from_node
    if node.type == 'MIX' and getattr(node, 'data_type', None) == 'RGBA' and getattr(node, 'blend_type', None) == 'MULTIPLY':
        for sock_vcol, sock_fac in (('A', 'B'), ('B', 'A')):
            if not node.inputs[sock_vcol].is_linked:
                continue
            src = node.inputs[sock_vcol].links[0].from_node
            if src.type not in ('VERTEX_COLOR', 'ATTRIBUTE'):
                continue
            if node.inputs[sock_fac].is_linked:
                return default
            return [float(x) for x in list(node.inputs[sock_fac].default_value)[:3]]
    return default


def _normalize_extension(ext: str | None) -> str:
    """Map Blender / informal wrap names to o_voxel keys."""
    if not ext:
        return 'REPEAT'
    e = str(ext).upper()
    aliases = {
        'CLAMP': 'CLIP',
        'CLAMP_TO_EDGE': 'EXTEND',
        'CLIP_CUBE': 'CLIP',
        'CHECKER': 'REPEAT',
    }
    e = aliases.get(e, e)
    if e not in ('REPEAT', 'EXTEND', 'CLIP', 'MIRROR'):
        return 'REPEAT'
    return e


def _next_power_of_two(n: int) -> int:
    """Smallest power of two >= n. o_voxel LANCZOS-resizes non-POT textures and breaks atlases."""
    if n <= 1:
        return 1
    if (n & (n - 1)) == 0:
        return n
    return 1 << (n - 1).bit_length()


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """Encode linear [0,1] RGB as sRGB [0,1] (glTF / Blender albedo convention)."""
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def encode_untextured_albedo_factor(pack: dict) -> dict:
    """Store untextured baseColorFactor RGB in sRGB-byte space.

    Principled / glTF factors are linear, but o_voxel samples albedo as uint8/255 with
    no sRGB decode, and Trellis shades with ``c ** 2.2``. Textured dumps already write
    sRGB PNGs; factor-only materials must match or dark colors (e.g. translucent green
    glass plates) crush to black after encode→decode / glTF texture export.
    Alpha stays linear.
    """
    if pack.get("baseColorTexture") is not None:
        return pack
    c = list(pack.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0])
    rgb = np.asarray(c[:3], dtype=np.float64)
    srgb = _linear_to_srgb(rgb)
    alpha = float(c[3]) if len(c) > 3 else 1.0
    pack["baseColorFactor"] = [float(srgb[0]), float(srgb[1]), float(srgb[2]), alpha]
    return pack


def _principled_emission_inputs(principled_node):
    """Blender 4: Emission Color + Strength; Blender 3: Emission (+ optional Strength)."""
    color_inp = principled_node.inputs.get('Emission Color')
    if color_inp is None:
        color_inp = principled_node.inputs.get('Emission')
    strength_inp = principled_node.inputs.get('Emission Strength')
    return color_inp, strength_inp


def _rgb_max(rgb) -> float:
    return float(max(float(rgb[0]), float(rgb[1]), float(rgb[2])))


def promote_emission_to_albedo(pack: dict, principled_node) -> dict:
    """Map emissive-only glTF materials into Trellis base_color.

    Many assets (e.g. Nano3D cups) use black/white inert Base Color + emissiveTexture /
    emissiveFactor for the visible color. Trellis has no emission channel, so dump those
    into baseColorTexture / baseColorFactor or encode→decode goes black.
    """
    if principled_node is None:
        return pack
    color_inp, strength_inp = _principled_emission_inputs(principled_node)
    if color_inp is None:
        return pack

    strength = 1.0
    if strength_inp is not None:
        try:
            if strength_inp.is_linked:
                # Linked strength graphs are rare; keep default unless a VALUE node.
                src = strength_inp.links[0].from_node
                if src.type == 'VALUE':
                    strength = float(src.outputs[0].default_value)
            else:
                strength = float(strength_inp.default_value)
        except Exception:
            strength = 1.0
    strength = float(np.clip(strength, 0.0, 16.0))

    has_base_tex = pack.get("baseColorTexture") is not None
    base = list(pack.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0])
    base_rgb = base[:3]
    base_max = _rgb_max(base_rgb)
    alpha = float(pack.get("alphaFactor", base[3] if len(base) > 3 else 1.0))
    # Texture present but factor still black (emission tex attached earlier) → unblock.
    if has_base_tex:
        if base_max < 1e-3:
            pack["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
        return pack
    # Inert albedo: untextured black, or untextured near-white (color lives in emission).
    inert_base = base_max < 1e-3 or base_max > 0.99
    if not inert_base:
        return pack

    em_tex = None
    em_rgb = None
    if color_inp.is_linked:
        link = color_inp.links[0]
        try:
            if link.from_node.type == 'RGB':
                em_rgb = list(link.from_node.outputs[0].default_value)[:3]
            else:
                try:
                    _factor, em_tex = try_extract_image_with_factor(link, 'RGB')
                except Exception:
                    tex = _find_tex_image_node(link)
                    if tex is not None and tex.image is not None:
                        em_tex = extract_image(tex, [0, 1, 2])
        except Exception:
            em_tex = None
            em_rgb = None
    else:
        try:
            em_rgb = list(color_inp.default_value)[:3]
        except Exception:
            em_rgb = None

    if em_tex is None and em_rgb is None:
        return pack
    if em_tex is None and em_rgb is not None and _rgb_max(em_rgb) * strength < 1e-4:
        return pack

    if em_tex is not None:
        pack["baseColorTexture"] = em_tex
        # o_voxel multiplies factor * (tex/255); keep strength as linear RGB scale.
        if strength > 1.0:
            pack["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
        else:
            s = float(np.clip(strength, 0.0, 1.0))
            pack["baseColorFactor"] = [s, s, s, 1.0]
    else:
        rgb = np.clip(np.asarray(em_rgb[:3], dtype=np.float64) * strength, 0.0, 1.0)
        pack["baseColorFactor"] = [float(rgb[0]), float(rgb[1]), float(rgb[2]), alpha]
        pack["baseColorTexture"] = None
    return pack


def pack_png_bytes(image_u8: np.ndarray, interpolation: str = 'Linear') -> dict:
    """Encode HxWxC uint8 array as the dump_pbr texture dict."""
    if image_u8.ndim == 2:
        pil_image = Image.fromarray(image_u8, mode='L')
    elif image_u8.shape[2] == 3:
        pil_image = Image.fromarray(image_u8, mode='RGB')
    else:
        pil_image = Image.fromarray(image_u8, mode='RGBA')
    buffer = io.BytesIO()
    pil_image.save(buffer, format='PNG')
    return {
        'image': buffer.getvalue(),
        'interpolation': interpolation,
        # o_voxel wrap keys: REPEAT / EXTEND / CLIP / MIRROR (no CLAMP)
        'extension': 'EXTEND',
    }


def corner_colors_to_atlas(corner_rgb: np.ndarray, cell_size: int = 8):
    """
    Bake per-corner RGB into a UV atlas that preserves COLOR_0 interpolation.

    corner_rgb: (F, 3, 3) uint8. Each face gets a cell; the UV triangle
    (bl, br, tr) is filled with barycentric blends of the three corner colors.

    Atlas is padded to a power-of-two size so o_voxel does not LANCZOS-resize it
    (non-POT resize destroys cell/UV alignment and muddies colors).
    """
    corner_rgb = np.asarray(corner_rgb, dtype=np.float32)
    if corner_rgb.ndim != 3 or corner_rgb.shape[1:] != (3, 3):
        raise ValueError(f'corner_rgb must be (F,3,3), got {corner_rgb.shape}')
    n_faces = int(corner_rgb.shape[0])
    if n_faces == 0:
        raise ValueError('corner_colors_to_atlas requires at least one face')
    grid_size = max(1, int(np.ceil(np.sqrt(n_faces))))
    # Pad up to POT, then grow cell_size so the packed block fills as much as possible
    # (reduces unused area that pollutes o_voxel texture mips).
    tex_size = _next_power_of_two(grid_size * max(int(cell_size), 4))
    cell_size = max(int(cell_size), tex_size // grid_size)
    packed_size = grid_size * cell_size

    ys, xs = np.mgrid[0:cell_size, 0:cell_size].astype(np.float32)
    u = (xs + 0.5) / cell_size
    v = (ys + 0.5) / cell_size
    # Barycentric weights for UV triangle (0,0)->c0, (1,0)->c1, (1,1)->c2.
    w0 = np.clip(1.0 - u, 0.0, 1.0)
    w1 = np.clip(u - v, 0.0, 1.0)
    w2 = np.clip(v, 0.0, 1.0)
    s = np.maximum(w0 + w1 + w2, 1e-8)
    w0, w1, w2 = w0 / s, w1 / s, w2 / s

    col = (
        w0[None, ..., None] * corner_rgb[:, 0, None, None, :]
        + w1[None, ..., None] * corner_rgb[:, 1, None, None, :]
        + w2[None, ..., None] * corner_rgb[:, 2, None, None, :]
    )  # (F, C, C, 3)

    rows = np.arange(n_faces) // grid_size
    cols = np.arange(n_faces) % grid_size
    texture_5d = np.zeros((grid_size, grid_size, cell_size, cell_size, 3), dtype=np.float32)
    texture_5d[rows, cols] = col
    packed = texture_5d.transpose(0, 2, 1, 3, 4).reshape(packed_size, packed_size, 3)
    # Fill POT padding with mesh mean color (not black). o_voxel builds mips; black
    # padding otherwise bleeds into coarse levels and darkens voxelized base_color.
    fill = packed.reshape(-1, 3).mean(axis=0) if n_faces else np.zeros(3, dtype=np.float32)
    texture = np.broadcast_to(fill, (tex_size, tex_size, 3)).copy()
    texture[:packed_size, :packed_size] = packed
    texture = texture.clip(0, 255).astype(np.uint8)

    pad = 0.5 / tex_size
    c0 = cols * cell_size
    r0 = rows * cell_size
    u0 = c0 / tex_size + pad
    u1 = (c0 + cell_size) / tex_size - pad
    v1 = 1.0 - r0 / tex_size - pad
    v0 = 1.0 - (r0 + cell_size) / tex_size + pad
    uvs = np.zeros((n_faces, 3, 2), dtype=np.float32)
    uvs[:, 0, 0], uvs[:, 0, 1] = u0, v0
    uvs[:, 1, 0], uvs[:, 1, 1] = u1, v0
    uvs[:, 2, 0], uvs[:, 2, 1] = u1, v1
    # Linear preserves within-cell COLOR_0 gradients; POT size + mean-filled
    # padding avoids o_voxel mip/LANCZOS damage that previously muddied colors.
    return pack_png_bytes(texture, interpolation='Linear'), uvs


def face_colors_to_atlas(face_colors: np.ndarray, cell_size: int = 2):
    """Legacy solid per-face atlas (used only as fallback)."""
    face_colors = np.asarray(face_colors, dtype=np.uint8)
    face_rgb = np.repeat(face_colors[:, :3][:, None, :], 3, axis=1)
    return corner_colors_to_atlas(face_rgb, cell_size=max(cell_size, 4))


def ensure_basecolor_rgb(tex_pack):
    """o_voxel asserts baseColorTexture has exactly 3 channels; drop alpha if present."""
    if tex_pack is None or tex_pack.get('image') is None:
        return tex_pack
    image = Image.open(io.BytesIO(tex_pack['image']))
    if image.mode == 'RGB':
        return tex_pack
    rgb = image.convert('RGB')
    buffer = io.BytesIO()
    rgb.save(buffer, format='PNG')
    return {
        'image': buffer.getvalue(),
        'interpolation': tex_pack.get('interpolation', 'Linear'),
        'extension': _normalize_extension(tex_pack.get('extension', 'CLIP')),
    }


def read_corner_colors_from_mesh(eval_mesh):
    """Per-polygon corner color-attribute values → (F,3,4) float32 in [0,1], or None."""
    color_attrs = getattr(eval_mesh, 'color_attributes', None)
    if color_attrs is None or len(color_attrs) == 0:
        vcols = getattr(eval_mesh, 'vertex_colors', None)
        if vcols is None or len(vcols) == 0:
            return None
        layer = vcols.active or vcols[0]
        n_loops = len(eval_mesh.loops)
        cols = np.zeros(n_loops * 4, dtype=np.float32)
        layer.data.foreach_get('color', cols)
        cols = cols.reshape(n_loops, 4)
    else:
        layer = color_attrs.active_color or color_attrs[0]
        n_loops = len(eval_mesh.loops)
        cols = np.zeros(n_loops * 4, dtype=np.float32)
        try:
            layer.data.foreach_get('color', cols)
        except Exception:
            cols = np.array([d.color[:] for d in layer.data], dtype=np.float32)
            if cols.shape[0] != n_loops and layer.domain == 'POINT':
                vert_cols = cols
                loop_verts = np.array([loop.vertex_index for loop in eval_mesh.loops], dtype=np.int64)
                cols = vert_cols[loop_verts]
            elif cols.shape[0] != n_loops:
                return None
        cols = cols.reshape(-1, 4)

    n_faces = len(eval_mesh.polygons)
    if n_faces == 0:
        return None
    loop_idx = np.array([list(p.loop_indices) for p in eval_mesh.polygons], dtype=np.int64)
    if loop_idx.ndim != 2 or loop_idx.shape[1] != 3:
        # Non-triangular leftovers: average into 3 slots from available corners.
        out = np.zeros((n_faces, 3, 4), dtype=np.float32)
        for fi, poly in enumerate(eval_mesh.polygons):
            idxs = list(poly.loop_indices)
            for k in range(3):
                out[fi, k] = cols[idxs[min(k, len(idxs) - 1)]]
        return out
    return cols[loop_idx]


def bake_vertex_colors_for_object(eval_mesh, pack, materials: list, vcol_factors: list) -> bool:
    """
    Bake COLOR_0 / color-attribute appearance into a UV atlas for o_voxel.

    Applies per-material MIX multiply factors (glTF baseColorFactor) and preserves
    per-corner colors so gradients match the original vertex colors.
    """
    corner_cols = read_corner_colors_from_mesh(eval_mesh)
    if corner_cols is None:
        return False

    mat_ids = np.asarray(pack.get('mat_ids', []), dtype=np.int32)
    needs_bake = pack.get('uvs') is None
    if not needs_bake and mat_ids.size:
        for mid in np.unique(mat_ids):
            if mid < 0 or mid >= len(materials):
                needs_bake = True
                break
            if materials[mid].get('baseColorTexture') is None:
                needs_bake = True
                break
    if not needs_bake:
        return False

    factors = np.ones((corner_cols.shape[0], 1, 3), dtype=np.float32)
    for mid in np.unique(mat_ids):
        mid = int(mid)
        if mid < 0 or mid >= len(vcol_factors):
            continue
        factors[mat_ids == mid] = np.asarray(vcol_factors[mid][:3], dtype=np.float32).reshape(1, 1, 3)

    # COLOR_0 is linear; bake shader result (vcol * baseColorFactor) then store as
    # sRGB like normal albedo textures. o_voxel samples uint8/255 without an sRGB
    # decode — same convention as TRELLIS PBR dumps — and Blender image nodes
    # sRGB-decode on load so bake-only previews match the original.
    linear = np.clip(corner_cols[..., :3] * factors, 0.0, 1.0)
    corner_rgb = np.clip(_linear_to_srgb(linear) * 255.0, 0, 255).astype(np.uint8)
    tex, uvs = corner_colors_to_atlas(corner_rgb, cell_size=8)
    mat_id = len(materials)
    materials.append({
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
        "alphaFactor": 1.0,
        "metallicFactor": 0.0,
        "roughnessFactor": 0.5,
        "alphaMode": "OPAQUE",
        "alphaCutoff": 0.5,
        "baseColorTexture": tex,
        "alphaTexture": None,
        "metallicTexture": None,
        "roughnessTexture": None,
    })
    pack['uvs'] = uvs
    pack['mat_ids'] = np.full((corner_rgb.shape[0],), mat_id, dtype=np.int32)
    fac_mean = factors.reshape(-1, 3).mean(0)
    print(
        f'[INFO] Baked vertex/corner colors → atlas '
        f'({corner_rgb.shape[0]} faces, cell=8, multiply_factor≈[{fac_mean[0]:.3f}, '
        f'{fac_mean[1]:.3f}, {fac_mean[2]:.3f}], mat_id={mat_id})'
    )
    return True


def dump_one_material(mat):
    """
    Parse one Blender material into the TRELLIS PBR pack.
    Falls back to defaults / first texture instead of aborting on exotic graphs.
    """
    pack = default_material_pack()
    if mat is None:
        return encode_untextured_albedo_factor(pack), True

    if not getattr(mat, 'use_nodes', False) or mat.node_tree is None:
        try:
            c = list(mat.diffuse_color)
            pack["baseColorFactor"] = c[:4] if len(c) >= 4 else c[:3] + [1.0]
        except Exception:
            pass
        return encode_untextured_albedo_factor(pack), True

    principled_node = find_principled_node(mat)
    if principled_node is None:
        return fallback_material_pack(mat), True

    try:
        # Handle base color
        if not principled_node.inputs['Base Color'].is_linked:
            pack["baseColorFactor"] = list(principled_node.inputs['Base Color'].default_value)
        else:
            link = principled_node.inputs['Base Color'].links[0]
            if link.from_node.type == 'RGB':
                pack["baseColorFactor"] = list(link.from_node.outputs[0].default_value)
            else:
                try:
                    factor, image = try_extract_image_with_factor(link, 'RGB')
                    pack["baseColorFactor"] = factor
                    pack["baseColorTexture"] = image
                except Exception:
                    tex = _find_tex_image_node(link)
                    if tex is not None and tex.image is not None:
                        pack["baseColorTexture"] = extract_image(tex, [0, 1, 2])
                    else:
                        pack["baseColorFactor"] = list(
                            principled_node.inputs['Base Color'].default_value
                        )

        # Handle alpha
        if not principled_node.inputs['Alpha'].is_linked:
            pack["alphaFactor"] = principled_node.inputs['Alpha'].default_value
            if pack["alphaFactor"] < 1.0:
                pack["alphaMode"] = "BLEND"
        else:
            link = principled_node.inputs['Alpha'].links[0]
            node = link.from_node
            try:
                if node.type == 'VALUE':
                    pack["alphaFactor"] = node.outputs[0].default_value
                    if pack["alphaFactor"] < 1.0:
                        pack["alphaMode"] = "BLEND"
                else:
                    pack["alphaMode"] = "BLEND"
                    if node.type == 'MATH':
                        if node.operation == 'ROUND':
                            assert node.inputs[0].is_linked, "Material is not supported"
                            pack["alphaMode"] = "MASK"
                            link = node.inputs[0].links[0]
                        elif node.operation == 'SUBTRACT':
                            assert node.inputs[0].default_value == 1.0 and \
                                node.inputs[1].is_linked and \
                                node.inputs[1].links[0].from_node.type == 'MATH' and \
                                node.inputs[1].links[0].from_node.operation == 'LESS_THAN', \
                                "Material is not supported"
                            assert node.inputs[1].links[0].from_node.inputs[0].is_linked, "Material is not supported"
                            pack["alphaMode"] = "MASK"
                            pack["alphaCutoff"] = node.inputs[1].links[0].from_node.inputs[1].default_value
                            link = node.inputs[1].links[0].from_node.inputs[0].links[0]
                    factor, image = try_extract_image_with_factor(link, 'A')
                    pack["alphaFactor"] = factor
                    pack["alphaTexture"] = image
            except Exception:
                pack["alphaFactor"] = float(principled_node.inputs['Alpha'].default_value)
                if pack["alphaFactor"] < 1.0:
                    pack["alphaMode"] = "BLEND"

        # Handle metallic
        if not principled_node.inputs['Metallic'].is_linked:
            pack["metallicFactor"] = principled_node.inputs['Metallic'].default_value
        else:
            link = principled_node.inputs['Metallic'].links[0]
            node = link.from_node
            try:
                if node.type == 'VALUE':
                    pack["metallicFactor"] = node.outputs[0].default_value
                else:
                    factor, image = try_extract_image_with_factor(link, 'B')
                    pack["metallicFactor"] = factor
                    pack["metallicTexture"] = image
            except Exception:
                pack["metallicFactor"] = float(principled_node.inputs['Metallic'].default_value)

        # Handle roughness
        if not principled_node.inputs['Roughness'].is_linked:
            pack["roughnessFactor"] = principled_node.inputs['Roughness'].default_value
        else:
            link = principled_node.inputs['Roughness'].links[0]
            node = link.from_node
            try:
                if node.type == 'VALUE':
                    pack["roughnessFactor"] = node.outputs[0].default_value
                else:
                    factor, image = try_extract_image_with_factor(link, 'G')
                    pack["roughnessFactor"] = factor
                    pack["roughnessTexture"] = image
            except Exception:
                pack["roughnessFactor"] = float(principled_node.inputs['Roughness'].default_value)

        promote_emission_to_albedo(pack, principled_node)
        return encode_untextured_albedo_factor(pack), False
    except Exception:
        return fallback_material_pack(mat), True


def main(arg):    
    # Initialize context
    if arg.object.endswith(".blend"):
        delete_invisible_objects()
    else:
        init_scene()
        load_object(arg.object)
    print('[INFO] Scene initialized.')
    
    # Normalize scene
    scale, offset, location = normalize_scene()
    print('[INFO] Scene normalized.')
    
    # Start dumping
    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene
    output = {
        'materials': [],
        'objects': [],
        'norm': {
            'scene_scale': float(scale),
            'offset': [float(v) for v in offset],
            'location': [float(v) for v in location],
        },
    }

    # Dumping materials (+ per-material UV Mapping from KHR_texture_transform)
    material_uv_transforms = []  # parallel to output['materials']
    material_uv_layer_names = []
    materials_use_vcol = []
    materials_vcol_factors = []
    for mat in bpy.data.materials:
        uv_transform, uv_layer_name = get_material_uv_mapping(mat)
        material_uv_transforms.append(uv_transform)
        material_uv_layer_names.append(uv_layer_name)
        uses_vcol = material_uses_vertex_color(mat)
        materials_use_vcol.append(uses_vcol)
        vcol_factor = get_vertex_color_multiply_factor(mat) if uses_vcol else [1.0, 1.0, 1.0]
        materials_vcol_factors.append(vcol_factor)

        pack, used_fallback = dump_one_material(mat)
        if uses_vcol:
            # Image-texture parser cannot represent Color Attribute graphs; force vcol bake.
            pack['baseColorTexture'] = None
            print(
                f'[INFO] Material "{mat.name}" uses vertex/color attribute; '
                f'will bake per-mesh atlas (multiply_factor={vcol_factor})'
            )
        elif used_fallback:
            print(f'[WARN] Material fallback for "{mat.name}": using best-effort PBR pack')
        output['materials'].append(pack)

    # Dumping meshes
    n_vcol_baked = 0
    for obj in scene.objects:
        if obj.type != 'MESH':
            continue
        
        pack = {
            "vertices": None,
            "faces": None,
            "uvs": None,
            "matIDs": None,
        }
        
        eval_obj = obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        
        bm = bmesh.new()
        bm.from_mesh(eval_mesh)
        bm.transform(obj.matrix_world)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.to_mesh(eval_mesh)
        bm.free()
                
        pack["vertices"] = np.array([
            v.co[:] for v in eval_mesh.vertices
        ], dtype=np.float32)   # (N, 3)
        
        pack["faces"] = np.array([
            [eval_mesh.loops[i].vertex_index for i in poly.loop_indices]
            for poly in eval_mesh.polygons
        ], dtype=np.int32)   # (F, 3)
        
        pack["normals"] = np.array([
            [eval_mesh.loops[i].normal for i in poly.loop_indices]
            for poly in eval_mesh.polygons
        ], dtype=np.float32)  # (F, 3, 3)
        
        pack["mat_ids"] = np.array([
            bpy.data.materials.find(obj.material_slots[poly.material_index].name)
            if len(obj.material_slots) > 0 and obj.material_slots[poly.material_index].material is not None else -1
            for poly in eval_mesh.polygons
        ], dtype=np.int32)

        if len(eval_mesh.uv_layers) > 0:
            # Prefer UV layer referenced by the material Mapping/UVMap node.
            uv_layer = eval_mesh.uv_layers.active
            for mid in pack["mat_ids"]:
                if mid >= 0 and material_uv_layer_names[mid]:
                    name = material_uv_layer_names[mid]
                    if name in eval_mesh.uv_layers:
                        uv_layer = eval_mesh.uv_layers[name]
                        break
            raw_uvs = np.array([
                [uv_layer.data[i].uv for i in poly.loop_indices]
                for poly in eval_mesh.polygons
            ], dtype=np.float32)  # (F, 3, 2)
            # Bake KHR_texture_transform (Blender Mapping) into UVs so o_voxel samples correctly.
            baked = raw_uvs.copy()
            for fi, mid in enumerate(pack["mat_ids"]):
                if mid >= 0 and material_uv_transforms[mid] is not None:
                    baked[fi] = apply_uv_transform(raw_uvs[fi], material_uv_transforms[mid])
            pack["uvs"] = baked

        # Animation / COLOR_0 assets often have no TEXCOORD; appearance lives in color attrs.
        force_vcol = False
        for mid in np.unique(pack["mat_ids"]):
            if 0 <= int(mid) < len(materials_use_vcol) and materials_use_vcol[int(mid)]:
                force_vcol = True
                break
        if force_vcol:
            pack["uvs"] = None  # atlas bake replaces any unused UVs
        if bake_vertex_colors_for_object(
            eval_mesh, pack, output['materials'], materials_vcol_factors
        ):
            n_vcol_baked += 1

        output['objects'].append(pack)
        eval_obj.to_mesh_clear()

    # o_voxel: baseColor must be RGB; wrap mode must be REPEAT/EXTEND/CLIP/MIRROR.
    n_rgba_fixed = 0
    tex_keys = (
        'baseColorTexture', 'alphaTexture', 'metallicTexture', 'roughnessTexture',
    )
    for mat in output['materials']:
        tex = mat.get('baseColorTexture')
        fixed = ensure_basecolor_rgb(tex)
        if fixed is not tex:
            n_rgba_fixed += 1
        mat['baseColorTexture'] = fixed
        for key in tex_keys:
            pack = mat.get(key)
            if isinstance(pack, dict) and 'extension' in pack:
                pack['extension'] = _normalize_extension(pack['extension'])

    n_tex = sum(1 for m in output['materials'] if m.get('baseColorTexture') is not None)
    print(f'[INFO] Materials with baseColorTexture: {n_tex}/{len(output["materials"])} '
          f'(vertex-color atlases baked for {n_vcol_baked} mesh objects; '
          f'RGBA→RGB coerced for {n_rgba_fixed})')

    # Save output
    os.makedirs(os.path.dirname(arg.output_path), exist_ok=True)
    with open(arg.output_path, 'wb') as f:
        pickle.dump(output, f)
    print('[INFO] Output saved to {}.'.format(arg.output_path))

        
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Dump mesh + PBR materials for Trellis2 encode.')
    parser.add_argument('--object', type=str, help='Path to the 3D model file.')
    parser.add_argument('--output_path', type=str, default='/tmp', help='The path the output will be dumped to.')
    argv = sys.argv[sys.argv.index("--") + 1:]
    args = parser.parse_args(argv)

    main(args)
