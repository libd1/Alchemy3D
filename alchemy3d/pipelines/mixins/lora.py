import os
from ...utils.hub import hub_download


class LoraMixin:
    def load_lora(self, args, root):
        models = args['models']
        for name, key in (
            ('sparse_structure_flow_model', 'sparse_structure_lora'),
            ('shape_slat_flow_model', 'shape_slat_lora'),
            ('tex_slat_flow_model', 'tex_slat_lora'),
        ):
            if key not in models:
                continue
            model = self.models[name]
            model.setup_r_embedder()
            path = f"{root}/{models[key]}.safetensors"
            if not os.path.exists(path):
                path = hub_download(root, f"{models[key]}.safetensors")
            model.load_lora_weights(path)
