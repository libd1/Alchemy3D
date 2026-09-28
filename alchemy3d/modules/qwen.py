import torch 
from typing import * 
from PIL import Image
from .utils import QWEN_PROMPT_TEMPLATE as PROMPT_TEMPLATE

class QwenExtractor:
    """
    Feature Extractor for Qwen3-VL/Qwen3.5/Qwen3.6, 
    supporting both image and text input. 
    Pass in the task ('generation' or 'editing') for different prompt template. 
    """
    def __init__(
            self, 
            model_name: str = 'Qwen/Qwen3-VL-2B-Instruct'
        ):
        self.model_name = model_name
        from ..utils.hub import from_pretrained
        if 'Qwen3-VL' in self.model_name:
            from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor 
            self.model = from_pretrained(Qwen3VLForConditionalGeneration.from_pretrained, self.model_name)
            self.processor = from_pretrained(Qwen3VLProcessor.from_pretrained, self.model_name)
        elif 'Qwen3.5' in self.model_name or 'Qwen3.6' in self.model_name:
            from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
            self.model = from_pretrained(Qwen3_5ForConditionalGeneration.from_pretrained, self.model_name)
            self.processor = from_pretrained(AutoProcessor.from_pretrained, self.model_name)
        self.model.cuda()

    def to(self, device):
        self.model.to(device)
    
    def cuda(self):
        self.model.cuda()
    
    def cpu(self):
        self.model.cpu() 
    
    def _extract_masked_hidden(self, hidden_states: torch.Tensor, mask: torch.Tensor):
        bool_mask = mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden_states[bool_mask]
        split_result = torch.split(selected, valid_lengths.tolist(), dim=0)

        return split_result

    def _build_prompt(self, image: List[Optional[torch.Tensor]], text: List[Optional[str]], mode: str) -> List[str]:
        prompts = []
        for img, t in zip(image, text):
            curr_mode = f"{mode}_text" if img is None else mode
            prompts.append(PROMPT_TEMPLATE[curr_mode].format(t))
        return prompts

    def _language_token_start_idx(self, ids: torch.Tensor) -> int:
        tokenizer = self.processor.tokenizer
        im_start_id = tokenizer.convert_tokens_to_ids('<|im_start|>')
        vision_end_id = tokenizer.convert_tokens_to_ids('<|vision_end|>')

        v_end_indices = (ids == vision_end_id).nonzero(as_tuple=True)[0]
        if len(v_end_indices) > 0:
            return v_end_indices[-1].item() + 1

        im_start_indices = (ids == im_start_id).nonzero(as_tuple=True)[0]
        if len(im_start_indices) >= 2:
            user_turn_start = im_start_indices[1].item()
            user_header_ids = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
            header_len = len(user_header_ids)
            if (
                header_len > 0
                and ids.shape[0] >= user_turn_start + header_len
                and ids[user_turn_start:user_turn_start + header_len].tolist() == user_header_ids
            ):
                return user_turn_start + header_len
            return user_turn_start + 1

        return 0

    @torch.no_grad()
    def __call__(self, image: torch.Tensor | List[Image.Image], text: List[str], mode: str = 'ss_generation', **kwargs):
        B = len(text)
        txt = self._build_prompt(image=image, text=text, mode=mode)
        valid_images = [img for img in image if img is not None]
        if len(valid_images) == 0:
            valid_images = None

        processor_kwargs = dict(
            text=txt,
            images=valid_images,
            padding=True,
            return_tensors="pt",
        )

        model_inputs = self.processor(**processor_kwargs).to(self.model.device)

        outputs = self.model(
            input_ids=model_inputs.input_ids,
            attention_mask=model_inputs.attention_mask,
            pixel_values=getattr(model_inputs, 'pixel_values', None),
            image_grid_thw=getattr(model_inputs, 'image_grid_thw', None),
            mm_token_type_ids=getattr(model_inputs, 'mm_token_type_ids', None),
            output_hidden_states=True,
        )

        hidden_states = outputs.hidden_states[-1]
        split_hidden_states = self._extract_masked_hidden(hidden_states, model_inputs.attention_mask)

        # Per-sample language-token slices (no truncation to a fixed length).
        per_sample = []
        for i, h in enumerate(split_hidden_states):
            ids = model_inputs.input_ids[i][model_inputs.attention_mask[i].bool()]
            start_idx = self._language_token_start_idx(ids)
            per_sample.append(h[start_idx:])

        # Pad to the batch-max language-token length (not a global fixed length)
        # so short samples aren't stretched and long samples aren't truncated.
        L_max = max(h.shape[0] for h in per_sample)
        D = hidden_states.shape[-1]
        prompt_embeds = torch.zeros(
            (len(per_sample), L_max, D),
            device=hidden_states.device, dtype=hidden_states.dtype,
        )
        text_mask = torch.zeros(
            (len(per_sample), L_max),
            device=hidden_states.device, dtype=torch.bool,
        )
        for i, h in enumerate(per_sample):
            prompt_embeds[i, :h.shape[0]] = h
            text_mask[i, :h.shape[0]] = True

        return prompt_embeds, text_mask
