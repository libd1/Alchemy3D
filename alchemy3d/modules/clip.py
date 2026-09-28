from transformers import AutoTokenizer, CLIPTextModel
from ..utils import dist_utils
import torch 
from typing import * 
class CLIPTextExtractor:
    def __init__(
            self, 
            model_name: str = 'openai/clip-vit-large-patch14'
        ):
        self.model_name = model_name
        from ..utils.hub import from_pretrained
        self.model = from_pretrained(CLIPTextModel.from_pretrained, self.model_name)
        self.tokenizer = from_pretrained(AutoTokenizer.from_pretrained, self.model_name)
        self.model.eval()
        self.model.cuda()
        self.null_cond = self.encode_text([''])
        self.length = 77 
        
    def to(self, device):
        self.model.to(device)
        return self 

    def cuda(self):
        self.model.cuda()
        return self
    
    def cpu(self):
        self.model.cpu() 
        return self
    
    @torch.no_grad()
    def encode_text(self, text: List[str]) -> torch.Tensor:
        assert isinstance(text, list) and isinstance(text[0], str), "CLIPExtractor only supports list of strings as cond"
        encoding = self.tokenizer(text, max_length=77, padding='max_length', truncation=True, return_tensors='pt')
        tokens = encoding['input_ids'].cuda()
        embeddings = self.model(input_ids=tokens).last_hidden_state
        return embeddings
    
    @torch.no_grad()
    def __call__(self, text: str | List[str], **kwargs):
        if isinstance(text, str):
            text = [text]
        return self.encode_text(text)
