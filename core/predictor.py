import torch
from torch.cuda.amp import autocast


class TextPredictor:
    def __init__(self, model, tokenizer, config, device=None):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def predict_topk(self, text, top_k=5):
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        with torch.no_grad(), autocast(device_type="cuda", enabled=torch.cuda.is_available()):
            outputs = self.model(**inputs)
            logits = outputs.logits[:, -1, :]
            probs = torch.nn.functional.softmax(logits, dim=-1)
            top_probs, top_ids = torch.topk(probs, k=top_k)

        tokens = [self.tokenizer.decode(i) for i in top_ids[0]]
        return list(zip(tokens, top_probs[0].tolist()))
