import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score
from torch.cuda.amp import autocast


class EvalDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.encodings.items()}


class ModelEvaluator:
    def __init__(self, model, tokenizer, device=None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def evaluate_accuracy(self, texts, labels):
        dataset = EvalDataset(texts, self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=4)

        preds, golds = [], []
        self.model.eval()

        with torch.no_grad():
            for batch in dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                with autocast(device_type="cuda", enabled=torch.cuda.is_available()):
                    outputs = self.model(**batch)
                    logits = outputs.logits[:, -1, :]
                    pred_ids = torch.argmax(logits, dim=-1)

                preds.extend(pred_ids.cpu().numpy().tolist())
                golds.extend(batch["input_ids"][:, -1].cpu().numpy().tolist())

        return accuracy_score(golds, preds)
