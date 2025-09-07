import os
import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm


class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=512):
        self.examples = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )["input_ids"]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class ModelTrainer:
    def __init__(self, model, tokenizer, config, profile):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.profile = profile
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.scaler = GradScaler(enabled=torch.cuda.is_available())  # FP16 scaler

    def quick_finetune(self, texts):
        dataset = TextDataset(texts, self.tokenizer, max_length=self.config.get("max_length", 512))
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.get("batch_size", 2),
            shuffle=True
        )

        optimizer = AdamW(self.model.parameters(), lr=self.config.get("learning_rate", 5e-5))
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=len(dataloader) * self.config.get("epochs", 1)
        )

        self.model.train()
        for epoch in range(self.config.get("epochs", 1)):
            loop = tqdm(dataloader, desc=f"Epoch {epoch+1}")
            for batch in loop:
                batch = batch.to(self.device)
                optimizer.zero_grad()

                with autocast(device_type="cuda", enabled=torch.cuda.is_available()):
                    outputs = self.model(batch, labels=batch)
                    loss = outputs.loss

                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()
                scheduler.step()

                loop.set_postfix(loss=loss.item())

        # Save fine-tuned model to profile
        save_path = os.path.join("profiles", self.profile["name"], "models")
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
