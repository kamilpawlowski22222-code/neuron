# -*- coding: utf-8 -*-
import os
import json
from pathlib import Path
from typing import Dict, List
from huggingface_hub import snapshot_download


with open('config/config.json', 'r', encoding='utf-8') as f:
    global_cfg = json.load(f)

def ensure_model_local(repo_id: str, local_dir: str, token: str = ""):
    """Jeśli brak modelu lokalnie – pobierz snapshot do local_dir."""
    p = Path(local_dir)
    if p.exists() and any(p.iterdir()):
        return
    p.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=local_dir, token=(token or None))


class ProfileManager:
    """Zarządza profilami w config/config.json i strukturą katalogów."""

    def __init__(self, global_cfg: Dict):
        self.global_cfg = global_cfg
        self._ensure_profiles_consistency()

    def _ensure_profiles_consistency(self):
        items = self.global_cfg.get("profiles", {}).get("items", {})
        if not items:
            raise RuntimeError("Brak profili w configu.")
        for name, prof in items.items():
            for k in ["root", "raw", "processed", "audio", "models", "exports"]:
                Path(prof["paths"][k]).mkdir(parents=True, exist_ok=True)
            # main_models folder
            Path(prof["config"]["llm"]["local_dir"]).parent.mkdir(parents=True, exist_ok=True)

    def list_profiles(self) -> List[str]:
        return list(self.global_cfg["profiles"]["items"].keys())

    def get_active_profile(self) -> Dict:
        active = self.global_cfg["profiles"]["active"]
        return self.global_cfg["profiles"]["items"][active]

    def set_active_profile(self, name: str) -> Dict:
        if name not in self.global_cfg["profiles"]["items"]:
            raise KeyError(f"Profil '{name}' nie istnieje.")
        self.global_cfg["profiles"]["active"] = name
        self._save()
        return self.global_cfg["profiles"]["items"][name]

    def create_profile(self, name: str) -> Dict:
        base = f"profiles/{name}"
        prof = {
            "name": name,
            "paths": {
                "root": base,
                "raw": f"{base}/data/raw",
                "processed": f"{base}/data/processed",
                "audio": f"{base}/audio",
                "models": f"{base}/models",
                "exports": f"{base}/exports",
            },
            "llm": {
                "name": "distilgpt2",
                "repo_id": "distilgpt2",
                "local_dir": f"main_models/distilgpt2",
                "hf_token": ""
            },
            "training": {
                "device": "cpu",
                "batch_size": 8,
                "epochs": 1,
                "lr": 5e-5,
                "warmup_steps": 100,
                "gradient_clip": 1.0,
                "block_size": 256,
                "val_ratio": 0.1,
                "mixed_precision": True,
                "save_every_steps": 500
            },
            "prediction": {
                "top_k": 5,
                "temperature": 0.8,
                "max_new_tokens": 32
            },
            "audio": {
                "language": "pl",
                "whisper_model": "base"
            },
            "eval": {
                "top_k": 5
            }
        }
        self.global_cfg["profiles"]["items"][name] = prof
        # pierwszy profil zostaje aktywny, albo podmiana aktywnego na nowy
        self.global_cfg["profiles"]["active"] = name
        self._save()
        # utwórz katalogi
        for k in ["root", "raw", "processed", "audio", "models", "exports"]:
            Path(prof["paths"][k]).mkdir(parents=True, exist_ok=True)
        return prof

    def save_profile_config(self, profile: Dict):
        name = profile["name"]
        self.global_cfg["profiles"]["items"][name] = profile
        self._save()

    def _save(self):
        Path("config").mkdir(parents=True, exist_ok=True)
        with open("config/config.json", "w", encoding="utf-8") as f:
            json.dump(self.global_cfg, f, indent=2, ensure_ascii=False)
