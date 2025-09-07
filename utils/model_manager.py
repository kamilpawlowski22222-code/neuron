import os
from pathlib import Path
from typing import Optional
from huggingface_hub import snapshot_download

class ModelManager:
    def __init__(self, default_repo="distilgpt2", base_dir="main_models"):
        self.default_repo = default_repo
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def ensure_model(self, repo_id: Optional[str]=None, token: Optional[str]=None) -> str:
        repo_id = repo_id or self.default_repo
        target = self.base_dir / repo_id
        if (target / "config.json").exists():
            return str(target)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target),
            local_dir_use_symlinks=False,
            token=token,
            ignore_patterns=["*.safetensors.index.json"]
        )
        return str(target)