# -*- coding: utf-8 -*-
import os
import json
import shutil
from pathlib import Path
from typing import List
from glob import glob


class DataProcessor:
    """Zarządzanie danymi RAW oraz wczytywanie korpusu."""

    def __init__(self, tokenizer, profile):
        self.tokenizer = tokenizer
        self.profile = profile
        self.paths = profile["paths"]
        Path(self.paths["raw"]).mkdir(parents=True, exist_ok=True)
        Path(self.paths["processed"]).mkdir(parents=True, exist_ok=True)

    def save_raw_text(self, text: str):
        out = Path(self.paths["raw"]) / "manual_input.txt"
        with open(out, "a", encoding="utf-8") as f:
            f.write(text.strip() + "\n")

    def copy_to_raw(self, fpath: str):
        dst = Path(self.paths["raw"]) / os.path.basename(fpath)
        shutil.copy2(fpath, dst)

    def copy_folder_to_raw(self, dpath: str) -> int:
        n = 0
        for p in glob(os.path.join(dpath, "*")):
            if os.path.isfile(p):
                self.copy_to_raw(p)
                n += 1
        return n

    def load_training_corpus(self) -> List[str]:
        texts = []
        for p in glob(os.path.join(self.paths["raw"], "*")):
            if p.lower().endswith(".txt"):
                try:
                    texts.append(open(p, "r", encoding="utf-8").read())
                except Exception:
                    pass
            elif p.lower().endswith(".json"):
                try:
                    obj = json.load(open(p, "r", encoding="utf-8"))
                    if isinstance(obj, dict) and "text" in obj:
                        texts.append(obj["text"])
                    elif isinstance(obj, dict) and "segments" in obj:
                        seg = " ".join([s.get("text", "") for s in obj["segments"] if isinstance(s, dict)])
                        texts.append(seg)
                except Exception:
                    pass
        return [t for t in texts if t and t.strip()]
