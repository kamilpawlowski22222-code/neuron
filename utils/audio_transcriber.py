# -*- coding: utf-8 -*-
import os
import json
import shutil
from pathlib import Path
import datetime

import whisper  # wymaga ffmpeg w systemie (PATH)


class AudioTranscriber:
    """
    Transkrypcja audio -> JSON (PL) + zapis oryginału audio w profiles/<profil>/audio
    Nazwy plików audio i JSON są spójne (timestamp + nazwa)
    """

    def __init__(self, audio_cfg, profile):
        self.audio_cfg = audio_cfg
        self.profile = profile
        self.audio_dir = Path(profile["paths"]["audio"])
        self.raw_dir = Path(profile["paths"]["raw"])
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.model = whisper.load_model(audio_cfg.get("whisper_model", "base"))

    def transcribe_and_save(self, fpath: str):
        # kopiuj audio do profilu
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"{ts}_{Path(fpath).stem}"
        audio_out = self.audio_dir / f"{base}{Path(fpath).suffix.lower()}"
        shutil.copy2(fpath, audio_out)

        # transkrypcja
        result = self.model.transcribe(str(audio_out), language=self.audio_cfg.get("language", "pl"))
        text = result.get("text", "").strip()
        segments = result.get("segments", [])

        # zapis JSON do RAW (aby mógł być użyty w treningu)
        json_path = self.raw_dir / f"{base}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"text": text, "segments": segments}, f, ensure_ascii=False, indent=2)

        return str(json_path), str(audio_out)
