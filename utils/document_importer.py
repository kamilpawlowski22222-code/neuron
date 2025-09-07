# -*- coding: utf-8 -*-
from pathlib import Path
import os
from typing import Optional
from PyPDF2 import PdfReader
import docx


class DocumentImporter:
    """Import PDF/DOCX do RAW (zapis czystego TXT)."""

    def __init__(self, profile):
        self.profile = profile
        self.raw_dir = Path(profile["paths"]["raw"])
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def import_file(self, path: str) -> bool:
        p = Path(path)
        if p.suffix.lower() == ".pdf":
            txt = self._parse_pdf(p)
        elif p.suffix.lower() == ".docx":
            txt = self._parse_docx(p)
        else:
            return False
        if not txt:
            return False
        out = self.raw_dir / f"{p.stem}.txt"
        with open(out, "w", encoding="utf-8") as f:
            f.write(txt)
        return True

    def _parse_pdf(self, p: Path) -> Optional[str]:
        try:
            reader = PdfReader(str(p))
            return "\n".join([page.extract_text() or "" for page in reader.pages])
        except Exception:
            return None

    def _parse_docx(self, p: Path) -> Optional[str]:
        try:
            d = docx.Document(str(p))
            return "\n".join([para.text for para in d.paragraphs])
        except Exception:
            return None
