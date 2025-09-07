# -*- coding: utf-8 -*-
from pathlib import Path
import pandas as pd


class StatsExporter:
    """Eksport metryk + top token stats do Excela."""

    def __init__(self, profile):
        self.profile = profile
        self.exports_dir = Path(profile["paths"]["exports"])
        self.exports_dir.mkdir(parents=True, exist_ok=True)

    def export_eval(self, metrics: dict, top_tokens: list) -> str:
        xlsx = self.exports_dir / "data_stats.xlsx"
        with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
            (pd.DataFrame([metrics])).to_excel(writer, sheet_name="summary", index=False)
            (pd.DataFrame(top_tokens)).to_excel(writer, sheet_name="top_tokens", index=False)
        return str(xlsx)
