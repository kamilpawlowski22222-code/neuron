# -*- coding: utf-8 -*-
import customtkinter as ctk


class LiveDashboard(ctk.CTkFrame):
    """
    GUI dashboard: TOP-5 + metryki.
    """

    def __init__(self, master):
        super().__init__(master)
        self.columnconfigure(0, weight=1)
        self.top5_frame = ctk.CTkFrame(self); self.top5_frame.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.metrics_frame = ctk.CTkFrame(self); self.metrics_frame.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)

        # TOP-5
        ctk.CTkLabel(self.top5_frame, text="TOP-5 tokenów (live)", font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=10, pady=6)
        self.rows = []
        for i in range(5):
            row = ctk.CTkFrame(self.top5_frame); row.pack(fill="x", padx=8, pady=4)
            lbl_rank = ctk.CTkLabel(row, text=f"#{i+1}", width=40, font=ctk.CTkFont(size=14, weight="bold"))
            lbl_word = ctk.CTkLabel(row, text="—", width=320)
            bar = ctk.CTkProgressBar(row, width=300); bar.set(0.0)
            lbl_p = ctk.CTkLabel(row, text="0.00%")
            lbl_rank.pack(side="left"); lbl_word.pack(side="left", padx=8); bar.pack(side="left", padx=8); lbl_p.pack(side="left", padx=8)
            self.rows.append({"word": lbl_word, "bar": bar, "p": lbl_p})

        # METRYKI
        ctk.CTkLabel(self.metrics_frame, text="Metryki ewaluacji", font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=10, pady=6)
        self.lbl_ppl = ctk.CTkLabel(self.metrics_frame, text="Perplexity: —")
        self.lbl_acc1 = ctk.CTkLabel(self.metrics_frame, text="Acc@1: —")
        self.lbl_accK = ctk.CTkLabel(self.metrics_frame, text="Acc@K: —")
        self.lbl_brier = ctk.CTkLabel(self.metrics_frame, text="Brier: —")
        self.lbl_samples = ctk.CTkLabel(self.metrics_frame, text="Tokenów (val): —")
        for w in [self.lbl_ppl, self.lbl_acc1, self.lbl_accK, self.lbl_brier, self.lbl_samples]:
            w.pack(anchor="w", padx=10, pady=2)

    def update_top5(self, preds):
        for i in range(5):
            if i < len(preds):
                token, prob = preds[i]
                self.rows[i]["word"].configure(text=token)
                self.rows[i]["bar"].set(float(prob))
                self.rows[i]["p"].configure(text=f"{prob*100:.2f}%")
            else:
                self.rows[i]["word"].configure(text="—")
                self.rows[i]["bar"].set(0.0)
                self.rows[i]["p"].configure(text="0.00%")

    def update_metrics(self, m: dict):
        self.lbl_ppl.configure(text=f"Perplexity: {m['perplexity']:.4f}")
        self.lbl_acc1.configure(text=f"Acc@1: {m['acc1']:.4f}")
        self.lbl_accK.configure(text=f"Acc@K: {m['accK']:.4f}")
        self.lbl_brier.configure(text=f"Brier: {m['brier']:.4f}")
        self.lbl_samples.configure(text=f"Tokenów (val): {m['n_samples']}")
