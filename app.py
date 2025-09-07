#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# PersonalizedLLM - GUI application

import os, json, queue
from pathlib import Path
import logging
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import customtkinter as ctk

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login

from core.trainer import ModelTrainer
from core.predictor import TextPredictor
from core.evaluator import ModelEvaluator
from utils.data_processor import DataProcessor
from utils.audio_transcriber import AudioTranscriber
from utils.profile_manager import ProfileManager
from utils.excel_exporter import ExcelExporter
from ui.dashboard import LiveDashboard

# --- HuggingFace Auth ---
login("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")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("logs/app.log", encoding="utf-8"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class PersonalizedLLMApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("PersonalizedLLM - System Przewidywania Słów")
        self.geometry("1500x850")
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.update_queue = queue.Queue()
        self.global_config = self.load_global_config()
        self.profile_mgr = ProfileManager(self.global_config)
        self.active_profile = self.profile_mgr.get_active_profile()

        self.tokenizer, self.model = self.load_llm_for_profile(self.active_profile)
        self.device = torch.device(self.active_profile["config"]["training"].get("device", "cuda"))
        self.model = self.model.to(self.device)

        self.predictor = TextPredictor(self.model, self.tokenizer, self.active_profile["config"]["prediction"], self.device)
        self.trainer = ModelTrainer(self.model, self.tokenizer, self.active_profile["config"]["training"], self.active_profile)
        self.evaluator = ModelEvaluator(self.model, self.tokenizer, self.device)
        self.audio_transcriber = AudioTranscriber(self.active_profile["config"]["audio"])
        self.data_processor = DataProcessor(self.tokenizer, self.active_profile)
        self.excel_exporter = ExcelExporter()

        self.build_ui()

    def load_global_config(self):
        path = Path("config/config.json")
        if path.exists():
            return json.load(open(path, encoding="utf-8"))
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = {"profiles": {"active": None}}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=4, ensure_ascii=False)
        return cfg

    def save_global_config(self):
        with open("config/config.json", "w", encoding="utf-8") as f:
            json.dump(self.global_config, f, indent=4, ensure_ascii=False)

    def load_llm_for_profile(self, profile):
        local_dir = profile["config"]["llm"]["local_dir"]
        tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=False)
        model = AutoModelForCausalLM.from_pretrained(local_dir, local_files_only=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer, model

    def build_ui(self):
        self.tabview = ctk.CTkTabview(self)
        self.tabview.pack(fill="both", expand=True, padx=10, pady=10)

        self.tab_dashboard = self.tabview.add("📊 Dashboard")
        self.tab_train = self.tabview.add("🎓 Uczenie")
        self.tab_predict = self.tabview.add("🔮 Predykcja")
        self.tab_audio = self.tabview.add("🎤 Audio")
        self.tab_eval = self.tabview.add("📈 Ewaluacja")
        self.tab_settings = self.tabview.add("⚙️ Ustawienia")

        # Dashboard
        self.dashboard = LiveDashboard(self.tab_dashboard)
        self.dashboard.pack(fill="both", expand=True, padx=10, pady=10)

        self.build_train_tab()
        self.build_predict_tab()
        self.build_audio_tab()
        self.build_eval_tab()
        self.build_settings_tab()

    # --- Train Tab ---
    def build_train_tab(self):
        frame = ctk.CTkScrollableFrame(self.tab_train)
        frame.pack(fill="both", expand=True, padx=20, pady=20)

        ctk.CTkLabel(frame, text="Instrukcje dodawania danych do treningu:", font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", pady=10)
        instructions = (
            "1. Wpisz fragment tekstu w stylu mówcy i kliknij ➕ Dodaj do treningu.\n"
            "2. Możesz też zaimportować pliki .txt/.json lub całe foldery.\n"
            "3. Pliki trafią do profiles/<profil>/data/raw/.\n"
            "4. Minimum 2000 tokenów na profil dla lepszych wyników.\n"
        )
        ctk.CTkLabel(frame, text=instructions, justify="left").pack(anchor="w", padx=10, pady=10)

        self.train_text = ctk.CTkTextbox(frame, height=180)
        self.train_text.pack(fill="x", pady=10)

        btn_row = ctk.CTkFrame(frame); btn_row.pack(fill="x", pady=5)
        ctk.CTkButton(btn_row, text="➕ Dodaj do treningu", command=self.add_training_text).pack(side="left", padx=5)
        ctk.CTkButton(btn_row, text="📁 Dodaj plik", command=self.add_file).pack(side="left", padx=5)
        ctk.CTkButton(btn_row, text="📂 Dodaj folder", command=self.add_folder).pack(side="left", padx=5)
        ctk.CTkButton(btn_row, text="▶️ Trenuj", command=self.start_quick_train).pack(side="left", padx=5)

    def add_training_text(self):
        txt = self.train_text.get("1.0", tk.END).strip()
        if txt:
            self.data_processor.save_raw_text(txt)
            messagebox.showinfo("OK", "Dodano dane do treningu.")
        else:
            messagebox.showwarning("Brak tekstu", "Pole jest puste.")

    def add_file(self):
        fpath = filedialog.askopenfilename(filetypes=[("Text/JSON", "*.txt *.json")])
        if fpath:
            self.data_processor.copy_to_raw(fpath)
            messagebox.showinfo("OK", f"Skopiowano {os.path.basename(fpath)} do danych profilu.")

    def add_folder(self):
        dpath = filedialog.askdirectory()
        if dpath:
            copied = self.data_processor.copy_folder_to_raw(dpath)
            messagebox.showinfo("OK", f"Skopiowano {copied} plików do danych profilu.")

    def start_quick_train(self):
        texts = self.data_processor.load_training_data()
        if not texts:
            messagebox.showwarning("Brak danych", "Dodaj dane do treningu w zakładce Uczenie.")
            return
        self.trainer.quick_finetune(texts)
        messagebox.showinfo("Trening zakończony", "Model zapisany do katalogu profilu.")

    # --- Predict Tab ---
    def build_predict_tab(self):
        frame = ctk.CTkFrame(self.tab_predict)
        frame.pack(fill="both", expand=True, padx=20, pady=20)

        ctk.CTkLabel(frame, text="Kontekst (ostatnie zdania mówcy):").pack(anchor="w")
        self.input_text = ctk.CTkTextbox(frame, height=140); self.input_text.pack(fill="x", pady=10)

        controls = ctk.CTkFrame(frame); controls.pack(fill="x", pady=5)
        ctk.CTkButton(controls, text="🔮 TOP-5 predykcji", command=self.show_predictions).pack(side="left", padx=5)

        self.pred_output = ctk.CTkTextbox(frame, height=240); self.pred_output.pack(fill="x", pady=10)

    def show_predictions(self):
        txt = self.input_text.get("1.0", tk.END).strip()
        if not txt:
            return
        preds = self.predictor.predict_topk(txt, top_k=self.active_profile["config"]["prediction"].get("top_k", 5))
        self.pred_output.delete("1.0", tk.END)
        for i, (token, prob) in enumerate(preds, 1):
            self.pred_output.insert(tk.END, f"#{i}  {token!r}  —  {prob*100:.2f}% \n")
        self.dashboard.update_top5(preds)

    # --- Audio Tab ---
    def build_audio_tab(self):
        frame = ctk.CTkFrame(self.tab_audio)
        frame.pack(fill="both", expand=True, padx=20, pady=20)
        ctk.CTkLabel(frame, text="Transkrypcja audio ➜ JSON + zapis oryginału audio").pack(anchor="w", pady=5)
        ctk.CTkButton(frame, text="🎵 Wybierz plik audio", command=self.choose_audio).pack(pady=10)
        self.audio_label = ctk.CTkLabel(frame, text="Nie wybrano pliku."); self.audio_label.pack(anchor="w")

    def choose_audio(self):
        fpath = filedialog.askopenfilename(filetypes=[("Audio", "*.mp3 *.wav *.m4a *.flac *.ogg")])
        if fpath:
            self.audio_label.configure(text=os.path.basename(fpath))
            out_json, out_audio = self.audio_transcriber.transcribe_and_save(fpath, self.active_profile)
            messagebox.showinfo("OK", f"Transkrypcja: {out_json}\nAudio: {out_audio}")

    # --- Evaluation Tab ---
    def build_eval_tab(self):
        frame = ctk.CTkFrame(self.tab_eval)
        frame.pack(fill="both", expand=True, padx=20, pady=20)

        ctk.CTkLabel(frame, text="Ewaluacja jakości predykcji", font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", pady=10)
        ctk.CTkButton(frame, text="📈 Uruchom ewaluację", command=self.run_eval).pack(pady=5)
        ctk.CTkButton(frame, text="💾 Eksport do Excela", command=self.export_eval).pack(pady=5)

        self.eval_output = ctk.CTkTextbox(frame, height=300); self.eval_output.pack(fill="x", pady=10)

    def run_eval(self):
        texts = self.data_processor.load_training_data(limit=200)
        if not texts:
            messagebox.showwarning("Brak danych", "Dodaj dane do treningu przed ewaluacją.")
            return
        labels = texts  # tu można dopasować etykiety (np. ostatni token)
        acc = self.evaluator.evaluate_accuracy(texts, labels)
        self.eval_output.insert(tk.END, f"Dokładność predykcji: {acc*100:.2f}%\n")

    def export_eval(self):
        results = self.eval_output.get("1.0", tk.END).strip().splitlines()
        if not results:
            messagebox.showwarning("Brak wyników", "Najpierw uruchom ewaluację.")
            return
        save_path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
        if save_path:
            self.excel_exporter.export_stats(results, save_path)
            messagebox.showinfo("OK", f"Wyniki zapisane do {save_path}")

    # --- Settings Tab ---
    def build_settings_tab(self):
        frame = ctk.CTkFrame(self.tab_settings); frame.pack(fill="both", expand=True, padx=20, pady=20)

        # Profile choice
        row = ctk.CTkFrame(frame); row.pack(fill="x", pady=6)
        ctk.CTkLabel(row, text="Profil użytkownika:", font=ctk.CTkFont(size=16, weight="bold")).pack(side="left")
        self.profile_option = ctk.CTkOptionMenu(row, values=self.profile_mgr.list_profiles(), command=self.change_profile)
        self.profile_option.set(self.active_profile["name"]); self.profile_option.pack(side="left", padx=8)
        ctk.CTkButton(row, text="➕ Dodaj profil", command=self.add_profile).pack(side="left", padx=8)

        # Device
        row2 = ctk.CTkFrame(frame); row2.pack(fill="x", pady=6)
        ctk.CTkLabel(row2, text="Urządzenie (CPU/CUDA):", font=ctk.CTkFont(size=16, weight="bold")).pack(side="left")
        self.device_option = ctk.CTkOptionMenu(row2, values=["cpu", "cuda"], command=self.change_device)
        self.device_option.set(self.device.type); self.device_option.pack(side="left", padx=8)

        # LLM info
        row3 = ctk.CTkFrame(frame); row3.pack(fill="x", pady=6)
        llm = self.active_profile["config"]["llm"]
        ctk.CTkLabel(row3, text=f"Model LLM: {llm['name']}  (źródło: {llm['local_dir']})").pack(anchor="w")

    def add_profile(self):
        new_name = simpledialog.askstring("Nowy profil", "Podaj nazwę profilu:")
        if new_name:
            self.profile_mgr.create_profile(new_name)
            self.profile_option.configure(values=self.profile_mgr.list_profiles())
            self.profile_option.set(new_name)
            self.change_profile(new_name)

    def change_profile(self, name: str):
        self.active_profile = self.profile_mgr.set_active_profile(name)
        self.tokenizer, self.model = self.load_llm_for_profile(self.active_profile)
        self.device = torch.device(self.active_profile["config"]["training"].get("device", "cpu"))
        self.model = self.model.to(self.device)
        self.predictor = TextPredictor(self.model, self.tokenizer, self.active_profile["config"]["prediction"], self.device)
        self.trainer = ModelTrainer(self.model, self.tokenizer, self.active_profile["config"]["training"], self.active_profile)
        self.evaluator = ModelEvaluator(self.model, self.tokenizer, self.device)
        self.audio_transcriber = AudioTranscriber(self.active_profile["config"]["audio"])
        self.data_processor = DataProcessor(self.tokenizer, self.active_profile)

    def change_device(self, choice: str):
        if choice == "cuda" and not torch.cuda.is_available():
            messagebox.showerror("CUDA", "CUDA jest niedostępna na tym urządzeniu.")
            self.device_option.set("cpu")
            return
        self.device = torch.device(choice)
        self.model = self.model.to(self.device)
        self.active_profile["config"]["training"]["device"] = choice
        self.profile_mgr.save_profile_config(self.active_profile)

    def on_closing(self):
        self.destroy()


if __name__ == "__main__":
    app = PersonalizedLLMApp()
    app.mainloop()
