
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

MODEL_NAME = "distilgpt2"
TARGET = Path("main_models") / MODEL_NAME

def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    tok.save_pretrained(TARGET)
    mdl.save_pretrained(TARGET)
    print(f"Downloaded {MODEL_NAME} to {TARGET}")

if __name__ == "__main__":
    main()
