import pickle
from pathlib import Path
from tensorflow.keras.models import load_model
from predict import generate_text_temperature

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "lstm_next_word.h5"
TOKENIZER_PATH = BASE_DIR / "models" / "tokenizer.pkl"
MAX_LEN = 30

model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

seed_text = "the meaning of life"

generated = generate_text_temperature(
    model=model,
    tokenizer=tokenizer,
    seed_text=seed_text,
    max_len=MAX_LEN,
    num_words=15,
    temperature=0.6
)

print("Seed text:")
print(seed_text)
print("\nGenerated text:")
print(generated)
