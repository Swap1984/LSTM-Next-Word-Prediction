import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.callbacks import EarlyStopping

from data_loader import load_text
from preprocessing import clean_text
from sequence_generator import create_sequences
from model import build_model

MAX_LEN = 30
VOCAB_SIZE = 3000
EPOCHS = 20
BATCH_SIZE = 64

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Data" / "raw" / "LSTM DATA.txt"

# Load and clean data
text = load_text(DATA_PATH)
text = clean_text(text)

# Tokenization
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts([text])

X, y = create_sequences(tokenizer, text, MAX_LEN)

# Build model
model = build_model(VOCAB_SIZE, MAX_LEN)

# Callbacks
early_stop = EarlyStopping(patience=3, restore_best_weights=True)

# Train
history = model.fit(
    X, y,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    callbacks=[early_stop]
)

MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Save model and tokenizer
model.save(MODELS_DIR / "lstm_next_word.h5")

with open(MODELS_DIR / "tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
