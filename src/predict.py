import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

def sample_with_temperature(preds, temperature=0.9):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-9) / temperature
    exp_preds = np.exp(preds)
    return np.random.choice(len(preds), p=exp_preds / np.sum(exp_preds))


def generate_text_temperature(model, tokenizer, seed_text, max_len, num_words, temperature=0.6):
    index_word = {v: k for k, v in tokenizer.word_index.items()}
    oov_index = tokenizer.word_index.get("<OOV>")

    output = seed_text

    for _ in range(num_words):
        seq = tokenizer.texts_to_sequences([output])[0]
        seq = pad_sequences([seq[-max_len:]], maxlen=max_len, padding="pre")

        preds = model.predict(seq, verbose=0)[0]

        if oov_index:
            preds[oov_index] = 0
            preds = preds / preds.sum()

        next_index = sample_with_temperature(preds, temperature)
        next_word = index_word.get(next_index, "")

        if not next_word or next_word == "<OOV>":
            continue

        output += " " + next_word

    return output
