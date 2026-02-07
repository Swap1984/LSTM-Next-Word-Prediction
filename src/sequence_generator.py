from tensorflow.keras.preprocessing.sequence import pad_sequences

def create_sequences(tokenizer, text, max_len):
    sequences = []
    token_list = tokenizer.texts_to_sequences([text])[0]

    for i in range(1, len(token_list)):
        seq = token_list[max(0, i - max_len): i + 1]
        sequences.append(seq)

    sequences = pad_sequences(sequences, maxlen=max_len + 1, padding="pre")

    X = sequences[:, :-1]
    y = sequences[:, -1]

    return X, y
