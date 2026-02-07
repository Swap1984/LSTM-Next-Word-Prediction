# LSTM Next Word Prediction

This project implements a word-level next-word prediction model using
Long Short-Term Memory (LSTM) networks.

## Objective
To predict the next word in a text sequence given a preceding context,
demonstrating the ability of LSTMs to learn sequential dependencies.

## Dataset
Raw text file (e.g., Project Gutenberg text) loaded and cleaned using
basic NLP preprocessing techniques.

## Model Architecture
- Embedding Layer (100 dimensions)
- Spatial Dropout
- Single LSTM Layer (128 units)
- Dense Softmax Output Layer

## Training Strategy
- Vocabulary size: 3000
- Context window: 30 words
- Early stopping (patience = 3)
- Gradient clipping
- Sparse categorical cross-entropy loss

## Inference
Temperature-based sampling is used during inference to balance coherence
and diversity in generated text.

## Results
The model learns grammatical patterns but struggles with semantic
coherence, which is expected for word-level LSTM models trained on
limited data.

## Limitations
- High perplexity
- Word-level tokenization
- No attention mechanism

## Conclusion
This project demonstrates the strengths and limitations of LSTMs for
language modeling. While effective at capturing short-term dependencies,
LSTMs are outperformed by modern transformer-based architectures for
text generation tasks.

## How to Run

### Train the model
```bash
python src/train.py
```

### Run inference
```bash
python src/run_inference.py
```

## Project Structure
- `Data/raw/LSTM DATA.txt`: input text file
- `models/`: saved model and tokenizer (created after training)
- `src/`: training and inference scripts

## Notes
- Make sure `Data/raw/LSTM DATA.txt` exists before training.
- If GitHub fails to render the notebook, use an nbviewer link (optional).
