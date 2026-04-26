# Emotify — Text to Emoji Predictor

A deep learning model that predicts the most fitting emoji for a given piece of text, built with an LSTM neural network in Keras/TensorFlow.

---

## Dataset

**File:** `archive/emoji_dataset_stage1.csv`

The dataset consists of text inputs paired with corresponding emoji labels, used to train a sequence classification model.

---

## Model Architecture

| Layer | Details |
|---|---|
| `Embedding` | input_dim = vocab size, output_dim = 64 |
| `LSTM` | 64 units |
| `Dense` | 32 units, ReLU activation |
| `Dense` (output) | N units (one per emoji class), Softmax activation |

- **Loss:** Categorical Crossentropy  
- **Optimizer:** Adam  
- **Epochs:** 100 | **Batch Size:** 64

---

## Pipeline

1. **Load** dataset from CSV
2. **Clean text** — lowercase, remove non-alpha characters, strip stopwords (NLTK)
3. **Encode labels** — map each unique emoji to an integer index
4. **Tokenize & pad** input sequences
5. **Train** the LSTM model
6. **Predict** — input a sentence, get an emoji back

---

## Example

```python
test_text = ["Im so happy"]
# → Predicted emoji: 😊
```

---

## Tech Stack

| Library | Purpose |
|---|---|
| `tensorflow` / `keras` | Model building and training |
| `pandas` / `numpy` | Data handling |
| `nltk` | Stopword removal |
| `re` | Text cleaning |

---

## Getting Started

```bash
git clone https://github.com/arch-Seraph/emotify.git
cd emotify
pip install tensorflow pandas numpy nltk
```

Place your dataset at `archive/emoji_dataset_stage1.csv`, then open `emotify.ipynb` in Jupyter and run all cells.
