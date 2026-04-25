# Emoji Prediction using LSTM

## Overview
This project builds a text-to-emoji prediction model using an **LSTM (Long Short-Term Memory)** neural network. Given a sentence as input, the model predicts the most appropriate emoji by learning semantic patterns and sequence dependencies in the text.

## Features
* **Text Vectorization:** Converts raw text into numerical sequences using tokenization.
* **Sequence Handling:** Uses padding to manage variable-length inputs.
* **Deep Learning:** Leverages an LSTM architecture to understand context.
* **Classification:** Outputs emoji predictions using Softmax classification.
* **Robustness:** Handles unseen words with Out-Of-Vocabulary (OOV) token support.

## Tech Stack
* **Language:** Python
* **Deep Learning:** TensorFlow / Keras
* **Data Manipulation:** NumPy, Pandas

## Dataset Format
The dataset used here was from kaggle.
The model expects a CSV file with the following structure:

| input | output |
| :--- | :--- |
| "I listen to music" | 🎵 |
| "She plays a melody" | 🎵 |
| "They hear a song" | 🎵 |
| "We enjoy the tune" | 🎵 |

> **Note:** Ensure the dataset is saved in **UTF-8** encoding to properly support emoji characters.

## Data Preprocessing
1. **Text Cleaning:** Convert all text to lowercase and remove punctuation.
2. **Tokenization:** Map words to unique integers using the `Tokenizer` class.
3. **Padding:** Use `pad_sequences` to ensure all input vectors have the same length.
4. **Label Encoding:** Emojis are mapped to integers and then converted to **One-Hot Encoded** vectors for categorical cross-entropy loss.

## Model Architecture
The model follows a sequential bottleneck design:
* **Embedding Layer:** Converts word integers into dense vectors of fixed size.
* **LSTM Layer:** Captures long-term dependencies and sequence context.
* **Dense (ReLU):** A fully connected layer for intermediate feature learning.
* **Dense (Softmax):** Final output layer providing a probability distribution across all emoji classes.
