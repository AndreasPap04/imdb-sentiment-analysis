# IMDb Sentiment Analysis

Sentiment analysis on the Keras IMDb movie reviews dataset comparing classical machine learning models with custom feature selection against a deep learning architecture.

## Dataset & Preprocessing

The dataset is loaded via `tf.keras.datasets.imdb` and decoded back into text using the dataset's word index dictionary (88,584 words) plus `[pad]`, `[bos]`, and `[oov]` special tokens.

Data splits:
- **Training set:** 20,000 reviews (80% of the original training set, `random_state=42`)
- **Validation / Dev set:** 5,000 reviews (20% of the original training set)
- **Test set:** 31,250 reviews (original test set concatenated with a 25% subset of the original training set)

## Feature Engineering & Embeddings

### Classical ML (Naive Bayes & Random Forest)
Both scikit-learn models use a custom vocabulary and feature selection pipeline built from scratch:
1. **Vocabulary pruning:** Removes the `N = 1,000` most frequent words and `K = 70,000` least frequent words from the training vocabulary (79,562 unique tokens → **8,562 remaining words**).
2. **Binary vectorization:** Each review is encoded as a binary vector indicating token presence/absence.
3. **Information Gain (IG) feature selection:** Computes class entropy $H(C)$ and Information Gain for every word, keeping the top $L$ most informative features.

### Deep Learning (Bidirectional LSTM)
- **Vocabulary:** Top 5,000 words built with `CountVectorizer(max_features=5000)` plus `PAD` and `UNK` tokens (5,002 total).
- **Embeddings:** Pretrained `word2vec-google-news-300` (300-dim, frozen during training), with `UNK` and out-of-vocabulary words mapped to the mean embedding vector.
- **Sequences:** Truncated/padded to `max_length=200` with `batch_size=64`.

## Models & Results

| Model | Features / Input | Key Configuration | Test Accuracy | Weighted / Macro F1 |
| :--- | :---: | :--- | :---: | :---: |
| **Bernoulli Naive Bayes** | 2,000 (IG) | `BernoulliNB()` | **0.78** | **0.78** (weighted) |
| **Random Forest** | 1,000 (IG) | `n_estimators=200`, `max_depth=30`, `max_features='sqrt'` | **0.74** | **0.73** (weighted) |
| **Bidirectional LSTM** | 5,000 vocab (Word2Vec 300d) | 2-layer BiLSTM (`hidden_dim=64`), Global Max Pooling, Dropout `0.4`, Adam (`lr=0.002`, `weight_decay=0.0002`), early stopping at epoch 22 | **0.8654** | **0.8646** (macro) |

### Detailed Test Metrics (31,250 reviews)

- **Bernoulli Naive Bayes:** Class 0 (Negative) — Precision 0.75, Recall 0.85, F1 0.80 | Class 1 (Positive) — Precision 0.83, Recall 0.71, F1 0.77
- **Random Forest:** Class 0 (Negative) — Precision 0.82, Recall 0.61, F1 0.70 | Class 1 (Positive) — Precision 0.69, Recall 0.87, F1 0.77
- **Bidirectional LSTM:** Positive class — Precision 0.8165, Recall 0.9425, F1 0.8750 | Micro Avg — 0.8654 | Macro Avg — Precision 0.8743, Recall 0.8654, F1 0.8646

## How to Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/imdb-sentiment-analysis.git
   cd imdb-sentiment-analysis

2. Install dependencies:
   ```bash
   pip install -r requirements.txt 

3. Open and run the notebooks inside notebooks/.