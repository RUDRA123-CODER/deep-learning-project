# 🛡️ Deep Learning Based Spam Email Classifier

A complete end-to-end spam detection system using a **Bidirectional LSTM** neural network trained on the UCI SMS Spam Collection dataset, with a professional **Streamlit** dashboard for real-time predictions.

---

## 📁 Project Structure

```
spam_classifier/
│
├── train.py            ← Data loading, preprocessing, model training & saving
├── app.py              ← Streamlit dashboard (load model → predict → display)
├── requirements.txt    ← All Python dependencies
├── README.md           ← This file
│
│   (generated after running train.py)
├── spam_model.h5       ← Saved Keras model
├── tokenizer.pkl       ← Saved Tokenizer (via pickle)
└── training_curves.png ← Accuracy & Loss plots
```

---

## ⚙️ Setup & Installation

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Mac / Linux
venv\Scripts\activate           # Windows

# 2. Install all dependencies
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Step 1 — Train the Model
```bash
python train.py
```
This will:
- Download the UCI SMS Spam Collection dataset automatically
- Preprocess (lowercase, tokenize, pad) the messages
- Train the Bidirectional LSTM model
- Print accuracy + classification report
- Save `spam_model.h5` and `tokenizer.pkl`
- Save training curve plots to `training_curves.png`

### Step 2 — Launch the Dashboard
```bash
streamlit run app.py
```
Open the URL shown in your terminal (usually `http://localhost:8501`).

---

## 🧠 Model Architecture

```
Input (integer sequence, length 150)
        ↓
Embedding Layer       [VOCAB=10000, DIM=64]
        ↓
SpatialDropout1D      [rate=0.3]
        ↓
Bidirectional LSTM    [64 units, dropout=0.2]
    ← forward pass    + backward pass →
        ↓
Dense(64, ReLU)
        ↓
Dropout(0.3)
        ↓
Dense(32, ReLU)
        ↓
Dropout(0.3)
        ↓
Dense(1, Sigmoid)     → P(spam) ∈ [0, 1]
```

**Key Design Choices (explain during viva):**

| Choice | Reason |
|--------|--------|
| Bidirectional LSTM | Reads the sentence in both directions, capturing context from future words as well as past |
| Embedding Layer | Learns dense semantic representations; similar words end up with similar vectors |
| SpatialDropout1D | Drops entire feature maps, more effective than scalar dropout for sequences |
| Sigmoid output | Binary classification — outputs a probability score |
| EarlyStopping | Prevents overfitting by stopping when validation loss plateaus |

---

## 📊 Preprocessing Pipeline

```
Raw text  →  Lowercase  →  Tokenizer.fit()  →  texts_to_sequences()  →  pad_sequences()  →  Model input
```

1. **Lowercase** – Reduces "FREE" and "free" to the same token
2. **Tokenizer** – Assigns a unique integer ID to each word (top 10,000 kept)
3. **Pad/Truncate** – All sequences made length 150; shorter → zero-padded at end

---

## 🎯 Expected Results

| Metric | Typical Value |
|--------|--------------|
| Test Accuracy | ~97–99% |
| Spam Recall | ~95–98% |
| Ham Precision | ~99% |

---

## 💡 Viva Quick-Reference

**Q: Why Bidirectional LSTM over plain LSTM?**  
A: A plain LSTM only reads left-to-right. BiLSTM also reads right-to-left and concatenates both hidden states, giving the model full sentence context for each word.

**Q: What does the Embedding Layer do?**  
A: Converts integer token IDs into dense floating-point vectors. Unlike one-hot encoding, these vectors are learned during training so semantically similar words end up geometrically close.

**Q: Why use Sigmoid and not Softmax?**  
A: Sigmoid is for binary classification (one output neuron). Softmax is for multi-class (multiple output neurons). Here we only need P(spam).

**Q: What is pickle used for?**  
A: The Tokenizer's word-index is a Python object. `pickle` serialises it to disk so `app.py` can reload the *exact same* vocabulary mapping that was used during training — otherwise prediction would be meaningless.

**Q: What is padding and why is it needed?**  
A: Neural networks require fixed-size inputs. Padding adds zeros at the end of shorter sequences so every batch has the same shape (150,).
