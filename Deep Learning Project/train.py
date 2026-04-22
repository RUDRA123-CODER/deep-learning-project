# ============================================================
# train.py — Deep Learning Spam Email Classifier
# Project: UCI SMS Spam Collection Dataset
# Model: Bidirectional LSTM with Embedding Layer
# ============================================================

import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import requests
import io

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, Bidirectional, LSTM,
    Dense, Dropout, SpatialDropout1D
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ─────────────────────────────────────────────
# HYPERPARAMETERS (easy to tune during viva)
# ─────────────────────────────────────────────
VOCAB_SIZE    = 10_000   # Maximum number of unique words to keep
MAX_LEN       = 150      # Maximum length of each padded sequence
EMBED_DIM     = 64       # Size of the word embedding vectors
LSTM_UNITS    = 64       # Number of units in the LSTM layer
DROPOUT_RATE  = 0.3      # Fraction of neurons to randomly drop
BATCH_SIZE    = 32       # Samples per gradient update
EPOCHS        = 10       # Maximum training epochs (EarlyStopping may stop earlier)
TEST_SIZE     = 0.2      # 20 % of data held out for testing


# ─────────────────────────────────────────────
# STEP 1: LOAD DATASET
# ─────────────────────────────────────────────
def load_dataset():
    """
    Downloads the UCI SMS Spam Collection dataset directly from the UCI ML repo.
    Falls back to a small built-in sample if the network is unavailable.

    Returns
    -------
    df : pd.DataFrame  with columns ['label', 'message']
    """
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases"
        "/00228/smsspamcollection.zip"
    )
    print("[INFO] Attempting to download dataset from UCI repository...")
    try:
        import zipfile, urllib.request, tempfile, os
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "sms.zip")
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(tmpdir)
            tsv_path = os.path.join(tmpdir, "SMSSpamCollection")
            df = pd.read_csv(tsv_path, sep="\t", header=None,
                             names=["label", "message"], encoding="latin-1")
        print(f"[INFO] Dataset loaded: {len(df)} rows")
    except Exception as e:
        print(f"[WARN] Download failed ({e}). Using built-in sample data.")
        # ── Minimal fallback so the script still runs offline ──
        data = {
            "label": (["spam"] * 10 + ["ham"] * 10),
            "message": [
                "WINNER!! You have been selected for a £1000 prize. Call now!",
                "Free entry in 2 a weekly competition to win FA Cup Final tickets!",
                "Congratulations! You've won a free vacation. Reply YES to claim.",
                "URGENT: Your account has been compromised. Verify now at spam.com",
                "You have 1 new message. Call 09061743811 to collect your prize.",
                "SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11",
                "PRIVATE! Your 2003 Account Statement is ready. Call 0207 583 9"]  \
                + ["Claim your FREE gift now. Text WIN to 80085."] * 3
                + [
                "Hey, are you coming to the party tonight?",
                "Can you pick me up from the station at 6?",
                "Thanks for the birthday wishes, really made my day!",
                "I'll be a bit late, stuck in traffic. Sorry!",
                "Did you see the game last night? Unbelievable finish.",
                "Let's grab lunch tomorrow, I know a great new place.",
                "Don't forget the meeting is at 10 AM tomorrow.",
                "Your package has been shipped and will arrive Friday.",
                "Happy to help anytime, just give me a call.",
                "Looking forward to the weekend trip we planned!",
            ],
        }
        df = pd.DataFrame(data)
    return df


# ─────────────────────────────────────────────
# STEP 2: PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df):
    """
    Cleans messages and converts labels to binary integers.

    Pipeline
    --------
    1. Lowercase  – reduces vocabulary size
    2. Strip whitespace
    3. Label encoding: 'spam' → 1, 'ham' → 0

    Returns
    -------
    texts  : list of cleaned strings
    labels : numpy array of 0/1 integers
    """
    print("[INFO] Preprocessing data...")

    # Lowercase every message
    df["message"] = df["message"].str.lower().str.strip()

    # Encode labels: spam=1, ham=0
    df["label"] = df["label"].map({"spam": 1, "ham": 0})

    texts  = df["message"].tolist()
    labels = df["label"].values.astype(np.float32)

    print(f"  Spam messages : {labels.sum():.0f}")
    print(f"  Ham  messages : {(1 - labels).sum():.0f}")
    return texts, labels


def tokenize_and_pad(texts):
    """
    Converts raw text into padded integer sequences.

    Steps
    -----
    1. Tokenizer  – builds a word index from the training corpus
    2. texts_to_sequences – replaces each word with its integer id
    3. pad_sequences – ensures every sequence has length MAX_LEN
                       (shorter → zero-padded at end; longer → truncated)

    Returns
    -------
    sequences : np.ndarray of shape (n_samples, MAX_LEN)
    tokenizer : fitted Tokenizer object (saved later for inference)
    """
    print("[INFO] Tokenizing and padding sequences...")

    # num_words keeps only the top VOCAB_SIZE words by frequency
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)   # builds internal word index

    sequences = tokenizer.texts_to_sequences(texts)   # word → int id
    padded    = pad_sequences(sequences, maxlen=MAX_LEN, padding="post",
                              truncating="post")

    print(f"  Vocabulary size : {len(tokenizer.word_index)}")
    print(f"  Sequence shape  : {padded.shape}")
    return padded, tokenizer


# ─────────────────────────────────────────────
# STEP 3: MODEL ARCHITECTURE
# ─────────────────────────────────────────────
def build_model():
    """
    Constructs the Bidirectional LSTM model.

    Architecture
    ────────────
    Embedding           – maps integer tokens → dense vectors (trainable)
    SpatialDropout1D    – drops entire embedding channels (regularisation)
    Bidirectional LSTM  – reads sequence left-to-right AND right-to-left,
                          then concatenates both hidden states
    Dropout             – randomly zeros activations to reduce overfitting
    Dense(64, relu)     – non-linear feature combination
    Dropout
    Dense(1, sigmoid)   – outputs a probability in [0, 1]
                          threshold 0.5 → 0=Ham / 1=Spam
    """
    model = Sequential([
        # ── Embedding Layer ──────────────────────────────────────
        # input_dim  : vocabulary size
        # output_dim : dimensionality of the dense embedding
        # input_length: length of input sequences
        Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM,
                  input_length=MAX_LEN),

        # Regularise the embeddings before the LSTM sees them
        SpatialDropout1D(DROPOUT_RATE),

        # ── Bidirectional LSTM ───────────────────────────────────
        # return_sequences=False → only the final hidden state is passed on
        Bidirectional(LSTM(LSTM_UNITS, dropout=0.2, recurrent_dropout=0.2)),

        # ── Fully-Connected Layers ───────────────────────────────
        Dense(64, activation="relu"),
        Dropout(DROPOUT_RATE),

        Dense(32, activation="relu"),
        Dropout(DROPOUT_RATE),

        # ── Output Layer ─────────────────────────────────────────
        # Sigmoid squashes output to (0,1) → interpreted as P(spam)
        Dense(1, activation="sigmoid"),
    ])

    # Binary cross-entropy is the correct loss for a 0/1 classification task
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
    return model


# ─────────────────────────────────────────────
# STEP 4: TRAINING
# ─────────────────────────────────────────────
def train(model, X_train, y_train, X_val, y_val):
    """
    Trains the model with two smart callbacks:
    - EarlyStopping   : halts training when val_loss stops improving
    - ModelCheckpoint : saves the weights that achieved the best val_loss
    """
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint("best_weights.h5", monitor="val_loss",
                        save_best_only=True, verbose=0),
    ]

    print("\n[INFO] Training started...\n")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )
    return history


# ─────────────────────────────────────────────
# STEP 5: EVALUATION & PLOTS
# ─────────────────────────────────────────────
def evaluate(model, X_test, y_test, history):
    """Prints metrics and saves training-curve plots."""
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[RESULT] Test Accuracy : {acc*100:.2f}%")
    print(f"[RESULT] Test Loss     : {loss:.4f}\n")

    y_pred = (model.predict(X_test) > 0.5).astype(int)
    print(classification_report(y_test, y_pred,
                                 target_names=["Ham", "Spam"]))

    # ── Training curves ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, title in zip(
        axes,
        [("accuracy", "val_accuracy"), ("loss", "val_loss")],
        ["Model Accuracy", "Model Loss"],
    ):
        ax.plot(history.history[metric[0]], label="Train")
        ax.plot(history.history[metric[1]], label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("[INFO] Training curves saved → training_curves.png")


# ─────────────────────────────────────────────
# STEP 6: SAVE MODEL & TOKENIZER
# ─────────────────────────────────────────────
def save_artifacts(model, tokenizer):
    """Persists the trained model and tokenizer for use in app.py."""
    model.save("spam_model.h5")
    print("[INFO] Model saved → spam_model.h5")

    with open("tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)
    print("[INFO] Tokenizer saved → tokenizer.pkl")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Data
    df                = load_dataset()
    texts, labels     = preprocess(df)
    padded, tokenizer = tokenize_and_pad(texts)

    # 2. Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        padded, labels, test_size=TEST_SIZE, random_state=42, stratify=labels
    )
    # Further split training into train + validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    print(f"\n[INFO] Split → Train:{len(X_train)} | Val:{len(X_val)} | Test:{len(X_test)}\n")

    # 3. Build
    model = build_model()

    # 4. Train
    history = train(model, X_train, y_train, X_val, y_val)

    # 5. Evaluate
    evaluate(model, X_test, y_test, history)

    # 6. Save
    save_artifacts(model, tokenizer)

    print("\n✅  All done! Run:  streamlit run app.py")
