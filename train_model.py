import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

# ✅ USE TENSORFLOW KERAS ONLY
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, GlobalMaxPooling1D,
    Dense, Dropout
)
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# ======================
# Load Dataset
# ======================
data = pd.read_csv("data/realistic_large_dna_dataset.csv")

sequences = data["Sequence"].astype(str).values
labels = data["Label"].values

# ======================
# 4-mer Encoding
# ======================
def encode_kmers(seq, k=4):
    base_map = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    vec = []
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i+k]
        val = 0
        for j, base in enumerate(kmer):
            val += base_map.get(base, 0) * (4 ** (k - j - 1))
        vec.append(val)
    return vec

encoded = [encode_kmers(seq.upper()) for seq in sequences]

# ======================
# Padding & Normalization
# ======================
max_len = max(len(seq) for seq in encoded)
X = pad_sequences(encoded, maxlen=max_len, padding="post")
X = X / 255.0

# ======================
# Label Encoding
# ======================
le = LabelEncoder()
y = le.fit_transform(labels)
y = to_categorical(y)

joblib.dump(le, "model/label_encoder.pkl")

# ======================
# Train-Test Split
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ======================
# CNN Model (DEPLOYMENT SAFE)
# ======================
model = Sequential([
    Conv1D(64, 5, activation="relu", input_shape=(X.shape[1], 1)),
    MaxPooling1D(2),
    Dropout(0.3),

    Conv1D(128, 5, activation="relu"),
    MaxPooling1D(2),
    Dropout(0.3),

    # Length-agnostic → safe for inference
    GlobalMaxPooling1D(),

    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(y.shape[1], activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ======================
# Training
# ======================
early_stop = EarlyStopping(
    patience=5,
    restore_best_weights=True
)

model.fit(
    X_train[..., np.newaxis],
    y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=64,
    callbacks=[early_stop]
)

# ======================
# Evaluation
# ======================
y_pred = model.predict(X_test[..., np.newaxis])
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

print(classification_report(y_true, y_pred_classes))

# ======================
# Save Model (TF-KERAS SAFE)
# ======================
model.save("model/dna_cnn_model.keras")

print("Model & Encoder Saved Successfully!")
