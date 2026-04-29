# =========================================================
# IMPROVED STABILITY IDS (FAST + LOW CV)
# =========================================================

import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# =========================================================
# CONFIG (OPTIMIZED)
# =========================================================
np.random.seed(42)
tf.random.set_seed(42)

RESULTS_DIR = r"C:\Users\DELL\Desktop\RESULTS_IMPROVED"
os.makedirs(RESULTS_DIR, exist_ok=True)

SAMPLE_SIZE = 200000      # 🔥 key speed improvement
RUN_SPLITS = 5
RUN_REPEATS = 5           # total = 25 runs
EPOCHS = 20               # with early stopping

# =========================================================
# LOAD DATA
# =========================================================
print("Loading dataset...")

files = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv"
]

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

df.columns = df.columns.str.strip()
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# =========================================================
# FEATURES
# =========================================================
X = df.drop("Label", axis=1)
y = df["Label"]

# Binary
y = y.apply(lambda x: 0 if x == "BENIGN" else 1).values

X = MinMaxScaler().fit_transform(X)

# 🔥 SAMPLE REDUCTION
idx = np.random.choice(len(X), SAMPLE_SIZE, replace=False)
X = X[idx]
y = y[idx]

print("Using shape:", X.shape)

# =========================================================
# MODEL (STABILITY IMPROVED)
# =========================================================
def build_model(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation='relu'),
        Dropout(0.5),  # 🔥 stronger regularization
        Dense(32, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=Adam(0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

# =========================================================
# METRICS
# =========================================================
def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn + 1e-10)

    return (
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred, zero_division=0),
        recall_score(y_true, y_pred, zero_division=0),
        f1_score(y_true, y_pred, zero_division=0),
        fpr
    )

# =========================================================
# TRAIN
# =========================================================
rkf = RepeatedStratifiedKFold(n_splits=RUN_SPLITS, n_repeats=RUN_REPEATS)

results = []

early_stop = EarlyStopping(
    monitor='loss',
    patience=3,
    restore_best_weights=True
)

print("\nRunning optimized experiment...")

for i, (train_idx, test_idx) in enumerate(rkf.split(X, y)):
    print(f"Run {i+1}/25")

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = build_model(X.shape[1])

    model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=128,   # 🔥 faster
        verbose=0,
        callbacks=[early_stop]
    )

    y_pred = (model.predict(X_test, verbose=0) > 0.5).astype(int).flatten()

    results.append(compute_metrics(y_test, y_pred))

# =========================================================
# RESULTS
# =========================================================
df_res = pd.DataFrame(results, columns=["Acc","Prec","Rec","F1","FPR"])
df_res.to_csv(f"{RESULTS_DIR}/results.csv", index=False)

mean_fpr = df_res["FPR"].mean()
cv = df_res["FPR"].std() / mean_fpr

print("\n===== IMPROVED RESULTS =====")
print("Mean FPR:", mean_fpr)
print("CV:", cv)

# =========================================================
# PLOTS
# =========================================================
plt.figure()
sns.histplot(df_res["FPR"], kde=True)
plt.savefig(f"{RESULTS_DIR}/fpr_dist.png")
plt.close()

plt.figure()
plt.plot(df_res["FPR"])
plt.savefig(f"{RESULTS_DIR}/fpr_runs.png")
plt.close()

plt.figure()
sns.boxplot(y=df_res["FPR"])
plt.savefig(f"{RESULTS_DIR}/fpr_box.png")
plt.close()

print("\n✅ DONE (FAST + STABLE)")