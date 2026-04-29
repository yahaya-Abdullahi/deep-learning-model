# =========================================================
# STABILITY-AWARE IDS WITH BASELINES (FAST VERSION)
# =========================================================

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

# =========================================================
# CONFIG
# =========================================================
np.random.seed(42)
tf.random.set_seed(42)

RESULTS_DIR = "baseline_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

SAMPLE_SIZE = 200000
RUN_SPLITS = 5
RUN_REPEATS = 5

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

X = df.drop("Label", axis=1)
y = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1).values

X = MinMaxScaler().fit_transform(X)

# Sample for speed
idx = np.random.choice(len(X), SAMPLE_SIZE, replace=False)
X = X[idx]
y = y[idx]

print("Dataset shape:", X.shape)

# =========================================================
# METRIC FUNCTION
# =========================================================
def compute_fpr(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return fp / (fp + tn + 1e-10)

# =========================================================
# MODELS
# =========================================================
def basic_dnn(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy')
    return model

def improved_dnn(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(32, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy')
    return model

# =========================================================
# TRAIN LOOP
# =========================================================
rkf = RepeatedStratifiedKFold(n_splits=RUN_SPLITS, n_repeats=RUN_REPEATS)

results = {
    "RF": [],
    "XGB": [],
    "Basic_DNN": [],
    "Proposed_DNN": []
}

early_stop = EarlyStopping(monitor='loss', patience=2)

print("\nRunning experiments...")

for i, (train_idx, test_idx) in enumerate(rkf.split(X, y)):
    print(f"Run {i+1}/25")

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # ---------------- RF ----------------
    rf = RandomForestClassifier(n_estimators=50)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    results["RF"].append(compute_fpr(y_test, y_pred))

    # ---------------- XGB ----------------
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    y_pred = xgb.predict(X_test)
    results["XGB"].append(compute_fpr(y_test, y_pred))

    # ---------------- BASIC DNN ----------------
    model = basic_dnn(X.shape[1])
    model.fit(X_train, y_train, epochs=10, batch_size=128, verbose=0)
    y_pred = (model.predict(X_test, verbose=0) > 0.5).astype(int).flatten()
    results["Basic_DNN"].append(compute_fpr(y_test, y_pred))

    # ---------------- PROPOSED ----------------
    model = improved_dnn(X.shape[1])
    model.fit(X_train, y_train, epochs=20, batch_size=128,
              verbose=0, callbacks=[early_stop])
    y_pred = (model.predict(X_test, verbose=0) > 0.5).astype(int).flatten()
    results["Proposed_DNN"].append(compute_fpr(y_test, y_pred))

# =========================================================
# RESULTS SUMMARY
# =========================================================
summary = []

for model in results:
    arr = np.array(results[model])
    mean = arr.mean()
    cv = arr.std() / mean
    summary.append([model, mean, cv])

df_summary = pd.DataFrame(summary, columns=["Model", "Mean_FPR", "CV"])
df_summary.to_csv(f"{RESULTS_DIR}/baseline_summary.csv", index=False)

print("\n===== FINAL RESULTS =====")
print(df_summary)

# =========================================================
# PLOT
# =========================================================
plt.figure()
sns.boxplot(data=pd.DataFrame(results))
plt.title("FPR Stability Comparison")
plt.savefig(f"{RESULTS_DIR}/comparison_boxplot.png")
plt.close()

print("\n✅ DONE")