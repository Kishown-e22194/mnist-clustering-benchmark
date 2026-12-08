from pathlib import Path
import numpy as np
import joblib
import time
import json

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Project directories
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"
MODEL_DIR = ROOT / "models" / "kmeans"
RESULTS_DIR = ROOT / "results" / "kmeans"

print("=" * 65)
print("KM-01: BASELINE K-MEANS VALIDATION")
print("=" * 65)

# Load trained model
saved_model = joblib.load(
    MODEL_DIR / "km01_baseline.joblib"
)

model = saved_model["model"]
cluster_mapping = saved_model["cluster_mapping"]

# Load validation dataset
X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

# Apply same preprocessing
X_val = X_val.reshape(len(X_val), -1)
X_val = X_val.astype(np.float32) / 255.0

# Predict validation clusters
start_time = time.perf_counter()

val_clusters = model.predict(X_val)

inference_time = time.perf_counter() - start_time

# Convert clusters into digit predictions
y_pred = np.array([
    cluster_mapping[c] for c in val_clusters
])

# Internal clustering metrics
silhouette = silhouette_score(
    X_val,
    val_clusters,
    sample_size=5000,
    random_state=42
)

dbi = davies_bouldin_score(
    X_val,
    val_clusters
)

ch_score = calinski_harabasz_score(
    X_val,
    val_clusters
)

# External clustering metrics
ari = adjusted_rand_score(
    y_val,
    val_clusters
)

nmi = normalized_mutual_info_score(
    y_val,
    val_clusters
)

# Digit recognition metrics
accuracy = accuracy_score(y_val, y_pred)

precision = precision_score(
    y_val,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_val,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_val,
    y_pred,
    average="macro",
    zero_division=0
)

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=np.arange(10)
)

# Calculate validation inertia
validation_inertia = -model.score(X_val)

# Display results
print(f"\nValidation shape : {X_val.shape}")

print("\nINTERNAL CLUSTERING METRICS")
print("-" * 65)

print(f"Silhouette score        : {silhouette:.6f}")
print(f"Davies-Bouldin Index    : {dbi:.6f}")
print(f"Calinski-Harabasz Index : {ch_score:.6f}")
print(f"Validation inertia      : {validation_inertia:.4f}")

print("\nEXTERNAL CLUSTERING METRICS")
print("-" * 65)

print(f"Adjusted Rand Index     : {ari:.6f}")
print(f"Normalized Mutual Info  : {nmi:.6f}")

print("\nDIGIT RECOGNITION METRICS")
print("-" * 65)

print(f"Accuracy                : {accuracy * 100:.3f}%")
print(f"Macro precision         : {precision:.6f}")
print(f"Macro recall            : {recall:.6f}")
print(f"Macro F1-score          : {f1:.6f}")

print("\nCOMPUTATIONAL PERFORMANCE")
print("-" * 65)

print(f"Total inference time    : {inference_time:.6f} s")
print(
    f"Time per image          : "
    f"{inference_time / len(X_val) * 1000:.6f} ms"
)

print("\nCONFUSION MATRIX")
print("-" * 65)
print(cm)

# Save validation results
results = {
    "experiment": "KM-01",
    "validation_samples": len(X_val),
    "silhouette_sample_size": 5000,
    "silhouette": float(silhouette),
    "davies_bouldin": float(dbi),
    "calinski_harabasz": float(ch_score),
    "validation_inertia": float(validation_inertia),
    "ari": float(ari),
    "nmi": float(nmi),
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1": float(f1),
    "inference_time_seconds": inference_time,
    "confusion_matrix": cm.tolist()
}

with open(
    RESULTS_DIR / "km01_validation_results.json", "w"
) as file:
    json.dump(results, file, indent=4)

print("\n" + "=" * 65)
print("VALIDATION COMPLETED")
print("=" * 65)