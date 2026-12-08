
from pathlib import Path
import numpy as np
import joblib
import time
import json
import csv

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
MODEL_DIR = ROOT / "models" / "kmeans" / "km02"
RESULTS_DIR = ROOT / "results" / "kmeans" / "km02"

PCA_COMPONENTS = [10, 25, 50, 75, 100, 150, 200]

# Load validation dataset
X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

# Flatten and normalize
X_val = X_val.reshape(len(X_val), -1)
X_val = X_val.astype(np.float32) / 255.0

all_results = []

print("=" * 70)
print("KM-02: PCA K-MEANS VALIDATION")
print("=" * 70)

for n_components in PCA_COMPONENTS:

    print("\n" + "=" * 70)
    print(f"VALIDATION: PCA = {n_components}")
    print("=" * 70)

    # ----------------------------------------
    # 1. Load trained model
    # ----------------------------------------

    saved = joblib.load(
        MODEL_DIR / f"pca_{n_components}.joblib"
    )

    model = saved["model"]
    pca = saved["pca"]
    mapping = saved["cluster_mapping"]

    # ----------------------------------------
    # 2. Transform validation data
    # ----------------------------------------

    start = time.perf_counter()

    X_pca = pca.transform(X_val)

    pca_transform_time = time.perf_counter() - start

    # ----------------------------------------
    # 3. Predict validation clusters
    # ----------------------------------------

    start = time.perf_counter()

    val_clusters = model.predict(X_pca)

    inference_time = time.perf_counter() - start

    y_pred = np.array([
        mapping[c]
        for c in val_clusters
    ])

    # ----------------------------------------
    # 4. Internal clustering metrics
    # ----------------------------------------

    silhouette = silhouette_score(
        X_pca,
        val_clusters,
        sample_size=5000,
        random_state=42
    )

    dbi = davies_bouldin_score(
        X_pca,
        val_clusters
    )

    ch_score = calinski_harabasz_score(
        X_pca,
        val_clusters
    )

    validation_inertia = -model.score(X_pca)

    # ----------------------------------------
    # 5. External clustering metrics
    # ----------------------------------------

    ari = adjusted_rand_score(
        y_val,
        val_clusters
    )

    nmi = normalized_mutual_info_score(
        y_val,
        val_clusters
    )

    # ----------------------------------------
    # 6. Digit recognition metrics
    # ----------------------------------------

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

    # Load corresponding training results
    with open(
        RESULTS_DIR / f"pca_{n_components}_training.json"
    ) as file:
        training_results = json.load(file)

    # ----------------------------------------
    # 7. Record results
    # ----------------------------------------

    results = {
        "pca_components": n_components,
        "explained_variance_percent": (
            training_results["explained_variance"] * 100
        ),
        "training_accuracy_percent": (
            training_results["mapped_training_accuracy"] * 100
        ),
        "validation_accuracy_percent": float(accuracy * 100),
        "silhouette": float(silhouette),
        "davies_bouldin": float(dbi),
        "calinski_harabasz": float(ch_score),
        "ari": float(ari),
        "nmi": float(nmi),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "training_inertia": training_results["inertia"],
        "validation_inertia": float(validation_inertia),
        "pca_time_seconds": training_results["pca_time_seconds"],
        "training_time_seconds": (
            training_results["training_time_seconds"]
        ),
        "total_fitting_time_seconds": (
            training_results["total_time_seconds"]
        ),
        "iterations": training_results["iterations"],
        "pca_transform_time_seconds": pca_transform_time,
        "inference_time_seconds": inference_time,
        "total_prediction_time_seconds": (
            pca_transform_time + inference_time
        ),
        "confusion_matrix": cm.tolist()
    }

    all_results.append(results)

    # Display results
    for key, value in results.items():

        if key == "confusion_matrix":
            continue

        if isinstance(value, float):
            print(f"{key:<35}: {value:.6f}")
        else:
            print(f"{key:<35}: {value}")

    print("\nCONFUSION MATRIX")
    print(cm)

    # Save individual validation results
    with open(
        RESULTS_DIR / f"pca_{n_components}_validation.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

# ----------------------------------------
# 8. Save combined results
# ----------------------------------------

with open(
    RESULTS_DIR / "validation_summary.json",
    "w"
) as file:
    json.dump(all_results, file, indent=4)

# Export CSV comparison table
csv_results = [
    {
        key: value
        for key, value in result.items()
        if key != "confusion_matrix"
    }
    for result in all_results
]

with open(
    RESULTS_DIR / "pca_comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(csv_results[0].keys())
    )

    writer.writeheader()
    writer.writerows(csv_results)

# ----------------------------------------
# 9. Display final comparison
# ----------------------------------------

print("\n" + "=" * 95)
print("FINAL PCA COMPARISON")
print("=" * 95)

print(
    f"{'PCA':<8}"
    f"{'Variance %':<14}"
    f"{'Train Acc %':<14}"
    f"{'Val Acc %':<14}"
    f"{'Silhouette':<14}"
    f"{'ARI':<12}"
    f"{'NMI':<12}"
)

for result in all_results:

    print(
        f"{result['pca_components']:<8}"
        f"{result['explained_variance_percent']:<14.3f}"
        f"{result['training_accuracy_percent']:<14.3f}"
        f"{result['validation_accuracy_percent']:<14.3f}"
        f"{result['silhouette']:<14.6f}"
        f"{result['ari']:<12.6f}"
        f"{result['nmi']:<12.6f}"
    )

print("=" * 95)
print(f"Results saved to: {RESULTS_DIR}")
print("ALL PCA VALIDATION EXPERIMENTS COMPLETED")
