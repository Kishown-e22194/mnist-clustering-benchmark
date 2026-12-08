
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
MODEL_DIR = ROOT / "models" / "kmeans" / "km03"
RESULTS_DIR = ROOT / "results" / "kmeans" / "km03"

K_VALUES = [10, 20, 30, 40, 50, 60, 80, 100]

# Load validation dataset
X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

# Flatten and normalize
X_val = X_val.reshape(len(X_val), -1)
X_val = X_val.astype(np.float32) / 255.0

# Load common PCA model
reference = joblib.load(
    MODEL_DIR / "k_10.joblib"
)

pca = reference["pca"]

# Transform validation dataset once
start = time.perf_counter()

X_pca = pca.transform(X_val)

pca_transform_time = time.perf_counter() - start

all_results = []

print("=" * 70)
print("KM-03: CLUSTER COUNT VALIDATION")
print("=" * 70)

print(f"Validation shape : {X_pca.shape}")

for K in K_VALUES:

    print("\n" + "=" * 70)
    print(f"VALIDATION: K = {K}")
    print("=" * 70)

    # Load trained model
    saved = joblib.load(
        MODEL_DIR / f"k_{K}.joblib"
    )

    model = saved["model"]
    mapping = saved["cluster_mapping"]

    # Predict clusters
    start = time.perf_counter()

    val_clusters = model.predict(X_pca)

    inference_time = time.perf_counter() - start

    # Convert cluster IDs to digit predictions
    y_pred = np.array([
        mapping[c]
        for c in val_clusters
    ])

    # ----------------------------------------
    # Internal clustering metrics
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
    # External clustering metrics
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
    # Recognition metrics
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

    # Individual digit recall
    class_recall = (
        cm.diagonal() / cm.sum(axis=1)
    )

    # Load training results
    with open(
        RESULTS_DIR / f"k_{K}_training.json"
    ) as file:
        training_results = json.load(file)

    # ----------------------------------------
    # Record experimental results
    # ----------------------------------------

    results = {
        "n_clusters": K,
        "pca_components": 50,
        "validation_samples": len(X_pca),

        "training_accuracy_percent": (
            training_results["mapped_training_accuracy"] * 100
        ),

        "validation_accuracy_percent": float(
            accuracy * 100
        ),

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

        "training_time_seconds": (
            training_results["training_time_seconds"]
        ),

        "iterations": training_results["iterations"],

        "pca_transform_time_seconds": pca_transform_time,
        "inference_time_seconds": inference_time,

        "total_prediction_time_seconds": (
            pca_transform_time + inference_time
        ),

        "mapped_class_count": len(
            set(mapping.values())
        ),

        "mapped_classes": sorted(
            set(mapping.values())
        ),

        "clusters_per_digit": (
            training_results["clusters_per_digit"]
        ),

        "class_recall": class_recall.tolist(),
        "confusion_matrix": cm.tolist()
    }

    all_results.append(results)

    # Display results
    for key, value in results.items():

        if key in ["confusion_matrix", "class_recall"]:
            continue

        if isinstance(value, float):
            print(f"{key:<35}: {value:.6f}")
        else:
            print(f"{key:<35}: {value}")

    print("\nCLASS-WISE RECALL")
    print("-" * 70)

    for digit in range(10):

        print(
            f"Digit {digit}: "
            f"{class_recall[digit]*100:.3f}%"
        )

    print("\nCONFUSION MATRIX")
    print("-" * 70)
    print(cm)

    # Save individual results
    with open(
        RESULTS_DIR / f"k_{K}_validation.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

# ----------------------------------------
# Save combined validation results
# ----------------------------------------

with open(
    RESULTS_DIR / "validation_summary.json",
    "w"
) as file:
    json.dump(all_results, file, indent=4)

# Export CSV comparison
csv_results = [
    {
        key: value
        for key, value in result.items()
        if not isinstance(value, (list, dict))
    }
    for result in all_results
]

with open(
    RESULTS_DIR / "cluster_count_comparison.csv",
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
# Final comparison
# ----------------------------------------

print("\n" + "=" * 110)
print("FINAL CLUSTER COUNT COMPARISON")
print("=" * 110)

print(
    f"{'K':<6}"
    f"{'Train Acc %':<14}"
    f"{'Val Acc %':<14}"
    f"{'Silhouette':<14}"
    f"{'DBI':<12}"
    f"{'ARI':<12}"
    f"{'NMI':<12}"
    f"{'F1':<12}"
    f"{'Classes':<8}"
)

for result in all_results:

    print(
        f"{result['n_clusters']:<6}"
        f"{result['training_accuracy_percent']:<14.3f}"
        f"{result['validation_accuracy_percent']:<14.3f}"
        f"{result['silhouette']:<14.6f}"
        f"{result['davies_bouldin']:<12.6f}"
        f"{result['ari']:<12.6f}"
        f"{result['nmi']:<12.6f}"
        f"{result['macro_f1']:<12.6f}"
        f"{result['mapped_class_count']:<8}"
    )

print("=" * 110)
print(f"Results saved to: {RESULTS_DIR}")
print("ALL CLUSTER COUNT VALIDATION EXPERIMENTS COMPLETED")
