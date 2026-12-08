
from pathlib import Path

import numpy as np
import joblib
import json
import csv
import time
import hashlib

from skimage.feature import hog

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    confusion_matrix,
    classification_report
)

# ========================================
# 1. Project directories
# ========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"

MODEL_PATH = (
    ROOT / "models" / "kmeans" / "km07"
    / "final_kmeans.joblib"
)

RESULTS_DIR = ROOT / "results" / "kmeans" / "km08"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ========================================
# 2. Load frozen model
# ========================================

saved = joblib.load(MODEL_PATH)

model = saved["model"]
pca = saved["pca"]
mapping = saved["cluster_mapping"]
hog_params = saved["hog_params"]

K = model.n_clusters
SEED = saved["random_seed"]

selection = saved["selection_metrics"]

# Verify that the selected model is loaded
assert K == 100
assert saved["n_features"] == 100
assert pca is not None
assert pca.n_components_ == 100
assert set(mapping.keys()) == set(range(K))

# Model integrity fingerprint
model_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

# ========================================
# 3. Load official test dataset
# ========================================

X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

assert X_test.shape == (10000, 28, 28)
assert y_test.shape == (10000,)

print("=" * 80)
print("KM-08: FINAL K-MEANS TEST EVALUATION")
print("=" * 80)

print(f"Test images       : {X_test.shape}")
print(f"Test labels       : {y_test.shape}")
print(f"Clusters          : {K}")
print(f"PCA components    : {pca.n_components_}")
print(f"Random seed       : {SEED}")
print(f"Initialization    : {model.init}")
print(f"n_init            : {model.n_init}")
print(f"max_iter          : {model.max_iter}")
print(f"Tolerance         : {model.tol}")
print(f"Model SHA-256     : {model_hash}")

# ========================================
# 4. Normalize test images
# ========================================

start = time.perf_counter()

X_normalized = X_test.astype(np.float32) / 255.0

normalization_time = time.perf_counter() - start

# ========================================
# 5. HOG feature extraction
# ========================================

print("\nEXTRACTING TEST HOG FEATURES")

X_hog = np.empty(
    (len(X_test), pca.n_features_in_),
    dtype=np.float32
)

start = time.perf_counter()

for i, image in enumerate(X_normalized):

    X_hog[i] = hog(
        image,
        **hog_params
    )

    if (i + 1) % 1000 == 0:

        print(
            f"{i + 1}/{len(X_test)} completed"
        )

hog_time = time.perf_counter() - start

# ========================================
# 6. Apply frozen PCA transformation
# ========================================

start = time.perf_counter()

X_pca = pca.transform(X_hog)

pca_time = time.perf_counter() - start

# ========================================
# 7. Predict clusters and digits
# ========================================

start = time.perf_counter()

test_clusters = model.predict(X_pca)

cluster_prediction_time = (
    time.perf_counter() - start
)

mapping_array = np.array([
    mapping[c] for c in range(K)
], dtype=np.int64)

start = time.perf_counter()

y_pred = mapping_array[test_clusters]

mapping_time = time.perf_counter() - start

total_prediction_time = (
    normalization_time
    + hog_time
    + pca_time
    + cluster_prediction_time
    + mapping_time
)

# ========================================
# 8. Recognition performance
# ========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

correct = int(np.sum(y_test == y_pred))
incorrect = int(np.sum(y_test != y_pred))

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(10)
)

class_recall = (
    cm.diagonal() / cm.sum(axis=1)
)

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(10),
    output_dict=True,
    zero_division=0
)

assert isinstance(report, dict)

# ========================================
# 9. Internal clustering evaluation
# ========================================

print("\nCALCULATING CLUSTERING METRICS")

silhouette = silhouette_score(
    X_pca,
    test_clusters,
    sample_size=5000,
    random_state=42
)

dbi = davies_bouldin_score(
    X_pca,
    test_clusters
)

ch = calinski_harabasz_score(
    X_pca,
    test_clusters
)

test_inertia = -model.score(X_pca)

# ========================================
# 10. External clustering evaluation
# ========================================

ari = adjusted_rand_score(
    y_test,
    test_clusters
)

nmi = normalized_mutual_info_score(
    y_test,
    test_clusters
)

# ========================================
# 11. Cluster-level analysis
# ========================================

cluster_details = []

for cluster_id in range(K):

    mask = test_clusters == cluster_id
    labels = y_test[mask]

    counts = np.bincount(
        labels,
        minlength=10
    )

    samples = int(mask.sum())

    mapped_digit = int(mapping[cluster_id])

    if samples > 0:

        # Diagnostic purity using test labels
        purity = float(counts.max() / samples)

        # Accuracy using frozen training mapping
        mapped_accuracy = float(
            counts[mapped_digit] / samples
        )

    else:

        purity = None
        mapped_accuracy = None

    cluster_details.append({
        "cluster_id": cluster_id,
        "test_samples": samples,
        "mapped_digit": mapped_digit,
        "purity": purity,
        "mapped_accuracy": mapped_accuracy,
        "digit_distribution": counts.tolist()
    })

occupied_clusters = int(
    len(np.unique(test_clusters))
)

# Test labels are used only for evaluation.
# The original cluster mapping is unchanged.

# ========================================
# 12. Single-image inference latency
# ========================================

def predict_single(image):

    normalized = image.astype(
        np.float32
    ) / 255.0

    features = hog(
        normalized,
        **hog_params
    )

    features = np.asarray(
        features,
        dtype=np.float32
    ).reshape(1, -1)

    reduced = pca.transform(features)

    cluster = int(
        model.predict(reduced)[0]
    )

    return mapping[cluster]


# Warm up the prediction pipeline
for image in X_test[:20]:
    predict_single(image)

# Select reproducible benchmark samples
rng = np.random.default_rng(SEED)

latency_indices = rng.choice(
    len(X_test),
    size=200,
    replace=False
)

latencies = []

for index in latency_indices:

    start = time.perf_counter()

    prediction = predict_single(
        X_test[index]
    )

    elapsed = time.perf_counter() - start

    latencies.append(elapsed * 1000)

latencies = np.array(latencies)

# ========================================
# 13. Model storage analysis
# ========================================

model_size_bytes = MODEL_PATH.stat().st_size

centroid_bytes = model.cluster_centers_.nbytes

pca_components_bytes = pca.components_.nbytes
pca_mean_bytes = pca.mean_.nbytes

# ========================================
# 14. Final results
# ========================================

results = {
    "experiment": "KM-08",

    "test_samples": len(X_test),
    "n_clusters": K,
    "pca_components": int(pca.n_components_),

    "pca_explained_variance_percent": float(
        pca.explained_variance_ratio_.sum() * 100
    ),

    "training_accuracy_percent": (
        selection["training_accuracy_percent"]
    ),

    "validation_accuracy_percent": (
        selection["validation_accuracy_percent"]
    ),

    "test_accuracy_percent": float(
        accuracy * 100
    ),

    "test_error_percent": float(
        (1 - accuracy) * 100
    ),

    "correct_predictions": correct,
    "incorrect_predictions": incorrect,

    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1": float(f1),
    "weighted_f1": float(weighted_f1),

    "silhouette": float(silhouette),
    "davies_bouldin": float(dbi),
    "calinski_harabasz": float(ch),

    "ari": float(ari),
    "nmi": float(nmi),

    "training_inertia": float(model.inertia_),
    "test_inertia": float(test_inertia),

    "training_time_seconds": (
        selection["training_time_seconds"]
    ),

    "total_fitting_time_seconds": (
        selection["total_fitting_time_seconds"]
    ),

    "normalization_time_seconds": (
        normalization_time
    ),

    "hog_time_seconds": hog_time,
    "pca_transform_time_seconds": pca_time,

    "cluster_prediction_time_seconds": (
        cluster_prediction_time
    ),

    "mapping_time_seconds": mapping_time,

    "total_prediction_time_seconds": (
        total_prediction_time
    ),

    "batch_average_time_ms": (
        total_prediction_time * 1000 / len(X_test)
    ),

    "throughput_images_per_second": (
        len(X_test) / total_prediction_time
    ),

    "single_image_latency_mean_ms": float(
        np.mean(latencies)
    ),

    "single_image_latency_std_ms": float(
        np.std(latencies, ddof=1)
    ),

    "single_image_latency_median_ms": float(
        np.median(latencies)
    ),

    "single_image_latency_p95_ms": float(
        np.percentile(latencies, 95)
    ),

    "single_image_latency_min_ms": float(
        np.min(latencies)
    ),

    "single_image_latency_max_ms": float(
        np.max(latencies)
    ),

    "model_file_size_bytes": model_size_bytes,

    "model_file_size_kib": (
        model_size_bytes / 1024
    ),

    "centroid_parameters": int(
        model.cluster_centers_.size
    ),

    "centroid_memory_kib": (
        centroid_bytes / 1024
    ),

    "pca_components_memory_kib": (
        pca_components_bytes / 1024
    ),

    "pca_mean_memory_kib": (
        pca_mean_bytes / 1024
    ),

    "occupied_test_clusters": occupied_clusters,

    "mapped_classes": sorted(
        set(mapping.values())
    ),

    "class_recall": class_recall.tolist(),

    "confusion_matrix": cm.tolist(),

    "model_sha256": model_hash
}

# ========================================
# 15. Save numerical results
# ========================================

with open(
    RESULTS_DIR / "final_test_results.json",
    "w"
) as file:

    json.dump(results, file, indent=4)

with open(
    RESULTS_DIR / "classification_report.json",
    "w"
) as file:

    json.dump(report, file, indent=4)

with open(
    RESULTS_DIR / "cluster_analysis.json",
    "w"
) as file:

    json.dump(cluster_details, file, indent=4)

# Classification report CSV
with open(
    RESULTS_DIR / "classification_report.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "digit",
        "precision",
        "recall",
        "f1_score",
        "support"
    ])

    for digit in range(10):

        row = report[str(digit)]

        assert isinstance(row, dict)

        writer.writerow([
            digit,
            row["precision"],
            row["recall"],
            row["f1-score"],
            row["support"]
        ])
        
# Save feature vectors and predictions
# for the separate visualization script

np.savez_compressed(
    RESULTS_DIR / "test_predictions.npz",

    y_true=y_test,
    y_pred=y_pred,

    clusters=test_clusters,

    X_hog=X_hog,
    X_pca=X_pca,

    confusion_matrix=cm,

    single_image_latencies_ms=latencies
)

np.savetxt(
    RESULTS_DIR / "confusion_matrix.csv",
    cm,
    fmt="%d",
    delimiter=","
)

# ========================================
# 16. Display final results
# ========================================

print("\n" + "=" * 80)
print("FINAL TEST PERFORMANCE")
print("=" * 80)

for key, value in results.items():

    if key in [
        "confusion_matrix",
        "class_recall"
    ]:
        continue

    if isinstance(value, float):

        print(f"{key:<40}: {value:.6f}")

    else:

        print(f"{key:<40}: {value}")

print("\n" + "=" * 80)
print("CLASSIFICATION REPORT")
print("=" * 80)

print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(10),
        digits=6,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASS-WISE RECALL")

for digit, value in enumerate(class_recall):

    print(f"Digit {digit}: {value * 100:.3f}%")

# Verify that model file remains unchanged
assert hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest() == model_hash

print("\n" + "=" * 80)
print("KM-08 FINAL TEST EVALUATION COMPLETED")
print("=" * 80)

print(f"Results saved to: {RESULTS_DIR}")
print("No model retraining performed.")
print("No PCA refitting performed.")
print("No cluster mapping modification performed.")
