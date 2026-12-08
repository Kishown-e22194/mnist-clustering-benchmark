
import json
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn

from sklearn.cluster import MiniBatchKMeans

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


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"

MODEL_DIR = ROOT / "models" / "minibatch_kmeans"

RESULTS_DIR = ROOT / "results" / "minibatch_kmeans"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "mbk01_baseline.joblib"


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

N_CLUSTERS = 10

RANDOM_SEED = 42

N_INIT = 10

MAX_ITER = 300

TOLERANCE = 1e-4

BATCH_SIZE = 1024

MAX_NO_IMPROVEMENT = 10

REASSIGNMENT_RATIO = 0.01

SILHOUETTE_SAMPLE_SIZE = 5000


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("=" * 80)
print("MBK-01: MINI-BATCH K-MEANS BASELINE")
print("=" * 80)

X_train_raw = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val_raw = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

assert X_train_raw.shape == (50000, 28, 28)
assert y_train.shape == (50000,)

assert X_val_raw.shape == (10000, 28, 28)
assert y_val.shape == (10000,)

print(f"Training images   : {X_train_raw.shape}")
print(f"Training labels   : {y_train.shape}")
print(f"Validation images : {X_val_raw.shape}")
print(f"Validation labels : {y_val.shape}")
print(f"Scikit-learn      : {sklearn.__version__}")


# ============================================================
# 4. NORMALIZATION AND FLATTENING
# ============================================================

print("\nPREPROCESSING")

start = time.perf_counter()

X_train = (
    X_train_raw
    .reshape(len(X_train_raw), -1)
    .astype(np.float32)
    / np.float32(255.0)
)

train_preprocessing_time = (
    time.perf_counter() - start
)

start = time.perf_counter()

X_val = (
    X_val_raw
    .reshape(len(X_val_raw), -1)
    .astype(np.float32)
    / np.float32(255.0)
)

val_preprocessing_time = (
    time.perf_counter() - start
)

print(f"Training features   : {X_train.shape}")
print(f"Validation features : {X_val.shape}")
print(f"Data type           : {X_train.dtype}")

print(
    f"Training range      : "
    f"[{X_train.min()}, {X_train.max()}]"
)

print("PCA                 : Disabled")
print("HOG                 : Disabled")


# ============================================================
# 5. CREATE MINI-BATCH K-MEANS MODEL
# ============================================================

model = MiniBatchKMeans(
    n_clusters=N_CLUSTERS,
    init="k-means++",
    n_init=N_INIT,
    max_iter=MAX_ITER,
    batch_size=BATCH_SIZE,
    tol=TOLERANCE,
    max_no_improvement=MAX_NO_IMPROVEMENT,
    reassignment_ratio=REASSIGNMENT_RATIO,
    init_size=None,
    compute_labels=True,
    random_state=RANDOM_SEED,
    verbose=0
)

print("\nMODEL CONFIGURATION")

for key, value in model.get_params().items():
    print(f"{key:25}: {value}")


# ============================================================
# 6. MODEL TRAINING
# ============================================================

print("\nTRAINING MINI-BATCH K-MEANS")

start = time.perf_counter()

model.fit(X_train)

training_time = time.perf_counter() - start

train_clusters = model.labels_

print("Training completed.")
print(f"Training time : {training_time:.6f} s")
print(f"Inertia       : {model.inertia_:.6f}")
print(f"Epochs        : {model.n_iter_}")
print(f"Batch steps   : {model.n_steps_}")


# ============================================================
# 7. TRAINING CLUSTER-TO-DIGIT MAPPING
# ============================================================

print("\nCLUSTER-TO-DIGIT MAPPING")

cluster_mapping = {}

cluster_details = []

empty_training_clusters = []

global_majority_digit = int(
    np.argmax(
        np.bincount(y_train, minlength=10)
    )
)

for cluster_id in range(N_CLUSTERS):

    mask = train_clusters == cluster_id

    cluster_labels = y_train[mask]

    cluster_size = len(cluster_labels)

    if cluster_size == 0:

        # Explicit fallback for an empty training cluster.

        empty_training_clusters.append(cluster_id)

        cluster_mapping[cluster_id] = (
            global_majority_digit
        )

        purity = None

        counts = np.zeros(10, dtype=int)

    else:

        counts = np.bincount(
            cluster_labels,
            minlength=10
        )

        majority_digit = int(np.argmax(counts))

        cluster_mapping[cluster_id] = majority_digit

        purity = float(
            counts[majority_digit] / cluster_size
        )

    cluster_details.append({
        "cluster_id": cluster_id,
        "cluster_size": cluster_size,
        "mapped_digit": cluster_mapping[cluster_id],
        "purity": purity,
        "digit_distribution": counts.tolist()
    })

    purity_text = (
        "N/A"
        if purity is None
        else f"{100 * purity:.3f}%"
    )

    print(
        f"Cluster {cluster_id:2d} "
        f"-> Digit {cluster_mapping[cluster_id]} | "
        f"Size: {cluster_size:5d} | "
        f"Purity: {purity_text}"
    )


# ============================================================
# 8. TRAINING PERFORMANCE
# ============================================================

mapping_array = np.array(
    [
        cluster_mapping[k]
        for k in range(N_CLUSTERS)
    ],
    dtype=np.int64
)

train_predictions = mapping_array[train_clusters]

training_accuracy = accuracy_score(
    y_train,
    train_predictions
)

mapped_classes = sorted(
    set(cluster_mapping.values())
)

clusters_per_digit = np.bincount(
    mapping_array,
    minlength=10
)

training_results = {
    "experiment": "MBK-01",
    "algorithm": "MiniBatchKMeans",
    "training_samples": len(X_train),
    "features": X_train.shape[1],
    "n_clusters": N_CLUSTERS,
    "batch_size": BATCH_SIZE,
    "initialization": "k-means++",
    "n_init": N_INIT,
    "max_iter": MAX_ITER,
    "tolerance": TOLERANCE,
    "max_no_improvement": MAX_NO_IMPROVEMENT,
    "reassignment_ratio": REASSIGNMENT_RATIO,
    "random_seed": RANDOM_SEED,

    "training_accuracy_percent":
        float(training_accuracy * 100),

    "training_inertia":
        float(model.inertia_),

    "training_time_seconds":
        float(training_time),

    "preprocessing_time_seconds":
        float(train_preprocessing_time),

    "epochs":
        int(model.n_iter_),

    "batch_steps":
        int(model.n_steps_),

    "occupied_training_clusters":
        int(len(np.unique(train_clusters))),

    "empty_training_clusters":
        empty_training_clusters,

    "mapped_classes":
        mapped_classes,

    "clusters_per_digit":
        clusters_per_digit.tolist(),

    "cluster_details":
        cluster_details,

    "sklearn_version":
        sklearn.__version__
}

print("\n" + "=" * 80)
print("TRAINING RESULTS")
print("=" * 80)

for key, value in training_results.items():

    if key == "cluster_details":
        continue

    if isinstance(value, float):
        print(f"{key:35}: {value:.6f}")
    else:
        print(f"{key:35}: {value}")


# ============================================================
# 9. SAVE TRAINED MODEL
# ============================================================

artifact = {
    "model": model,
    "cluster_mapping": cluster_mapping,
    "normalization": True,
    "pca": None,
    "use_hog": False,
    "n_features": 784,
    "n_clusters": N_CLUSTERS,
    "batch_size": BATCH_SIZE,
    "random_seed": RANDOM_SEED,
    "preprocessing": "flatten_normalize_float32",
    "sklearn_version": sklearn.__version__
}

joblib.dump(artifact, MODEL_PATH)

with open(
    RESULTS_DIR / "mbk01_training_results.json",
    "w"
) as file:

    json.dump(
        training_results,
        file,
        indent=4
    )

print(f"\nModel saved to: {MODEL_PATH}")


# ============================================================
# 10. VALIDATION PREDICTION
# ============================================================

print("\nVALIDATING MODEL")

start = time.perf_counter()

val_clusters = model.predict(X_val)

inference_time = time.perf_counter() - start

val_predictions = mapping_array[val_clusters]

validation_accuracy = accuracy_score(
    y_val,
    val_predictions
)

macro_precision = precision_score(
    y_val,
    val_predictions,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_val,
    val_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_val,
    val_predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_val,
    val_predictions,
    average="weighted",
    zero_division=0
)


# ============================================================
# 11. CLUSTERING METRICS
# ============================================================

print("\nCALCULATING CLUSTERING METRICS")

occupied_clusters = len(np.unique(val_clusters))

silhouette = None
dbi = None
ch = None

if 2 <= occupied_clusters < len(X_val):

    silhouette = float(
        silhouette_score(
            X_val,
            val_clusters,
            sample_size=SILHOUETTE_SAMPLE_SIZE,
            random_state=RANDOM_SEED
        )
    )

    dbi = float(
        davies_bouldin_score(
            X_val,
            val_clusters
        )
    )

    ch = float(
        calinski_harabasz_score(
            X_val,
            val_clusters
        )
    )

ari = adjusted_rand_score(
    y_val,
    val_clusters
)

nmi = normalized_mutual_info_score(
    y_val,
    val_clusters
)

validation_inertia = -model.score(X_val)


# ============================================================
# 12. CONFUSION MATRIX AND CLASSIFICATION REPORT
# ============================================================

cm = confusion_matrix(
    y_val,
    val_predictions,
    labels=np.arange(10)
)

report = classification_report(
    y_val,
    val_predictions,
    labels=np.arange(10),
    output_dict=True,
    zero_division=0
)

assert isinstance(report, dict)

class_recall = (
    cm.diagonal()
    / np.maximum(cm.sum(axis=1), 1)
)


# ============================================================
# 13. VALIDATION RESULTS
# ============================================================

validation_results = {

    "experiment": "MBK-01",

    "validation_samples":
        len(X_val),

    "n_clusters":
        N_CLUSTERS,

    "batch_size":
        BATCH_SIZE,

    "validation_accuracy_percent":
        float(validation_accuracy * 100),

    "correct_predictions":
        int(np.sum(y_val == val_predictions)),

    "incorrect_predictions":
        int(np.sum(y_val != val_predictions)),

    "macro_precision":
        float(macro_precision),

    "macro_recall":
        float(macro_recall),

    "macro_f1":
        float(macro_f1),

    "weighted_f1":
        float(weighted_f1),

    "silhouette":
        silhouette,

    "davies_bouldin":
        dbi,

    "calinski_harabasz":
        ch,

    "ari":
        float(ari),

    "nmi":
        float(nmi),

    "validation_inertia":
        float(validation_inertia),

    "inference_time_seconds":
        float(inference_time),

    "preprocessing_time_seconds":
        float(val_preprocessing_time),

    "batch_average_time_ms":
        float(
            inference_time / len(X_val) * 1000
        ),

    "occupied_validation_clusters":
        int(occupied_clusters),

    "model_file_size_bytes":
        MODEL_PATH.stat().st_size,

    "class_recall":
        class_recall.tolist(),

    "confusion_matrix":
        cm.tolist(),

    "classification_report":
        report
}

print("\n" + "=" * 80)
print("VALIDATION RESULTS")
print("=" * 80)

for key, value in validation_results.items():

    if key in [
        "confusion_matrix",
        "classification_report",
        "class_recall"
    ]:
        continue

    if isinstance(value, float):
        print(f"{key:35}: {value:.6f}")
    else:
        print(f"{key:35}: {value}")


# ============================================================
# 14. DETAILED CLASSIFICATION REPORT
# ============================================================

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_val,
        val_predictions,
        labels=np.arange(10),
        digits=6,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")

print(cm)

print("\nCLASS-WISE RECALL")

for digit in range(10):

    print(
        f"Digit {digit}: "
        f"{class_recall[digit] * 100:.3f}%"
    )


# ============================================================
# 15. SAVE VALIDATION RESULTS
# ============================================================

with open(
    RESULTS_DIR / "mbk01_validation_results.json",
    "w"
) as file:

    json.dump(
        validation_results,
        file,
        indent=4
    )

np.save(
    RESULTS_DIR / "mbk01_confusion_matrix.npy",
    cm
)


# ============================================================
# 16. COMPLETION
# ============================================================

print("\n" + "=" * 80)
print("MBK-01 BASELINE COMPLETED")
print("=" * 80)

print(f"Model saved to   : {MODEL_PATH}")
print(f"Results saved to : {RESULTS_DIR}")

print("\nNo test data accessed.")
print("No PCA applied.")
print("No HOG applied.")
print("No digit labels used during model fitting.")
