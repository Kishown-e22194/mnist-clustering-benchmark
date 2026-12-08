
import csv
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

BASE_MODEL_PATH = (
    ROOT
    / "models"
    / "minibatch_kmeans"
    / "mbk02"
    / "pca_50.joblib"
)

BASE_RESULTS_PATH = (
    ROOT
    / "results"
    / "minibatch_kmeans"
    / "mbk02"
    / "pca_50_results.json"
)

MODEL_DIR = (
    ROOT
    / "models"
    / "minibatch_kmeans"
    / "mbk03"
)

RESULTS_DIR = (
    ROOT
    / "results"
    / "minibatch_kmeans"
    / "mbk03"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

CLUSTER_COUNTS = [
    10, 20, 30, 40, 50, 60, 80, 100
]

PCA_COMPONENTS = 50

BATCH_SIZE = 1024
N_INIT = 10
MAX_ITER = 300

TOLERANCE = 1e-4

MAX_NO_IMPROVEMENT = 10
REASSIGNMENT_RATIO = 0.01

RANDOM_SEED = 42

SILHOUETTE_SAMPLE_SIZE = 5000


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("=" * 90)
print("MBK-03: EFFECT OF NUMBER OF CLUSTERS")
print("=" * 90)

X_train_raw = np.load(
    DATA_DIR / "X_train.npy"
)

y_train = np.load(
    DATA_DIR / "y_train.npy"
)

X_val_raw = np.load(
    DATA_DIR / "X_val.npy"
)

y_val = np.load(
    DATA_DIR / "y_val.npy"
)

assert X_train_raw.shape == (50000, 28, 28)
assert X_val_raw.shape == (10000, 28, 28)

assert y_train.shape == (50000,)
assert y_val.shape == (10000,)

print(f"Training images   : {X_train_raw.shape}")
print(f"Validation images : {X_val_raw.shape}")
print(f"Scikit-learn      : {sklearn.__version__}")


# ============================================================
# 4. NORMALIZATION AND FLATTENING
# ============================================================

start = time.perf_counter()

X_train = (
    X_train_raw
    .reshape(len(X_train_raw), -1)
    .astype(np.float32)
    / np.float32(255.0)
)

train_normalization_time = (
    time.perf_counter() - start
)

start = time.perf_counter()

X_val = (
    X_val_raw
    .reshape(len(X_val_raw), -1)
    .astype(np.float32)
    / np.float32(255.0)
)

val_normalization_time = (
    time.perf_counter() - start
)

print("\nNORMALIZATION COMPLETED")

print(f"Training shape   : {X_train.shape}")
print(f"Validation shape : {X_val.shape}")


# ============================================================
# 5. LOAD PREVIOUSLY FITTED PCA
# ============================================================

print("\nLOADING FITTED PCA MODEL")

base_artifact = joblib.load(
    BASE_MODEL_PATH
)

pca = base_artifact["pca"]

assert pca.n_components_ == PCA_COMPONENTS

assert base_artifact["model"].n_clusters == 10

assert (
    base_artifact["model"].batch_size
    == BATCH_SIZE
)

explained_variance = float(
    pca.explained_variance_ratio_.sum() * 100
)

print(f"PCA components     : {pca.n_components_}")

print(
    f"Explained variance : "
    f"{explained_variance:.6f}%"
)

print("Existing PCA transformation reused.")
print("No PCA refitting performed.")


# ============================================================
# 6. TRANSFORM FEATURES
# ============================================================

start = time.perf_counter()

X_train_pca = np.ascontiguousarray(
    pca.transform(X_train),
    dtype=np.float32
)

train_pca_transform_time = (
    time.perf_counter() - start
)

start = time.perf_counter()

X_val_pca = np.ascontiguousarray(
    pca.transform(X_val),
    dtype=np.float32
)

val_pca_transform_time = (
    time.perf_counter() - start
)

assert X_train_pca.shape == (50000, 50)
assert X_val_pca.shape == (10000, 50)

print("\nPCA TRANSFORMATION COMPLETED")

print(
    f"Training features      : "
    f"{X_train_pca.shape}"
)

print(
    f"Validation features    : "
    f"{X_val_pca.shape}"
)

print(
    f"Training transform time: "
    f"{train_pca_transform_time:.6f} s"
)

print(
    f"Validation transform   : "
    f"{val_pca_transform_time:.6f} s"
)

print(
    f"Training feature memory: "
    f"{X_train_pca.nbytes / 1024**2:.6f} MiB"
)

# Release original arrays

del X_train
del X_val
del X_train_raw
del X_val_raw


# ============================================================
# 7. REUSE K = 10 REFERENCE RESULTS
# ============================================================

with open(
    BASE_RESULTS_PATH,
    encoding="utf-8"
) as file:

    baseline = json.load(file)

baseline["source_experiment"] = (
    baseline["experiment"]
)

baseline["experiment"] = "MBK-03-K-10"

baseline["n_clusters"] = 10
baseline["batch_size"] = BATCH_SIZE
baseline["reused_model"] = True

baseline["model_path"] = str(
    BASE_MODEL_PATH
)

# Retain earlier measured fitting time.

reference_pca_fitting_time = (
    baseline["pca_fitting_time_seconds"]
)

baseline["reference_pca_fitting_time_seconds"] = (
    reference_pca_fitting_time
)

baseline["centroid_parameters"] = (
    10 * PCA_COMPONENTS
)

baseline["equivalent_dataset_passes"] = (
    baseline["batch_steps"]
    * BATCH_SIZE
    / len(X_train_pca)
)

all_results = [baseline]

print("\nREUSED REFERENCE CONFIGURATION")

print(
    f"Validation accuracy : "
    f"{baseline['validation_accuracy_percent']:.3f}%"
)

print(
    f"Training time       : "
    f"{baseline['training_time_seconds']:.6f} s"
)

print(
    f"Mapped classes      : "
    f"{baseline['mapped_classes']}"
)

with open(
    RESULTS_DIR / "k_10_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        baseline,
        file,
        indent=4
    )


# ============================================================
# 8. CLUSTER-TO-DIGIT MAPPING
# ============================================================

def create_mapping(clusters, labels, k):

    mapping = {}
    details = []
    empty_clusters = []

    global_majority = int(
        np.argmax(
            np.bincount(
                labels,
                minlength=10
            )
        )
    )

    for cluster_id in range(k):

        mask = clusters == cluster_id

        assigned_labels = labels[mask]

        cluster_size = len(
            assigned_labels
        )

        counts = np.bincount(
            assigned_labels,
            minlength=10
        )

        if cluster_size == 0:

            empty_clusters.append(
                cluster_id
            )

            mapped_digit = global_majority
            purity = None

        else:

            mapped_digit = int(
                np.argmax(counts)
            )

            purity = float(
                counts[mapped_digit]
                / cluster_size
            )

        mapping[cluster_id] = (
            mapped_digit
        )

        details.append({
            "cluster_id": cluster_id,
            "cluster_size": cluster_size,
            "mapped_digit": mapped_digit,
            "purity": purity,
            "digit_distribution": counts.tolist()
        })

    return mapping, details, empty_clusters


# ============================================================
# 9. CLUSTER COUNT EXPERIMENTS
# ============================================================

for k in CLUSTER_COUNTS:

    if k == 10:

        # Already completed in MBK-02.

        continue

    print("\n" + "=" * 90)
    print(f"EXPERIMENT: K = {k}")
    print("=" * 90)

    # --------------------------------------------------------
    # 9.1 MODEL CONFIGURATION
    # --------------------------------------------------------

    model = MiniBatchKMeans(
        n_clusters=k,
        batch_size=BATCH_SIZE,
        init="k-means++",
        n_init=N_INIT,
        max_iter=MAX_ITER,
        tol=TOLERANCE,
        max_no_improvement=MAX_NO_IMPROVEMENT,
        reassignment_ratio=REASSIGNMENT_RATIO,
        init_size=None,
        compute_labels=True,
        random_state=RANDOM_SEED,
        verbose=0
    )

    # --------------------------------------------------------
    # 9.2 TRAIN MODEL
    # --------------------------------------------------------

    print("\nTRAINING MINI-BATCH K-MEANS")

    start = time.perf_counter()

    model.fit(X_train_pca)

    training_time = (
        time.perf_counter() - start
    )

    train_clusters = model.labels_

    print("Training completed.")

    print(
        f"Training time : "
        f"{training_time:.6f} s"
    )

    print(
        f"Inertia       : "
        f"{model.inertia_:.6f}"
    )

    print(f"Epochs        : {model.n_iter_}")

    print(f"Batch steps   : {model.n_steps_}")

    # --------------------------------------------------------
    # 9.3 TRAINING-DERIVED CLUSTER MAPPING
    # --------------------------------------------------------

    (
        cluster_mapping,
        cluster_details,
        empty_training_clusters

    ) = create_mapping(
        train_clusters,
        y_train,
        k
    )

    mapping_array = np.array(
        [
            cluster_mapping[cluster_id]
            for cluster_id in range(k)
        ],
        dtype=np.int64
    )

    train_predictions = (
        mapping_array[train_clusters]
    )

    training_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    occupied_training_ids = np.unique(
        train_clusters
    )

    occupied_mapping = mapping_array[
        occupied_training_ids
    ]

    mapped_digits = sorted(
        set(occupied_mapping.tolist())
    )

    missing_digits = sorted(
        set(range(10)) - set(mapped_digits)
    )

    clusters_per_digit = np.bincount(
        occupied_mapping,
        minlength=10
    )

    print("\nCLUSTER-TO-DIGIT MAPPING")

    for digit in range(10):

        print(
            f"Digit {digit}: "
            f"{clusters_per_digit[digit]} clusters"
        )

    print(
        f"Mapped classes : "
        f"{len(mapped_digits)}/10"
    )

    print(
        f"Missing digits : "
        f"{missing_digits}"
    )

    # --------------------------------------------------------
    # 9.4 VALIDATION PREDICTION
    # --------------------------------------------------------

    print("\nVALIDATING MODEL")

    start = time.perf_counter()

    val_clusters = model.predict(
        X_val_pca
    )

    inference_time = (
        time.perf_counter() - start
    )

    val_predictions = (
        mapping_array[val_clusters]
    )

    validation_accuracy = accuracy_score(
        y_val,
        val_predictions
    )

    macro_precision = precision_score(
        y_val,
        val_predictions,
        labels=np.arange(10),
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_val,
        val_predictions,
        labels=np.arange(10),
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_val,
        val_predictions,
        labels=np.arange(10),
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_val,
        val_predictions,
        average="weighted",
        zero_division=0
    )

    # --------------------------------------------------------
    # 9.5 INTERNAL CLUSTERING METRICS
    # --------------------------------------------------------

    print("\nCALCULATING CLUSTERING METRICS")

    occupied_val_clusters = int(
        len(np.unique(val_clusters))
    )

    silhouette = None
    dbi = None
    ch = None

    if 2 <= occupied_val_clusters < len(X_val_pca):

        silhouette = float(
            silhouette_score(
                X_val_pca,
                val_clusters,
                sample_size=SILHOUETTE_SAMPLE_SIZE,
                random_state=RANDOM_SEED
            )
        )

        dbi = float(
            davies_bouldin_score(
                X_val_pca,
                val_clusters
            )
        )

        ch = float(
            calinski_harabasz_score(
                X_val_pca,
                val_clusters
            )
        )

    # --------------------------------------------------------
    # 9.6 EXTERNAL CLUSTERING METRICS
    # --------------------------------------------------------

    ari = adjusted_rand_score(
        y_val,
        val_clusters
    )

    nmi = normalized_mutual_info_score(
        y_val,
        val_clusters
    )

    validation_inertia = -model.score(
        X_val_pca
    )

    # --------------------------------------------------------
    # 9.7 CLASSIFICATION REPORT
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_val,
        val_predictions,
        labels=np.arange(10)
    )

    class_recall = (
        cm.diagonal()
        / np.maximum(cm.sum(axis=1), 1)
    )

    report = classification_report(
        y_val,
        val_predictions,
        labels=np.arange(10),
        output_dict=True,
        zero_division=0
    )

    assert isinstance(report, dict)

    correct_predictions = int(
        np.sum(y_val == val_predictions)
    )

    incorrect_predictions = int(
        np.sum(y_val != val_predictions)
    )

    # Consistency checks

    assert cm.sum() == len(y_val)

    assert np.trace(cm) == (
        correct_predictions
    )

    assert (
        correct_predictions
        + incorrect_predictions
        == len(y_val)
    )

    # --------------------------------------------------------
    # 9.8 SAVE TRAINED MODEL
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / f"k_{k}.joblib"
    )

    artifact = {
        "model": model,
        "pca": pca,

        "cluster_mapping":
            cluster_mapping,

        "normalization": True,
        "use_hog": False,

        "n_features":
            PCA_COMPONENTS,

        "pca_components":
            PCA_COMPONENTS,

        "n_clusters": k,

        "batch_size":
            BATCH_SIZE,

        "random_seed":
            RANDOM_SEED,

        "model_params":
            model.get_params(),

        "preprocessing":
            "flatten_normalize_float32",

        "sklearn_version":
            sklearn.__version__
    }

    joblib.dump(
        artifact,
        model_path
    )

    # --------------------------------------------------------
    # 9.9 EXPERIMENT RESULTS
    # --------------------------------------------------------

    equivalent_passes = (
        model.n_steps_
        * BATCH_SIZE
        / len(X_train_pca)
    )

    result = {

        "experiment":
            f"MBK-03-K-{k}",

        "features":
            PCA_COMPONENTS,

        "n_clusters": k,

        "batch_size":
            BATCH_SIZE,

        "explained_variance_percent":
            explained_variance,

        "training_accuracy_percent":
            float(training_accuracy * 100),

        "validation_accuracy_percent":
            float(validation_accuracy * 100),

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

        "training_inertia":
            float(model.inertia_),

        "validation_inertia":
            float(validation_inertia),

        "training_inertia_per_sample":
            float(
                model.inertia_
                / len(X_train_pca)
            ),

        "validation_inertia_per_sample":
            float(
                validation_inertia
                / len(X_val_pca)
            ),

        "training_time_seconds":
            float(training_time),

        "reference_pca_fitting_time_seconds":
            reference_pca_fitting_time,

        "total_fitting_time_seconds":
            float(
                reference_pca_fitting_time
                + training_time
            ),

        "training_normalization_time_seconds":
            train_normalization_time,

        "validation_normalization_time_seconds":
            val_normalization_time,

        "pca_training_transform_time_seconds":
            train_pca_transform_time,

        "pca_validation_time_seconds":
            val_pca_transform_time,

        "inference_time_seconds":
            float(inference_time),

        "total_prediction_time_seconds":
            float(
                val_pca_transform_time
                + inference_time
            ),

        "epochs":
            int(model.n_iter_),

        "batch_steps":
            int(model.n_steps_),

        "equivalent_dataset_passes":
            float(equivalent_passes),

        "mapped_classes":
            len(mapped_digits),

        "mapped_digits":
            mapped_digits,

        "missing_digits":
            missing_digits,

        "clusters_per_digit":
            clusters_per_digit.tolist(),

        "occupied_training_clusters":
            int(len(occupied_training_ids)),

        "occupied_validation_clusters":
            occupied_val_clusters,

        "empty_training_clusters":
            empty_training_clusters,

        "training_feature_memory_mib":
            float(
                X_train_pca.nbytes
                / 1024**2
            ),

        "centroid_parameters":
            int(k * PCA_COMPONENTS),

        "centroid_memory_kib":
            float(
                model.cluster_centers_.nbytes
                / 1024
            ),

        "model_file_size_bytes":
            model_path.stat().st_size,

        "correct_predictions":
            correct_predictions,

        "incorrect_predictions":
            incorrect_predictions,

        "class_recall":
            class_recall.tolist(),

        "confusion_matrix":
            cm.tolist(),

        "classification_report":
            report,

        "cluster_details":
            cluster_details,

        "model_path":
            str(model_path),

        "reused_model":
            False
    }

    # --------------------------------------------------------
    # 9.10 SAVE NUMERICAL RESULTS
    # --------------------------------------------------------

    with open(
        RESULTS_DIR / f"k_{k}_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    np.save(
        RESULTS_DIR
        / f"k_{k}_confusion_matrix.npy",
        cm
    )

    all_results.append(result)

    # --------------------------------------------------------
    # 9.11 DISPLAY RESULTS
    # --------------------------------------------------------

    print("\nEXPERIMENT RESULTS")

    excluded = {
        "confusion_matrix",
        "classification_report",
        "cluster_details",
        "class_recall"
    }

    for key, value in result.items():

        if key in excluded:
            continue

        if isinstance(value, float):

            print(
                f"{key:<43}: "
                f"{value:.6f}"
            )

        else:

            print(
                f"{key:<43}: "
                f"{value}"
            )

    print("\nCONFUSION MATRIX")

    print(cm)

    print("\nCLASS-WISE RECALL")

    for digit, recall_value in enumerate(
        class_recall
    ):

        print(
            f"Digit {digit}: "
            f"{recall_value * 100:.3f}%"
        )

    print(
        f"\nSaved model: {model_path}"
    )


# ============================================================
# 10. CONSOLIDATE RESULTS
# ============================================================

all_results.sort(
    key=lambda item: item["n_clusters"]
)

with open(
    RESULTS_DIR
    / "cluster_count_comparison.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        all_results,
        file,
        indent=4
    )

csv_fields = [

    "experiment",
    "features",
    "n_clusters",
    "batch_size",

    "training_accuracy_percent",
    "validation_accuracy_percent",

    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",

    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",

    "ari",
    "nmi",

    "training_inertia",
    "validation_inertia",

    "training_time_seconds",
    "reference_pca_fitting_time_seconds",
    "total_fitting_time_seconds",

    "inference_time_seconds",
    "total_prediction_time_seconds",

    "epochs",
    "batch_steps",
    "equivalent_dataset_passes",

    "mapped_classes",
    "occupied_training_clusters",
    "occupied_validation_clusters",

    "training_feature_memory_mib",
    "centroid_parameters",
    "centroid_memory_kib",
    "model_file_size_bytes",

    "correct_predictions",
    "incorrect_predictions",

    "reused_model"
]

with open(
    RESULTS_DIR
    / "cluster_count_comparison.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=csv_fields,
        extrasaction="ignore"
    )

    writer.writeheader()

    writer.writerows(all_results)


# ============================================================
# 11. FINAL RECOGNITION COMPARISON
# ============================================================

print("\n" + "=" * 110)
print("FINAL CLUSTER COUNT RECOGNITION COMPARISON")
print("=" * 110)

print(
    f"{'K':>6}"
    f"{'Train Acc %':>15}"
    f"{'Val Acc %':>15}"
    f"{'Macro F1':>14}"
    f"{'ARI':>14}"
    f"{'NMI':>14}"
    f"{'Classes':>12}"
)

for r in all_results:

    print(
        f"{r['n_clusters']:>6}"
        f"{r['training_accuracy_percent']:>15.3f}"
        f"{r['validation_accuracy_percent']:>15.3f}"
        f"{r['macro_f1']:>14.6f}"
        f"{r['ari']:>14.6f}"
        f"{r['nmi']:>14.6f}"
        f"{r['mapped_classes']:>12}"
    )


# ============================================================
# 12. FINAL CLUSTERING COMPARISON
# ============================================================

print("\n" + "=" * 110)
print("FINAL CLUSTERING METRICS COMPARISON")
print("=" * 110)

for r in all_results:

    print(
        f"\nK = {r['n_clusters']}"
    )

    print(
        f"Silhouette        : "
        f"{r['silhouette']}"
    )

    print(
        f"Davies-Bouldin    : "
        f"{r['davies_bouldin']}"
    )

    print(
        f"Calinski-Harabasz : "
        f"{r['calinski_harabasz']}"
    )

    print(
        f"ARI               : "
        f"{r['ari']:.6f}"
    )

    print(
        f"NMI               : "
        f"{r['nmi']:.6f}"
    )

    print(
        f"Training inertia  : "
        f"{r['training_inertia']:.6f}"
    )

    print(
        f"Validation inertia: "
        f"{r['validation_inertia']:.6f}"
    )


# ============================================================
# 13. FINAL COMPUTATIONAL COMPARISON
# ============================================================

print("\n" + "=" * 120)
print("FINAL COMPUTATIONAL COMPARISON")
print("=" * 120)

print(
    f"{'K':>6}"
    f"{'MBK Fit(s)':>15}"
    f"{'Total Fit(s)':>15}"
    f"{'Predict(s)':>15}"
    f"{'Epochs':>10}"
    f"{'Steps':>10}"
    f"{'Centroids KiB':>16}"
)

for r in all_results:

    print(
        f"{r['n_clusters']:>6}"
        f"{r['training_time_seconds']:>15.6f}"
        f"{r['total_fitting_time_seconds']:>15.6f}"
        f"{r['inference_time_seconds']:>15.6f}"
        f"{r['epochs']:>10}"
        f"{r['batch_steps']:>10}"
        f"{r['centroid_memory_kib']:>16.6f}"
    )


# ============================================================
# 14. INERTIA REDUCTION ANALYSIS
# ============================================================

print("\n" + "=" * 90)
print("INERTIA REDUCTION ANALYSIS")
print("=" * 90)

base_inertia = baseline[
    "training_inertia"
]

for r in all_results:

    inertia_reduction = (
        (base_inertia - r["training_inertia"])
        / base_inertia
        * 100
    )

    print(
        f"K = {r['n_clusters']:3d} | "
        f"Inertia = "
        f"{r['training_inertia']:.6f} | "
        f"Reduction = "
        f"{inertia_reduction:.3f}%"
    )


# ============================================================
# 15. DIGIT COVERAGE COMPARISON
# ============================================================

print("\n" + "=" * 90)
print("DIGIT COVERAGE COMPARISON")
print("=" * 90)

for r in all_results:

    print(
        f"K = {r['n_clusters']:3d} | "
        f"Mapped classes = "
        f"{r['mapped_classes']}/10 | "
        f"Clusters per digit = "
        f"{r['clusters_per_digit']}"
    )


# ============================================================
# 16. CANDIDATE MODEL SELECTION
# ============================================================

best_accuracy = max(
    all_results,
    key=lambda r: (
        r["validation_accuracy_percent"],
        r["macro_f1"],
        -r["n_clusters"]
    )
)

best_f1 = max(
    all_results,
    key=lambda r:
        r["macro_f1"]
)

best_ari = max(
    all_results,
    key=lambda r:
        r["ari"]
)

best_nmi = max(
    all_results,
    key=lambda r:
        r["nmi"]
)

lowest_inertia = min(
    all_results,
    key=lambda r:
        r["training_inertia"]
)

fastest_model = min(
    all_results,
    key=lambda r:
        r["training_time_seconds"]
)

full_coverage_models = [
    r for r in all_results
    if r["mapped_classes"] == 10
]

print("\n" + "=" * 90)
print("CANDIDATE CONFIGURATIONS")
print("=" * 90)

print(
    f"Highest validation accuracy : "
    f"K = {best_accuracy['n_clusters']} "
    f"({best_accuracy['validation_accuracy_percent']:.3f}%)"
)

print(
    f"Highest macro F1            : "
    f"K = {best_f1['n_clusters']} "
    f"({best_f1['macro_f1']:.6f})"
)

print(
    f"Highest ARI                 : "
    f"K = {best_ari['n_clusters']} "
    f"({best_ari['ari']:.6f})"
)

print(
    f"Highest NMI                 : "
    f"K = {best_nmi['n_clusters']} "
    f"({best_nmi['nmi']:.6f})"
)

print(
    f"Lowest training inertia     : "
    f"K = {lowest_inertia['n_clusters']} "
    f"({lowest_inertia['training_inertia']:.6f})"
)

print(
    f"Fastest model fitting       : "
    f"K = {fastest_model['n_clusters']} "
    f"({fastest_model['training_time_seconds']:.6f} s)"
)

if full_coverage_models:

    first_full_coverage = min(
        full_coverage_models,
        key=lambda r:
            r["n_clusters"]
    )

    print(
        f"First complete digit coverage: "
        f"K = {first_full_coverage['n_clusters']}"
    )

else:

    print(
        "No model achieved full digit coverage."
    )


# ============================================================
# 17. SAVE CANDIDATE SUMMARY
# ============================================================

candidate_summary = {

    "highest_accuracy": {
        "n_clusters":
            best_accuracy["n_clusters"],

        "validation_accuracy_percent":
            best_accuracy[
                "validation_accuracy_percent"
            ],

        "model_path":
            best_accuracy["model_path"]
    },

    "highest_macro_f1": {
        "n_clusters":
            best_f1["n_clusters"],

        "macro_f1":
            best_f1["macro_f1"]
    },

    "highest_ari": {
        "n_clusters":
            best_ari["n_clusters"],

        "ari":
            best_ari["ari"]
    },

    "highest_nmi": {
        "n_clusters":
            best_nmi["n_clusters"],

        "nmi":
            best_nmi["nmi"]
    },

    "lowest_training_inertia": {
        "n_clusters":
            lowest_inertia["n_clusters"],

        "training_inertia":
            lowest_inertia["training_inertia"]
    },

    "fastest_model": {
        "n_clusters":
            fastest_model["n_clusters"],

        "training_time_seconds":
            fastest_model["training_time_seconds"]
    }
}

with open(
    RESULTS_DIR / "candidate_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        candidate_summary,
        file,
        indent=4
    )


# ============================================================
# 18. COMPLETION
# ============================================================

print("\n" + "=" * 90)
print("MBK-03 COMPLETED SUCCESSFULLY")
print("=" * 90)

print(f"Models saved to  : {MODEL_DIR}")

print(f"Results saved to : {RESULTS_DIR}")

print("\nNumber of configurations : 8")
print("New model fits           : 7")
print("Reused model             : 1")

print("\nNo test data accessed.")
print("No PCA refitting performed.")
print("No HOG applied.")
print("No digit labels used during model fitting.")

print(
    "Final cluster count selection "
    "requires result analysis."
)
