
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
    ROOT / "models" / "minibatch_kmeans"
    / "mbk03" / "k_100.joblib"
)

BASE_RESULTS_PATH = (
    ROOT / "results" / "minibatch_kmeans"
    / "mbk03" / "k_100_results.json"
)

MODEL_DIR = (
    ROOT / "models" / "minibatch_kmeans" / "mbk04"
)

RESULTS_DIR = (
    ROOT / "results" / "minibatch_kmeans" / "mbk04"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

BATCH_SIZES = [
    128, 256, 512, 1024, 2048, 4096
]

REFERENCE_BATCH_SIZE = 1024

PCA_COMPONENTS = 50
N_CLUSTERS = 100

N_INIT = 10
MAX_ITER = 300

TOLERANCE = 1e-4

MAX_NO_IMPROVEMENT = 10
REASSIGNMENT_RATIO = 0.01

RANDOM_SEED = 42

SILHOUETTE_SAMPLE_SIZE = 5000


# ============================================================
# 3. LOAD TRAINING AND VALIDATION DATA
# ============================================================

print("=" * 90)
print("MBK-04: BATCH SIZE OPTIMIZATION")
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
# 4. NORMALIZATION
# ============================================================

start = time.perf_counter()

X_train = (
    X_train_raw.reshape(len(X_train_raw), -1)
    .astype(np.float32)
    / np.float32(255.0)
)

train_normalization_time = (
    time.perf_counter() - start
)

start = time.perf_counter()

X_val = (
    X_val_raw.reshape(len(X_val_raw), -1)
    .astype(np.float32)
    / np.float32(255.0)
)

val_normalization_time = (
    time.perf_counter() - start
)


# ============================================================
# 5. LOAD FITTED PCA AND REFERENCE MODEL
# ============================================================

print("\nLOADING MBK-03 REFERENCE MODEL")

base_artifact = joblib.load(BASE_MODEL_PATH)

base_model = base_artifact["model"]

pca = base_artifact["pca"]

assert pca.n_components_ == PCA_COMPONENTS
assert base_model.n_clusters == N_CLUSTERS
assert base_model.batch_size == REFERENCE_BATCH_SIZE
assert base_model.n_init == N_INIT
assert base_model.max_iter == MAX_ITER
assert base_model.tol == TOLERANCE
assert base_model.max_no_improvement == MAX_NO_IMPROVEMENT
assert base_model.reassignment_ratio == REASSIGNMENT_RATIO
assert base_model.random_state == RANDOM_SEED
assert base_model.init == "k-means++"
assert base_model.init_size is None
assert base_model.compute_labels is True

explained_variance = float(
    pca.explained_variance_ratio_.sum() * 100
)

print(f"PCA components     : {pca.n_components_}")
print(f"Explained variance : {explained_variance:.6f}%")
print(f"Number of clusters : {N_CLUSTERS}")

print("Existing PCA transformation reused.")
print("No PCA refitting performed.")


# ============================================================
# 6. TRANSFORM TRAINING AND VALIDATION FEATURES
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

print("\nPREPROCESSING COMPLETED")

print(f"Training features   : {X_train_pca.shape}")
print(f"Validation features : {X_val_pca.shape}")

print(
    f"Training feature memory : "
    f"{X_train_pca.nbytes / 1024**2:.6f} MiB"
)

print(
    f"Training PCA transform  : "
    f"{train_pca_transform_time:.6f} s"
)

print(
    f"Validation PCA transform: "
    f"{val_pca_transform_time:.6f} s"
)

del X_train
del X_val
del X_train_raw
del X_val_raw


# ============================================================
# 7. LOAD EXISTING BATCH SIZE 1024 RESULTS
# ============================================================

with open(
    BASE_RESULTS_PATH,
    encoding="utf-8"
) as file:

    baseline = json.load(file)

baseline["source_experiment"] = baseline["experiment"]

baseline["experiment"] = "MBK-04-B-1024"

baseline["reused_model"] = True

baseline["model_path"] = str(BASE_MODEL_PATH)

reference_pca_fitting_time = baseline[
    "reference_pca_fitting_time_seconds"
]

baseline["batch_feature_memory_kib"] = float(
    REFERENCE_BATCH_SIZE
    * PCA_COMPONENTS
    * X_train_pca.itemsize
    / 1024
)

baseline["batch_dataset_percentage"] = float(
    REFERENCE_BATCH_SIZE
    / len(X_train_pca)
    * 100
)

baseline["processed_sample_draws"] = (
    baseline["batch_steps"]
    * REFERENCE_BATCH_SIZE
)

# Private diagnostic attribute:
# May not be available in every sklearn version.

effective_init_size = getattr(
    base_model,
    "_init_size",
    None
)

baseline["effective_init_size"] = (
    None
    if effective_init_size is None
    else int(effective_init_size)
)

all_results = [baseline]

with open(
    RESULTS_DIR / "batch_1024_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(baseline, file, indent=4)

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
    f"Batch steps         : "
    f"{baseline['batch_steps']}"
)


# ============================================================
# 8. CLUSTER-TO-DIGIT MAPPING FUNCTION
# ============================================================

def create_mapping(clusters, labels, k):

    mapping = {}
    details = []
    empty_clusters = []

    global_majority = int(
        np.argmax(
            np.bincount(labels, minlength=10)
        )
    )

    for cluster_id in range(k):

        assigned_labels = labels[
            clusters == cluster_id
        ]

        cluster_size = len(assigned_labels)

        counts = np.bincount(
            assigned_labels,
            minlength=10
        )

        if cluster_size == 0:

            empty_clusters.append(cluster_id)

            digit = global_majority

            purity = None

        else:

            digit = int(np.argmax(counts))

            purity = float(
                counts[digit] / cluster_size
            )

        mapping[cluster_id] = digit

        details.append({
            "cluster_id": cluster_id,
            "cluster_size": cluster_size,
            "mapped_digit": digit,
            "purity": purity,
            "digit_distribution": counts.tolist()
        })

    return mapping, details, empty_clusters


# ============================================================
# 9. BATCH SIZE EXPERIMENTS
# ============================================================

for batch_size in BATCH_SIZES:

    if batch_size == REFERENCE_BATCH_SIZE:

        # Already trained in MBK-03.

        continue

    print("\n" + "=" * 90)
    print(f"EXPERIMENT: BATCH SIZE = {batch_size}")
    print("=" * 90)

    # --------------------------------------------------------
    # 9.1 MODEL CONFIGURATION
    # --------------------------------------------------------

    model = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        batch_size=batch_size,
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

    print(f"Inertia       : {model.inertia_:.6f}")
    print(f"Epochs        : {model.n_iter_}")
    print(f"Batch steps   : {model.n_steps_}")

    effective_init_size = getattr(
        model,
        "_init_size",
        None
    )

    print(
        f"Effective initialization size: "
        f"{effective_init_size}"
    )

    # --------------------------------------------------------
    # 9.3 CLUSTER MAPPING
    # --------------------------------------------------------

    (
        cluster_mapping,
        cluster_details,
        empty_training_clusters

    ) = create_mapping(
        train_clusters,
        y_train,
        N_CLUSTERS
    )

    mapping_array = np.array(
        [
            cluster_mapping[k]
            for k in range(N_CLUSTERS)
        ],
        dtype=np.int64
    )

    train_predictions = (
        mapping_array[train_clusters]
    )

    train_accuracy = accuracy_score(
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

    print(f"Mapped classes : {len(mapped_digits)}/10")
    print(f"Missing digits : {missing_digits}")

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

    assert cm.sum() == len(y_val)

    assert np.trace(cm) == correct_predictions

    assert (
        correct_predictions
        + incorrect_predictions
        == len(y_val)
    )

    # --------------------------------------------------------
    # 9.8 COMPUTATIONAL ANALYSIS
    # --------------------------------------------------------

    processed_sample_draws = int(
        model.n_steps_ * batch_size
    )

    equivalent_passes = (
        processed_sample_draws
        / len(X_train_pca)
    )

    batch_feature_memory = (
        batch_size
        * PCA_COMPONENTS
        * X_train_pca.itemsize
        / 1024
    )

    # --------------------------------------------------------
    # 9.9 SAVE TRAINED MODEL
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / f"batch_{batch_size}.joblib"
    )

    artifact = {

        "model": model,
        "pca": pca,

        "cluster_mapping": cluster_mapping,

        "normalization": True,
        "use_hog": False,

        "n_features": PCA_COMPONENTS,
        "pca_components": PCA_COMPONENTS,

        "n_clusters": N_CLUSTERS,
        "batch_size": batch_size,

        "random_seed": RANDOM_SEED,

        "model_params": model.get_params(),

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
    # 9.10 SAVE EXPERIMENT RESULTS
    # --------------------------------------------------------

    result = {

        "experiment":
            f"MBK-04-B-{batch_size}",

        "features":
            PCA_COMPONENTS,

        "n_clusters":
            N_CLUSTERS,

        "batch_size":
            batch_size,

        "batch_dataset_percentage":
            float(
                batch_size
                / len(X_train_pca)
                * 100
            ),

        "explained_variance_percent":
            explained_variance,

        "effective_init_size":
            (
                None
                if effective_init_size is None
                else int(effective_init_size)
            ),

        "training_accuracy_percent":
            float(train_accuracy * 100),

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

        "processed_sample_draws":
            processed_sample_draws,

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

        "batch_feature_memory_kib":
            float(batch_feature_memory),

        "centroid_parameters":
            N_CLUSTERS * PCA_COMPONENTS,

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

    with open(
        RESULTS_DIR
        / f"batch_{batch_size}_results.json",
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
        / f"batch_{batch_size}_confusion_matrix.npy",
        cm
    )

    all_results.append(result)

    # --------------------------------------------------------
    # 9.11 DISPLAY EXPERIMENT RESULTS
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
                f"{key:<43}: {value:.6f}"
            )

        else:

            print(
                f"{key:<43}: {value}"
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

    print(f"\nSaved model: {model_path}")


# ============================================================
# 10. CONSOLIDATE RESULTS
# ============================================================

all_results.sort(
    key=lambda item: item["batch_size"]
)

with open(
    RESULTS_DIR / "batch_size_comparison.json",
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
    "effective_init_size",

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
    "processed_sample_draws",
    "equivalent_dataset_passes",

    "mapped_classes",
    "occupied_training_clusters",
    "occupied_validation_clusters",

    "training_feature_memory_mib",
    "batch_feature_memory_kib",
    "centroid_memory_kib",
    "model_file_size_bytes",

    "correct_predictions",
    "incorrect_predictions",

    "reused_model"
]

with open(
    RESULTS_DIR / "batch_size_comparison.csv",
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

print("\n" + "=" * 115)
print("FINAL BATCH SIZE RECOGNITION COMPARISON")
print("=" * 115)

print(
    f"{'Batch':>8}"
    f"{'Train Acc %':>15}"
    f"{'Val Acc %':>15}"
    f"{'Macro F1':>14}"
    f"{'ARI':>14}"
    f"{'NMI':>14}"
    f"{'Classes':>10}"
)

for r in all_results:

    print(
        f"{r['batch_size']:>8}"
        f"{r['training_accuracy_percent']:>15.3f}"
        f"{r['validation_accuracy_percent']:>15.3f}"
        f"{r['macro_f1']:>14.6f}"
        f"{r['ari']:>14.6f}"
        f"{r['nmi']:>14.6f}"
        f"{r['mapped_classes']:>10}"
    )


# ============================================================
# 12. FINAL CLUSTERING COMPARISON
# ============================================================

print("\n" + "=" * 100)
print("FINAL CLUSTERING METRICS COMPARISON")
print("=" * 100)

for r in all_results:

    print(f"\nBatch size = {r['batch_size']}")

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

print("\n" + "=" * 125)
print("FINAL COMPUTATIONAL COMPARISON")
print("=" * 125)

print(
    f"{'Batch':>8}"
    f"{'MBK Fit(s)':>14}"
    f"{'Total Fit(s)':>15}"
    f"{'Predict(s)':>14}"
    f"{'Epochs':>9}"
    f"{'Steps':>9}"
    f"{'Passes':>11}"
    f"{'Batch KiB':>13}"
)

for r in all_results:

    print(
        f"{r['batch_size']:>8}"
        f"{r['training_time_seconds']:>14.6f}"
        f"{r['total_fitting_time_seconds']:>15.6f}"
        f"{r['inference_time_seconds']:>14.6f}"
        f"{r['epochs']:>9}"
        f"{r['batch_steps']:>9}"
        f"{r['equivalent_dataset_passes']:>11.3f}"
        f"{r['batch_feature_memory_kib']:>13.3f}"
    )


# ============================================================
# 14. INITIALIZATION SIZE AND MEMORY COMPARISON
# ============================================================

print("\n" + "=" * 100)
print("INITIALIZATION SIZE AND MEMORY COMPARISON")
print("=" * 100)

for r in all_results:

    print(
        f"Batch = {r['batch_size']:4d} | "
        f"Init size = {str(r['effective_init_size']):>6} | "
        f"Batch memory = "
        f"{r['batch_feature_memory_kib']:.3f} KiB | "
        f"Model = "
        f"{r['model_file_size_bytes'] / 1024:.3f} KiB"
    )


# ============================================================
# 15. COMPARISON WITH REFERENCE BATCH SIZE 1024
# ============================================================

print("\n" + "=" * 100)
print("COMPARISON WITH REFERENCE BATCH SIZE 1024")
print("=" * 100)

for r in all_results:

    accuracy_change = (
        r["validation_accuracy_percent"]
        - baseline["validation_accuracy_percent"]
    )

    speedup = (
        baseline["training_time_seconds"]
        / r["training_time_seconds"]
    )

    inertia_change = (
        (
            r["training_inertia"]
            - baseline["training_inertia"]
        )
        / baseline["training_inertia"]
        * 100
    )

    print(
        f"Batch = {r['batch_size']:4d} | "
        f"Accuracy change = {accuracy_change:+.3f} pp | "
        f"Speedup = {speedup:.3f}x | "
        f"Inertia change = {inertia_change:+.3f}%"
    )


# ============================================================
# 16. IDENTIFY CANDIDATE CONFIGURATIONS
# ============================================================

best_accuracy = max(
    all_results,
    key=lambda r: (
        r["validation_accuracy_percent"],
        r["macro_f1"],
        -r["batch_size"]
    )
)

best_f1 = max(
    all_results,
    key=lambda r: r["macro_f1"]
)

best_ari = max(
    all_results,
    key=lambda r: r["ari"]
)

best_nmi = max(
    all_results,
    key=lambda r: r["nmi"]
)

fastest_model = min(
    all_results,
    key=lambda r: r["training_time_seconds"]
)

lowest_inertia = min(
    all_results,
    key=lambda r: r["training_inertia"]
)

print("\n" + "=" * 100)
print("CANDIDATE CONFIGURATIONS")
print("=" * 100)

print(
    f"Highest validation accuracy : "
    f"Batch {best_accuracy['batch_size']} "
    f"({best_accuracy['validation_accuracy_percent']:.3f}%)"
)

print(
    f"Highest macro F1            : "
    f"Batch {best_f1['batch_size']} "
    f"({best_f1['macro_f1']:.6f})"
)

print(
    f"Highest ARI                 : "
    f"Batch {best_ari['batch_size']} "
    f"({best_ari['ari']:.6f})"
)

print(
    f"Highest NMI                 : "
    f"Batch {best_nmi['batch_size']} "
    f"({best_nmi['nmi']:.6f})"
)

print(
    f"Lowest training inertia     : "
    f"Batch {lowest_inertia['batch_size']} "
    f"({lowest_inertia['training_inertia']:.6f})"
)

print(
    f"Fastest model fitting       : "
    f"Batch {fastest_model['batch_size']} "
    f"({fastest_model['training_time_seconds']:.6f} s)"
)


# ============================================================
# 17. SAVE CANDIDATE SUMMARY
# ============================================================

candidate_summary = {

    "highest_accuracy": {

        "batch_size":
            best_accuracy["batch_size"],

        "validation_accuracy_percent":
            best_accuracy["validation_accuracy_percent"],

        "model_path":
            best_accuracy["model_path"]
    },

    "highest_macro_f1": {

        "batch_size":
            best_f1["batch_size"],

        "macro_f1":
            best_f1["macro_f1"]
    },

    "highest_ari": {

        "batch_size":
            best_ari["batch_size"],

        "ari":
            best_ari["ari"]
    },

    "highest_nmi": {

        "batch_size":
            best_nmi["batch_size"],

        "nmi":
            best_nmi["nmi"]
    },

    "lowest_training_inertia": {

        "batch_size":
            lowest_inertia["batch_size"],

        "training_inertia":
            lowest_inertia["training_inertia"]
    },

    "fastest_model": {

        "batch_size":
            fastest_model["batch_size"],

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
print("MBK-04 COMPLETED SUCCESSFULLY")
print("=" * 90)

print(f"Models saved to  : {MODEL_DIR}")
print(f"Results saved to : {RESULTS_DIR}")

print("\nNumber of configurations : 6")
print("New model fits           : 5")
print("Reused model             : 1")

print("\nNo test data accessed.")
print("No PCA refitting performed.")
print("No HOG applied.")
print("No digit labels used during model fitting.")

print(
    "Batch array memory is not "
    "peak runtime memory."
)

print(
    "Final batch size selection "
    "requires result analysis."
)
