
import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
import skimage

from sklearn.base import clone
from sklearn.decomposition import PCA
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


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"

BASE_NAME = (
    "iter_10_tol_0e+00_ninit_10"
    "_patience_None_reassign_0.01"
)

BASE_MODEL_PATH = (
    ROOT / "models" / "minibatch_kmeans"
    / "mbk06" / f"{BASE_NAME}.joblib"
)

BASE_RESULTS_PATH = (
    ROOT / "results" / "minibatch_kmeans"
    / "mbk06" / f"{BASE_NAME}_results.json"
)

MODEL_DIR = (
    ROOT / "models" / "minibatch_kmeans" / "mbk07"
)

RESULTS_DIR = (
    ROOT / "results" / "minibatch_kmeans" / "mbk07"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

N_CLUSTERS = 100
BATCH_SIZE = 512
N_INIT = 10
MAX_ITER = 10
TOLERANCE = 0.0

MAX_NO_IMPROVEMENT = None
REASSIGNMENT_RATIO = 0.01

RANDOM_SEED = 42
PCA_COMPONENTS = 50

SILHOUETTE_SAMPLE_SIZE = 5000

HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (7, 7),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": False,
    "feature_vector": True,
    "channel_axis": None
}

KM_REFERENCES = {
    "pixel_pca_50": {
        "accuracy": 87.220,
        "training_time": 3.616150,
        "total_fitting_time": 4.306183
    },

    "hog_324": {
        "accuracy": 93.600,
        "training_time": 30.901111,
        "total_fitting_time": 39.689141
    },

    "hog_pca_50": {
        "accuracy": 93.050,
        "training_time": 4.208192,
        "total_fitting_time": 13.472474
    }
}


# ============================================================
# 3. LOAD ORIGINAL MNIST DATA
# ============================================================

print("=" * 100)
print("MBK-07: HOG FEATURE EXTRACTION")
print("=" * 100)

X_train_raw = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val_raw = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

assert X_train_raw.shape == (50000, 28, 28)
assert X_val_raw.shape == (10000, 28, 28)

assert y_train.shape == (50000,)
assert y_val.shape == (10000,)

print(f"Training images   : {X_train_raw.shape}")
print(f"Validation images : {X_val_raw.shape}")

print(f"Scikit-learn      : {sklearn.__version__}")
print(f"Scikit-image      : {skimage.__version__}")


# ============================================================
# 4. LOAD MBK-06 REFERENCE MODEL
# ============================================================

base_artifact = joblib.load(BASE_MODEL_PATH)
base_model = base_artifact["model"]

expected_params = {
    "n_clusters": N_CLUSTERS,
    "batch_size": BATCH_SIZE,
    "init": "k-means++",
    "n_init": N_INIT,
    "max_iter": MAX_ITER,
    "tol": TOLERANCE,
    "max_no_improvement": MAX_NO_IMPROVEMENT,
    "reassignment_ratio": REASSIGNMENT_RATIO,
    "random_state": RANDOM_SEED,
    "init_size": None,
    "compute_labels": True
}

for key, expected in expected_params.items():

    actual = base_model.get_params()[key]

    assert actual == expected, (
        f"Reference parameter mismatch: {key}"
    )

assert base_artifact["pca"].n_components_ == 50

with open(
    BASE_RESULTS_PATH,
    encoding="utf-8"
) as file:

    baseline = json.load(file)

baseline["source_experiment"] = baseline["experiment"]

baseline["experiment"] = "MBK-07A"
baseline["feature_type"] = "pixel_pca_50"

baseline["n_features"] = 50
baseline["pca_components"] = 50

baseline["use_hog"] = False
baseline["reused_model"] = True

baseline["model_path"] = str(BASE_MODEL_PATH)

baseline["hog_training_time_seconds"] = 0.0
baseline["hog_validation_time_seconds"] = 0.0

baseline["training_feature_time_seconds"] = (
    baseline["reference_pca_fitting_time_seconds"]
)

baseline["validation_feature_time_seconds"] = (
    baseline["pca_validation_time_seconds"]
)

baseline["pca_fitting_time_seconds"] = (
    baseline["reference_pca_fitting_time_seconds"]
)

baseline["accuracy_change_pp"] = 0.0

baseline["pca_explained_variance_percent"] = float(
    base_artifact["pca"]
    .explained_variance_ratio_.sum() * 100
)

baseline["speedup_vs_kmeans"] = (
    KM_REFERENCES["pixel_pca_50"]["training_time"]
    / baseline["training_time_seconds"]
)

all_results = [baseline]

with open(
    RESULTS_DIR / "pixel_pca_50_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(baseline, file, indent=4)

print("\nREFERENCE MODEL LOADED")

print(
    f"Validation accuracy : "
    f"{baseline['validation_accuracy_percent']:.3f}%"
)

print(
    f"Training time       : "
    f"{baseline['training_time_seconds']:.6f} s"
)

print("\nFIXED MODEL PARAMETERS")

for key, value in expected_params.items():

    print(f"{key:<25}: {value}")


# ============================================================
# 5. NORMALIZE ORIGINAL IMAGES
# ============================================================

start = time.perf_counter()

X_train_normalized = (
    X_train_raw.astype(np.float32)
    / np.float32(255.0)
)

train_normalization_time = (
    time.perf_counter() - start
)

start = time.perf_counter()

X_val_normalized = (
    X_val_raw.astype(np.float32)
    / np.float32(255.0)
)

val_normalization_time = (
    time.perf_counter() - start
)

del X_train_raw
del X_val_raw

print("\nNORMALIZATION COMPLETED")

print(f"Training shape   : {X_train_normalized.shape}")
print(f"Validation shape : {X_val_normalized.shape}")


# ============================================================
# 6. HOG FEATURE EXTRACTION FUNCTION
# ============================================================

def extract_hog_features(images, dataset_name):

    n_samples = len(images)

    features = np.empty(
        (n_samples, 324),
        dtype=np.float32
    )

    print(f"\nEXTRACTING HOG: {dataset_name}")

    start = time.perf_counter()

    for i, image in enumerate(images):

        descriptor = hog(
            image,
            visualize=False,
            **HOG_PARAMS
        )

        features[i] = np.asarray(
            descriptor,
            dtype=np.float32
        )

        if (i + 1) % 5000 == 0 or i + 1 == n_samples:

            print(
                f"Processed {i + 1:6d}"
                f" / {n_samples}"
            )

    elapsed = time.perf_counter() - start

    assert np.isfinite(features).all()

    print(f"Feature shape   : {features.shape}")
    print(f"Extraction time : {elapsed:.6f} s")

    return features, elapsed


# ============================================================
# 7. EXTRACT HOG FEATURES
# ============================================================

print("\nHOG CONFIGURATION")

for key, value in HOG_PARAMS.items():

    print(f"{key:<25}: {value}")

X_train_hog, train_hog_time = (
    extract_hog_features(
        X_train_normalized,
        "TRAINING"
    )
)

X_val_hog, val_hog_time = (
    extract_hog_features(
        X_val_normalized,
        "VALIDATION"
    )
)

assert X_train_hog.shape == (50000, 324)
assert X_val_hog.shape == (10000, 324)

del X_train_normalized
del X_val_normalized

np.save(
    RESULTS_DIR / "X_train_hog.npy",
    X_train_hog
)

np.save(
    RESULTS_DIR / "X_val_hog.npy",
    X_val_hog
)

feature_metadata = {
    "hog_params": HOG_PARAMS,
    "normalization": "float32_divide_by_255",
    "training_shape": list(X_train_hog.shape),
    "validation_shape": list(X_val_hog.shape),
    "training_hog_time_seconds": train_hog_time,
    "validation_hog_time_seconds": val_hog_time,
    "training_normalization_time_seconds":
        train_normalization_time,
    "validation_normalization_time_seconds":
        val_normalization_time,
    "skimage_version": skimage.__version__,
    "sklearn_version": sklearn.__version__,
    "training_source": str(DATA_DIR / "X_train.npy"),
    "validation_source": str(DATA_DIR / "X_val.npy")
}

with open(
    RESULTS_DIR / "hog_feature_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(feature_metadata, file, indent=4)

print("\nHOG FEATURE EXTRACTION COMPLETED")

print(
    f"Training HOG memory: "
    f"{X_train_hog.nbytes / 1024**2:.6f} MiB"
)

print(
    f"Validation HOG memory: "
    f"{X_val_hog.nbytes / 1024**2:.6f} MiB"
)


# ============================================================
# 8. HOG + PCA FEATURE EXTRACTION
# ============================================================

print("\nFITTING PCA ON HOG TRAINING FEATURES")

hog_pca = PCA(
    n_components=PCA_COMPONENTS,
    svd_solver="randomized",
    whiten=False,
    random_state=RANDOM_SEED
)

start = time.perf_counter()

hog_pca.fit(X_train_hog)

X_train_hog_pca = hog_pca.transform(
    X_train_hog
)

hog_pca_fitting_time = (
    time.perf_counter() - start
)

X_train_hog_pca = np.ascontiguousarray(
    X_train_hog_pca,
    dtype=np.float32
)

start = time.perf_counter()

X_val_hog_pca = hog_pca.transform(
    X_val_hog
)

hog_pca_validation_time = (
    time.perf_counter() - start
)

X_val_hog_pca = np.ascontiguousarray(
    X_val_hog_pca,
    dtype=np.float32
)

assert X_train_hog_pca.shape == (50000, 50)
assert X_val_hog_pca.shape == (10000, 50)

hog_explained_variance = float(
    hog_pca.explained_variance_ratio_.sum()
    * 100
)

print("\nHOG-PCA RESULTS")

print(
    f"Training features   : "
    f"{X_train_hog_pca.shape}"
)

print(
    f"Validation features : "
    f"{X_val_hog_pca.shape}"
)

print(
    f"Explained variance  : "
    f"{hog_explained_variance:.6f}%"
)

print(
    f"PCA fitting time    : "
    f"{hog_pca_fitting_time:.6f} s"
)

print(
    f"Dimension reduction : "
    f"{(1 - 50 / 324) * 100:.6f}%"
)


# ============================================================
# 9. CLUSTER-TO-DIGIT MAPPING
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

        size = len(assigned_labels)

        counts = np.bincount(
            assigned_labels,
            minlength=10
        )

        if size == 0:

            empty_clusters.append(cluster_id)

            digit = global_majority
            purity = None

        else:

            digit = int(np.argmax(counts))

            purity = float(
                counts[digit] / size
            )

        mapping[cluster_id] = digit

        details.append({
            "cluster_id": cluster_id,
            "cluster_size": size,
            "mapped_digit": digit,
            "purity": purity,
            "digit_distribution": counts.tolist()
        })

    return mapping, details, empty_clusters


# ============================================================
# 10. GENERAL FEATURE EXPERIMENT FUNCTION
# ============================================================

def run_experiment(
    experiment,
    feature_type,
    train_features,
    val_features,
    fitted_pca,
    pca_fit_time,
    pca_val_time
):

    print("\n" + "=" * 100)
    print(f"{experiment}: {feature_type}")
    print("=" * 100)

    n_features = train_features.shape[1]

    print(f"Training features   : {train_features.shape}")
    print(f"Validation features : {val_features.shape}")

    # --------------------------------------------------------
    # 10.1 CREATE MODEL
    # --------------------------------------------------------

    model = clone(base_model)

    # --------------------------------------------------------
    # 10.2 TRAIN MODEL
    # --------------------------------------------------------

    print("\nTRAINING MINI-BATCH K-MEANS")

    start = time.perf_counter()

    model.fit(train_features)

    training_time = time.perf_counter() - start

    train_clusters = model.labels_

    print("Training completed.")
    print(f"Training time : {training_time:.6f} s")
    print(f"Inertia       : {model.inertia_:.6f}")
    print(f"Epochs        : {model.n_iter_}")
    print(f"Batch steps   : {model.n_steps_}")

    # --------------------------------------------------------
    # 10.3 TRAINING-DERIVED DIGIT MAPPING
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

    train_predictions = mapping_array[
        train_clusters
    ]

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

    # --------------------------------------------------------
    # 10.4 VALIDATION PREDICTION
    # --------------------------------------------------------

    start = time.perf_counter()

    val_clusters = model.predict(
        val_features
    )

    inference_time = time.perf_counter() - start

    val_predictions = mapping_array[
        val_clusters
    ]

    val_accuracy = accuracy_score(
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
        labels=np.arange(10),
        average="weighted",
        zero_division=0
    )

    # --------------------------------------------------------
    # 10.5 INTERNAL CLUSTERING METRICS
    # --------------------------------------------------------

    print("\nCALCULATING CLUSTERING METRICS")

    occupied_val_clusters = int(
        len(np.unique(val_clusters))
    )

    silhouette = None
    dbi = None
    ch = None

    if 2 <= occupied_val_clusters < len(val_features):

        silhouette = float(
            silhouette_score(
                val_features,
                val_clusters,
                sample_size=SILHOUETTE_SAMPLE_SIZE,
                random_state=RANDOM_SEED
            )
        )

        dbi = float(
            davies_bouldin_score(
                val_features,
                val_clusters
            )
        )

        ch = float(
            calinski_harabasz_score(
                val_features,
                val_clusters
            )
        )

    # --------------------------------------------------------
    # 10.6 EXTERNAL CLUSTERING METRICS
    # --------------------------------------------------------

    ari = adjusted_rand_score(
        y_val,
        val_clusters
    )

    nmi = normalized_mutual_info_score(
        y_val,
        val_clusters
    )

    val_inertia = -model.score(
        val_features
    )

    # --------------------------------------------------------
    # 10.7 CLASSIFICATION REPORT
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

    assert np.isclose(
        val_accuracy,
        correct_predictions / len(y_val)
    )

    # --------------------------------------------------------
    # 10.8 COMPUTATIONAL ANALYSIS
    # --------------------------------------------------------

    train_feature_time = (
        train_hog_time + pca_fit_time
    )

    val_feature_time = (
        val_hog_time + pca_val_time
    )

    total_fitting_time = (
        train_feature_time + training_time
    )

    total_prediction_time = (
        val_feature_time + inference_time
    )

    processed_sample_draws = int(
        model.n_steps_ * BATCH_SIZE
    )

    maximum_batch_steps = (
        len(train_features)
        * MAX_ITER
        // BATCH_SIZE
    )

    assert model.n_steps_ == maximum_batch_steps

    explained_variance = (
        None
        if fitted_pca is None
        else float(
            fitted_pca.explained_variance_ratio_.sum()
            * 100
        )
    )

    # --------------------------------------------------------
    # 10.9 SAVE MODEL
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR / f"{feature_type}.joblib"
    )

    artifact = {
        "model": model,
        "pca": fitted_pca,

        "cluster_mapping": cluster_mapping,

        "normalization": True,
        "feature_type": feature_type,

        "use_hog": True,
        "hog_params": HOG_PARAMS,

        "n_features": n_features,

        "pca_components": (
            None
            if fitted_pca is None
            else PCA_COMPONENTS
        ),

        "n_clusters": N_CLUSTERS,
        "batch_size": BATCH_SIZE,

        "initialization": "k-means++",
        "random_seed": RANDOM_SEED,

        "n_init": N_INIT,
        "max_iter": MAX_ITER,
        "tol": TOLERANCE,

        "max_no_improvement":
            MAX_NO_IMPROVEMENT,

        "reassignment_ratio":
            REASSIGNMENT_RATIO,

        "model_params": model.get_params(),

        "sklearn_version": sklearn.__version__,
        "skimage_version": skimage.__version__
    }

    joblib.dump(
        artifact,
        model_path
    )

    # --------------------------------------------------------
    # 10.10 CONSOLIDATED RESULTS
    # --------------------------------------------------------

    result = {
        "experiment": experiment,
        "feature_type": feature_type,

        "features": n_features,
        "n_features": n_features,

        "use_hog": True,

        "pca_components": (
            None
            if fitted_pca is None
            else PCA_COMPONENTS
        ),

        "pca_explained_variance_percent":
            explained_variance,

        "n_clusters": N_CLUSTERS,
        "batch_size": BATCH_SIZE,

        "initialization": "k-means++",
        "random_seed": RANDOM_SEED,

        "n_init": N_INIT,
        "max_iter": MAX_ITER,
        "tol": TOLERANCE,

        "max_no_improvement":
            MAX_NO_IMPROVEMENT,

        "reassignment_ratio":
            REASSIGNMENT_RATIO,

        "training_accuracy_percent":
            float(train_accuracy * 100),

        "validation_accuracy_percent":
            float(val_accuracy * 100),

        "macro_precision":
            float(macro_precision),

        "macro_recall":
            float(macro_recall),

        "macro_f1":
            float(macro_f1),

        "weighted_f1":
            float(weighted_f1),

        "silhouette": silhouette,
        "davies_bouldin": dbi,
        "calinski_harabasz": ch,

        "ari": float(ari),
        "nmi": float(nmi),

        "training_inertia":
            float(model.inertia_),

        "validation_inertia":
            float(val_inertia),

        "training_normalization_time_seconds":
            train_normalization_time,

        "validation_normalization_time_seconds":
            val_normalization_time,

        "hog_training_time_seconds":
            train_hog_time,

        "hog_validation_time_seconds":
            val_hog_time,

        "pca_fitting_time_seconds":
            pca_fit_time,

        "pca_validation_time_seconds":
            pca_val_time,

        "training_feature_time_seconds":
            train_feature_time,

        "validation_feature_time_seconds":
            val_feature_time,

        "training_time_seconds":
            training_time,

        "total_fitting_time_seconds":
            total_fitting_time,

        "inference_time_seconds":
            inference_time,

        "total_prediction_time_seconds":
            total_prediction_time,

        "epochs":
            int(model.n_iter_),

        "batch_steps":
            int(model.n_steps_),

        "maximum_batch_steps":
            maximum_batch_steps,

        "processed_sample_draws":
            processed_sample_draws,

        "equivalent_dataset_passes":
            float(
                processed_sample_draws
                / len(train_features)
            ),

        "early_stopping_disabled": True,

        "occupied_training_clusters":
            int(len(occupied_training_ids)),

        "occupied_validation_clusters":
            occupied_val_clusters,

        "mapped_classes":
            len(mapped_digits),

        "mapped_digits":
            mapped_digits,

        "missing_digits":
            missing_digits,

        "clusters_per_digit":
            clusters_per_digit.tolist(),

        "empty_training_clusters":
            empty_training_clusters,

        "training_feature_memory_mib":
            float(
                train_features.nbytes / 1024**2
            ),

        "batch_feature_memory_kib":
            float(
                BATCH_SIZE
                * n_features
                * train_features.itemsize
                / 1024
            ),

        "centroid_parameters":
            N_CLUSTERS * n_features,

        "centroid_memory_kib":
            float(
                model.cluster_centers_.nbytes / 1024
            ),

        "model_file_size_bytes":
            model_path.stat().st_size,

        "correct_predictions":
            correct_predictions,

        "incorrect_predictions":
            incorrect_predictions,

        "accuracy_change_pp":
            float(
                val_accuracy * 100
                - baseline[
                    "validation_accuracy_percent"
                ]
            ),

        "speedup_vs_kmeans":
            float(
                KM_REFERENCES[
                    feature_type
                ]["training_time"]
                / training_time
            ),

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

        "reused_model": False
    }

    # --------------------------------------------------------
    # 10.11 SAVE EXPERIMENT RESULTS
    # --------------------------------------------------------

    with open(
        RESULTS_DIR / f"{feature_type}_results.json",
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
        / f"{feature_type}_confusion_matrix.npy",
        cm
    )

    all_results.append(result)

    # --------------------------------------------------------
    # 10.12 DISPLAY RESULTS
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

            print(f"{key:<43}: {value:.6f}")

        else:

            print(f"{key:<43}: {value}")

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

    for digit, value in enumerate(class_recall):

        print(
            f"Digit {digit}: "
            f"{100 * value:.3f}%"
        )

    print(f"\nSaved model: {model_path}")

    return result


# ============================================================
# 11. MBK-07B: HOG 324
# ============================================================

hog_result = run_experiment(
    experiment="MBK-07B",
    feature_type="hog_324",
    train_features=X_train_hog,
    val_features=X_val_hog,
    fitted_pca=None,
    pca_fit_time=0.0,
    pca_val_time=0.0
)


# ============================================================
# 12. MBK-07C: HOG + PCA 50
# ============================================================

hog_pca_result = run_experiment(
    experiment="MBK-07C",
    feature_type="hog_pca_50",
    train_features=X_train_hog_pca,
    val_features=X_val_hog_pca,
    fitted_pca=hog_pca,
    pca_fit_time=hog_pca_fitting_time,
    pca_val_time=hog_pca_validation_time
)


# ============================================================
# 13. SAVE CONSOLIDATED RESULTS
# ============================================================

assert len(all_results) == 3

with open(
    RESULTS_DIR / "feature_comparison.json",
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
    "feature_type",
    "n_features",
    "pca_components",
    "pca_explained_variance_percent",

    "n_clusters",
    "batch_size",
    "n_init",
    "max_iter",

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

    "hog_training_time_seconds",
    "hog_validation_time_seconds",

    "pca_fitting_time_seconds",
    "pca_validation_time_seconds",

    "training_feature_time_seconds",
    "validation_feature_time_seconds",

    "training_time_seconds",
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
    "batch_feature_memory_kib",
    "centroid_memory_kib",
    "model_file_size_bytes",

    "correct_predictions",
    "incorrect_predictions",

    "accuracy_change_pp",
    "speedup_vs_kmeans",

    "reused_model"
]

with open(
    RESULTS_DIR / "feature_comparison.csv",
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
# 14. FINAL RECOGNITION COMPARISON
# ============================================================

print("\n" + "=" * 120)
print("FINAL FEATURE RECOGNITION COMPARISON")
print("=" * 120)

print(
    f"{'Representation':>20}"
    f"{'Features':>10}"
    f"{'Train Acc %':>14}"
    f"{'Val Acc %':>14}"
    f"{'Macro F1':>13}"
    f"{'ARI':>12}"
    f"{'NMI':>12}"
)

for r in all_results:

    print(
        f"{r['feature_type']:>20}"
        f"{r['n_features']:>10}"
        f"{r['training_accuracy_percent']:>14.3f}"
        f"{r['validation_accuracy_percent']:>14.3f}"
        f"{r['macro_f1']:>13.6f}"
        f"{r['ari']:>12.6f}"
        f"{r['nmi']:>12.6f}"
    )


# ============================================================
# 15. FINAL CLUSTERING COMPARISON
# ============================================================

print("\n" + "=" * 100)
print("FINAL CLUSTERING COMPARISON")
print("=" * 100)

for r in all_results:

    print(f"\nRepresentation: {r['feature_type']}")

    for metric in [
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "ari",
        "nmi",
        "training_inertia",
        "validation_inertia"
    ]:

        value = r[metric]

        if value is None:

            print(f"{metric:<30}: N/A")

        else:

            print(f"{metric:<30}: {value:.6f}")


# ============================================================
# 16. FINAL COMPUTATIONAL COMPARISON
# ============================================================

print("\n" + "=" * 135)
print("FINAL COMPUTATIONAL COMPARISON")
print("=" * 135)

print(
    f"{'Representation':>20}"
    f"{'Feature(s)':>14}"
    f"{'MBK Fit(s)':>14}"
    f"{'Total Fit(s)':>15}"
    f"{'Val Feature(s)':>16}"
    f"{'Predict(s)':>14}"
    f"{'Total Pred(s)':>16}"
    f"{'Steps':>8}"
)

for r in all_results:

    print(
        f"{r['feature_type']:>20}"
        f"{r['training_feature_time_seconds']:>14.6f}"
        f"{r['training_time_seconds']:>14.6f}"
        f"{r['total_fitting_time_seconds']:>15.6f}"
        f"{r['validation_feature_time_seconds']:>16.6f}"
        f"{r['inference_time_seconds']:>14.6f}"
        f"{r['total_prediction_time_seconds']:>16.6f}"
        f"{r['batch_steps']:>8}"
    )


# ============================================================
# 17. CONVENTIONAL K-MEANS COMPARISON
# ============================================================

print("\n" + "=" * 120)
print("COMPARISON WITH CONVENTIONAL K-MEANS")
print("=" * 120)

print(
    f"{'Representation':>20}"
    f"{'KM Acc %':>12}"
    f"{'MBK Acc %':>12}"
    f"{'Gap pp':>12}"
    f"{'KM Fit(s)':>14}"
    f"{'MBK Fit(s)':>14}"
    f"{'Speedup':>12}"
)

for r in all_results:

    km = KM_REFERENCES[r["feature_type"]]

    gap = (
        km["accuracy"]
        - r["validation_accuracy_percent"]
    )

    speedup = (
        km["training_time"]
        / r["training_time_seconds"]
    )

    print(
        f"{r['feature_type']:>20}"
        f"{km['accuracy']:>12.3f}"
        f"{r['validation_accuracy_percent']:>12.3f}"
        f"{gap:>+12.3f}"
        f"{km['training_time']:>14.6f}"
        f"{r['training_time_seconds']:>14.6f}"
        f"{speedup:>12.3f}"
    )


# ============================================================
# 18. CLASS-WISE RECALL COMPARISON
# ============================================================

print("\n" + "=" * 100)
print("CLASS-WISE RECALL COMPARISON")
print("=" * 100)

print(
    f"{'Digit':>8}"
    f"{'Pixel PCA 50':>17}"
    f"{'HOG 324':>17}"
    f"{'HOG PCA 50':>17}"
)

for digit in range(10):

    print(
        f"{digit:>8}"
        f"{baseline['class_recall'][digit] * 100:>17.3f}"
        f"{hog_result['class_recall'][digit] * 100:>17.3f}"
        f"{hog_pca_result['class_recall'][digit] * 100:>17.3f}"
    )


# ============================================================
# 19. RECOGNITION ERROR IMPROVEMENT
# ============================================================

print("\n" + "=" * 100)
print("RECOGNITION ERROR IMPROVEMENT")
print("=" * 100)

base_errors = baseline["incorrect_predictions"]

for r in all_results:

    error_reduction = (
        (base_errors - r["incorrect_predictions"])
        / base_errors
        * 100
    )

    print(f"\nRepresentation: {r['feature_type']}")

    print(
        f"Accuracy improvement : "
        f"{r['accuracy_change_pp']:+.3f} pp"
    )

    print(
        f"Correct predictions  : "
        f"{r['correct_predictions']}"
    )

    print(
        f"Incorrect predictions: "
        f"{r['incorrect_predictions']}"
    )

    print(
        f"Relative error reduction: "
        f"{error_reduction:.3f}%"
    )


# ============================================================
# 20. MEMORY COMPARISON
# ============================================================

print("\n" + "=" * 100)
print("FEATURE AND MODEL MEMORY COMPARISON")
print("=" * 100)

for r in all_results:

    print(f"\nRepresentation: {r['feature_type']}")

    print(
        f"Training feature memory: "
        f"{r['training_feature_memory_mib']:.6f} MiB"
    )

    print(
        f"Batch feature memory   : "
        f"{r['batch_feature_memory_kib']:.6f} KiB"
    )

    print(
        f"Centroid memory        : "
        f"{r['centroid_memory_kib']:.6f} KiB"
    )

    print(
        f"Serialized model size  : "
        f"{r['model_file_size_bytes'] / 1024:.6f} KiB"
    )


# ============================================================
# 21. CANDIDATE MODEL SELECTION
# ============================================================

best_accuracy = max(
    all_results,
    key=lambda r: (
        r["validation_accuracy_percent"],
        r["macro_f1"]
    )
)

best_f1 = max(
    all_results,
    key=lambda r: r["macro_f1"]
)

fastest_clustering = min(
    all_results,
    key=lambda r: r["training_time_seconds"]
)

fastest_pipeline = min(
    all_results,
    key=lambda r: r["total_fitting_time_seconds"]
)

candidate_summary = {

    "highest_accuracy": {
        "feature_type": best_accuracy["feature_type"],
        "validation_accuracy_percent":
            best_accuracy["validation_accuracy_percent"],
        "model_path": best_accuracy["model_path"]
    },

    "highest_macro_f1": {
        "feature_type": best_f1["feature_type"],
        "macro_f1": best_f1["macro_f1"]
    },

    "fastest_clustering": {
        "feature_type":
            fastest_clustering["feature_type"],
        "training_time_seconds":
            fastest_clustering["training_time_seconds"]
    },

    "fastest_pipeline": {
        "feature_type":
            fastest_pipeline["feature_type"],
        "total_fitting_time_seconds":
            fastest_pipeline["total_fitting_time_seconds"]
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

print("\n" + "=" * 100)
print("CANDIDATE CONFIGURATIONS")
print("=" * 100)

for name, result in candidate_summary.items():

    print(f"\n{name.upper()}")

    for key, value in result.items():

        print(f"{key:<35}: {value}")


# ============================================================
# 22. COMPLETION
# ============================================================

print("\n" + "=" * 100)
print("MBK-07 COMPLETED SUCCESSFULLY")
print("=" * 100)

print(f"Models saved to  : {MODEL_DIR}")
print(f"Results saved to : {RESULTS_DIR}")

print("\nConfigurations evaluated : 3")
print("New model fits           : 2")
print("Reused reference model   : 1")

print("\nOriginal MNIST training dataset used.")
print("All 50,000 training images supplied to fit().")
print("All 10,000 validation images evaluated.")

print("No test data accessed.")
print("PCA fitted using training features only.")
print("No digit labels used during clustering fitting.")

print(
    "\nInertia is not directly comparable "
    "across different feature spaces."
)

print(
    "Memory values describe individual arrays "
    "and serialized models, not peak process memory."
)

print(
    "\nFinal feature representation selection "
    "requires result analysis."
)
