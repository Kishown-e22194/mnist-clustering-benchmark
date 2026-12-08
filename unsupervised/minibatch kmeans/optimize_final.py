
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

PREVIOUS_MODEL_DIR = (
    ROOT / "models" / "minibatch_kmeans" / "mbk07"
)

PREVIOUS_RESULTS_DIR = (
    ROOT / "results" / "minibatch_kmeans" / "mbk07"
)

MODEL_DIR = (
    ROOT / "models" / "minibatch_kmeans" / "mbk08"
)

RESULTS_DIR = (
    ROOT / "results" / "minibatch_kmeans" / "mbk08"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

PCA_DIMENSIONS = [50, 75, 100, 150, 200, 324]

CLUSTER_COUNTS = [60, 80, 100]

BATCH_SIZES = [128, 256, 512, 1024]

N_INIT_VALUES = [1, 3, 5, 10]

REASSIGNMENT_VALUES = [0.01, 0.05]

EPOCH_VALUES = [5, 10, 20, 50]

STABILITY_SEEDS = [7, 21, 42, 84, 123]

REFERENCE_SEED = 42

EVALUATION_SEED = 42

SILHOUETTE_SAMPLE_SIZE = 5000

ACCURACY_TOLERANCE_PP = 0.1

REFERENCE_PARAMS = {
    "dimensions": 324,
    "n_clusters": 100,
    "batch_size": 512,
    "n_init": 10,
    "max_iter": 10,
    "reassignment_ratio": 0.01,
    "random_seed": 42
}

HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (7, 7),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": False,
    "feature_vector": True,
    "channel_axis": None
}


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def save_json(path, data):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(data, file, indent=4)


def load_json(path):

    with open(path, encoding="utf-8") as file:

        return json.load(file)


# ============================================================
# 4. LOAD ORIGINAL DATASET LABELS AND HOG FEATURES
# ============================================================

print("=" * 100)
print("MBK-08: FINAL HYPERPARAMETER OPTIMIZATION")
print("=" * 100)

y_train = np.load(DATA_DIR / "y_train.npy")

y_val = np.load(DATA_DIR / "y_val.npy")

X_train_hog = np.load(
    PREVIOUS_RESULTS_DIR / "X_train_hog.npy"
)

X_val_hog = np.load(
    PREVIOUS_RESULTS_DIR / "X_val_hog.npy"
)

assert X_train_hog.shape == (50000, 324)
assert X_val_hog.shape == (10000, 324)

assert y_train.shape == (50000,)
assert y_val.shape == (10000,)

assert X_train_hog.dtype == np.float32
assert X_val_hog.dtype == np.float32

assert np.isfinite(X_train_hog).all()
assert np.isfinite(X_val_hog).all()

print(f"Training HOG features   : {X_train_hog.shape}")
print(f"Validation HOG features : {X_val_hog.shape}")

print(f"Scikit-learn : {sklearn.__version__}")
print(f"Scikit-image : {skimage.__version__}")


# ============================================================
# 5. VERIFY FEATURE CACHE
# ============================================================

metadata = load_json(
    PREVIOUS_RESULTS_DIR / "hog_feature_metadata.json"
)

expected_hog_metadata = json.loads(
    json.dumps(HOG_PARAMS)
)

assert metadata["hog_params"] == expected_hog_metadata

assert metadata["normalization"] == (
    "float32_divide_by_255"
)

assert metadata["skimage_version"] == skimage.__version__

assert metadata["training_shape"] == [50000, 324]

assert metadata["validation_shape"] == [10000, 324]

train_hog_time = metadata[
    "training_hog_time_seconds"
]

val_hog_time = metadata[
    "validation_hog_time_seconds"
]

rng = np.random.default_rng(42)

# Recompute selected descriptors to check feature alignment.

for split, features in [
    ("train", X_train_hog),
    ("val", X_val_hog)
]:

    raw_images = np.load(
        DATA_DIR / f"X_{split}.npy",
        mmap_mode="r"
    )

    assert raw_images.shape == (
        len(features), 28, 28
    )

    indices = rng.choice(
        len(features),
        size=20,
        replace=False
    )

    for index in indices:

        image = (
            raw_images[index].astype(np.float32)
            / np.float32(255.0)
        )

        descriptor = np.asarray(
            hog(
                image,
                visualize=False,
                **HOG_PARAMS
            ),
            dtype=np.float32
        )

        assert np.allclose(
            descriptor,
            features[index],
            rtol=1e-5,
            atol=1e-6
        ), f"HOG cache mismatch: {split}, {index}"

    del raw_images

print("\nHOG CACHE VERIFICATION PASSED")
print("Existing MBK-07 features reused.")


# ============================================================
# 6. LOAD REFERENCE MODELS
# ============================================================

hog_artifact = joblib.load(
    PREVIOUS_MODEL_DIR / "hog_324.joblib"
)

hog_pca_artifact = joblib.load(
    PREVIOUS_MODEL_DIR / "hog_pca_50.joblib"
)

base_model = hog_artifact["model"]

reference_hog = load_json(
    PREVIOUS_RESULTS_DIR / "hog_324_results.json"
)

reference_hog_pca = load_json(
    PREVIOUS_RESULTS_DIR / "hog_pca_50_results.json"
)

assert base_model.n_clusters == 100
assert base_model.batch_size == 512
assert base_model.init == "k-means++"
assert base_model.n_init == 10
assert base_model.max_iter == 10
assert base_model.tol == 0.0
assert base_model.max_no_improvement is None
assert base_model.reassignment_ratio == 0.01
assert base_model.random_state == 42
assert base_model.init_size is None
assert base_model.compute_labels is True

assert hog_pca_artifact["pca"].n_components_ == 50

assert (
    hog_pca_artifact["model"].get_params()
    == base_model.get_params()
)

assert hog_artifact["hog_params"] == HOG_PARAMS

assert hog_pca_artifact["hog_params"] == HOG_PARAMS

print("\nREFERENCE MODELS LOADED")

print(
    f"HOG 324 accuracy    : "
    f"{reference_hog['validation_accuracy_percent']:.3f}%"
)

print(
    f"HOG PCA 50 accuracy : "
    f"{reference_hog_pca['validation_accuracy_percent']:.3f}%"
)


# ============================================================
# 7. FEATURE CACHE
# ============================================================

feature_cache = {
    324: {
        "train": X_train_hog,
        "val": X_val_hog,
        "pca": None,
        "variance_percent": None,
        "pca_fit_time": 0.0,
        "pca_val_time": 0.0
    }
}


def get_features(dimensions):

    if dimensions in feature_cache:

        return feature_cache[dimensions]

    print("\n" + "-" * 80)

    print(
        f"PREPARING HOG PCA: "
        f"{dimensions} COMPONENTS"
    )

    if dimensions == 50:

        pca = hog_pca_artifact["pca"]

        X_train = pca.transform(X_train_hog)
        X_val = pca.transform(X_val_hog)

        pca_fit_time = reference_hog_pca[
            "pca_fitting_time_seconds"
        ]

        pca_val_time = reference_hog_pca[
            "pca_validation_time_seconds"
        ]

        print("Previously fitted PCA reused.")

    else:

        pca = PCA(
            n_components=dimensions,
            svd_solver="randomized",
            whiten=False,
            random_state=REFERENCE_SEED
        )

        start = time.perf_counter()

        pca.fit(X_train_hog)

        X_train = pca.transform(X_train_hog)

        pca_fit_time = (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        X_val = pca.transform(X_val_hog)

        pca_val_time = (
            time.perf_counter() - start
        )

    X_train = np.ascontiguousarray(
        X_train,
        dtype=np.float32
    )

    X_val = np.ascontiguousarray(
        X_val,
        dtype=np.float32
    )

    variance = float(
        pca.explained_variance_ratio_.sum() * 100
    )

    feature_cache[dimensions] = {

        "train": X_train,
        "val": X_val,
        "pca": pca,

        "variance_percent": variance,

        "pca_fit_time": pca_fit_time,

        "pca_val_time": pca_val_time
    }

    print(f"Training shape     : {X_train.shape}")
    print(f"Validation shape   : {X_val.shape}")
    print(f"Explained variance : {variance:.6f}%")

    return feature_cache[dimensions]


# ============================================================
# 8. CONFIGURATION IDENTIFIERS
# ============================================================

def configuration_key(params):

    return (
        params["dimensions"],
        params["n_clusters"],
        params["batch_size"],
        params["n_init"],
        params["max_iter"],
        params["reassignment_ratio"],
        params["random_seed"]
    )


def configuration_name(params):

    return (
        f"d_{params['dimensions']}"
        f"_k_{params['n_clusters']}"
        f"_b_{params['batch_size']}"
        f"_ninit_{params['n_init']}"
        f"_epochs_{params['max_iter']}"
        f"_reassign_{params['reassignment_ratio']:g}"
        f"_seed_{params['random_seed']}"
    )


# ============================================================
# 9. REGISTER PREVIOUSLY TRAINED MODELS
# ============================================================

experiment_cache = {}

all_results = []

stage_results = {}

stage_winners = {}


def register_reference(
    original_result,
    dimensions,
    model_path
):

    params = REFERENCE_PARAMS.copy()

    params["dimensions"] = dimensions

    result = original_result.copy()

    result.update(params)

    result["params"] = params.copy()

    result["configuration"] = configuration_name(
        params
    )

    result["source_experiment"] = (
        original_result["experiment"]
    )

    result["experiment"] = "MBK-08-REUSED"

    result["reused_model"] = True

    result["model_path"] = str(model_path)

    result["accuracy_change_pp"] = (
        result["validation_accuracy_percent"]
        - reference_hog["validation_accuracy_percent"]
    )

    experiment_cache[
        configuration_key(params)
    ] = result

    all_results.append(result)

    save_json(
        RESULTS_DIR
        / f"{result['configuration']}_results.json",
        result
    )


register_reference(
    reference_hog,
    324,
    PREVIOUS_MODEL_DIR / "hog_324.joblib"
)

register_reference(
    reference_hog_pca,
    50,
    PREVIOUS_MODEL_DIR / "hog_pca_50.joblib"
)


# ============================================================
# 10. CLUSTER-TO-DIGIT MAPPING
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
# 11. GENERAL EXPERIMENT FUNCTION
# ============================================================

def run_experiment(stage, params):

    key = configuration_key(params)

    name = configuration_name(params)

    print("\n" + "=" * 100)
    print(f"STAGE: {stage}")
    print(f"CONFIGURATION: {name}")
    print("=" * 100)

    # Avoid duplicate model fitting.

    if key in experiment_cache:

        result = experiment_cache[key]

        print("Existing configuration reused.")

        print(
            f"Validation accuracy: "
            f"{result['validation_accuracy_percent']:.3f}%"
        )

        return result

    dimensions = params["dimensions"]
    k = params["n_clusters"]
    batch_size = params["batch_size"]

    features = get_features(dimensions)

    X_train = features["train"]
    X_val = features["val"]
    pca = features["pca"]

    # --------------------------------------------------------
    # 11.1 MODEL CONFIGURATION
    # --------------------------------------------------------

    model = clone(base_model)

    model.set_params(

        n_clusters=k,

        batch_size=batch_size,

        n_init=params["n_init"],

        max_iter=params["max_iter"],

        reassignment_ratio=params[
            "reassignment_ratio"
        ],

        random_state=params["random_seed"],

        tol=0.0,

        max_no_improvement=None
    )

    # --------------------------------------------------------
    # 11.2 UNSUPERVISED MODEL FITTING
    # --------------------------------------------------------

    start = time.perf_counter()

    model.fit(X_train)

    training_time = (
        time.perf_counter() - start
    )

    train_clusters = model.labels_

    # --------------------------------------------------------
    # 11.3 TRAINING-DERIVED MAPPING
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
            cluster_mapping[i]
            for i in range(k)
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

    occupied_train_ids = np.unique(
        train_clusters
    )

    occupied_mapping = mapping_array[
        occupied_train_ids
    ]

    mapped_digits = sorted(
        set(occupied_mapping.tolist())
    )

    clusters_per_digit = np.bincount(
        occupied_mapping,
        minlength=10
    )

    # --------------------------------------------------------
    # 11.4 VALIDATION
    # --------------------------------------------------------

    start = time.perf_counter()

    val_clusters = model.predict(X_val)

    inference_time = (
        time.perf_counter() - start
    )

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
    # 11.5 CLUSTERING METRICS
    # --------------------------------------------------------

    occupied_val_clusters = int(
        len(np.unique(val_clusters))
    )

    silhouette = None
    dbi = None
    ch = None

    if 2 <= occupied_val_clusters < len(X_val):

        silhouette = float(
            silhouette_score(
                X_val,
                val_clusters,
                sample_size=SILHOUETTE_SAMPLE_SIZE,
                random_state=EVALUATION_SEED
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

    # --------------------------------------------------------
    # 11.6 CLASSIFICATION METRICS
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

    correct = int(
        np.sum(y_val == val_predictions)
    )

    incorrect = int(
        np.sum(y_val != val_predictions)
    )

    assert cm.sum() == len(y_val)

    assert np.trace(cm) == correct

    assert np.isclose(
        val_accuracy,
        correct / len(y_val)
    )

    # --------------------------------------------------------
    # 11.7 COMPUTATIONAL METRICS
    # --------------------------------------------------------

    train_feature_time = (
        train_hog_time
        + features["pca_fit_time"]
    )

    val_feature_time = (
        val_hog_time
        + features["pca_val_time"]
    )

    maximum_batch_steps = (
        len(X_train)
        * params["max_iter"]
        // batch_size
    )

    assert model.n_steps_ == maximum_batch_steps

    processed_draws = (
        int(model.n_steps_) * batch_size
    )

    feature_type = (
        "hog_324"
        if dimensions == 324
        else f"hog_pca_{dimensions}"
    )

    # --------------------------------------------------------
    # 11.8 SAVE MODEL
    # --------------------------------------------------------

    model_path = MODEL_DIR / f"{name}.joblib"

    artifact = {

        "model": model,

        "pca": pca,

        "cluster_mapping": cluster_mapping,

        "normalization": True,

        "feature_type": feature_type,

        "use_hog": True,

        "hog_params": HOG_PARAMS,

        "n_features": dimensions,

        "pca_components": (
            None
            if pca is None
            else dimensions
        ),

        "n_clusters": k,

        "batch_size": batch_size,

        "initialization": "k-means++",

        "random_seed": params["random_seed"],

        "n_init": params["n_init"],

        "max_iter": params["max_iter"],

        "tol": 0.0,

        "max_no_improvement": None,

        "reassignment_ratio":
            params["reassignment_ratio"],

        "model_params": model.get_params(),

        "sklearn_version": sklearn.__version__,

        "skimage_version": skimage.__version__
    }

    joblib.dump(
        artifact,
        model_path
    )

    # --------------------------------------------------------
    # 11.9 SAVE ALL RESULTS
    # --------------------------------------------------------

    result = {

        "experiment": stage,

        "configuration": name,

        "params": params.copy(),

        **params,

        "feature_type": feature_type,

        "features": dimensions,

        "n_features": dimensions,

        "use_hog": True,

        "pca_components": (
            None if pca is None else dimensions
        ),

        "pca_explained_variance_percent":
            features["variance_percent"],

        "initialization": "k-means++",

        "tol": 0.0,

        "max_no_improvement": None,

        "effective_init_size": (
            int(model._init_size)
            if hasattr(model, "_init_size")
            else None
        ),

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
            float(validation_inertia),

        "hog_training_time_seconds":
            train_hog_time,

        "hog_validation_time_seconds":
            val_hog_time,

        "pca_fitting_time_seconds":
            features["pca_fit_time"],

        "pca_validation_time_seconds":
            features["pca_val_time"],

        "training_feature_time_seconds":
            train_feature_time,

        "validation_feature_time_seconds":
            val_feature_time,

        "training_time_seconds":
            training_time,

        "total_fitting_time_seconds":
            train_feature_time + training_time,

        "inference_time_seconds":
            inference_time,

        "total_prediction_time_seconds":
            val_feature_time + inference_time,

        "epochs":
            int(model.n_iter_),

        "batch_steps":
            int(model.n_steps_),

        "maximum_batch_steps":
            maximum_batch_steps,

        "processed_sample_draws":
            processed_draws,

        "equivalent_dataset_passes":
            float(
                processed_draws / len(X_train)
            ),

        "early_stopping_disabled": True,

        "occupied_training_clusters":
            int(len(occupied_train_ids)),

        "occupied_validation_clusters":
            occupied_val_clusters,

        "mapped_classes":
            len(mapped_digits),

        "mapped_digits":
            mapped_digits,

        "missing_digits":
            sorted(
                set(range(10)) - set(mapped_digits)
            ),

        "clusters_per_digit":
            clusters_per_digit.tolist(),

        "empty_training_clusters":
            empty_training_clusters,

        "training_feature_memory_mib":
            float(X_train.nbytes / 1024**2),

        "batch_feature_memory_kib":
            float(
                batch_size
                * dimensions
                * X_train.itemsize
                / 1024
            ),

        "centroid_parameters":
            k * dimensions,

        "centroid_memory_kib":
            float(
                model.cluster_centers_.nbytes
                / 1024
            ),

        "model_file_size_bytes":
            model_path.stat().st_size,

        "correct_predictions":
            correct,

        "incorrect_predictions":
            incorrect,

        "accuracy_change_pp":
            float(
                val_accuracy * 100
                - reference_hog[
                    "validation_accuracy_percent"
                ]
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

    save_json(
        RESULTS_DIR / f"{name}_results.json",
        result
    )

    np.save(
        RESULTS_DIR / f"{name}_confusion_matrix.npy",
        cm
    )

    experiment_cache[key] = result

    all_results.append(result)

    print(f"Training accuracy : {train_accuracy * 100:.3f}%")

    print(f"Validation accuracy: {val_accuracy * 100:.3f}%")

    print(f"Macro F1           : {macro_f1:.6f}")

    print(f"Silhouette         : {silhouette}")

    print(f"ARI                : {ari:.6f}")

    print(f"NMI                : {nmi:.6f}")

    print(f"Training inertia   : {model.inertia_:.6f}")

    print(f"Training time      : {training_time:.6f} s")

    print(
        f"Total fitting time : "
        f"{result['total_fitting_time_seconds']:.6f} s"
    )

    print(f"Batch steps        : {model.n_steps_}")

    print(f"Mapped classes     : {len(mapped_digits)}/10")

    return result


# ============================================================
# 12. MODEL SELECTION FUNCTION
# ============================================================

def select_candidate(results):

    eligible = [
        r for r in results
        if r["mapped_classes"] == 10
    ]

    if not eligible:

        raise RuntimeError(
            "No candidate represents all ten digits."
        )

    highest_accuracy = max(
        r["validation_accuracy_percent"]
        for r in eligible
    )

    near_best = [

        r for r in eligible

        if r["validation_accuracy_percent"] >= (
            highest_accuracy
            - ACCURACY_TOLERANCE_PP
            - 1e-9
        )
    ]

    return min(

        near_best,

        key=lambda r: (

            r["training_time_seconds"],

            -r["validation_accuracy_percent"],

            -r["macro_f1"],

            r["centroid_parameters"]
        )
    )


def run_stage(
    stage,
    parameter,
    values,
    base_params
):

    results = []

    for value in values:

        params = base_params.copy()

        params[parameter] = value

        result = run_experiment(
            stage,
            params
        )

        entry = result.copy()

        entry["stage"] = stage

        entry["varied_parameter"] = parameter

        entry["varied_value"] = value

        results.append(entry)

    stage_results[stage] = results

    best = select_candidate(results)

    stage_winners[stage] = best

    print("\n" + "-" * 80)
    print(f"SELECTED CONFIGURATION: {stage}")
    print("-" * 80)

    print(f"{parameter}: {best[parameter]}")

    print(
        f"Validation accuracy : "
        f"{best['validation_accuracy_percent']:.3f}%"
    )

    print(
        f"Training time : "
        f"{best['training_time_seconds']:.6f} s"
    )

    save_json(
        RESULTS_DIR / "stage_results.json",
        stage_results
    )

    save_json(
        RESULTS_DIR / "stage_winners.json",
        stage_winners
    )

    return best["params"].copy()


# ============================================================
# 13. MBK-08A: FEATURE DIMENSIONS
# ============================================================

params = run_stage(

    "MBK-08A",

    "dimensions",

    PCA_DIMENSIONS,

    REFERENCE_PARAMS
)


# ============================================================
# 14. MBK-08B: CLUSTER COUNT
# ============================================================

params = run_stage(

    "MBK-08B",

    "n_clusters",

    CLUSTER_COUNTS,

    params
)


# ============================================================
# 15. MBK-08C: BATCH SIZE
# ============================================================

params = run_stage(

    "MBK-08C",

    "batch_size",

    BATCH_SIZES,

    params
)


# ============================================================
# 16. MBK-08D: INITIALIZATION COUNT
# ============================================================

params = run_stage(

    "MBK-08D",

    "n_init",

    N_INIT_VALUES,

    params
)


# ============================================================
# 17. MBK-08E: CENTROID REASSIGNMENT
# ============================================================

params = run_stage(

    "MBK-08E",

    "reassignment_ratio",

    REASSIGNMENT_VALUES,

    params
)


# ============================================================
# 18. MBK-08F: TRAINING EPOCHS
# ============================================================

params = run_stage(

    "MBK-08F",

    "max_iter",

    EPOCH_VALUES,

    params
)


# ============================================================
# 19. SELECT FINAL CONFIGURATION
# ============================================================

# Selection happens before the stability investigation.
# Only the predefined seed 42 is used.

selection_candidates = [

    r for r in all_results

    if r["random_seed"] == REFERENCE_SEED
]

highest_accuracy_model = max(

    selection_candidates,

    key=lambda r: (
        r["validation_accuracy_percent"],
        r["macro_f1"]
    )
)

final_result = select_candidate(
    selection_candidates
)

final_params = final_result["params"].copy()

assert final_params["random_seed"] == 42

print("\n" + "=" * 100)
print("FINAL CONFIGURATION SELECTED")
print("=" * 100)

for key, value in final_params.items():

    print(f"{key:<25}: {value}")

print(
    f"\nHighest observed accuracy : "
    f"{highest_accuracy_model['validation_accuracy_percent']:.3f}%"
)

print(
    f"Selected accuracy : "
    f"{final_result['validation_accuracy_percent']:.3f}%"
)

print(
    f"Selected fitting time : "
    f"{final_result['training_time_seconds']:.6f} s"
)

print(
    f"Accuracy tolerance: "
    f"{ACCURACY_TOLERANCE_PP} pp"
)


# ============================================================
# 20. MBK-08G: RANDOM SEED STABILITY
# ============================================================

stability_results = []

for seed in STABILITY_SEEDS:

    seed_params = final_params.copy()

    seed_params["random_seed"] = seed

    result = run_experiment(
        "MBK-08G",
        seed_params
    )

    entry = result.copy()

    entry["stage"] = "MBK-08G"

    entry["varied_parameter"] = "random_seed"

    entry["varied_value"] = seed

    stability_results.append(entry)

stage_results["MBK-08G"] = stability_results

assert len(stability_results) == 5


# ============================================================
# 21. STATISTICAL STABILITY ANALYSIS
# ============================================================

stability_metrics = [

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

    "total_fitting_time_seconds",

    "inference_time_seconds",

    "batch_steps"
]

stability_summary = {}

for metric in stability_metrics:

    values = np.array(

        [
            r[metric]
            for r in stability_results
            if r[metric] is not None
        ],

        dtype=np.float64
    )

    if len(values) == 0:

        stability_summary[metric] = None

        continue

    stability_summary[metric] = {

        "mean": float(np.mean(values)),

        "std": (
            float(np.std(values, ddof=1))
            if len(values) > 1
            else 0.0
        ),

        "min": float(np.min(values)),

        "max": float(np.max(values)),

        "median": float(np.median(values)),

        "count": int(len(values))
    }

save_json(
    RESULTS_DIR / "stability_summary.json",
    stability_summary
)


# ============================================================
# 22. ACCURACY-TIME PARETO FRONTIER
# ============================================================

pareto_results = []

for candidate in selection_candidates:

    dominated = any(

        other["validation_accuracy_percent"]
        >= candidate["validation_accuracy_percent"]

        and

        other["training_time_seconds"]
        <= candidate["training_time_seconds"]

        and

        (
            other["validation_accuracy_percent"]
            > candidate["validation_accuracy_percent"]

            or

            other["training_time_seconds"]
            < candidate["training_time_seconds"]
        )

        for other in selection_candidates
    )

    if not dominated:

        pareto_results.append(candidate)

pareto_results.sort(

    key=lambda r: r["training_time_seconds"]
)

save_json(
    RESULTS_DIR / "pareto_frontier.json",
    pareto_results
)


# ============================================================
# 23. SAVE FINAL FROZEN MODEL
# ============================================================

final_artifact = joblib.load(
    final_result["model_path"]
)

final_artifact["selection_dataset"] = "validation"

final_artifact["selection_seed"] = REFERENCE_SEED

final_artifact["selection_rule"] = (
    "Fastest observed clustering fitting time "
    "within 0.1 percentage points of highest "
    "validation accuracy among candidates "
    "with full digit coverage."
)

final_artifact["selection_metrics"] = final_result

final_artifact["stability_summary"] = (
    stability_summary
)

final_artifact["final_parameters"] = final_params

final_artifact["frozen_for_test"] = True

final_model_path = (

    MODEL_DIR / "final_minibatch_kmeans.joblib"
)

joblib.dump(
    final_artifact,
    final_model_path
)

final_summary = final_result.copy()

final_summary["source_model_path"] = (
    final_result["model_path"]
)

final_summary["model_path"] = str(
    final_model_path
)

final_summary["model_file_size_bytes"] = (
    final_model_path.stat().st_size
)

final_summary["selection_dataset"] = "validation"

final_summary["accuracy_tolerance_pp"] = (
    ACCURACY_TOLERANCE_PP
)

final_summary["stability_summary"] = (
    stability_summary
)

save_json(
    RESULTS_DIR / "final_model_results.json",
    final_summary
)

save_json(
    RESULTS_DIR / "highest_accuracy_model.json",
    highest_accuracy_model
)

np.save(

    RESULTS_DIR / "final_validation_confusion_matrix.npy",

    np.asarray(
        final_result["confusion_matrix"],
        dtype=np.int64
    )
)


# ============================================================
# 24. SAVE CONSOLIDATED RESULTS
# ============================================================

save_json(
    RESULTS_DIR / "all_experiments.json",
    all_results
)

save_json(
    RESULTS_DIR / "stage_results.json",
    stage_results
)

save_json(
    RESULTS_DIR / "stage_winners.json",
    stage_winners
)

save_json(
    RESULTS_DIR / "stability_results.json",
    stability_results
)

csv_fields = [

    "experiment",

    "configuration",

    "feature_type",

    "dimensions",

    "n_clusters",

    "batch_size",

    "n_init",

    "max_iter",

    "reassignment_ratio",

    "random_seed",

    "pca_explained_variance_percent",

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

    "training_feature_time_seconds",

    "training_time_seconds",

    "total_fitting_time_seconds",

    "validation_feature_time_seconds",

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

    "centroid_parameters",

    "centroid_memory_kib",

    "model_file_size_bytes",

    "correct_predictions",

    "incorrect_predictions",

    "accuracy_change_pp",

    "reused_model",

    "model_path"
]

with open(

    RESULTS_DIR / "optimization_comparison.csv",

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
# 25. PRINT STAGE RESULTS
# ============================================================

for stage, results in stage_results.items():

    print("\n" + "=" * 135)
    print(f"{stage}: EXPERIMENTAL COMPARISON")
    print("=" * 135)

    print(

        f"{'Value':>12}"

        f"{'Train Acc %':>14}"

        f"{'Val Acc %':>14}"

        f"{'Macro F1':>12}"

        f"{'ARI':>11}"

        f"{'NMI':>11}"

        f"{'Fit(s)':>12}"

        f"{'Total(s)':>12}"

        f"{'Steps':>10}"
    )

    for r in results:

        print(

            f"{str(r['varied_value']):>12}"

            f"{r['training_accuracy_percent']:>14.3f}"

            f"{r['validation_accuracy_percent']:>14.3f}"

            f"{r['macro_f1']:>12.6f}"

            f"{r['ari']:>11.6f}"

            f"{r['nmi']:>11.6f}"

            f"{r['training_time_seconds']:>12.6f}"

            f"{r['total_fitting_time_seconds']:>12.6f}"

            f"{r['batch_steps']:>10}"
        )


# ============================================================
# 26. PRINT STAGE WINNERS
# ============================================================

print("\n" + "=" * 100)
print("SELECTED CONFIGURATION FROM EACH STAGE")
print("=" * 100)

for stage, r in stage_winners.items():

    print(

        f"{stage} | "

        f"{r['varied_parameter']} = "

        f"{r['varied_value']} | "

        f"Accuracy = "

        f"{r['validation_accuracy_percent']:.3f}% | "

        f"Fit = "

        f"{r['training_time_seconds']:.6f} s"
    )


# ============================================================
# 27. PRINT STABILITY SUMMARY
# ============================================================

print("\n" + "=" * 120)
print("FINAL MODEL STABILITY ACROSS FIVE RANDOM SEEDS")
print("=" * 120)

print(

    f"{'Metric':<40}"

    f"{'Mean':>18}"

    f"{'SD':>18}"

    f"{'Minimum':>18}"

    f"{'Maximum':>18}"
)

for metric, stats in stability_summary.items():

    if stats is None:

        continue

    print(

        f"{metric:<40}"

        f"{stats['mean']:>18.6f}"

        f"{stats['std']:>18.6f}"

        f"{stats['min']:>18.6f}"

        f"{stats['max']:>18.6f}"
    )


# ============================================================
# 28. PRINT PARETO FRONTIER
# ============================================================

print("\n" + "=" * 120)
print("ACCURACY-TIME PARETO FRONTIER")
print("=" * 120)

for r in pareto_results:

    print(

        f"{r['configuration']} | "

        f"Accuracy: "

        f"{r['validation_accuracy_percent']:.3f}% | "

        f"Fit: "

        f"{r['training_time_seconds']:.6f} s"
    )


# ============================================================
# 29. FINAL MODEL RESULTS
# ============================================================

print("\n" + "=" * 100)
print("FINAL MINI-BATCH K-MEANS MODEL")
print("=" * 100)

excluded = {

    "params",

    "confusion_matrix",

    "classification_report",

    "cluster_details",

    "class_recall",

    "stability_summary"
}

for key, value in final_summary.items():

    if key in excluded:

        continue

    if isinstance(value, float):

        print(f"{key:<43}: {value:.6f}")

    else:

        print(f"{key:<43}: {value}")

print("\nFINAL VALIDATION CLASSIFICATION REPORT")

report = final_result["classification_report"]

print(
    f"{'Digit':>8}"
    f"{'Precision':>14}"
    f"{'Recall':>14}"
    f"{'F1':>14}"
    f"{'Support':>12}"
)

for digit in range(10):

    r = report[str(digit)]

    print(

        f"{digit:>8}"

        f"{r['precision']:>14.6f}"

        f"{r['recall']:>14.6f}"

        f"{r['f1-score']:>14.6f}"

        f"{int(r['support']):>12}"
    )

print("\nFINAL VALIDATION CONFUSION MATRIX")

print(
    np.asarray(
        final_result["confusion_matrix"]
    )
)

print("\nCLASS-WISE RECALL")

for digit, recall_value in enumerate(

    final_result["class_recall"]
):

    print(

        f"Digit {digit}: "

        f"{100 * recall_value:.3f}%"
    )


# ============================================================
# 30. COMPARISON WITH PREVIOUS RESULTS
# ============================================================

print("\n" + "=" * 100)
print("FINAL EXPERIMENTAL DEVELOPMENT")
print("=" * 100)

progression = [

    ("MBK-01 Normalized baseline", 53.120),

    ("MBK-02 PCA 50", 57.330),

    ("MBK-03 K=100", 85.610),

    ("MBK-04 Batch 512", 85.800),

    ("MBK-05 K-Means++", 85.800),

    ("MBK-06 Extended training", 86.430),

    ("MBK-07 HOG 324", 92.700),

    (
        "MBK-08 Final optimization",

        final_result[
            "validation_accuracy_percent"
        ]
    )
]

for stage, accuracy in progression:

    print(f"{stage:<35}: {accuracy:.3f}%")

overall_gain = (

    final_result["validation_accuracy_percent"]

    - 53.120
)

hog_gain = (

    final_result["validation_accuracy_percent"]

    - 92.700
)

print(f"\nOverall accuracy gain: {overall_gain:+.3f} pp")

print(f"Gain over MBK-07     : {hog_gain:+.3f} pp")

print("\nCOMPARISON WITH FINAL CONVENTIONAL K-MEANS")

print("K-Means validation accuracy : 93.750%")

print(

    f"Mini-Batch validation accuracy: "

    f"{final_result['validation_accuracy_percent']:.3f}%"
)

print(

    f"Accuracy gap: "

    f"{93.750 - final_result['validation_accuracy_percent']:+.3f} pp"
)

print("K-Means fitting time: 7.108558 s")

print(

    f"Mini-Batch fitting time: "

    f"{final_result['training_time_seconds']:.6f} s"
)

print(

    f"Observed fitting speedup: "

    f"{7.108558 / final_result['training_time_seconds']:.3f}x"
)

print(
    "Comparison uses independently optimized "
    "configurations and previously recorded timings."
)


# ============================================================
# 31. COMPLETION
# ============================================================

new_fits = sum(

    not r["reused_model"]

    for r in all_results
)

reused_models = sum(

    r["reused_model"]

    for r in all_results
)

print("\n" + "=" * 100)
print("MBK-08 COMPLETED SUCCESSFULLY")
print("=" * 100)

print(f"Unique configurations : {len(all_results)}")

print(f"New model fits        : {new_fits}")

print(f"Reused models         : {reused_models}")

print(f"\nModels directory  : {MODEL_DIR}")

print(f"Results directory : {RESULTS_DIR}")

print(f"\nFINAL FROZEN MODEL: {final_model_path}")

