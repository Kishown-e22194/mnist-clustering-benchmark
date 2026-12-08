
import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn

from sklearn.base import clone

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
    / "mbk04" / "batch_512.joblib"
)

BASE_RESULTS_PATH = (
    ROOT / "results" / "minibatch_kmeans"
    / "mbk04" / "batch_512_results.json"
)

MODEL_DIR = (
    ROOT / "models" / "minibatch_kmeans" / "mbk06"
)

RESULTS_DIR = (
    ROOT / "results" / "minibatch_kmeans" / "mbk06"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

N_CLUSTERS = 100
PCA_COMPONENTS = 50
BATCH_SIZE = 512

RANDOM_SEED = 42
EVALUATION_SEED = 42

SILHOUETTE_SAMPLE_SIZE = 5000

REFERENCE_PARAMS = {
    "max_iter": 300,
    "tol": 1e-4,
    "n_init": 10,
    "max_no_improvement": 10,
    "reassignment_ratio": 0.01
}

MAX_ITER_VALUES = [
    25, 50, 100, 200, 300, 500
]

TOLERANCE_VALUES = [
    0.0, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6
]

N_INIT_VALUES = [
    1, 3, 5, 10, 20
]

NO_IMPROVEMENT_VALUES = [
    5, 10, 20, 50, 100, None
]

REASSIGNMENT_VALUES = [
    0.0, 0.001, 0.01, 0.05, 0.1
]

EXTENDED_EPOCHS = [
    5, 10, 20, 50, 100
]

KM_REFERENCE_ACCURACY = 86.880

KM_REFERENCE_TIME = 11.198125

KM_OPTIMIZED_ACCURACY = 87.220

KM_OPTIMIZED_TIME = 3.616150


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("=" * 100)
print("MBK-06: CONVERGENCE AND EXTENDED TRAINING")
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


# ============================================================
# 4. LOAD REFERENCE MODEL AND FITTED PCA
# ============================================================

print("\nLOADING REFERENCE MODEL")

base_artifact = joblib.load(BASE_MODEL_PATH)

base_model = base_artifact["model"]
pca = base_artifact["pca"]

assert pca.n_components_ == PCA_COMPONENTS

assert base_model.n_clusters == N_CLUSTERS
assert base_model.batch_size == BATCH_SIZE
assert base_model.init == "k-means++"
assert base_model.random_state == RANDOM_SEED
assert base_model.init_size is None
assert base_model.compute_labels is True

for key, expected_value in REFERENCE_PARAMS.items():

    actual_value = base_model.get_params()[key]

    assert actual_value == expected_value, (
        f"Unexpected reference parameter: {key}"
    )

explained_variance = float(
    pca.explained_variance_ratio_.sum() * 100
)

print(f"PCA components : {PCA_COMPONENTS}")
print(f"Clusters       : {N_CLUSTERS}")
print(f"Batch size     : {BATCH_SIZE}")

print(
    f"Explained variance: "
    f"{explained_variance:.6f}%"
)

print("Existing PCA transformation reused.")


# ============================================================
# 5. NORMALIZATION AND PCA TRANSFORMATION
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

del X_train_raw
del X_val_raw
del X_train
del X_val

assert X_train_pca.shape == (50000, 50)
assert X_val_pca.shape == (10000, 50)

print("\nPREPROCESSING COMPLETED")

print(f"Training features   : {X_train_pca.shape}")
print(f"Validation features : {X_val_pca.shape}")

print(
    f"Training feature memory: "
    f"{X_train_pca.nbytes / 1024**2:.6f} MiB"
)

print("No PCA refitting performed.")


# ============================================================
# 6. CONFIGURATION IDENTIFIER
# ============================================================

def configuration_key(params):

    return (
        params["max_iter"],
        params["tol"],
        params["n_init"],
        params["max_no_improvement"],
        params["reassignment_ratio"]
    )


def configuration_name(params):

    return (
        f"iter_{params['max_iter']}"
        f"_tol_{params['tol']:.0e}"
        f"_ninit_{params['n_init']}"
        f"_patience_{params['max_no_improvement']}"
        f"_reassign_{params['reassignment_ratio']:g}"
    )


# ============================================================
# 7. LOAD REFERENCE RESULTS
# ============================================================

with open(
    BASE_RESULTS_PATH,
    encoding="utf-8"
) as file:

    reference = json.load(file)

reference_pca_fitting_time = reference[
    "reference_pca_fitting_time_seconds"
]

reference["source_experiment"] = reference["experiment"]

reference["experiment"] = "MBK-06-REFERENCE"

reference["configuration"] = configuration_name(
    REFERENCE_PARAMS
)

reference["initialization"] = "k-means++"
reference["random_seed"] = RANDOM_SEED

reference.update(REFERENCE_PARAMS)

reference["tolerance"] = REFERENCE_PARAMS["tol"]

reference["maximum_batch_steps"] = (
    len(X_train_pca)
    * REFERENCE_PARAMS["max_iter"]
    // BATCH_SIZE
)

reference["reached_iteration_budget"] = (
    reference["batch_steps"]
    >= reference["maximum_batch_steps"]
)

reference["early_stopping_disabled"] = False

reference["stopping_status"] = (
    "iteration_budget_reached"
    if reference["reached_iteration_budget"]
    else "early_stopping"
)

reference["model_path"] = str(BASE_MODEL_PATH)

reference["reused_model"] = True

reference["accuracy_change_pp"] = 0.0

reference["speedup_vs_reference"] = 1.0

reference["speedup_vs_kmeans"] = (
    KM_REFERENCE_TIME
    / reference["training_time_seconds"]
)

reference["accuracy_gap_vs_kmeans_pp"] = (
    KM_REFERENCE_ACCURACY
    - reference["validation_accuracy_percent"]
)

reference["speedup_vs_optimized_kmeans"] = (
    KM_OPTIMIZED_TIME
    / reference["training_time_seconds"]
)

reference["accuracy_gap_vs_optimized_kmeans_pp"] = (
    KM_OPTIMIZED_ACCURACY
    - reference["validation_accuracy_percent"]
)

experiment_cache = {
    configuration_key(REFERENCE_PARAMS): reference
}

all_results = [reference]

stage_results = {}

with open(
    RESULTS_DIR / "reference_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(reference, file, indent=4)

print("\nREFERENCE CONFIGURATION")

print(
    f"Validation accuracy : "
    f"{reference['validation_accuracy_percent']:.3f}%"
)

print(
    f"Training time       : "
    f"{reference['training_time_seconds']:.6f} s"
)

print(
    f"Batch steps         : "
    f"{reference['batch_steps']}"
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
# 9. GENERAL EXPERIMENT FUNCTION
# ============================================================

def run_experiment(stage, params):

    key = configuration_key(params)

    name = configuration_name(params)

    print("\n" + "=" * 100)
    print(f"STAGE: {stage}")
    print(f"CONFIGURATION: {name}")
    print("=" * 100)

    # --------------------------------------------------------
    # 9.1 REUSE DUPLICATE CONFIGURATIONS
    # --------------------------------------------------------

    if key in experiment_cache:

        result = experiment_cache[key]

        print("Existing configuration reused.")

        print(
            f"Validation accuracy: "
            f"{result['validation_accuracy_percent']:.3f}%"
        )

        return result

    # --------------------------------------------------------
    # 9.2 CREATE NEW UNFITTED MODEL
    # --------------------------------------------------------

    model = clone(base_model)

    model.set_params(**params)

    for parameter, value in params.items():

        print(f"{parameter:<25}: {value}")

    # --------------------------------------------------------
    # 9.3 TRAIN MODEL
    # --------------------------------------------------------

    print("\nTRAINING MINI-BATCH K-MEANS")

    start = time.perf_counter()

    model.fit(X_train_pca)

    training_time = (
        time.perf_counter() - start
    )

    train_clusters = model.labels_

    print("Training completed.")

    print(f"Training time : {training_time:.6f} s")
    print(f"Training inertia: {model.inertia_:.6f}")
    print(f"Epochs        : {model.n_iter_}")
    print(f"Batch steps   : {model.n_steps_}")

    # --------------------------------------------------------
    # 9.4 TRAINING-DERIVED CLUSTER MAPPING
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

    # --------------------------------------------------------
    # 9.5 VALIDATION PREDICTION
    # --------------------------------------------------------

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
        average="weighted",
        zero_division=0
    )

    # --------------------------------------------------------
    # 9.6 CLUSTERING METRICS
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
                random_state=EVALUATION_SEED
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

    assert np.isclose(
        val_accuracy,
        correct_predictions / len(y_val)
    )

    # --------------------------------------------------------
    # 9.8 CONVERGENCE ANALYSIS
    # --------------------------------------------------------

    maximum_batch_steps = (
        len(X_train_pca)
        * params["max_iter"]
        // BATCH_SIZE
    )

    actual_batch_steps = int(
        model.n_steps_
    )

    processed_sample_draws = (
        actual_batch_steps
        * BATCH_SIZE
    )

    equivalent_passes = (
        processed_sample_draws
        / len(X_train_pca)
    )

    reached_iteration_budget = (
        actual_batch_steps
        >= maximum_batch_steps
    )

    early_stopping_disabled = (
        params["tol"] == 0.0
        and params["max_no_improvement"] is None
    )

    if reached_iteration_budget:

        stopping_status = (
            "iteration_budget_reached"
        )

    else:

        stopping_status = "early_stopping"

    # If both stopping mechanisms are disabled,
    # the complete update budget is expected.

    if early_stopping_disabled:

        assert reached_iteration_budget, (
            "Unexpected early termination."
        )

    budget_utilization = (
        actual_batch_steps
        / maximum_batch_steps
        * 100
    )

    # --------------------------------------------------------
    # 9.9 SAVE TRAINED MODEL
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR / f"{name}.joblib"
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

        "batch_size": BATCH_SIZE,

        "initialization": "k-means++",
        "random_seed": RANDOM_SEED,

        "max_iter": params["max_iter"],
        "tol": params["tol"],
        "n_init": params["n_init"],

        "max_no_improvement":
            params["max_no_improvement"],

        "reassignment_ratio":
            params["reassignment_ratio"],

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
    # 9.10 CONSOLIDATE RESULTS
    # --------------------------------------------------------

    result = {

        "experiment": stage,

        "configuration": name,

        "initialization": "k-means++",
        "random_seed": RANDOM_SEED,

        "features": PCA_COMPONENTS,
        "n_clusters": N_CLUSTERS,
        "batch_size": BATCH_SIZE,

        **params,

        "tolerance": params["tol"],

        "effective_init_size": (
            int(model._init_size)
            if hasattr(model, "_init_size")
            else None
        ),

        "explained_variance_percent":
            explained_variance,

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
            actual_batch_steps,

        "maximum_batch_steps":
            maximum_batch_steps,

        "batch_budget_utilization_percent":
            float(budget_utilization),

        "processed_sample_draws":
            processed_sample_draws,

        "equivalent_dataset_passes":
            float(equivalent_passes),

        "reached_iteration_budget":
            reached_iteration_budget,

        "early_stopping_disabled":
            early_stopping_disabled,

        "stopping_status":
            stopping_status,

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
                X_train_pca.nbytes / 1024**2
            ),

        "batch_feature_memory_kib":
            float(
                BATCH_SIZE
                * PCA_COMPONENTS
                * X_train_pca.itemsize
                / 1024
            ),

        "centroid_parameters":
            N_CLUSTERS * PCA_COMPONENTS,

        "centroid_memory_kib":
            float(
                model.cluster_centers_.nbytes
                / 1024
            ),

        "model_file_size_bytes":
            model_path.stat().st_size,

        "accuracy_change_pp":
            float(
                val_accuracy * 100
                - reference[
                    "validation_accuracy_percent"
                ]
            ),

        "speedup_vs_reference":
            float(
                reference["training_time_seconds"]
                / training_time
            ),

        "speedup_vs_kmeans":
            float(
                KM_REFERENCE_TIME
                / training_time
            ),

        "accuracy_gap_vs_kmeans_pp":
            float(
                KM_REFERENCE_ACCURACY
                - val_accuracy * 100
            ),

        "speedup_vs_optimized_kmeans":
            float(
                KM_OPTIMIZED_TIME
                / training_time
            ),

        "accuracy_gap_vs_optimized_kmeans_pp":
            float(
                KM_OPTIMIZED_ACCURACY
                - val_accuracy * 100
            ),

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
    # 9.11 SAVE RESULTS
    # --------------------------------------------------------

    with open(
        RESULTS_DIR / f"{name}_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(result, file, indent=4)

    np.save(
        RESULTS_DIR
        / f"{name}_confusion_matrix.npy",
        cm
    )

    experiment_cache[key] = result

    all_results.append(result)

    # --------------------------------------------------------
    # 9.12 DISPLAY RESULTS
    # --------------------------------------------------------

    print("\nEXPERIMENT RESULTS")

    excluded = {
        "confusion_matrix",
        "classification_report",
        "cluster_details",
        "class_recall"
    }

    for key_name, value in result.items():

        if key_name in excluded:
            continue

        if isinstance(value, float):

            print(
                f"{key_name:<45}: {value:.6f}"
            )

        else:

            print(
                f"{key_name:<45}: {value}"
            )

    print("\nCONFUSION MATRIX")

    print(cm)

    print("\nCLASS-WISE RECALL")

    for digit, value in enumerate(class_recall):

        print(
            f"Digit {digit}: {value * 100:.3f}%"
        )

    print(f"\nSaved model: {model_path}")

    return result


# ============================================================
# 10. ONE-PARAMETER EXPERIMENT FUNCTION
# ============================================================

def run_parameter_stage(
    stage,
    parameter,
    values
):

    results = []

    for value in values:

        params = REFERENCE_PARAMS.copy()

        params[parameter] = value

        result = run_experiment(
            stage,
            params
        )

        stage_entry = result.copy()

        stage_entry["stage"] = stage

        stage_entry["varied_parameter"] = (
            parameter
        )

        stage_entry["varied_value"] = value

        results.append(stage_entry)

    stage_results[stage] = results


# ============================================================
# 11. MBK-06A: MAXIMUM ITERATIONS
# ============================================================

run_parameter_stage(
    "MBK-06A",
    "max_iter",
    MAX_ITER_VALUES
)


# ============================================================
# 12. MBK-06B: CONVERGENCE TOLERANCE
# ============================================================

run_parameter_stage(
    "MBK-06B",
    "tol",
    TOLERANCE_VALUES
)


# ============================================================
# 13. MBK-06C: INITIALIZATION COUNT
# ============================================================

run_parameter_stage(
    "MBK-06C",
    "n_init",
    N_INIT_VALUES
)


# ============================================================
# 14. MBK-06D: INERTIA EARLY-STOPPING PATIENCE
# ============================================================

run_parameter_stage(
    "MBK-06D",
    "max_no_improvement",
    NO_IMPROVEMENT_VALUES
)


# ============================================================
# 15. MBK-06E: CENTROID REASSIGNMENT RATIO
# ============================================================

run_parameter_stage(
    "MBK-06E",
    "reassignment_ratio",
    REASSIGNMENT_VALUES
)


# ============================================================
# 16. MBK-06F: EXTENDED TRAINING
# ============================================================

extended_results = []

for epochs in EXTENDED_EPOCHS:

    params = REFERENCE_PARAMS.copy()

    params.update({

        "max_iter": epochs,

        "tol": 0.0,

        "max_no_improvement": None
    })

    result = run_experiment(
        "MBK-06F",
        params
    )

    stage_entry = result.copy()

    stage_entry["stage"] = "MBK-06F"

    stage_entry["varied_parameter"] = (
        "extended_training_epochs"
    )

    stage_entry["varied_value"] = epochs

    extended_results.append(stage_entry)

stage_results["MBK-06F"] = extended_results


# ============================================================
# 17. SAVE COMPLETE EXPERIMENT RESULTS
# ============================================================

assert len(all_results) == 29

with open(
    RESULTS_DIR / "convergence_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        all_results,
        file,
        indent=4
    )

with open(
    RESULTS_DIR / "stage_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        stage_results,
        file,
        indent=4
    )

csv_fields = [

    "experiment",
    "configuration",
    "features",
    "n_clusters",
    "batch_size",

    "max_iter",
    "tol",
    "n_init",
    "max_no_improvement",
    "reassignment_ratio",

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
    "total_prediction_time_seconds",

    "epochs",
    "batch_steps",
    "maximum_batch_steps",
    "batch_budget_utilization_percent",
    "processed_sample_draws",
    "equivalent_dataset_passes",

    "early_stopping_disabled",
    "reached_iteration_budget",
    "stopping_status",

    "mapped_classes",
    "occupied_training_clusters",
    "occupied_validation_clusters",

    "centroid_memory_kib",
    "model_file_size_bytes",

    "accuracy_change_pp",
    "speedup_vs_reference",

    "speedup_vs_kmeans",
    "accuracy_gap_vs_kmeans_pp",

    "speedup_vs_optimized_kmeans",
    "accuracy_gap_vs_optimized_kmeans_pp",

    "correct_predictions",
    "incorrect_predictions",

    "model_path",
    "reused_model"
]

with open(
    RESULTS_DIR / "convergence_comparison.csv",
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
# 18. PRINT STAGE-BY-STAGE COMPARISON
# ============================================================

stage_titles = {

    "MBK-06A":
        "MAXIMUM ITERATIONS",

    "MBK-06B":
        "CONVERGENCE TOLERANCE",

    "MBK-06C":
        "INITIALIZATION COUNT",

    "MBK-06D":
        "EARLY-STOPPING PATIENCE",

    "MBK-06E":
        "CENTROID REASSIGNMENT",

    "MBK-06F":
        "EXTENDED TRAINING WITHOUT EARLY STOPPING"
}

for stage, results in stage_results.items():

    print("\n" + "=" * 130)

    print(
        f"{stage}: {stage_titles[stage]}"
    )

    print("=" * 130)

    print(
        f"{'Value':>12}"
        f"{'Train Acc %':>14}"
        f"{'Val Acc %':>14}"
        f"{'Macro F1':>12}"
        f"{'Inertia':>17}"
        f"{'Fit(s)':>12}"
        f"{'Epochs':>9}"
        f"{'Steps':>10}"
        f"{'Budget hit':>13}"
    )

    for r in results:

        print(
            f"{str(r['varied_value']):>12}"
            f"{r['training_accuracy_percent']:>14.3f}"
            f"{r['validation_accuracy_percent']:>14.3f}"
            f"{r['macro_f1']:>12.6f}"
            f"{r['training_inertia']:>17.3f}"
            f"{r['training_time_seconds']:>12.6f}"
            f"{r['epochs']:>9}"
            f"{r['batch_steps']:>10}"
            f"{str(r['reached_iteration_budget']):>13}"
        )


# ============================================================
# 19. CLUSTERING QUALITY COMPARISON
# ============================================================

print("\n" + "=" * 130)
print("CLUSTERING QUALITY COMPARISON")
print("=" * 130)

for stage, results in stage_results.items():

    print(f"\n{stage}: {stage_titles[stage]}")

    print(
        f"{'Value':>12}"
        f"{'Silhouette':>14}"
        f"{'DBI':>14}"
        f"{'CH':>14}"
        f"{'ARI':>14}"
        f"{'NMI':>14}"
    )

    for r in results:

        print(
            f"{str(r['varied_value']):>12}"
            f"{str(r['silhouette']):>14.14}"
            f"{str(r['davies_bouldin']):>14.14}"
            f"{str(r['calinski_harabasz']):>14.14}"
            f"{r['ari']:>14.6f}"
            f"{r['nmi']:>14.6f}"
        )


# ============================================================
# 20. EXTENDED TRAINING ANALYSIS
# ============================================================

print("\n" + "=" * 130)
print("EXTENDED TRAINING ANALYSIS")
print("=" * 130)

print(
    f"{'Epochs':>9}"
    f"{'Steps':>10}"
    f"{'Passes':>10}"
    f"{'Accuracy %':>14}"
    f"{'Gain pp':>12}"
    f"{'Fit(s)':>12}"
    f"{'KM Speedup':>14}"
    f"{'KM Gap pp':>14}"
)

for r in extended_results:

    print(
        f"{r['max_iter']:>9}"
        f"{r['batch_steps']:>10}"
        f"{r['equivalent_dataset_passes']:>10.3f}"
        f"{r['validation_accuracy_percent']:>14.3f}"
        f"{r['accuracy_change_pp']:>+12.3f}"
        f"{r['training_time_seconds']:>12.6f}"
        f"{r['speedup_vs_kmeans']:>14.3f}"
        f"{r['accuracy_gap_vs_kmeans_pp']:>14.3f}"
    )


# ============================================================
# 21. ACCURACY-TIME PARETO FRONTIER
# ============================================================

# A configuration is dominated if another configuration
# achieves at least the same accuracy with no more
# training time, and improves one of the two metrics.

pareto_results = []

for candidate in all_results:

    dominated = False

    for other in all_results:

        better_accuracy = (
            other["validation_accuracy_percent"]
            >= candidate["validation_accuracy_percent"]
        )

        better_time = (
            other["training_time_seconds"]
            <= candidate["training_time_seconds"]
        )

        strictly_better = (

            other["validation_accuracy_percent"]
            > candidate["validation_accuracy_percent"]

            or

            other["training_time_seconds"]
            < candidate["training_time_seconds"]
        )

        if (
            better_accuracy
            and better_time
            and strictly_better
        ):

            dominated = True
            break

    if not dominated:

        pareto_results.append(candidate)

pareto_results.sort(
    key=lambda r: r["training_time_seconds"]
)

with open(
    RESULTS_DIR / "pareto_frontier.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        pareto_results,
        file,
        indent=4
    )

print("\n" + "=" * 130)
print("ACCURACY-TIME PARETO FRONTIER")
print("=" * 130)

for r in pareto_results:

    print(f"\nConfiguration: {r['configuration']}")

    print(
        f"Validation accuracy : "
        f"{r['validation_accuracy_percent']:.3f}%"
    )

    print(
        f"Training time       : "
        f"{r['training_time_seconds']:.6f} s"
    )

    print(
        f"Batch steps         : "
        f"{r['batch_steps']}"
    )

    print(
        f"K-Means speedup     : "
        f"{r['speedup_vs_kmeans']:.3f}x"
    )


# ============================================================
# 22. IDENTIFY CANDIDATE CONFIGURATIONS
# ============================================================

best_accuracy = max(

    all_results,

    key=lambda r: (

        r["validation_accuracy_percent"],

        r["macro_f1"],

        -r["training_time_seconds"]
    )
)

best_f1 = max(
    all_results,
    key=lambda r: r["macro_f1"]
)

lowest_inertia = min(
    all_results,
    key=lambda r: r["training_inertia"]
)

fastest_model = min(
    all_results,
    key=lambda r: r["training_time_seconds"]
)

best_extended_model = max(
    extended_results,
    key=lambda r: (
        r["validation_accuracy_percent"],
        -r["training_time_seconds"]
    )
)

# Accuracy improvement without losing the observed
# fitting-time advantage over KM-03.

faster_than_kmeans = [

    r for r in all_results

    if (
        r["training_time_seconds"]
        < KM_REFERENCE_TIME
    )
]

best_faster_model = max(

    faster_than_kmeans,

    key=lambda r: (
        r["validation_accuracy_percent"],
        -r["training_time_seconds"]
    ),

    default=None
)

# Additional comparison against KM-05,
# which uses optimized convergence parameters.

faster_than_optimized_kmeans = [

    r for r in all_results

    if (
        r["training_time_seconds"]
        < KM_OPTIMIZED_TIME
    )
]

best_faster_optimized_model = max(

    faster_than_optimized_kmeans,

    key=lambda r: (
        r["validation_accuracy_percent"],
        -r["training_time_seconds"]
    ),

    default=None
)

# Identify fast candidates within 0.1 percentage
# points of the highest observed accuracy.

near_best_models = [

    r for r in all_results

    if (
        r["validation_accuracy_percent"]
        >= best_accuracy[
            "validation_accuracy_percent"
        ] - 0.1 - 1e-9
    )
]

fastest_near_best = min(

    near_best_models,

    key=lambda r: r["training_time_seconds"]
)


# ============================================================
# 23. CANDIDATE SUMMARY
# ============================================================

def candidate_information(result):

    if result is None:

        return None

    return {

        "configuration":
            result["configuration"],

        "max_iter":
            result["max_iter"],

        "tol":
            result["tol"],

        "n_init":
            result["n_init"],

        "max_no_improvement":
            result["max_no_improvement"],

        "reassignment_ratio":
            result["reassignment_ratio"],

        "validation_accuracy_percent":
            result["validation_accuracy_percent"],

        "macro_f1":
            result["macro_f1"],

        "training_inertia":
            result["training_inertia"],

        "training_time_seconds":
            result["training_time_seconds"],

        "batch_steps":
            result["batch_steps"],

        "equivalent_dataset_passes":
            result["equivalent_dataset_passes"],

        "stopping_status":
            result["stopping_status"],

        "accuracy_change_pp":
            result["accuracy_change_pp"],

        "speedup_vs_kmeans":
            result["speedup_vs_kmeans"],

        "accuracy_gap_vs_kmeans_pp":
            result["accuracy_gap_vs_kmeans_pp"],

        "speedup_vs_optimized_kmeans":
            result["speedup_vs_optimized_kmeans"],

        "accuracy_gap_vs_optimized_kmeans_pp":
            result[
                "accuracy_gap_vs_optimized_kmeans_pp"
            ],

        "model_path":
            result["model_path"]
    }


candidates = {

    "highest_accuracy":
        best_accuracy,

    "highest_macro_f1":
        best_f1,

    "lowest_training_inertia":
        lowest_inertia,

    "fastest_model":
        fastest_model,

    "best_extended_training":
        best_extended_model,

    "best_model_faster_than_kmeans":
        best_faster_model,

    "best_model_faster_than_optimized_kmeans":
        best_faster_optimized_model,

    "fastest_within_0_1pp_of_best":
        fastest_near_best
}

candidate_summary = {

    name: candidate_information(result)

    for name, result in candidates.items()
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

for name, info in candidate_summary.items():

    print("\n" + name.upper())

    if info is None:

        print("No qualifying configuration.")

        continue

    for key, value in info.items():

        if isinstance(value, float):

            print(
                f"{key:<40}: {value:.6f}"
            )

        else:

            print(
                f"{key:<40}: {value}"
            )


# ============================================================
# 24. RESEARCH QUESTION EVALUATION
# ============================================================

print("\n" + "=" * 100)
print("RESEARCH QUESTION EVALUATION")
print("=" * 100)

print(
    "Can additional centroid updates improve accuracy "
    "while maintaining the K-Means speed advantage?"
)

successful_models = [

    r for r in all_results

    if (

        r["batch_steps"]
        > reference["batch_steps"]

        and

        r["validation_accuracy_percent"]
        > reference["validation_accuracy_percent"]

        and

        r["training_time_seconds"]
        < KM_REFERENCE_TIME
    )
]

successful_models.sort(

    key=lambda r: (

        -r["validation_accuracy_percent"],

        r["training_time_seconds"]
    )
)

print(
    f"\nQualifying configurations: "
    f"{len(successful_models)}"
)

for r in successful_models:

    print(
        f"{r['configuration']} | "
        f"Accuracy: "
        f"{r['validation_accuracy_percent']:.3f}% | "
        f"Steps: {r['batch_steps']} | "
        f"Time: {r['training_time_seconds']:.6f}s | "
        f"KM speedup: {r['speedup_vs_kmeans']:.3f}x"
    )

with open(
    RESULTS_DIR / "research_question_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        successful_models,
        file,
        indent=4
    )

if successful_models:

    print(
        "\nAt least one configuration improved "
        "validation accuracy with more batch updates "
        "and retained the observed fitting-time advantage."
    )

else:

    print(
        "\nNo tested configuration met all three "
        "research criteria simultaneously."
    )

print(
    "\nUse MBK-06F for the controlled analysis "
    "of extended training budgets."
)

print(
    "Other configurations may also change "
    "initialization or centroid reassignment."
)


# ============================================================
# 25. COMPLETION
# ============================================================

print("\n" + "=" * 100)
print("MBK-06 COMPLETED SUCCESSFULLY")
print("=" * 100)

print(f"Models saved to  : {MODEL_DIR}")
print(f"Results saved to : {RESULTS_DIR}")

print(
    f"\nUnique configurations : {len(all_results)}"
)

print(
    f"New model fits        : "
    f"{sum(not r['reused_model'] for r in all_results)}"
)

print("Reused reference model: 1")

print("\nNo test data accessed.")
print("No PCA refitting performed.")
print("No HOG applied.")
print("No digit labels used during model fitting.")

print(
    "\nStopping status distinguishes early termination "
    "from reaching the maximum update budget."
)

print(
    "The specific early-stopping mechanism is "
    "not identified by this experiment output."
)

print(
    "\nFinal convergence parameter selection "
    "requires result analysis."
)
