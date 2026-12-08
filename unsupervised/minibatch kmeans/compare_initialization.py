
import csv
import json
import time
from pathlib import Path
from typing import Literal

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
    / "mbk04" / "batch_512.joblib"
)

BASE_RESULTS_PATH = (
    ROOT / "results" / "minibatch_kmeans"
    / "mbk04" / "batch_512_results.json"
)

MODEL_DIR = (
    ROOT / "models" / "minibatch_kmeans" / "mbk05"
)

RESULTS_DIR = (
    ROOT / "results" / "minibatch_kmeans" / "mbk05"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

INITIALIZATIONS: list[
    Literal["random", "k-means++"]
] = [
    "random",
    "k-means++"
]

RANDOM_SEEDS = [7, 21, 42, 84, 123]

REFERENCE_SEED = 42

PCA_COMPONENTS = 50

N_CLUSTERS = 100

BATCH_SIZE = 512

N_INIT = 10

MAX_ITER = 300

TOLERANCE = 1e-4

MAX_NO_IMPROVEMENT = 10

REASSIGNMENT_RATIO = 0.01

SILHOUETTE_SAMPLE_SIZE = 5000

# Keep silhouette sampling fixed across experiments.

EVALUATION_SEED = 42


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("=" * 90)
print("MBK-05: CENTROID INITIALIZATION")
print("=" * 90)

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
# 5. LOAD PREVIOUSLY FITTED PCA
# ============================================================

print("\nLOADING MBK-04 REFERENCE MODEL")

base_artifact = joblib.load(BASE_MODEL_PATH)

base_model = base_artifact["model"]
pca = base_artifact["pca"]

assert pca.n_components_ == PCA_COMPONENTS

assert base_model.n_clusters == N_CLUSTERS
assert base_model.batch_size == BATCH_SIZE

assert base_model.init == "k-means++"
assert base_model.random_state == REFERENCE_SEED

assert base_model.n_init == N_INIT
assert base_model.max_iter == MAX_ITER
assert base_model.tol == TOLERANCE

assert (
    base_model.max_no_improvement
    == MAX_NO_IMPROVEMENT
)

assert (
    base_model.reassignment_ratio
    == REASSIGNMENT_RATIO
)

assert base_model.init_size is None
assert base_model.compute_labels is True

explained_variance = float(
    pca.explained_variance_ratio_.sum() * 100
)

print(f"PCA components     : {pca.n_components_}")
print(f"Explained variance : {explained_variance:.6f}%")

print(f"Number of clusters : {N_CLUSTERS}")
print(f"Batch size         : {BATCH_SIZE}")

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

print("\nPREPROCESSING COMPLETED")

print(f"Training features   : {X_train_pca.shape}")
print(f"Validation features : {X_val_pca.shape}")

print(
    f"Training feature memory : "
    f"{X_train_pca.nbytes / 1024**2:.6f} MiB"
)

del X_train
del X_val
del X_train_raw
del X_val_raw


# ============================================================
# 7. LOAD EXISTING REFERENCE RESULTS
# ============================================================

with open(
    BASE_RESULTS_PATH,
    encoding="utf-8"
) as file:

    baseline = json.load(file)

baseline["source_experiment"] = baseline["experiment"]

baseline["experiment"] = (
    "MBK-05-KMEANS-PLUS-SEED-42"
)

baseline["initialization"] = "k-means++"

baseline["random_seed"] = REFERENCE_SEED

baseline["n_init"] = N_INIT
baseline["max_iter"] = MAX_ITER
baseline["tolerance"] = TOLERANCE

baseline["max_no_improvement"] = MAX_NO_IMPROVEMENT
baseline["reassignment_ratio"] = REASSIGNMENT_RATIO

baseline["reused_model"] = True

baseline["model_path"] = str(BASE_MODEL_PATH)

reference_pca_fitting_time = baseline[
    "reference_pca_fitting_time_seconds"
]

print("\nREUSED REFERENCE CONFIGURATION")

print(
    f"Validation accuracy : "
    f"{baseline['validation_accuracy_percent']:.3f}%"
)

print(
    f"Training time       : "
    f"{baseline['training_time_seconds']:.6f} s"
)

all_results = []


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
# 9. INITIALIZATION EXPERIMENTS
# ============================================================

for initialization in INITIALIZATIONS:

    for seed in RANDOM_SEEDS:

        method_name = (
            "random"
            if initialization == "random"
            else "kmeans_plus"
        )

        experiment_name = (
            f"{method_name}_seed_{seed}"
        )

        print("\n" + "=" * 90)

        print(
            f"INITIALIZATION: {initialization} | "
            f"SEED: {seed}"
        )

        print("=" * 90)

        # ----------------------------------------------------
        # 9.1 REUSE EXISTING REFERENCE MODEL
        # ----------------------------------------------------

        if (
            initialization == "k-means++"
            and seed == REFERENCE_SEED
        ):

            result = baseline.copy()

            all_results.append(result)

            with open(
                RESULTS_DIR
                / f"{experiment_name}_results.json",
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(result, file, indent=4)

            print("Existing MBK-04 model reused.")

            print(
                f"Validation accuracy : "
                f"{result['validation_accuracy_percent']:.3f}%"
            )

            print(
                f"Macro F1            : "
                f"{result['macro_f1']:.6f}"
            )

            print(
                f"Training time       : "
                f"{result['training_time_seconds']:.6f} s"
            )

            continue

        # ----------------------------------------------------
        # 9.2 CREATE MODEL
        # ----------------------------------------------------

        model = MiniBatchKMeans(
            n_clusters=N_CLUSTERS,
            batch_size=BATCH_SIZE,
            init=initialization,
            n_init=N_INIT,
            max_iter=MAX_ITER,
            tol=TOLERANCE,
            max_no_improvement=MAX_NO_IMPROVEMENT,
            reassignment_ratio=REASSIGNMENT_RATIO,
            init_size=None,
            compute_labels=True,
            random_state=seed,
            verbose=0
        )

        # ----------------------------------------------------
        # 9.3 TRAIN MODEL
        # ----------------------------------------------------

        print("\nTRAINING MINI-BATCH K-MEANS")

        start = time.perf_counter()

        model.fit(X_train_pca)

        training_time = (
            time.perf_counter() - start
        )

        train_clusters = model.labels_

        print("Training completed.")

        print(
            f"Training time : {training_time:.6f} s"
        )

        print(
            f"Inertia       : {model.inertia_:.6f}"
        )

        print(f"Epochs        : {model.n_iter_}")

        print(f"Batch steps   : {model.n_steps_}")

        effective_init_size = getattr(
            model,
            "_init_size",
            None
        )

        # ----------------------------------------------------
        # 9.4 TRAINING-DERIVED CLUSTER MAPPING
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # 9.5 VALIDATION PREDICTION
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # 9.6 INTERNAL CLUSTERING METRICS
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # 9.7 EXTERNAL CLUSTERING METRICS
        # ----------------------------------------------------

        ari = adjusted_rand_score(
            y_val,
            val_clusters
        )

        nmi = normalized_mutual_info_score(
            y_val,
            val_clusters
        )

        val_inertia = -model.score(
            X_val_pca
        )

        # ----------------------------------------------------
        # 9.8 CLASSIFICATION REPORT
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # 9.9 COMPUTATIONAL ANALYSIS
        # ----------------------------------------------------

        processed_sample_draws = int(
            model.n_steps_ * BATCH_SIZE
        )

        equivalent_passes = (
            processed_sample_draws
            / len(X_train_pca)
        )

        # ----------------------------------------------------
        # 9.10 SAVE TRAINED MODEL
        # ----------------------------------------------------

        model_path = (
            MODEL_DIR
            / f"{experiment_name}.joblib"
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

            "initialization": initialization,
            "random_seed": seed,

            "n_init": N_INIT,
            "max_iter": MAX_ITER,
            "tol": TOLERANCE,

            "max_no_improvement":
                MAX_NO_IMPROVEMENT,

            "reassignment_ratio":
                REASSIGNMENT_RATIO,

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

        # ----------------------------------------------------
        # 9.11 SAVE EXPERIMENT RESULTS
        # ----------------------------------------------------

        result = {

            "experiment":
                f"MBK-05-{experiment_name}",

            "initialization":
                initialization,

            "random_seed":
                seed,

            "features":
                PCA_COMPONENTS,

            "n_clusters":
                N_CLUSTERS,

            "batch_size":
                BATCH_SIZE,

            "n_init":
                N_INIT,

            "max_iter":
                MAX_ITER,

            "tolerance":
                TOLERANCE,

            "max_no_improvement":
                MAX_NO_IMPROVEMENT,

            "reassignment_ratio":
                REASSIGNMENT_RATIO,

            "effective_init_size":
                (
                    None
                    if effective_init_size is None
                    else int(effective_init_size)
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
                float(val_inertia),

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
            / f"{experiment_name}_results.json",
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
            / f"{experiment_name}_confusion_matrix.npy",
            cm
        )

        all_results.append(result)

        # ----------------------------------------------------
        # 9.12 PRINT RESULTS
        # ----------------------------------------------------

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
# 10. SAVE ALL EXPERIMENT RESULTS
# ============================================================

assert len(all_results) == 10

with open(
    RESULTS_DIR / "initialization_results.json",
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
    "initialization",
    "random_seed",

    "features",
    "n_clusters",
    "batch_size",
    "n_init",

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
    "equivalent_dataset_passes",

    "mapped_classes",
    "effective_init_size",
    "model_file_size_bytes",

    "correct_predictions",
    "incorrect_predictions",

    "reused_model"
]

with open(
    RESULTS_DIR / "initialization_comparison.csv",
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
# 11. INDIVIDUAL RECOGNITION COMPARISON
# ============================================================

print("\n" + "=" * 120)
print("FINAL INITIALIZATION RECOGNITION COMPARISON")
print("=" * 120)

print(
    f"{'Method':>13}"
    f"{'Seed':>7}"
    f"{'Train Acc %':>15}"
    f"{'Val Acc %':>15}"
    f"{'Macro F1':>13}"
    f"{'ARI':>12}"
    f"{'NMI':>12}"
    f"{'Fit(s)':>13}"
)

for r in all_results:

    print(
        f"{r['initialization']:>13}"
        f"{r['random_seed']:>7}"
        f"{r['training_accuracy_percent']:>15.3f}"
        f"{r['validation_accuracy_percent']:>15.3f}"
        f"{r['macro_f1']:>13.6f}"
        f"{r['ari']:>12.6f}"
        f"{r['nmi']:>12.6f}"
        f"{r['training_time_seconds']:>13.6f}"
    )


# ============================================================
# 12. STATISTICAL ANALYSIS FUNCTION
# ============================================================

def calculate_statistics(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    return {
        "mean": float(np.mean(values)),

        "std": float(
            np.std(values, ddof=1)
        ) if len(values) > 1 else 0.0,

        "min": float(np.min(values)),

        "max": float(np.max(values)),

        "median": float(np.median(values)),

        "count": int(len(values))
    }


# ============================================================
# 13. STATISTICAL SUMMARY
# ============================================================

metrics = [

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
    "equivalent_dataset_passes",

    "mapped_classes"
]

statistical_summary = {}

for initialization in INITIALIZATIONS:

    method_results = [
        r for r in all_results
        if r["initialization"] == initialization
    ]

    assert len(method_results) == 5

    statistical_summary[initialization] = {}

    for metric in metrics:

        values = [
            r[metric]
            for r in method_results
            if r[metric] is not None
        ]

        if not values:

            statistical_summary[
                initialization
            ][metric] = None

            continue

        statistical_summary[
            initialization
        ][metric] = calculate_statistics(
            values
        )


with open(
    RESULTS_DIR / "statistical_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        statistical_summary,
        file,
        indent=4
    )


# ============================================================
# 14. PRINT STATISTICAL COMPARISON
# ============================================================

print("\n" + "=" * 130)
print("STATISTICAL COMPARISON ACROSS FIVE RANDOM SEEDS")
print("=" * 130)

print(
    f"{'Metric':<40}"
    f"{'Random Mean':>19}"
    f"{'Random SD':>19}"
    f"{'KMeans++ Mean':>19}"
    f"{'KMeans++ SD':>19}"
)

for metric in metrics:

    random_stats = (
        statistical_summary["random"][metric]
    )

    plus_stats = (
        statistical_summary["k-means++"][metric]
    )

    if random_stats is None or plus_stats is None:
        continue

    print(
        f"{metric:<40}"
        f"{random_stats['mean']:>19.6f}"
        f"{random_stats['std']:>19.6f}"
        f"{plus_stats['mean']:>19.6f}"
        f"{plus_stats['std']:>19.6f}"
    )


# ============================================================
# 15. PAIRED SEED COMPARISON
# ============================================================

print("\n" + "=" * 100)
print("PAIRED RANDOM SEED COMPARISON")
print("=" * 100)

paired_results = []

for seed in RANDOM_SEEDS:

    random_result = next(
        r for r in all_results
        if (
            r["initialization"] == "random"
            and r["random_seed"] == seed
        )
    )

    plus_result = next(
        r for r in all_results
        if (
            r["initialization"] == "k-means++"
            and r["random_seed"] == seed
        )
    )

    accuracy_difference = (
        plus_result["validation_accuracy_percent"]
        - random_result["validation_accuracy_percent"]
    )

    inertia_difference = (
        plus_result["training_inertia"]
        - random_result["training_inertia"]
    )

    speed_ratio = (
        plus_result["training_time_seconds"]
        / random_result["training_time_seconds"]
    )

    paired_results.append({

        "seed": seed,

        "random_accuracy":
            random_result["validation_accuracy_percent"],

        "kmeans_plus_accuracy":
            plus_result["validation_accuracy_percent"],

        "accuracy_difference_pp":
            accuracy_difference,

        "inertia_difference":
            inertia_difference,

        "plus_to_random_time_ratio":
            speed_ratio
    })

    print(
        f"Seed {seed:3d} | "
        f"Random: "
        f"{random_result['validation_accuracy_percent']:.3f}% | "
        f"KMeans++: "
        f"{plus_result['validation_accuracy_percent']:.3f}% | "
        f"Difference: "
        f"{accuracy_difference:+.3f} pp"
    )


with open(
    RESULTS_DIR / "paired_comparison.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        paired_results,
        file,
        indent=4
    )


# ============================================================
# 16. STABILITY ANALYSIS
# ============================================================

print("\n" + "=" * 90)
print("INITIALIZATION STABILITY ANALYSIS")
print("=" * 90)

for initialization in INITIALIZATIONS:

    stats = statistical_summary[
        initialization
    ]["validation_accuracy_percent"]

    assert stats is not None

    print(f"\nMethod: {initialization}")

    print(
        f"Mean accuracy     : "
        f"{stats['mean']:.6f}%"
    )

    print(
        f"Standard deviation: "
        f"{stats['std']:.6f} pp"
    )

    print(
        f"Minimum accuracy  : "
        f"{stats['min']:.6f}%"
    )

    print(
        f"Maximum accuracy  : "
        f"{stats['max']:.6f}%"
    )

    print(
        f"Accuracy range    : "
        f"{stats['max'] - stats['min']:.6f} pp"
    )


# ============================================================
# 17. CANDIDATE SELECTION
# ============================================================

best_individual_model = max(
    all_results,
    key=lambda r: (
        r["validation_accuracy_percent"],
        r["macro_f1"]
    )
)

def mean_accuracy(method):

    stats = statistical_summary[
        method
    ]["validation_accuracy_percent"]

    assert stats is not None

    return stats["mean"]


def accuracy_std(method):

    stats = statistical_summary[
        method
    ]["validation_accuracy_percent"]

    assert stats is not None

    return stats["std"]


def mean_training_time(method):

    stats = statistical_summary[
        method
    ]["training_time_seconds"]

    assert stats is not None

    return stats["mean"]


best_mean_method = max(
    INITIALIZATIONS,
    key=mean_accuracy
)

most_stable_method = min(
    INITIALIZATIONS,
    key=accuracy_std
)

fastest_method = min(
    INITIALIZATIONS,
    key=mean_training_time
)

print("\n" + "=" * 90)
print("CANDIDATE INITIALIZATION METHODS")
print("=" * 90)

print(
    f"Highest mean accuracy : "
    f"{best_mean_method}"
)

print(
    f"Most stable method    : "
    f"{most_stable_method}"
)

print(
    f"Fastest mean fitting  : "
    f"{fastest_method}"
)

print(
    f"Highest individual accuracy : "
    f"{best_individual_model['initialization']} | "
    f"Seed {best_individual_model['random_seed']} | "
    f"{best_individual_model['validation_accuracy_percent']:.3f}%"
)

candidate_summary = {

    "highest_mean_accuracy_method":
        best_mean_method,

    "most_stable_method":
        most_stable_method,

    "fastest_mean_fitting_method":
        fastest_method,

    "best_individual_model": {

        "initialization":
            best_individual_model["initialization"],

        "random_seed":
            best_individual_model["random_seed"],

        "validation_accuracy_percent":
            best_individual_model[
                "validation_accuracy_percent"
            ],

        "model_path":
            best_individual_model["model_path"]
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
print("MBK-05 COMPLETED SUCCESSFULLY")
print("=" * 90)

print(f"Models saved to  : {MODEL_DIR}")

print(f"Results saved to : {RESULTS_DIR}")

print("\nNumber of configurations : 10")
print("New model fits           : 9")
print("Reused model             : 1")

print("\nNo test data accessed.")
print("No PCA refitting performed.")
print("No HOG applied.")
print("No digit labels used during model fitting.")

print("Sample standard deviation uses ddof=1.")

print("Evaluation sampling seed fixed at 42.")

print(
    "Final initialization selection "
    "requires result analysis."
)
