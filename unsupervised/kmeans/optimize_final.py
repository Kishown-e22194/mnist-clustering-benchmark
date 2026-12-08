
from pathlib import Path

import numpy as np
import joblib
import json
import csv
import time

import sklearn
import skimage

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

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

# ========================================
# 1. Project directories
# ========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"

PREVIOUS_MODELS = (
    ROOT / "models" / "kmeans" / "km06"
)

PREVIOUS_RESULTS = (
    ROOT / "results" / "kmeans" / "km06"
)

MODEL_DIR = ROOT / "models" / "kmeans" / "km07"
RESULTS_DIR = ROOT / "results" / "kmeans" / "km07"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ========================================
# 2. Experimental configuration
# ========================================

DIMENSIONS = [50, 75, 100, 150, 200, 324]
K_VALUES = [60, 80, 100]
N_INIT_VALUES = [1, 3, 5]

STABILITY_SEEDS = [7, 21, 42, 84, 123]

REFERENCE_SEED = 42
REFERENCE_K = 100
REFERENCE_N_INIT = 3

MAX_ITER = 300
TOL = 1e-4

# ========================================
# 3. Load existing HOG features
# ========================================

X_train_hog = np.load(
    PREVIOUS_RESULTS / "X_train_hog.npy"
)

X_val_hog = np.load(
    PREVIOUS_RESULTS / "X_val_hog.npy"
)

y_train = np.load(DATA_DIR / "y_train.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

assert X_train_hog.shape == (50000, 324)
assert X_val_hog.shape == (10000, 324)

print("=" * 80)
print("KM-07: FINAL HYPERPARAMETER OPTIMIZATION")
print("=" * 80)

print(f"Training HOG shape   : {X_train_hog.shape}")
print(f"Validation HOG shape : {X_val_hog.shape}")
print(f"Scikit-learn        : {sklearn.__version__}")
print(f"Scikit-image        : {skimage.__version__}")

# ========================================
# 4. Load previous models and measurements
# ========================================

hog_reference = joblib.load(
    PREVIOUS_MODELS / "hog_324.joblib"
)

pca_reference = joblib.load(
    PREVIOUS_MODELS / "hog_pca_50.joblib"
)

with open(
    PREVIOUS_RESULTS / "hog_324.json"
) as file:
    hog_reference_results = json.load(file)

with open(
    PREVIOUS_RESULTS / "hog_pca_50.json"
) as file:
    pca_reference_results = json.load(file)

HOG_PARAMS = hog_reference["hog_params"]

HOG_TRAIN_TIME = hog_reference_results[
    "training_feature_time_seconds"
]

HOG_VAL_TIME = hog_reference_results[
    "validation_feature_time_seconds"
]

# Cache feature representations
feature_cache = {}

# Cache completed experimental configurations
experiment_cache = {}

all_results = []
stage_results = {}

# ========================================
# 5. Prepare feature representations
# ========================================

def prepare_features(dimensions):

    if dimensions in feature_cache:
        return feature_cache[dimensions]

    print(f"\nPreparing {dimensions} features...")

    # Original HOG features
    if dimensions == 324:

        pca = None

        X_training = X_train_hog
        X_validation = X_val_hog

        variance = None

        pca_fit_time = 0.0
        pca_transform_time = 0.0

    # Reuse fitted PCA 50 from KM-06
    elif dimensions == 50:

        pca = pca_reference["pca"]

        X_training = pca.transform(X_train_hog)

        pca_fit_time = (
            pca_reference_results[
                "training_feature_time_seconds"
            ] - HOG_TRAIN_TIME
        )

        start = time.perf_counter()

        X_validation = pca.transform(X_val_hog)

        pca_transform_time = (
            time.perf_counter() - start
        )

        variance = float(
            pca.explained_variance_ratio_.sum()
        )

    # Fit new PCA representations
    else:

        pca = PCA(
            n_components=dimensions,
            svd_solver="randomized",
            whiten=False,
            random_state=REFERENCE_SEED
        )

        start = time.perf_counter()

        pca.fit(X_train_hog)

        X_training = pca.transform(X_train_hog)

        pca_fit_time = time.perf_counter() - start

        start = time.perf_counter()

        X_validation = pca.transform(X_val_hog)

        pca_transform_time = (
            time.perf_counter() - start
        )

        variance = float(
            pca.explained_variance_ratio_.sum()
        )

    features = {
        "X_train": X_training,
        "X_val": X_validation,
        "pca": pca,
        "variance": variance,
        "pca_fit_time": pca_fit_time,
        "pca_transform_time": pca_transform_time,

        "training_feature_time": (
            HOG_TRAIN_TIME + pca_fit_time
        ),

        "validation_feature_time": (
            HOG_VAL_TIME + pca_transform_time
        )
    }

    feature_cache[dimensions] = features

    print(f"Training shape   : {X_training.shape}")
    print(f"Validation shape : {X_validation.shape}")

    if variance is not None:

        print(
            f"Explained variance: "
            f"{variance * 100:.3f}%"
        )

    return features


# ========================================
# 6. Run one experimental configuration
# ========================================

def run_experiment(dimensions, k, n_init, seed):

    key = (dimensions, k, n_init, seed)

    if key in experiment_cache:

        print(f"\nReusing completed configuration: {key}")

        return experiment_cache[key]

    model_name = (
        f"d_{dimensions}"
        f"_k_{k}"
        f"_ninit_{n_init}"
        f"_seed_{seed}"
    )

    print("\n" + "=" * 80)
    print(f"EXPERIMENT: {model_name}")
    print("=" * 80)

    features = prepare_features(dimensions)

    X_training = features["X_train"]
    X_validation = features["X_val"]

    pca = features["pca"]

    reused_model = False

    # Reuse previously trained KM-06 models
    if (
        k == REFERENCE_K
        and n_init == REFERENCE_N_INIT
        and seed == REFERENCE_SEED
        and dimensions in [50, 324]
    ):

        if dimensions == 324:

            model = hog_reference["model"]

            training_time = hog_reference_results[
                "training_time_seconds"
            ]

        else:

            model = pca_reference["model"]

            training_time = pca_reference_results[
                "training_time_seconds"
            ]

        reused_model = True

        print("Reusing existing KM-06 model.")

    else:

        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=n_init,
            max_iter=MAX_ITER,
            tol=TOL,
            random_state=seed,
            algorithm="lloyd"
        )

        print("Training K-Means...")

        start = time.perf_counter()

        model.fit(X_training)

        training_time = time.perf_counter() - start

    # ====================================
    # 7. Training cluster mapping
    # ====================================

    train_clusters = model.predict(X_training)

    mapping = {}

    for cluster_id in range(k):

        labels = y_train[
            train_clusters == cluster_id
        ]

        if len(labels) == 0:
            raise RuntimeError(
                f"Empty cluster: {cluster_id}"
            )

        mapping[cluster_id] = int(
            np.bincount(
                labels,
                minlength=10
            ).argmax()
        )

    train_predictions = np.array([
        mapping[c]
        for c in train_clusters
    ])

    # ====================================
    # 8. Validation prediction
    # ====================================

    start = time.perf_counter()

    val_clusters = model.predict(X_validation)

    inference_time = time.perf_counter() - start

    y_pred = np.array([
        mapping[c]
        for c in val_clusters
    ])

    cm = confusion_matrix(
        y_val,
        y_pred,
        labels=np.arange(10)
    )

    # ====================================
    # 9. Evaluation metrics
    # ====================================

    result = {
        "model_name": model_name,

        "feature_type": (
            "hog"
            if dimensions == 324
            else "hog_pca"
        ),

        "features": dimensions,
        "n_clusters": k,
        "n_init": n_init,
        "random_seed": seed,

        "max_iter": MAX_ITER,
        "tolerance": TOL,

        "pca_explained_variance": (
            features["variance"]
        ),

        "training_accuracy_percent": float(
            accuracy_score(
                y_train,
                train_predictions
            ) * 100
        ),

        "validation_accuracy_percent": float(
            accuracy_score(y_val, y_pred) * 100
        ),

        "silhouette": float(
            silhouette_score(
                X_validation,
                val_clusters,
                sample_size=5000,
                random_state=42
            )
        ),

        "davies_bouldin": float(
            davies_bouldin_score(
                X_validation,
                val_clusters
            )
        ),

        "calinski_harabasz": float(
            calinski_harabasz_score(
                X_validation,
                val_clusters
            )
        ),

        "ari": float(
            adjusted_rand_score(
                y_val,
                val_clusters
            )
        ),

        "nmi": float(
            normalized_mutual_info_score(
                y_val,
                val_clusters
            )
        ),

        "macro_precision": float(
            precision_score(
                y_val,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                y_val,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y_val,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "training_inertia": float(
            model.inertia_
        ),

        "validation_inertia": float(
            -model.score(X_validation)
        ),

        "training_time_seconds": training_time,

        "training_feature_time_seconds": (
            features["training_feature_time"]
        ),

        "total_fitting_time_seconds": (
            training_time
            + features["training_feature_time"]
        ),

        "validation_feature_time_seconds": (
            features["validation_feature_time"]
        ),

        "inference_time_seconds": inference_time,

        "total_prediction_time_seconds": (
            inference_time
            + features["validation_feature_time"]
        ),

        "iterations": int(model.n_iter_),

        "iteration_limit_reached": bool(
            model.n_iter_ >= MAX_ITER
        ),

        "centroid_parameters": k * dimensions,

        "mapped_classes": sorted(
            set(mapping.values())
        ),

        "clusters_per_digit": np.bincount(
            list(mapping.values()),
            minlength=10
        ).tolist(),

        "class_recall": (
            cm.diagonal() / cm.sum(axis=1)
        ).tolist(),

        "confusion_matrix": cm.tolist(),

        "reused_model": reused_model
    }

    # ====================================
    # 10. Save candidate model
    # ====================================

    joblib.dump(
        {
            "model": model,
            "pca": pca,
            "cluster_mapping": mapping,
            "normalization": True,
            "feature_type": result["feature_type"],
            "use_hog": True,
            "hog_params": HOG_PARAMS,
            "n_features": dimensions,
            "n_clusters": k,
            "initialization": "k-means++",
            "n_init": n_init,
            "max_iter": MAX_ITER,
            "tol": TOL,
            "random_seed": seed,
            "sklearn_version": sklearn.__version__,
            "skimage_version": skimage.__version__
        },
        MODEL_DIR / f"{model_name}.joblib"
    )

    with open(
        RESULTS_DIR / f"{model_name}.json",
        "w"
    ) as file:
        json.dump(result, file, indent=4)

    experiment_cache[key] = result
    all_results.append(result)

    print(
        f"Training accuracy   : "
        f"{result['training_accuracy_percent']:.3f}%"
    )

    print(
        f"Validation accuracy : "
        f"{result['validation_accuracy_percent']:.3f}%"
    )

    print(f"Macro F1            : {result['macro_f1']:.6f}")
    print(f"ARI                 : {result['ari']:.6f}")
    print(f"NMI                 : {result['nmi']:.6f}")
    print(f"Training time       : {training_time:.6f} s")
    print(f"Iterations          : {model.n_iter_}")

    return result


# ========================================
# 11. Candidate selection function
# ========================================

def select_best(results):

    # Primary: validation accuracy
    # Secondary: macro F1
    # Tie-breaker: smaller model and n_init

    return max(
        results,
        key=lambda r: (
            r["validation_accuracy_percent"],
            r["macro_f1"],
            -r["centroid_parameters"],
            -r["n_init"]
        )
    )


# ========================================
# 12. Comparison table function
# ========================================

def print_comparison(title, results):

    print("\n" + "=" * 125)
    print(title)
    print("=" * 125)

    print(
        f"{'Features':<10}"
        f"{'K':<8}"
        f"{'n_init':<10}"
        f"{'Seed':<8}"
        f"{'Val Acc %':<14}"
        f"{'F1':<12}"
        f"{'ARI':<12}"
        f"{'NMI':<12}"
        f"{'Train (s)':<14}"
        f"{'Total fit (s)':<15}"
    )

    for r in results:

        print(
            f"{r['features']:<10}"
            f"{r['n_clusters']:<8}"
            f"{r['n_init']:<10}"
            f"{r['random_seed']:<8}"
            f"{r['validation_accuracy_percent']:<14.3f}"
            f"{r['macro_f1']:<12.6f}"
            f"{r['ari']:<12.6f}"
            f"{r['nmi']:<12.6f}"
            f"{r['training_time_seconds']:<14.6f}"
            f"{r['total_fitting_time_seconds']:<15.6f}"
        )

    print("=" * 125)


# ========================================
# 13. KM-07A: Feature dimensionality
# ========================================

dimension_results = []

for dimensions in DIMENSIONS:

    result = run_experiment(
        dimensions=dimensions,
        k=REFERENCE_K,
        n_init=REFERENCE_N_INIT,
        seed=REFERENCE_SEED
    )

    dimension_results.append(result)

best_dimension_result = select_best(
    dimension_results
)

BEST_DIMENSION = best_dimension_result["features"]

stage_results["KM-07A"] = dimension_results

print_comparison(
    "KM-07A: FEATURE DIMENSION OPTIMIZATION",
    dimension_results
)

print(f"Selected dimension: {BEST_DIMENSION}")

# ========================================
# 14. KM-07B: Cluster count
# ========================================

cluster_results = []

for k in K_VALUES:

    result = run_experiment(
        dimensions=BEST_DIMENSION,
        k=k,
        n_init=REFERENCE_N_INIT,
        seed=REFERENCE_SEED
    )

    cluster_results.append(result)

best_cluster_result = select_best(
    cluster_results
)

BEST_K = best_cluster_result["n_clusters"]

stage_results["KM-07B"] = cluster_results

print_comparison(
    "KM-07B: CLUSTER COUNT OPTIMIZATION",
    cluster_results
)

print(f"Selected K: {BEST_K}")

# ========================================
# 15. KM-07C: Number of initializations
# ========================================

initialization_results = []

for n_init in N_INIT_VALUES:

    result = run_experiment(
        dimensions=BEST_DIMENSION,
        k=BEST_K,
        n_init=n_init,
        seed=REFERENCE_SEED
    )

    initialization_results.append(result)

best_initialization_result = select_best(
    initialization_results
)

BEST_N_INIT = best_initialization_result["n_init"]

stage_results["KM-07C"] = initialization_results

print_comparison(
    "KM-07C: N_INIT OPTIMIZATION",
    initialization_results
)

print(f"Selected n_init: {BEST_N_INIT}")

# ========================================
# 16. KM-07D: Stability verification
# ========================================

stability_results = []

for seed in STABILITY_SEEDS:

    result = run_experiment(
        dimensions=BEST_DIMENSION,
        k=BEST_K,
        n_init=BEST_N_INIT,
        seed=seed
    )

    stability_results.append(result)

stage_results["KM-07D"] = stability_results

print_comparison(
    "KM-07D: FINAL STABILITY VERIFICATION",
    stability_results
)

# ========================================
# 17. Stability statistics
# ========================================

METRICS = [
    "training_accuracy_percent",
    "validation_accuracy_percent",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "ari",
    "nmi",
    "training_inertia",
    "validation_inertia",
    "training_time_seconds",
    "total_fitting_time_seconds",
    "total_prediction_time_seconds",
    "iterations"
]

stability_summary = {}

print("\n" + "=" * 95)
print("FINAL STABILITY STATISTICS")
print("=" * 95)

print(
    f"{'Metric':<35}"
    f"{'Mean':<18}"
    f"{'Std':<18}"
    f"{'Min':<18}"
    f"{'Max':<18}"
)

for metric in METRICS:

    values = np.array([
        result[metric]
        for result in stability_results
    ], dtype=np.float64)

    stats = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "min": float(np.min(values)),
        "max": float(np.max(values))
    }

    stability_summary[metric] = stats

    print(
        f"{metric:<35}"
        f"{stats['mean']:<18.6f}"
        f"{stats['std']:<18.6f}"
        f"{stats['min']:<18.6f}"
        f"{stats['max']:<18.6f}"
    )

# ========================================
# 18. Freeze final model using seed 42
# ========================================

final_result = next(
    result
    for result in stability_results
    if result["random_seed"] == REFERENCE_SEED
)

final_model = joblib.load(
    MODEL_DIR
    / f"{final_result['model_name']}.joblib"
)

final_model["selection_metrics"] = final_result

final_model["stability_summary"] = (
    stability_summary
)

final_model["selection_dataset"] = "validation"

joblib.dump(
    final_model,
    MODEL_DIR / "final_kmeans.joblib"
)

# ========================================
# 19. Save final optimization results
# ========================================

with open(
    RESULTS_DIR / "all_experiments.json",
    "w"
) as file:
    json.dump(all_results, file, indent=4)

with open(
    RESULTS_DIR / "stage_results.json",
    "w"
) as file:
    json.dump(stage_results, file, indent=4)

with open(
    RESULTS_DIR / "stability_summary.json",
    "w"
) as file:
    json.dump(stability_summary, file, indent=4)

with open(
    RESULTS_DIR / "final_model_results.json",
    "w"
) as file:
    json.dump(final_result, file, indent=4)

# Export CSV
csv_results = [
    {
        key: value
        for key, value in result.items()
        if not isinstance(value, (list, dict))
    }
    for result in all_results
]

with open(
    RESULTS_DIR / "optimization_comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(csv_results[0].keys())
    )

    writer.writeheader()
    writer.writerows(csv_results)

# ========================================
# 20. Final selected configuration
# ========================================

print("\n" + "=" * 80)
print("FINAL SELECTED K-MEANS MODEL")
print("=" * 80)

print(f"Feature type        : {final_result['feature_type']}")
print(f"Feature dimensions  : {BEST_DIMENSION}")
print(f"Clusters            : {BEST_K}")
print(f"Initialization      : K-Means++")
print(f"n_init              : {BEST_N_INIT}")
print(f"max_iter            : {MAX_ITER}")
print(f"Tolerance           : {TOL}")
print(f"Random seed         : {REFERENCE_SEED}")

print(
    f"Training accuracy   : "
    f"{final_result['training_accuracy_percent']:.3f}%"
)

print(
    f"Validation accuracy : "
    f"{final_result['validation_accuracy_percent']:.3f}%"
)

print(
    f"Mean validation accuracy: "
    f"{stability_summary['validation_accuracy_percent']['mean']:.3f}%"
)

print(
    f"Accuracy SD         : "
    f"{stability_summary['validation_accuracy_percent']['std']:.6f}"
)

print(f"Macro F1            : {final_result['macro_f1']:.6f}")
print(f"ARI                 : {final_result['ari']:.6f}")
print(f"NMI                 : {final_result['nmi']:.6f}")
print(f"Iterations          : {final_result['iterations']}")

print("\nFINAL MODEL CONFUSION MATRIX")

print(np.array(final_result["confusion_matrix"]))

print("\nFINAL MODEL CLASS-WISE RECALL")

for digit, recall in enumerate(
    final_result["class_recall"]
):

    print(f"Digit {digit}: {recall * 100:.3f}%")

# Count unique experiments
new_fits = sum(
    not result["reused_model"]
    for result in all_results
)

print("\n" + "=" * 80)
print("KM-07 OPTIMIZATION COMPLETED")
print("=" * 80)

print(f"Unique configurations : {len(all_results)}")
print(f"New model fits        : {new_fits}")
print(f"Final model saved to  : {MODEL_DIR / 'final_kmeans.joblib'}")
print(f"Results saved to      : {RESULTS_DIR}")
print("Official test dataset was not accessed.")
