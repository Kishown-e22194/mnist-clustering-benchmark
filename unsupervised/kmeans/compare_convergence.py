
from pathlib import Path

import numpy as np
import joblib
import time
import json
import csv

from sklearn.cluster import KMeans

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
MODEL_DIR = ROOT / "models" / "kmeans" / "km05"
RESULTS_DIR = ROOT / "results" / "kmeans" / "km05"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ========================================
# 2. Experimental configuration
# ========================================

K = 100
PCA_COMPONENTS = 50
RANDOM_SEED = 42

BASE_MAX_ITER = 300
BASE_TOL = 1e-4
BASE_N_INIT = 10

MAX_ITER_VALUES = [25, 50, 100, 200, 300, 500]

TOL_VALUES = [
    1e-2,
    1e-3,
    1e-4,
    1e-5,
    1e-6
]

N_INIT_VALUES = [1, 3, 5, 10, 20]

# ========================================
# 3. Load prepared datasets
# ========================================

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

# Flatten and normalize
X_train = X_train.reshape(len(X_train), -1)
X_train = X_train.astype(np.float32) / 255.0

X_val = X_val.reshape(len(X_val), -1)
X_val = X_val.astype(np.float32) / 255.0

# ========================================
# 4. Load existing PCA and reference model
# ========================================

reference = joblib.load(
    ROOT / "models" / "kmeans" / "km04"
    / "kmeans_plus_seed_42.joblib"
)

with open(
    ROOT / "results" / "kmeans" / "km04"
    / "kmeans_plus_seed_42.json"
) as file:
    reference_results = json.load(file)

pca = reference["pca"]

X_train_pca = pca.transform(X_train)
X_val_pca = pca.transform(X_val)

print("=" * 80)
print("KM-05: CONVERGENCE AND ITERATION ANALYSIS")
print("=" * 80)

print(f"Training shape   : {X_train_pca.shape}")
print(f"Validation shape : {X_val_pca.shape}")
print(f"PCA components   : {PCA_COMPONENTS}")
print(f"Clusters         : {K}")
print(f"Initialization   : K-Means++")
print(f"Random seed      : {RANDOM_SEED}")

# ========================================
# 5. Define experimental configurations
# ========================================

experiments = []

# KM-05A: Maximum iterations
for value in MAX_ITER_VALUES:

    experiments.append({
        "group": "max_iter",
        "value": value,
        "max_iter": value,
        "tol": BASE_TOL,
        "n_init": BASE_N_INIT
    })

# KM-05B: Convergence tolerance
for value in TOL_VALUES:

    experiments.append({
        "group": "tolerance",
        "value": value,
        "max_iter": BASE_MAX_ITER,
        "tol": value,
        "n_init": BASE_N_INIT
    })

# KM-05C: Number of initializations
for value in N_INIT_VALUES:

    experiments.append({
        "group": "n_init",
        "value": value,
        "max_iter": BASE_MAX_ITER,
        "tol": BASE_TOL,
        "n_init": value
    })

# Store results of unique configurations
completed = {}

all_results = []

# ========================================
# 6. Run experiments
# ========================================

for config in experiments:

    group = config["group"]
    value = config["value"]

    max_iter = config["max_iter"]
    tol = config["tol"]
    n_init = config["n_init"]

    config_key = (max_iter, tol, n_init)

    model_name = (
        f"iter_{max_iter}"
        f"_tol_{tol:.0e}"
        f"_ninit_{n_init}"
    )

    print("\n" + "=" * 80)
    print(f"EXPERIMENT: {group} = {value}")
    print("=" * 80)

    print(f"max_iter : {max_iter}")
    print(f"tol      : {tol}")
    print(f"n_init   : {n_init}")

    # Avoid repeating identical experiments
    if config_key in completed:

        print("Reusing completed configuration.")

        result = completed[config_key].copy()

        result["group"] = group
        result["investigated_value"] = value

        all_results.append(result)

        continue

    # ====================================
    # 7. Initialize and train model
    # ====================================

    is_reference = (
        max_iter == BASE_MAX_ITER
        and tol == BASE_TOL
        and n_init == BASE_N_INIT
    )

    if is_reference:

        print("Reusing reference model from KM-04.")

        model = reference["model"]

        training_time = reference_results[
            "training_time_seconds"
        ]

    else:

        model = KMeans(
            n_clusters=K,
            init="k-means++",
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            random_state=RANDOM_SEED,
            algorithm="lloyd"
        )

        print("Training K-Means...")

        start = time.perf_counter()

        model.fit(X_train_pca)

        training_time = time.perf_counter() - start

    train_clusters = model.labels_

    # ====================================
    # 8. Cluster-to-digit mapping
    # ====================================

    mapping = {}

    for cluster_id in range(K):

        labels = y_train[
            train_clusters == cluster_id
        ]

        if len(labels) == 0:
            raise RuntimeError("Empty cluster detected.")

        mapped_digit = int(
            np.bincount(
                labels,
                minlength=10
            ).argmax()
        )

        mapping[cluster_id] = mapped_digit

    train_predictions = np.array([
        mapping[c] for c in train_clusters
    ])

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    # ====================================
    # 9. Validation
    # ====================================

    start = time.perf_counter()

    val_clusters = model.predict(X_val_pca)

    inference_time = time.perf_counter() - start

    y_pred = np.array([
        mapping[c] for c in val_clusters
    ])

    # ====================================
    # 10. Calculate performance metrics
    # ====================================

    cm = confusion_matrix(
        y_val,
        y_pred,
        labels=np.arange(10)
    )

    result = {
        "group": group,
        "investigated_value": value,

        "model_name": model_name,
        "n_clusters": K,
        "pca_components": PCA_COMPONENTS,
        "random_seed": RANDOM_SEED,

        "max_iter": max_iter,
        "tol": tol,
        "n_init": n_init,

        "iterations": int(model.n_iter_),

        "iteration_limit_reached": bool(
            model.n_iter_ >= max_iter
        ),

        "training_accuracy_percent": float(
            train_accuracy * 100
        ),

        "validation_accuracy_percent": float(
            accuracy_score(y_val, y_pred) * 100
        ),

        "silhouette": float(
            silhouette_score(
                X_val_pca,
                val_clusters,
                sample_size=5000,
                random_state=42
            )
        ),

        "davies_bouldin": float(
            davies_bouldin_score(
                X_val_pca,
                val_clusters
            )
        ),

        "calinski_harabasz": float(
            calinski_harabasz_score(
                X_val_pca,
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
            -model.score(X_val_pca)
        ),

        "training_time_seconds": training_time,

        "inference_time_seconds": inference_time,

        "mapped_class_count": len(
            set(mapping.values())
        ),

        "reused_reference_model": is_reference,

        "confusion_matrix": cm.tolist()
    }

    # Cache unique configuration
    completed[config_key] = result.copy()

    all_results.append(result)

    # ====================================
    # 11. Save trained model
    # ====================================

    joblib.dump(
        {
            "model": model,
            "pca": pca,
            "cluster_mapping": mapping,
            "normalization": True,
            "pca_components": PCA_COMPONENTS,
            "n_clusters": K,
            "initialization": "k-means++",
            "random_seed": RANDOM_SEED,
            "max_iter": max_iter,
            "tol": tol,
            "n_init": n_init,
            "preprocessing": "flatten_normalize_float32"
        },
        MODEL_DIR / f"{model_name}.joblib"
    )

    # Save individual results
    with open(
        RESULTS_DIR / f"{model_name}.json",
        "w"
    ) as file:
        json.dump(result, file, indent=4)

    # Display results
    print("\nEXPERIMENTAL RESULTS")
    print("-" * 80)

    for key, metric_value in result.items():

        if key == "confusion_matrix":
            continue

        if isinstance(metric_value, float):
            print(f"{key:<35}: {metric_value:.6f}")
        else:
            print(f"{key:<35}: {metric_value}")

# ========================================
# 12. Save combined results
# ========================================

with open(
    RESULTS_DIR / "convergence_results.json",
    "w"
) as file:
    json.dump(all_results, file, indent=4)

# Export CSV
csv_results = [
    {
        key: value
        for key, value in result.items()
        if key != "confusion_matrix"
    }
    for result in all_results
]

with open(
    RESULTS_DIR / "convergence_comparison.csv",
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
# 13. Print experimental comparisons
# ========================================

groups = {
    "max_iter": "KM-05A: MAXIMUM ITERATIONS",
    "tolerance": "KM-05B: CONVERGENCE TOLERANCE",
    "n_init": "KM-05C: NUMBER OF INITIALIZATIONS"
}

for group, title in groups.items():

    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)

    group_results = [
        result for result in all_results
        if result["group"] == group
    ]

    print(
        f"{'Value':<12}"
        f"{'Train Acc %':<14}"
        f"{'Val Acc %':<14}"
        f"{'F1':<12}"
        f"{'Inertia':<18}"
        f"{'Iterations':<12}"
        f"{'Time (s)':<14}"
        f"{'Hit Limit':<12}"
    )

    for result in group_results:

        print(
            f"{result['investigated_value']:<12g}"
            f"{result['training_accuracy_percent']:<14.3f}"
            f"{result['validation_accuracy_percent']:<14.3f}"
            f"{result['macro_f1']:<12.6f}"
            f"{result['training_inertia']:<18.3f}"
            f"{result['iterations']:<12}"
            f"{result['training_time_seconds']:<14.6f}"
            f"{str(result['iteration_limit_reached']):<12}"
        )

    # Best observed validation accuracy
    best = max(
        group_results,
        key=lambda result:
        result["validation_accuracy_percent"]
    )

    print("\nHighest observed validation accuracy:")

    print(
        f"{group} = {best['investigated_value']}"
    )

    print(
        f"Accuracy = "
        f"{best['validation_accuracy_percent']:.3f}%"
    )

print("\n" + "=" * 80)
print("KM-05 EXPERIMENT COMPLETED")
print("=" * 80)

print(f"Unique configurations : {len(completed)}")
print(f"New model fits        : {len(completed) - 1}")
print(f"Results saved to      : {RESULTS_DIR}")
