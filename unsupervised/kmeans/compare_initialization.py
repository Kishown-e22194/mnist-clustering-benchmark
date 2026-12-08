
from pathlib import Path

import numpy as np
import joblib
import time
import json
import csv
from typing import Literal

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

# ----------------------------------------
# 1. Project directories
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"
MODEL_DIR = ROOT / "models" / "kmeans" / "km04"
RESULTS_DIR = ROOT / "results" / "kmeans" / "km04"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------
# 2. Experimental configuration
# ----------------------------------------

K = 100
PCA_COMPONENTS = 50

INITIALIZATIONS: list[Literal["random", "k-means++"]] = [
    "random",
    "k-means++"
]
SEEDS = [7, 21, 42, 84, 123]

N_INIT = 10
MAX_ITER = 300
TOL = 1e-4

# ----------------------------------------
# 3. Load prepared dataset
# ----------------------------------------

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

# Flatten and normalize
X_train = X_train.reshape(len(X_train), -1)
X_train = X_train.astype(np.float32) / 255.0

X_val = X_val.reshape(len(X_val), -1)
X_val = X_val.astype(np.float32) / 255.0

# ----------------------------------------
# 4. Load existing PCA transformation
# ----------------------------------------

reference = joblib.load(
    ROOT / "models" / "kmeans" / "km03" / "k_100.joblib"
)

pca = reference["pca"]

# Reuse exactly the same feature space
X_train_pca = pca.transform(X_train)
X_val_pca = pca.transform(X_val)

print("=" * 75)
print("KM-04: CENTROID INITIALIZATION COMPARISON")
print("=" * 75)

print(f"Training shape  : {X_train_pca.shape}")
print(f"Validation shape: {X_val_pca.shape}")
print(f"PCA components  : {PCA_COMPONENTS}")
print(f"Clusters        : {K}")
print(f"Random seeds    : {SEEDS}")
print(f"Initializations : {N_INIT}")

all_results = []

# ----------------------------------------
# 5. Run experiments
# ----------------------------------------

for index, seed in enumerate(SEEDS):

    # Alternate execution order to reduce
    # systematic first-run timing effects
    methods = INITIALIZATIONS.copy()

    if index % 2 != 0:
        methods.reverse()

    for method in methods:

        print("\n" + "=" * 75)
        print(f"INITIALIZATION: {method}")
        print(f"RANDOM SEED   : {seed}")
        print("=" * 75)

        # Initialize model
        model = KMeans(
            n_clusters=K,
            init= method,
            n_init=N_INIT,
            max_iter=MAX_ITER,
            tol=TOL,
            random_state=seed,
            algorithm="lloyd"
        )

        # ----------------------------------------
        # 6. Unsupervised training
        # ----------------------------------------

        start = time.perf_counter()

        model.fit(X_train_pca)

        training_time = time.perf_counter() - start

        train_clusters = model.labels_

        # ----------------------------------------
        # 7. Cluster-to-digit mapping
        # ----------------------------------------

        cluster_mapping = {}

        for cluster_id in range(K):

            labels = y_train[
                train_clusters == cluster_id
            ]

            if len(labels) == 0:
                raise RuntimeError(
                    "Empty cluster detected."
                )

            mapped_digit = int(
                np.bincount(
                    labels,
                    minlength=10
                ).argmax()
            )

            cluster_mapping[cluster_id] = mapped_digit

        train_predictions = np.array([
            cluster_mapping[c]
            for c in train_clusters
        ])

        train_accuracy = accuracy_score(
            y_train, train_predictions
        )

        # ----------------------------------------
        # 8. Validation prediction
        # ----------------------------------------

        start = time.perf_counter()

        val_clusters = model.predict(X_val_pca)

        inference_time = time.perf_counter() - start

        y_pred = np.array([
            cluster_mapping[c]
            for c in val_clusters
        ])

        # ----------------------------------------
        # 9. Performance evaluation
        # ----------------------------------------

        results = {
            "initialization": method,
            "random_seed": seed,
            "n_clusters": K,
            "pca_components": PCA_COMPONENTS,
            "n_init": N_INIT,
            "max_iter": MAX_ITER,
            "tolerance": TOL,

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
                    X_val_pca, val_clusters
                )
            ),

            "calinski_harabasz": float(
                calinski_harabasz_score(
                    X_val_pca, val_clusters
                )
            ),

            "ari": float(
                adjusted_rand_score(
                    y_val, val_clusters
                )
            ),

            "nmi": float(
                normalized_mutual_info_score(
                    y_val, val_clusters
                )
            ),

            "macro_precision": float(
                precision_score(
                    y_val, y_pred,
                    average="macro",
                    zero_division=0
                )
            ),

            "macro_recall": float(
                recall_score(
                    y_val, y_pred,
                    average="macro",
                    zero_division=0
                )
            ),

            "macro_f1": float(
                f1_score(
                    y_val, y_pred,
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

            "iterations": int(model.n_iter_),

            "mapped_class_count": len(
                set(cluster_mapping.values())
            ),

            "confusion_matrix": confusion_matrix(
                y_val,
                y_pred,
                labels=np.arange(10)
            ).tolist()
        }

        all_results.append(results)

        # ----------------------------------------
        # 10. Save individual model
        # ----------------------------------------

        method_name = (
            "kmeans_plus"
            if method == "k-means++"
            else "random"
        )

        model_name = f"{method_name}_seed_{seed}"

        joblib.dump(
            {
                "model": model,
                "pca": pca,
                "cluster_mapping": cluster_mapping,
                "normalization": True,
                "pca_components": PCA_COMPONENTS,
                "n_clusters": K,
                "initialization": method,
                "random_seed": seed,
                "preprocessing": "flatten_normalize_float32"
            },
            MODEL_DIR / f"{model_name}.joblib"
        )

        with open(
            RESULTS_DIR / f"{model_name}.json",
            "w"
        ) as file:
            json.dump(results, file, indent=4)

        # Display individual results
        for key, value in results.items():

            if key == "confusion_matrix":
                continue

            if isinstance(value, float):
                print(f"{key:<35}: {value:.6f}")
            else:
                print(f"{key:<35}: {value}")

# ----------------------------------------
# 11. Statistical comparison
# ----------------------------------------

METRICS = [
    "training_accuracy_percent",
    "validation_accuracy_percent",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "ari",
    "nmi",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "training_inertia",
    "validation_inertia",
    "training_time_seconds",
    "inference_time_seconds",
    "iterations",
    "mapped_class_count"
]

summary = {}

for method in INITIALIZATIONS:

    method_results = [
        result for result in all_results
        if result["initialization"] == method
    ]

    summary[method] = {}

    for metric in METRICS:

        values = np.array([
            result[metric]
            for result in method_results
        ], dtype=np.float64)

        summary[method][metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "min": float(np.min(values)),
            "max": float(np.max(values))
        }

# ----------------------------------------
# 12. Save experimental results
# ----------------------------------------

with open(
    RESULTS_DIR / "initialization_results.json",
    "w"
) as file:
    json.dump(all_results, file, indent=4)

with open(
    RESULTS_DIR / "statistical_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)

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
    RESULTS_DIR / "initialization_comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(csv_results[0].keys())
    )

    writer.writeheader()
    writer.writerows(csv_results)

# ----------------------------------------
# 13. Individual run comparison
# ----------------------------------------

print("\n" + "=" * 105)
print("INDIVIDUAL RUN COMPARISON")
print("=" * 105)

print(
    f"{'Method':<15}"
    f"{'Seed':<8}"
    f"{'Val Acc %':<14}"
    f"{'F1':<12}"
    f"{'Inertia':<18}"
    f"{'Time (s)':<14}"
    f"{'Iterations':<12}"
)

for result in all_results:

    print(
        f"{result['initialization']:<15}"
        f"{result['random_seed']:<8}"
        f"{result['validation_accuracy_percent']:<14.3f}"
        f"{result['macro_f1']:<12.6f}"
        f"{result['training_inertia']:<18.3f}"
        f"{result['training_time_seconds']:<14.6f}"
        f"{result['iterations']:<12}"
    )

# ----------------------------------------
# 14. Final statistical comparison
# ----------------------------------------

print("\n" + "=" * 105)
print("FINAL INITIALIZATION COMPARISON")
print("Values: Mean +/- Sample Standard Deviation")
print("=" * 105)

print(
    f"{'Metric':<35}"
    f"{'Random':<35}"
    f"{'K-Means++':<35}"
)

for metric in METRICS:

    random_stats = summary["random"][metric]
    plus_stats = summary["k-means++"][metric]

    random_text = (
        f"{random_stats['mean']:.6f} +/- "
        f"{random_stats['std']:.6f}"
    )

    plus_text = (
        f"{plus_stats['mean']:.6f} +/- "
        f"{plus_stats['std']:.6f}"
    )

    print(
        f"{metric:<35}"
        f"{random_text:<35}"
        f"{plus_text:<35}"
    )

print("=" * 105)

# Select provisional method by mean accuracy
best_method = max(
    INITIALIZATIONS,
    key=lambda method: summary[method][
        "validation_accuracy_percent"
    ]["mean"]
)

print(f"\nHighest mean validation accuracy: {best_method}")

print(
    f"Mean validation accuracy: "
    f"{summary[best_method]['validation_accuracy_percent']['mean']:.3f}%"
)

print(f"\nResults saved to: {RESULTS_DIR}")
print("KM-04 EXPERIMENT COMPLETED")
