
from pathlib import Path

import numpy as np
import joblib
import time
import json
import csv
import skimage
import sklearn

from skimage.feature import hog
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
MODEL_DIR = ROOT / "models" / "kmeans" / "km06"
RESULTS_DIR = ROOT / "results" / "kmeans" / "km06"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ========================================
# 2. Experimental configuration
# ========================================

K = 100
PCA_COMPONENTS = 50
RANDOM_SEED = 42

N_INIT = 3
MAX_ITER = 300
TOL = 1e-4

HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (7, 7),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": False,
    "feature_vector": True,
    "channel_axis": None
}

HOG_DIMENSIONS = 324

# ========================================
# 3. Load prepared datasets
# ========================================

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

# Normalize without flattening
X_train = X_train.astype(np.float32) / 255.0
X_val = X_val.astype(np.float32) / 255.0

print("=" * 75)
print("KM-06: HOG FEATURE EXTRACTION")
print("=" * 75)

print(f"Training images   : {X_train.shape}")
print(f"Validation images : {X_val.shape}")
print(f"Scikit-image      : {skimage.__version__}")
print(f"Scikit-learn      : {sklearn.__version__}")
print(f"HOG configuration : {HOG_PARAMS}")

# ========================================
# 4. HOG feature extraction function
# ========================================

def extract_hog_features(images, dataset_name):

    features = np.empty(
        (len(images), HOG_DIMENSIONS),
        dtype=np.float32
    )

    start = time.perf_counter()

    for i, image in enumerate(images):

        features[i] = hog(
            image,
            orientations=9,
            pixels_per_cell=(7, 7),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=False,
            transform_sqrt=False,
            feature_vector=True,
            channel_axis=None
        )

        if (i + 1) % 5000 == 0:

            print(
                f"{dataset_name}: "
                f"{i + 1}/{len(images)} completed"
            )

    elapsed = time.perf_counter() - start

    return features, elapsed


# ========================================
# 5. Extract HOG features
# ========================================

print("\nEXTRACTING TRAINING HOG FEATURES")

X_train_hog, hog_train_time = extract_hog_features(
    X_train,
    "Training"
)

print("\nEXTRACTING VALIDATION HOG FEATURES")

X_val_hog, hog_val_time = extract_hog_features(
    X_val,
    "Validation"
)

print("\nHOG FEATURE EXTRACTION RESULTS")
print("-" * 75)

print(f"Training shape     : {X_train_hog.shape}")
print(f"Validation shape   : {X_val_hog.shape}")
print(f"Training HOG time  : {hog_train_time:.6f} s")
print(f"Validation HOG time: {hog_val_time:.6f} s")

# Save extracted features for future experiments
np.save(
    RESULTS_DIR / "X_train_hog.npy",
    X_train_hog
)

np.save(
    RESULTS_DIR / "X_val_hog.npy",
    X_val_hog
)

# ========================================
# 6. Evaluation function
# ========================================

def evaluate_model(
    model,
    X_training,
    X_validation,
    name,
    training_time,
    train_feature_time,
    val_feature_time,
    pca_variance=None
):

    train_clusters = model.predict(X_training)

    # Mapping using training labels only
    mapping = {}

    for cluster_id in range(K):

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

    # Validation prediction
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

    results = {
        "experiment": name,

        "features": X_training.shape[1],

        "n_clusters": K,
        "n_init": N_INIT,
        "max_iter": MAX_ITER,
        "tolerance": TOL,
        "random_seed": RANDOM_SEED,

        "pca_explained_variance": pca_variance,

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

        "iterations": int(model.n_iter_),

        "iteration_limit_reached": bool(
            model.n_iter_ >= MAX_ITER
        ),

        "training_time_seconds": training_time,

        "training_feature_time_seconds": (
            train_feature_time
        ),

        "total_fitting_time_seconds": (
            train_feature_time + training_time
        ),

        "validation_feature_time_seconds": (
            val_feature_time
        ),

        "inference_time_seconds": inference_time,

        "total_prediction_time_seconds": (
            val_feature_time + inference_time
        ),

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

        "confusion_matrix": cm.tolist()
    }

    return results, mapping


# ========================================
# 7. Load existing reference model
# ========================================

reference_name = "iter_300_tol_1e-04_ninit_3"

reference = joblib.load(
    ROOT / "models" / "kmeans" / "km05"
    / f"{reference_name}.joblib"
)

with open(
    ROOT / "results" / "kmeans" / "km05"
    / f"{reference_name}.json"
) as file:
    reference_results = json.load(file)

with open(
    ROOT / "results" / "kmeans" / "km02"
    / "pca_50_training.json"
) as file:
    reference_pca_results = json.load(file)

reference_pca = reference["pca"]

X_train_flat = X_train.reshape(len(X_train), -1)
X_val_flat = X_val.reshape(len(X_val), -1)

X_train_reference = reference_pca.transform(
    X_train_flat
)

start = time.perf_counter()

X_val_reference = reference_pca.transform(
    X_val_flat
)

reference_transform_time = (
    time.perf_counter() - start
)

# ========================================
# 8. Fit PCA on HOG training features
# ========================================

print("\nFITTING PCA ON HOG FEATURES")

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

hog_pca_fit_time = time.perf_counter() - start

start = time.perf_counter()

X_val_hog_pca = hog_pca.transform(
    X_val_hog
)

hog_pca_transform_time = (
    time.perf_counter() - start
)

hog_explained_variance = float(
    hog_pca.explained_variance_ratio_.sum()
)

print(
    f"HOG PCA shape: {X_train_hog_pca.shape}"
)

print(
    f"HOG PCA variance retained: "
    f"{hog_explained_variance * 100:.3f}%"
)

# ========================================
# 9. Define feature representations
# ========================================

experiments = [
    {
        "name": "pixel_pca_50",
        "X_train": X_train_reference,
        "X_val": X_val_reference,
        "pca": reference_pca,
        "variance": float(
            reference_pca.explained_variance_ratio_.sum()
        ),
        "train_feature_time": (
            reference_pca_results["pca_time_seconds"]
        ),
        "val_feature_time": reference_transform_time,
        "use_hog": False,
        "reuse_model": True
    },
    {
        "name": "hog_324",
        "X_train": X_train_hog,
        "X_val": X_val_hog,
        "pca": None,
        "variance": None,
        "train_feature_time": hog_train_time,
        "val_feature_time": hog_val_time,
        "use_hog": True,
        "reuse_model": False
    },
    {
        "name": "hog_pca_50",
        "X_train": X_train_hog_pca,
        "X_val": X_val_hog_pca,
        "pca": hog_pca,
        "variance": hog_explained_variance,
        "train_feature_time": (
            hog_train_time + hog_pca_fit_time
        ),
        "val_feature_time": (
            hog_val_time + hog_pca_transform_time
        ),
        "use_hog": True,
        "reuse_model": False
    }
]

all_results = []

# ========================================
# 10. Train and evaluate configurations
# ========================================

for config in experiments:

    name = config["name"]

    X_training = config["X_train"]
    X_validation = config["X_val"]

    print("\n" + "=" * 75)
    print(f"EXPERIMENT: {name.upper()}")
    print("=" * 75)

    print(f"Training shape   : {X_training.shape}")
    print(f"Validation shape : {X_validation.shape}")

    if config["reuse_model"]:

        print("Reusing selected KM-05 model.")

        model = reference["model"]

        training_time = reference_results[
            "training_time_seconds"
        ]

    else:

        model = KMeans(
            n_clusters=K,
            init="k-means++",
            n_init=N_INIT,
            max_iter=MAX_ITER,
            tol=TOL,
            random_state=RANDOM_SEED,
            algorithm="lloyd"
        )

        print("Training K-Means...")

        start = time.perf_counter()

        model.fit(X_training)

        training_time = time.perf_counter() - start

    # Evaluate
    results, mapping = evaluate_model(
        model=model,
        X_training=X_training,
        X_validation=X_validation,
        name=name,
        training_time=training_time,
        train_feature_time=config["train_feature_time"],
        val_feature_time=config["val_feature_time"],
        pca_variance=config["variance"]
    )

    results["reused_reference_model"] = (
        config["reuse_model"]
    )

    all_results.append(results)

    # ====================================
    # 11. Save complete model
    # ====================================

    joblib.dump(
        {
            "model": model,
            "pca": config["pca"],
            "cluster_mapping": mapping,
            "normalization": True,
            "feature_type": name,
            "use_hog": config["use_hog"],
            "hog_params": (
                HOG_PARAMS
                if config["use_hog"]
                else None
            ),
            "n_features": X_training.shape[1],
            "n_clusters": K,
            "n_init": N_INIT,
            "max_iter": MAX_ITER,
            "tol": TOL,
            "random_seed": RANDOM_SEED,
            "skimage_version": skimage.__version__,
            "sklearn_version": sklearn.__version__
        },
        MODEL_DIR / f"{name}.joblib"
    )

    with open(
        RESULTS_DIR / f"{name}.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    # Display results
    for key, value in results.items():

        if key in [
            "confusion_matrix",
            "class_recall"
        ]:
            continue

        if isinstance(value, float):
            print(f"{key:<35}: {value:.6f}")
        else:
            print(f"{key:<35}: {value}")

    print("\nCLASS-WISE RECALL")

    for digit, recall in enumerate(
        results["class_recall"]
    ):

        print(
            f"Digit {digit}: {recall * 100:.3f}%"
        )

    print("\nCONFUSION MATRIX")
    print(np.array(results["confusion_matrix"]))

# ========================================
# 12. Save combined experimental results
# ========================================

with open(
    RESULTS_DIR / "feature_comparison.json",
    "w"
) as file:
    json.dump(all_results, file, indent=4)

csv_results = [
    {
        key: value
        for key, value in result.items()
        if not isinstance(value, (list, dict))
    }
    for result in all_results
]

with open(
    RESULTS_DIR / "feature_comparison.csv",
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
# 13. Final recognition comparison
# ========================================

print("\n" + "=" * 120)
print("FINAL FEATURE REPRESENTATION COMPARISON")
print("=" * 120)

print(
    f"{'Method':<18}"
    f"{'Features':<10}"
    f"{'Train Acc %':<14}"
    f"{'Val Acc %':<14}"
    f"{'F1':<12}"
    f"{'Silhouette':<14}"
    f"{'ARI':<12}"
    f"{'NMI':<12}"
)

for result in all_results:

    print(
        f"{result['experiment']:<18}"
        f"{result['features']:<10}"
        f"{result['training_accuracy_percent']:<14.3f}"
        f"{result['validation_accuracy_percent']:<14.3f}"
        f"{result['macro_f1']:<12.6f}"
        f"{result['silhouette']:<14.6f}"
        f"{result['ari']:<12.6f}"
        f"{result['nmi']:<12.6f}"
    )

# ========================================
# 14. Computational comparison
# ========================================

print("\n" + "=" * 110)
print("COMPUTATIONAL PERFORMANCE COMPARISON")
print("=" * 110)

print(
    f"{'Method':<18}"
    f"{'Feature (s)':<16}"
    f"{'Training (s)':<16}"
    f"{'Total fit (s)':<16}"
    f"{'Prediction (s)':<18}"
    f"{'Iterations':<12}"
)

for result in all_results:

    print(
        f"{result['experiment']:<18}"
        f"{result['training_feature_time_seconds']:<16.6f}"
        f"{result['training_time_seconds']:<16.6f}"
        f"{result['total_fitting_time_seconds']:<16.6f}"
        f"{result['total_prediction_time_seconds']:<18.6f}"
        f"{result['iterations']:<12}"
    )

best = max(
    all_results,
    key=lambda result:
    result["validation_accuracy_percent"]
)

print("\nHIGHEST VALIDATION ACCURACY")
print(f"Method   : {best['experiment']}")
print(
    f"Accuracy : "
    f"{best['validation_accuracy_percent']:.3f}%"
)

print("\n" + "=" * 75)
print("KM-06 EXPERIMENT COMPLETED")
print("=" * 75)

print(f"Results saved to: {RESULTS_DIR}")
