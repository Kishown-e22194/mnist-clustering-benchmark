
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import numpy as np
import joblib
import time
import json

# Project directories
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"
MODEL_DIR = ROOT / "models" / "kmeans" / "km02"
RESULTS_DIR = ROOT / "results" / "kmeans" / "km02"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Experimental configuration
PCA_COMPONENTS = [10, 25, 50, 75, 100, 150, 200]

K = 10
RANDOM_SEED = 42
N_INIT = 10
MAX_ITER = 300
TOL = 1e-4

# Load prepared training dataset
X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

# Flatten and normalize
X_train = X_train.reshape(len(X_train), -1)
X_train = X_train.astype(np.float32) / 255.0

print("=" * 70)
print("KM-02: PCA FEATURE EXTRACTION AND K-MEANS TRAINING")
print("=" * 70)

print(f"Training shape : {X_train.shape}")
print(f"Pixel range    : [{X_train.min()}, {X_train.max()}]")

# Store all experimental results
all_results = []

for n_components in PCA_COMPONENTS:

    print("\n" + "=" * 70)
    print(f"EXPERIMENT: PCA = {n_components}")
    print("=" * 70)

    # ----------------------------------------
    # 1. Fit PCA using training data only
    # ----------------------------------------

    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=RANDOM_SEED,
        whiten=False
    )

    start = time.perf_counter()

    pca.fit(X_train)
    X_pca = pca.transform(X_train)

    pca_time = time.perf_counter() - start

    explained_variance = float(
        pca.explained_variance_ratio_.sum()
    )

    reduction = (
        1 - n_components / X_train.shape[1]
    ) * 100

    print(f"Original features  : {X_train.shape[1]}")
    print(f"Reduced features   : {X_pca.shape[1]}")
    print(f"Reduced data shape : {X_pca.shape}")
    print(f"Dimension reduction: {reduction:.3f}%")

    print(
        f"Explained variance : "
        f"{explained_variance * 100:.3f}%"
    )

    print(f"PCA time           : {pca_time:.6f} s")

    # ----------------------------------------
    # 2. Initialize K-Means
    # ----------------------------------------

    model = KMeans(
        n_clusters=K,
        init="k-means++",
        n_init=N_INIT,
        max_iter=MAX_ITER,
        tol=TOL,
        random_state=RANDOM_SEED,
        algorithm="lloyd"
    )

    # ----------------------------------------
    # 3. Train K-Means without labels
    # ----------------------------------------

    print("\nTraining K-Means...")

    start = time.perf_counter()

    model.fit(X_pca)

    training_time = time.perf_counter() - start

    train_clusters = model.labels_

    # ----------------------------------------
    # 4. Cluster-to-digit mapping
    # ----------------------------------------

    cluster_mapping = {}

    print("\nCLUSTER ANALYSIS")
    print("-" * 70)

    print(f"{'Cluster':<12}{'Samples':<15}{'Mapped digit'}")

    for cluster_id in range(K):

        mask = train_clusters == cluster_id
        cluster_labels = y_train[mask]

        if len(cluster_labels) == 0:
            raise RuntimeError("Empty cluster detected.")

        mapped_digit = int(
            np.bincount(
                cluster_labels,
                minlength=10
            ).argmax()
        )

        cluster_mapping[cluster_id] = mapped_digit

        print(
            f"{cluster_id:<12}"
            f"{mask.sum():<15}"
            f"{mapped_digit}"
        )

    train_predictions = np.array([
        cluster_mapping[c]
        for c in train_clusters
    ])

    train_accuracy = float(
        np.mean(train_predictions == y_train)
    )

    # ----------------------------------------
    # 5. Save trained model and PCA
    # ----------------------------------------

    model_path = MODEL_DIR / f"pca_{n_components}.joblib"

    joblib.dump(
        {
            "model": model,
            "pca": pca,
            "cluster_mapping": cluster_mapping,
            "normalization": True,
            "pca_components": n_components,
            "preprocessing": "flatten_normalize_float32"
        },
        model_path
    )

    # ----------------------------------------
    # 6. Record experimental results
    # ----------------------------------------

    results = {
        "experiment": f"KM-02-PCA-{n_components}",
        "training_samples": len(X_train),
        "original_features": X_train.shape[1],
        "pca_components": n_components,
        "dimension_reduction_percent": reduction,
        "explained_variance": explained_variance,
        "pca_time_seconds": pca_time,
        "training_time_seconds": training_time,
        "total_time_seconds": pca_time + training_time,
        "n_clusters": K,
        "iterations": int(model.n_iter_),
        "inertia": float(model.inertia_),
        "mapped_training_accuracy": train_accuracy,
        "mapped_classes": sorted(
            set(cluster_mapping.values())
        ),
        "random_seed": RANDOM_SEED,
        "n_init": N_INIT,
        "max_iter": MAX_ITER,
        "tolerance": TOL
    }

    all_results.append(results)

    with open(
        RESULTS_DIR / f"pca_{n_components}_training.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    # ----------------------------------------
    # 7. Display results
    # ----------------------------------------

    print("\nTRAINING RESULTS")
    print("-" * 70)

    print(f"PCA components     : {n_components}")
    print(f"Training time      : {training_time:.6f} s")
    print(f"Total fitting time : {pca_time + training_time:.6f} s")
    print(f"Iterations         : {model.n_iter_}")
    print(f"Inertia            : {model.inertia_:.6f}")
    print(f"Training accuracy  : {train_accuracy * 100:.3f}%")
    print(f"Mapped classes     : {results['mapped_classes']}")
    print(f"Model saved to     : {model_path}")

    del X_pca

# Save combined training results
with open(
    RESULTS_DIR / "training_summary.json",
    "w"
) as file:
    json.dump(all_results, file, indent=4)

print("\n" + "=" * 70)
print("ALL PCA TRAINING EXPERIMENTS COMPLETED")
print("=" * 70)
