
from pathlib import Path
from sklearn.cluster import KMeans
import numpy as np
import joblib
import time
import json

# Project directories
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"
MODEL_DIR = ROOT / "models" / "kmeans" / "km03"
RESULTS_DIR = ROOT / "results" / "kmeans" / "km03"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Experimental configuration
K_VALUES = [10, 20, 30, 40, 50, 60, 80, 100]

RANDOM_SEED = 42
N_INIT = 10
MAX_ITER = 300
TOL = 1e-4

# Load existing PCA 50 model
reference = joblib.load(
    ROOT / "models" / "kmeans" / "km02" / "pca_50.joblib"
)

pca = reference["pca"]

# Load training dataset
X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

# Flatten and normalize
X_train = X_train.reshape(len(X_train), -1)
X_train = X_train.astype(np.float32) / 255.0

# Apply existing PCA transformation
start = time.perf_counter()

X_pca = pca.transform(X_train)

pca_transform_time = time.perf_counter() - start

print("=" * 70)
print("KM-03: EFFECT OF NUMBER OF CLUSTERS")
print("=" * 70)

print(f"Original shape     : {X_train.shape}")
print(f"Reduced shape      : {X_pca.shape}")
print(f"PCA transform time : {pca_transform_time:.6f} s")
print(f"Explained variance : {pca.explained_variance_ratio_.sum()*100:.3f}%")

all_results = []

for K in K_VALUES:

    print("\n" + "=" * 70)
    print(f"EXPERIMENT: K = {K}")
    print("=" * 70)

    # Reuse K=10 model from KM-02
    if K == 10:

        print("Reusing existing K=10 model")

        model = reference["model"]

        with open(
            ROOT / "results" / "kmeans" / "km02"
            / "pca_50_training.json"
        ) as file:
            previous_results = json.load(file)

        training_time = previous_results[
            "training_time_seconds"
        ]

    else:

        # Initialize K-Means
        model = KMeans(
            n_clusters=K,
            init="k-means++",
            n_init=N_INIT,
            max_iter=MAX_ITER,
            tol=TOL,
            random_state=RANDOM_SEED,
            algorithm="lloyd"
        )

        # Train without digit labels
        print("Training K-Means...")

        start = time.perf_counter()

        model.fit(X_pca)

        training_time = time.perf_counter() - start

    train_clusters = model.labels_

    # ----------------------------------------
    # Cluster-to-digit mapping
    # ----------------------------------------

    cluster_mapping = {}
    cluster_details = []

    print("\nCLUSTER ANALYSIS")
    print("-" * 70)

    print(
        f"{'Cluster':<10}"
        f"{'Samples':<12}"
        f"{'Digit':<10}"
        f"{'Purity %':<12}"
    )

    for cluster_id in range(K):

        mask = train_clusters == cluster_id
        labels = y_train[mask]

        if len(labels) == 0:
            raise RuntimeError("Empty cluster detected.")

        counts = np.bincount(
            labels,
            minlength=10
        )

        mapped_digit = int(counts.argmax())

        purity = float(
            counts.max() / len(labels)
        )

        cluster_mapping[cluster_id] = mapped_digit

        cluster_details.append({
            "cluster_id": cluster_id,
            "samples": int(mask.sum()),
            "mapped_digit": mapped_digit,
            "purity": purity,
            "digit_distribution": counts.tolist()
        })

        print(
            f"{cluster_id:<10}"
            f"{mask.sum():<12}"
            f"{mapped_digit:<10}"
            f"{purity * 100:<12.3f}"
        )

    # ----------------------------------------
    # Training recognition accuracy
    # ----------------------------------------

    train_predictions = np.array([
        cluster_mapping[c]
        for c in train_clusters
    ])

    train_accuracy = float(
        np.mean(train_predictions == y_train)
    )

    # Number of clusters mapped to each digit
    clusters_per_digit = np.bincount(
        list(cluster_mapping.values()),
        minlength=10
    )

    mapped_classes = sorted(
        set(cluster_mapping.values())
    )

    # ----------------------------------------
    # Save model
    # ----------------------------------------

    model_path = MODEL_DIR / f"k_{K}.joblib"

    joblib.dump(
        {
            "model": model,
            "pca": pca,
            "cluster_mapping": cluster_mapping,
            "normalization": True,
            "pca_components": 50,
            "n_clusters": K,
            "preprocessing": "flatten_normalize_float32"
        },
        model_path
    )

    # ----------------------------------------
    # Record experimental results
    # ----------------------------------------

    results = {
        "experiment": f"KM-03-K-{K}",
        "training_samples": len(X_pca),
        "pca_components": 50,
        "n_clusters": K,
        "training_time_seconds": training_time,
        "iterations": int(model.n_iter_),
        "inertia": float(model.inertia_),
        "mapped_training_accuracy": train_accuracy,
        "mapped_classes": mapped_classes,
        "clusters_per_digit": clusters_per_digit.tolist(),
        "cluster_details": cluster_details,
        "random_seed": RANDOM_SEED,
        "n_init": N_INIT,
        "max_iter": MAX_ITER,
        "tolerance": TOL,
        "reused_model": K == 10
    }

    all_results.append(results)

    with open(
        RESULTS_DIR / f"k_{K}_training.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    # Display training results
    print("\nTRAINING RESULTS")
    print("-" * 70)

    print(f"Number of clusters : {K}")
    print(f"Centroid shape     : {model.cluster_centers_.shape}")
    print(f"Training time      : {training_time:.6f} s")
    print(f"Iterations         : {model.n_iter_}")
    print(f"Inertia            : {model.inertia_:.6f}")
    print(f"Training accuracy  : {train_accuracy * 100:.3f}%")
    print(f"Mapped classes     : {mapped_classes}")
    print(f"Clusters per digit : {clusters_per_digit.tolist()}")
    print(f"Model saved to     : {model_path}")

# Save combined training results
with open(
    RESULTS_DIR / "training_summary.json",
    "w"
) as file:
    json.dump(all_results, file, indent=4)

# Final training comparison
print("\n" + "=" * 80)
print("FINAL TRAINING COMPARISON")
print("=" * 80)

print(
    f"{'K':<8}"
    f"{'Accuracy %':<16}"
    f"{'Inertia':<20}"
    f"{'Time (s)':<15}"
    f"{'Iterations':<12}"
)

for result in all_results:

    print(
        f"{result['n_clusters']:<8}"
        f"{result['mapped_training_accuracy']*100:<16.3f}"
        f"{result['inertia']:<20.3f}"
        f"{result['training_time_seconds']:<15.6f}"
        f"{result['iterations']:<12}"
    )

print("=" * 80)
print("ALL CLUSTER COUNT TRAINING EXPERIMENTS COMPLETED")
