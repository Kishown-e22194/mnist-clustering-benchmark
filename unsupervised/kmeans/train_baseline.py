from pathlib import Path
from sklearn.cluster import KMeans
import numpy as np
import joblib
import time
import json

# Project directories
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"
MODEL_DIR = ROOT / "models" / "kmeans"
RESULTS_DIR = ROOT / "results" / "kmeans"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Experimental configuration
K = 10
RANDOM_SEED = 42
N_INIT = 10
MAX_ITER = 300
TOL = 1e-4

print("=" * 65)
print("KM-01: BASELINE K-MEANS TRAINING")
print("=" * 65)

# Load prepared training images
X_train = np.load(DATA_DIR / "X_train.npy")

print(f"Original shape : {X_train.shape}")

# Flatten and convert to float32
X_train = X_train.reshape(len(X_train), -1)
X_train = X_train.astype(np.float32) / 255.0

print(f"Input shape    : {X_train.shape}")
print(f"Data type      : {X_train.dtype}")
print(f"Pixel range    : [{X_train.min()}, {X_train.max()}]")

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
print("\nTraining K-Means model...")

start_time = time.perf_counter()

model.fit(X_train)

training_time = time.perf_counter() - start_time

train_clusters = model.labels_

# Construct cluster-to-digit mapping AFTER training
y_train = np.load(DATA_DIR / "y_train.npy")

cluster_mapping = {}

print("\nCLUSTER ANALYSIS")
print("-" * 65)

print(f"{'Cluster':<12}{'Samples':<15}{'Mapped digit'}")

for cluster_id in range(K):

    mask = train_clusters == cluster_id

    cluster_labels = y_train[mask]

    if len(cluster_labels) == 0:
        raise RuntimeError("Empty training cluster detected.")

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

# Calculate mapped training accuracy
train_predictions = np.array([
    cluster_mapping[c] for c in train_clusters
])

train_accuracy = np.mean(
    train_predictions == y_train
)

# Save model and mapping
model_path = MODEL_DIR / "km01_baseline.joblib"

joblib.dump(
    {
        "model": model,
        "cluster_mapping": cluster_mapping,
        "preprocessing": "flatten_float32",
        "normalization": False,
        "pca": False
    },
    model_path
)

# Save experimental results
results = {
    "experiment": "KM-01",
    "training_samples": len(X_train),
    "features": X_train.shape[1],
    "n_clusters": K,
    "initialization": "k-means++",
    "n_init": N_INIT,
    "max_iter": MAX_ITER,
    "tolerance": TOL,
    "random_seed": RANDOM_SEED,
    "training_time_seconds": training_time,
    "iterations": int(model.n_iter_),
    "inertia": float(model.inertia_),
    "mapped_training_accuracy": float(train_accuracy)
}

with open(
    RESULTS_DIR / "km01_training_results.json", "w"
) as file:
    json.dump(results, file, indent=4)

# Display training results
print("\n" + "=" * 65)
print("TRAINING RESULTS")
print("=" * 65)

print(f"Number of clusters  : {K}")
print(f"Centroid shape      : {model.cluster_centers_.shape}")
print(f"Training time       : {training_time:.4f} seconds")
print(f"Iterations          : {model.n_iter_}")
print(f"Inertia             : {model.inertia_:.4f}")
print(f"Mapped accuracy     : {train_accuracy * 100:.3f}%")

print(f"\nModel saved to: {model_path}")
print("=" * 65)