from pathlib import Path
from torchvision.datasets import MNIST
from sklearn.model_selection import train_test_split
import numpy as np
import hashlib
import json

# Project directories
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"
PREPARED_DIR = ROOT / "data" / "prepared"

PREPARED_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
RANDOM_SEED = 42
VALIDATION_SIZE = 10000

# Load original datasets
train_dataset = MNIST(
    root=str(DATA_DIR),
    train=True,
    download=False
)

test_dataset = MNIST(
    root=str(DATA_DIR),
    train=False,
    download=False
)

# Convert tensors to NumPy arrays
X_original = train_dataset.data.numpy()
y_original = train_dataset.targets.numpy()

X_test = test_dataset.data.numpy()
y_test = test_dataset.targets.numpy()

# Generate original sample indices
indices = np.arange(len(X_original))

# Stratified training-validation split
train_indices, val_indices = train_test_split(
    indices,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_SEED,
    shuffle=True,
    stratify=y_original
)

# Construct training and validation datasets
X_train = X_original[train_indices]
y_train = y_original[train_indices]

X_val = X_original[val_indices]
y_val = y_original[val_indices]

print("=" * 65)
print("MNIST DATASET SPLITTING")
print("=" * 65)

# Verify dataset dimensions
print(f"Training images   : {X_train.shape}")
print(f"Training labels   : {y_train.shape}")

print(f"Validation images : {X_val.shape}")
print(f"Validation labels : {y_val.shape}")

print(f"Testing images    : {X_test.shape}")
print(f"Testing labels    : {y_test.shape}")

# Verify index overlap
index_overlap = np.intersect1d(
    train_indices,
    val_indices
).size

print(f"\nTraining-validation index overlap: {index_overlap}")

# Verify original training samples are preserved
assert index_overlap == 0
assert len(X_train) == 50000
assert len(X_val) == 10000
assert len(X_test) == 10000

# Check exact duplicate images between partitions
def generate_hashes(images):
    return {
        hashlib.sha256(image.tobytes()).digest()
        for image in images
    }

train_hashes = generate_hashes(X_train)
val_hashes = generate_hashes(X_val)
test_hashes = generate_hashes(X_test)

train_val_overlap = len(train_hashes & val_hashes)
train_test_overlap = len(train_hashes & test_hashes)
val_test_overlap = len(val_hashes & test_hashes)

print("\nEXACT IMAGE OVERLAP")
print("-" * 65)

print(f"Training - Validation : {train_val_overlap}")
print(f"Training - Testing    : {train_test_overlap}")
print(f"Validation - Testing  : {val_test_overlap}")

# Display class distribution
train_counts = np.bincount(y_train, minlength=10)
val_counts = np.bincount(y_val, minlength=10)
test_counts = np.bincount(y_test, minlength=10)

print("\nCLASS DISTRIBUTION")
print("-" * 65)

print(
    f"{'Digit':<10}"
    f"{'Training':<15}"
    f"{'Validation':<15}"
    f"{'Testing':<15}"
)

for digit in range(10):
    print(
        f"{digit:<10}"
        f"{train_counts[digit]:<15}"
        f"{val_counts[digit]:<15}"
        f"{test_counts[digit]:<15}"
    )

# Save images and labels
np.save(PREPARED_DIR / "X_train.npy", X_train)
np.save(PREPARED_DIR / "y_train.npy", y_train)

np.save(PREPARED_DIR / "X_val.npy", X_val)
np.save(PREPARED_DIR / "y_val.npy", y_val)

np.save(PREPARED_DIR / "X_test.npy", X_test)
np.save(PREPARED_DIR / "y_test.npy", y_test)

# Save original indices for reproducibility
np.save(
    PREPARED_DIR / "train_indices.npy",
    train_indices
)

np.save(
    PREPARED_DIR / "val_indices.npy",
    val_indices
)

# Save dataset metadata
metadata = {
    "dataset": "MNIST",
    "random_seed": RANDOM_SEED,
    "split_method": "stratified_random_sampling",
    "training_samples": len(X_train),
    "validation_samples": len(X_val),
    "testing_samples": len(X_test),
    "image_dimensions": [28, 28],
    "image_dtype": str(X_train.dtype),
    "pixel_range": [0, 255],
    "normalization": False,
    "feature_extraction": False,
    "official_test_preserved": True,
    "exact_image_overlap": {
        "train_validation": train_val_overlap,
        "train_test": train_test_overlap,
        "validation_test": val_test_overlap
    },
    "class_distribution": {
        "training": train_counts.tolist(),
        "validation": val_counts.tolist(),
        "testing": test_counts.tolist()
    }
}

with open(
    PREPARED_DIR / "metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)

print("\n" + "=" * 65)
print("DATASET SPLITTING COMPLETED")
print(f"Saved location: {PREPARED_DIR}")
print("Original dataset remains unchanged.")
print("=" * 65)