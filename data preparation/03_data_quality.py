from pathlib import Path
from collections import defaultdict
from torchvision.datasets import MNIST
import numpy as np
import hashlib

# Project directories
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"

# Load original training dataset
dataset = MNIST(
    root=str(DATA_DIR),
    train=True,
    download=False
)

images = dataset.data.numpy()
labels = dataset.targets.numpy()

print("=" * 60)
print("MNIST DATA QUALITY INSPECTION")
print("=" * 60)

# 1. Missing values
missing_pixels = np.isnan(images).sum()
missing_labels = np.isnan(labels).sum()

# 2. Invalid pixel values
invalid_pixels = np.count_nonzero(
    (images < 0) | (images > 255)
)

# 3. Invalid labels
invalid_labels = np.count_nonzero(
    ~np.isin(labels, np.arange(10))
)

# 4. Check image and label counts
count_match = len(images) == len(labels)

# 5. Blank images
blank_images = np.count_nonzero(
    np.all(images == 0, axis=(1, 2))
)

# 6. Duplicate image detection
image_groups = defaultdict(list)

for index, image in enumerate(images):
    image_hash = hashlib.sha256(
        image.tobytes()
    ).hexdigest()

    image_groups[image_hash].append(index)

unique_images = len(image_groups)

duplicate_images = len(images) - unique_images

duplicate_groups = sum(
    len(indices) > 1
    for indices in image_groups.values()
)

# 7. Conflicting labels
conflicting_groups = 0

for indices in image_groups.values():
    if len(indices) > 1:
        group_labels = labels[indices]

        if len(np.unique(group_labels)) > 1:
            conflicting_groups += 1

# Display results
print(f"Total images             : {len(images)}")
print(f"Total labels             : {len(labels)}")
print(f"Image-label count match  : {count_match}")

print(f"Missing pixel values     : {missing_pixels}")
print(f"Missing labels           : {missing_labels}")
print(f"Invalid pixel values     : {invalid_pixels}")
print(f"Invalid labels           : {invalid_labels}")
print(f"Blank images             : {blank_images}")

print(f"Unique images            : {unique_images}")
print(f"Duplicate images         : {duplicate_images}")
print(f"Duplicate groups         : {duplicate_groups}")
print(f"Conflicting label groups : {conflicting_groups}")

print("\n" + "=" * 60)
print("DATA QUALITY INSPECTION COMPLETED")
print("No original data was modified.")
print("=" * 60)