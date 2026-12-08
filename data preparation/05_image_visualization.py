from pathlib import Path
from torchvision.datasets import MNIST
import numpy as np
import matplotlib.pyplot as plt

# Project directories
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results" / "data_preparation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load original training dataset
dataset = MNIST(
    root=str(DATA_DIR),
    train=True,
    download=False
)

images = dataset.data.numpy()
labels = dataset.targets.numpy()

# Configuration
RANDOM_SEED = 42
SAMPLES_PER_CLASS = 10
NUM_CLASSES = 10

rng = np.random.default_rng(RANDOM_SEED)

print("=" * 60)
print("MNIST IMAGE VISUALIZATION")
print("=" * 60)

# Create visualization grid
fig, axes = plt.subplots(
    NUM_CLASSES,
    SAMPLES_PER_CLASS,
    figsize=(14, 14)
)

for digit in range(NUM_CLASSES):

    # Find images belonging to current digit
    class_indices = np.where(labels == digit)[0]

    # Randomly select samples without replacement
    selected_indices = rng.choice(
        class_indices,
        size=SAMPLES_PER_CLASS,
        replace=False
    )

    for column, index in enumerate(selected_indices):

        ax = axes[digit, column]

        ax.imshow(
            images[index],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_xticks([])
        ax.set_yticks([])

        # Display digit class on the first column
        if column == 0:
            ax.set_ylabel(
                f"Digit {digit}",
                fontsize=11,
                rotation=0,
                labelpad=30
            )

    print(
        f"Digit {digit}: "
        f"{SAMPLES_PER_CLASS} samples selected"
    )

fig.suptitle(
    "MNIST Training Dataset - Random Samples by Class",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

# Save visualization
output_path = RESULTS_DIR / "sample_images.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("-" * 60)
print(f"Random seed       : {RANDOM_SEED}")
print(f"Samples per class : {SAMPLES_PER_CLASS}")
print(f"Total displayed   : {NUM_CLASSES * SAMPLES_PER_CLASS}")
print(f"Figure saved to   : {output_path}")

print("=" * 60)
print("IMAGE VISUALIZATION COMPLETED")
print("=" * 60)

plt.show()