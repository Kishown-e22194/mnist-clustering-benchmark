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

labels = dataset.targets.numpy()

# Calculate class distribution
classes = np.arange(10)
counts = np.bincount(labels, minlength=10)
percentages = counts / len(labels) * 100

# Display class distribution
print("=" * 60)
print("MNIST CLASS DISTRIBUTION ANALYSIS")
print("=" * 60)

print(f"{'Digit':<10}{'Image Count':<20}{'Percentage'}")
print("-" * 60)

for digit, count, percentage in zip(
    classes, counts, percentages
):
    print(f"{digit:<10}{count:<20}{percentage:.3f}%")

# Identify majority and minority classes
majority_class = np.argmax(counts)
minority_class = np.argmin(counts)

imbalance_ratio = counts.max() / counts.min()

print("-" * 60)
print(f"Total images       : {len(labels)}")
print(f"Majority class     : {majority_class}")
print(f"Majority count     : {counts.max()}")
print(f"Minority class     : {minority_class}")
print(f"Minority count     : {counts.min()}")
print(f"Imbalance ratio    : {imbalance_ratio:.3f}")

# Generate class distribution graph
fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    classes,
    counts,
    color="steelblue",
    edgecolor="black",
    width=0.65
)

ax.bar_label(bars, padding=4, fontsize=10)

ax.set_title("MNIST Training Dataset Class Distribution")
ax.set_xlabel("Digit Class")
ax.set_ylabel("Number of Images")

ax.set_xticks(classes)
ax.set_ylim(0, counts.max() * 1.15)

ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

plt.tight_layout()

# Save graph
output_path = RESULTS_DIR / "class_distribution.png"

plt.savefig(output_path, dpi=300, bbox_inches="tight")

print(f"\nGraph saved to: {output_path}")

print("=" * 60)
print("CLASS DISTRIBUTION ANALYSIS COMPLETED")
print("=" * 60)

plt.show()