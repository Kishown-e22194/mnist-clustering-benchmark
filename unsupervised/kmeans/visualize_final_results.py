
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import joblib
import json

from sklearn.manifold import TSNE
from sklearn.metrics import ConfusionMatrixDisplay

# ========================================
# 1. Project directories
# ========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"
RESULTS_DIR = ROOT / "results" / "kmeans" / "km08"
FIGURE_DIR = RESULTS_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = (
    ROOT / "models" / "kmeans" / "km07"
    / "final_kmeans.joblib"
)

# ========================================
# 2. Load saved test results
# ========================================

with open(
    RESULTS_DIR / "final_test_results.json"
) as file:

    results = json.load(file)

with open(
    RESULTS_DIR / "classification_report.json"
) as file:

    report = json.load(file)

with open(
    RESULTS_DIR / "cluster_analysis.json"
) as file:

    cluster_details = json.load(file)

data = np.load(
    RESULTS_DIR / "test_predictions.npz"
)

saved = joblib.load(MODEL_PATH)

model = saved["model"]
mapping = saved["cluster_mapping"]

X_test = np.load(DATA_DIR / "X_test.npy")

y_true = data["y_true"]
y_pred = data["y_pred"]

clusters = data["clusters"]
X_pca = data["X_pca"]

cm = data["confusion_matrix"]

latencies = data["single_image_latencies_ms"]

rng = np.random.default_rng(42)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300
})


def save_figure(fig, filename):

    fig.tight_layout()

    path = FIGURE_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Saved: {path.name}")


# ========================================
# 3. Confusion matrix
# ========================================

fig, ax = plt.subplots(figsize=(9, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(10)
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=True
)

ax.set_title("K-Means Test Confusion Matrix")

save_figure(
    fig,
    "01_confusion_matrix.png"
)

# ========================================
# 4. Normalized confusion matrix
# ========================================

cm_normalized = (
    cm / cm.sum(axis=1, keepdims=True)
) * 100

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm_normalized,
    display_labels=np.arange(10)
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format=".1f",
    colorbar=True
)

ax.set_title(
    "Normalized Test Confusion Matrix (%)"
)

save_figure(
    fig,
    "02_normalized_confusion_matrix.png"
)

# ========================================
# 5. Training-validation-test comparison
# ========================================

names = [
    "Training",
    "Validation",
    "Testing"
]

accuracy_values = [
    results["training_accuracy_percent"],
    results["validation_accuracy_percent"],
    results["test_accuracy_percent"]
]

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    names,
    accuracy_values
)

ax.set_ylim(0, 105)
ax.set_ylabel("Accuracy (%)")

ax.set_title(
    "Training, Validation and Test Accuracy"
)

for bar, value in zip(bars, accuracy_values):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.3f}%",
        ha="center"
    )

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "03_accuracy_comparison.png"
)

# ========================================
# 6. Class-wise precision, recall and F1
# ========================================

digits = np.arange(10)

precision = [
    report[str(i)]["precision"]
    for i in digits
]

recall = [
    report[str(i)]["recall"]
    for i in digits
]

f1 = [
    report[str(i)]["f1-score"]
    for i in digits
]

fig, ax = plt.subplots(figsize=(12, 6))

width = 0.25

ax.bar(
    digits - width,
    precision,
    width,
    label="Precision"
)

ax.bar(
    digits,
    recall,
    width,
    label="Recall"
)

ax.bar(
    digits + width,
    f1,
    width,
    label="F1-score"
)

ax.set_xticks(digits)
ax.set_xlabel("Digit")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)

ax.set_title(
    "Class-wise Recognition Performance"
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "04_classification_metrics.png"
)

# ========================================
# 7. Existing PCA feature visualization
# ========================================

sample_indices = rng.choice(
    len(X_pca),
    size=3000,
    replace=False
)

fig, ax = plt.subplots(figsize=(10, 8))

for digit in range(10):

    mask = y_true[sample_indices] == digit

    points = X_pca[sample_indices][mask]

    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=9,
        alpha=0.65,
        label=str(digit)
    )

ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")

ax.set_title(
    "Test Data in HOG-PCA Feature Space"
)

ax.legend(
    title="Actual digit",
    ncol=2
)

save_figure(
    fig,
    "05_pca_visualization.png"
)

# ========================================
# 8. t-SNE feature visualization
# ========================================

print("\nCalculating t-SNE visualization...")

tsne_indices = rng.choice(
    len(X_pca),
    size=2000,
    replace=False
)

tsne = TSNE(
    n_components=2,
    perplexity=30,
    init="pca",
    learning_rate="auto",
    random_state=42
)

embedding = tsne.fit_transform(
    X_pca[tsne_indices]
)

np.savez_compressed(
    RESULTS_DIR / "tsne_embedding.npz",
    embedding=embedding,
    test_indices=tsne_indices
)

fig, ax = plt.subplots(figsize=(10, 8))

for digit in range(10):

    mask = y_true[tsne_indices] == digit

    ax.scatter(
        embedding[mask, 0],
        embedding[mask, 1],
        s=10,
        alpha=0.7,
        label=str(digit)
    )

ax.set_xlabel("t-SNE dimension 1")
ax.set_ylabel("t-SNE dimension 2")

ax.set_title(
    "t-SNE Visualization of Test Features"
)

ax.legend(
    title="Actual digit",
    ncol=2
)

save_figure(
    fig,
    "06_tsne_visualization.png"
)

# ========================================
# 9. Representative image of each cluster
# ========================================

K = model.n_clusters

fig, axes = plt.subplots(
    10,
    10,
    figsize=(14, 16)
)

axes = axes.flatten()

# Group clusters according to their
# frozen mapped digit

ordered_clusters = sorted(
    range(K),
    key=lambda c: (mapping[c], c)
)

for position, cluster_id in enumerate(
    ordered_clusters
):

    ax = axes[position]

    indices = np.flatnonzero(
        clusters == cluster_id
    )

    if len(indices) > 0:

        center = model.cluster_centers_[
            cluster_id
        ]

        distances = np.sum(
            (X_pca[indices] - center) ** 2,
            axis=1
        )

        representative = indices[
            np.argmin(distances)
        ]

        ax.imshow(
            X_test[representative],
            cmap="gray"
        )

        ax.set_title(
            f"C{cluster_id} | D{mapping[cluster_id]}",
            fontsize=9
        )

    else:

        ax.set_title(
            f"C{cluster_id}: Empty",
            fontsize=8
        )

    ax.axis("off")

fig.suptitle(
    "Representative Test Images of 100 Clusters",
    fontsize=16
)

save_figure(
    fig,
    "07_cluster_representatives.png"
)

# ========================================
# 10. Misclassified images
# ========================================

wrong_indices = np.flatnonzero(
    y_true != y_pred
)

if len(wrong_indices) > 0:

    selected = rng.choice(
        wrong_indices,
        size=min(50, len(wrong_indices)),
        replace=False
    )

    fig, axes = plt.subplots(
        5,
        10,
        figsize=(15, 9)
    )

    for ax in axes.flatten():
        ax.axis("off")

    for ax, index in zip(
        axes.flatten(),
        selected
    ):

        ax.imshow(
            X_test[index],
            cmap="gray"
        )

        ax.set_title(
            f"T:{y_true[index]} P:{y_pred[index]}",
            fontsize=10
        )

    fig.suptitle(
        "Misclassified Test Images",
        fontsize=16
    )

    save_figure(
        fig,
        "08_misclassified_images.png"
    )

# ========================================
# 11. Cluster size distribution
# ========================================

cluster_sizes = [
    item["test_samples"]
    for item in cluster_details
]

fig, ax = plt.subplots(figsize=(13, 5))

ax.bar(
    np.arange(K),
    cluster_sizes
)

ax.set_xlabel("Cluster ID")
ax.set_ylabel("Number of test images")

ax.set_title(
    "Test Cluster Size Distribution"
)

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "09_cluster_sizes.png"
)

# ========================================
# 12. Cluster purity distribution
# ========================================

occupied = [
    item for item in cluster_details
    if item["test_samples"] > 0
]

cluster_ids = [
    item["cluster_id"]
    for item in occupied
]

purities = [
    item["purity"] * 100
    for item in occupied
]

mapped_accuracy = [
    item["mapped_accuracy"] * 100
    for item in occupied
]

fig, ax = plt.subplots(figsize=(13, 5))

ax.bar(
    cluster_ids,
    purities,
    alpha=0.6,
    label="Test cluster purity"
)

ax.scatter(
    cluster_ids,
    mapped_accuracy,
    s=10,
    label="Frozen mapping accuracy"
)

ax.set_xlabel("Cluster ID")
ax.set_ylabel("Percentage (%)")
ax.set_ylim(0, 105)

ax.set_title(
    "Cluster Purity and Recognition Accuracy"
)

ax.legend()

save_figure(
    fig,
    "10_cluster_purity.png"
)

# ========================================
# 13. Computational time breakdown
# ========================================

stages = [
    "Normalization",
    "HOG extraction",
    "PCA transform",
    "Cluster prediction",
    "Digit mapping"
]

times = [
    results["normalization_time_seconds"],
    results["hog_time_seconds"],
    results["pca_transform_time_seconds"],
    results["cluster_prediction_time_seconds"],
    results["mapping_time_seconds"]
]

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(
    stages,
    times
)

ax.set_xlabel("Processing time (seconds)")

ax.set_title(
    "Complete Test Prediction Time Breakdown"
)

ax.set_xlim(0, max(times) * 1.25)

for bar, value in zip(bars, times):

    ax.text(
        value + max(times) * 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.6f} s",
        va="center"
    )

save_figure(
    fig,
    "11_computational_breakdown.png"
)

# ========================================
# 14. Single-image latency distribution
# ========================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(
    latencies,
    bins=25,
    edgecolor="white"
)

ax.axvline(
    np.median(latencies),
    linestyle="--",
    label=f"Median: {np.median(latencies):.3f} ms"
)

ax.axvline(
    np.percentile(latencies, 95),
    linestyle=":",
    label=(
        f"P95: "
        f"{np.percentile(latencies, 95):.3f} ms"
    )
)

ax.set_xlabel("Single-image latency (ms)")
ax.set_ylabel("Frequency")

ax.set_title(
    "Single-image Prediction Latency"
)

ax.legend()

save_figure(
    fig,
    "12_latency_distribution.png"
)

# ========================================
# 15. Overall experimental development
# ========================================

stage_names = [
    "KM-01",
    "KM-02",
    "KM-03",
    "KM-04",
    "KM-05",
    "KM-06",
    "KM-07"
]

validation_accuracy = [
    57.690,
    57.510,
    86.880,
    86.880,
    87.220,
    93.600,
    93.750
]

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    stage_names,
    validation_accuracy,
    marker="o",
    linewidth=2
)

for i, value in enumerate(
    validation_accuracy
):

    ax.annotate(
        f"{value:.2f}%",
        (i, value),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center"
    )

ax.set_ylim(50, 100)
ax.set_xlabel("Experimental stage")
ax.set_ylabel("Validation accuracy (%)")

ax.set_title(
    "K-Means Performance Development"
)

ax.grid(alpha=0.2)

save_figure(
    fig,
    "13_experimental_development.png"
)

print("\n" + "=" * 75)
print("FINAL VISUALIZATION COMPLETED")
print("=" * 75)

print(f"Figures saved to: {FIGURE_DIR}")
