
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"

RESULTS_DIR = (
    ROOT / "results" / "minibatch_kmeans" / "mbk09"
)

OPTIMIZATION_DIR = (
    ROOT / "results" / "minibatch_kmeans" / "mbk08"
)

FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TSNE_SAMPLE_SIZE = 5000
DPI = 300

rng = np.random.default_rng(RANDOM_SEED)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False
})


# ============================================================
# 2. LOAD SAVED RESULTS
# ============================================================

def load_json(path):

    with open(path, encoding="utf-8") as file:

        return json.load(file)


results = load_json(
    RESULTS_DIR / "final_test_results.json"
)

cluster_details = load_json(
    RESULTS_DIR / "cluster_analysis.json"
)

classification = load_json(
    RESULTS_DIR / "classification_report.json"
)

optimization = load_json(
    OPTIMIZATION_DIR / "all_experiments.json"
)

predictions = np.load(
    RESULTS_DIR / "test_predictions.npz"
)

X_test = np.load(
    DATA_DIR / "X_test.npy"
)

y_true = predictions["y_true"]
y_pred = predictions["y_pred"]

clusters = predictions["clusters"]

X_pca = predictions["X_pca"]

cm = predictions["confusion_matrix"]

normalized_cm = predictions[
    "normalized_confusion_matrix"
]

latencies = predictions[
    "single_image_latencies_ms"
]

assert X_test.shape == (10000, 28, 28)
assert X_pca.shape == (10000, 100)

assert np.array_equal(
    y_true,
    np.load(DATA_DIR / "y_test.npy")
)

assert cm.sum() == 10000

assert np.trace(cm) == results[
    "correct_predictions"
]

assert results["model_unchanged"] is True

DIGITS = np.arange(10)

generated_figures = []

print("=" * 90)
print("MBK-10: FINAL VISUALIZATIONS")
print("=" * 90)

print(f"Test images: {X_test.shape}")
print(f"Test features: {X_pca.shape}")

print(
    f"Test accuracy: "
    f"{results['test_accuracy_percent']:.3f}%"
)


# ============================================================
# 3. FIGURE SAVING FUNCTION
# ============================================================

def save_figure(fig, filename):

    path = FIGURES_DIR / filename

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.15
    )

    plt.close(fig)

    generated_figures.append(filename)

    print(f"Saved: {filename}")


def add_bar_labels(ax, bars, decimals=2):

    for bar in bars:

        height = bar.get_height()

        ax.annotate(
            f"{height:.{decimals}f}",
            (
                bar.get_x() + bar.get_width() / 2,
                height
            ),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10
        )


# ============================================================
# FIGURE 01: CONFUSION MATRIX
# ============================================================

fig, ax = plt.subplots(figsize=(9, 8))

im = ax.imshow(cm, cmap="Blues")

fig.colorbar(im, ax=ax, label="Number of images")

for i in range(10):

    for j in range(10):

        ax.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=10,
            color=(
                "white"
                if cm[i, j] > cm.max() / 2
                else "black"
            )
        )

ax.set_xticks(DIGITS)
ax.set_yticks(DIGITS)

ax.set_xlabel("Predicted digit")
ax.set_ylabel("Actual digit")

ax.set_title(
    "Mini-Batch K-Means — Test Confusion Matrix"
)

save_figure(fig, "01_confusion_matrix.png")


# ============================================================
# FIGURE 02: NORMALIZED CONFUSION MATRIX
# ============================================================

fig, ax = plt.subplots(figsize=(10, 8))

matrix_percent = normalized_cm * 100

im = ax.imshow(
    matrix_percent,
    cmap="Blues",
    vmin=0,
    vmax=100
)

fig.colorbar(im, ax=ax, label="Percentage (%)")

for i in range(10):

    for j in range(10):

        ax.text(
            j, i,
            f"{matrix_percent[i, j]:.1f}",
            ha="center",
            va="center",
            fontsize=9,
            color=(
                "white"
                if matrix_percent[i, j] > 50
                else "black"
            )
        )

ax.set_xticks(DIGITS)
ax.set_yticks(DIGITS)

ax.set_xlabel("Predicted digit")
ax.set_ylabel("Actual digit")

ax.set_title(
    "Normalized Test Confusion Matrix (%)"
)

save_figure(
    fig,
    "02_normalized_confusion_matrix.png"
)


# ============================================================
# FIGURE 03: ACCURACY COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

names = ["Training", "Validation", "Testing"]

accuracies = [
    results["training_accuracy_percent"],
    results["validation_accuracy_percent"],
    results["test_accuracy_percent"]
]

bars = ax.bar(
    names,
    accuracies,
    color=["#64748b", "#2563eb", "#16a34a"],
    width=0.55
)

add_bar_labels(ax, bars, decimals=3)

ax.set_ylim(0, 105)
ax.set_ylabel("Recognition accuracy (%)")

ax.set_title(
    "Training, Validation and Test Accuracy"
)

ax.grid(axis="y", alpha=0.2)

save_figure(fig, "03_accuracy_comparison.png")


# ============================================================
# FIGURE 04: CLASSIFICATION METRICS
# ============================================================

precision = [
    classification[str(i)]["precision"]
    for i in DIGITS
]

recall = [
    classification[str(i)]["recall"]
    for i in DIGITS
]

f1 = [
    classification[str(i)]["f1-score"]
    for i in DIGITS
]

fig, ax = plt.subplots(figsize=(12, 5))

width = 0.25

ax.bar(
    DIGITS - width,
    precision,
    width,
    label="Precision",
    color="#2563eb"
)

ax.bar(
    DIGITS,
    recall,
    width,
    label="Recall",
    color="#16a34a"
)

ax.bar(
    DIGITS + width,
    f1,
    width,
    label="F1-score",
    color="#f59e0b"
)

ax.set_xticks(DIGITS)
ax.set_ylim(0, 1.05)

ax.set_xlabel("Digit")
ax.set_ylabel("Score")

ax.set_title(
    "Class-wise Test Recognition Performance"
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "04_classification_metrics.png"
)


# ============================================================
# FIGURE 05: PCA VISUALIZATION
# ============================================================

# Visualization only; no classifier refitting.

X_2d = X_pca[:, :2]

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for ax, labels, title in [
    (axes[0], y_true, "True Digit Labels"),
    (axes[1], y_pred, "Mapped Cluster Predictions")
]:

    scatter = ax.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=labels,
        cmap="tab10",
        vmin=-0.5,
        vmax=9.5,
        s=7,
        alpha=0.65
    )

    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")

    ax.set_title(title)

    fig.colorbar(
        scatter,
        ax=ax,
        ticks=DIGITS,
        label="Digit"
    )

fig.suptitle(
    "Two-Dimensional PCA Feature Visualization"
)

fig.tight_layout()

save_figure(fig, "05_pca_visualization.png")


# ============================================================
# FIGURE 06: t-SNE VISUALIZATION
# ============================================================

print("\nCOMPUTING t-SNE EMBEDDING")

tsne_indices = rng.choice(
    len(X_pca),
    size=TSNE_SAMPLE_SIZE,
    replace=False
)

tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate="auto",
    init="pca",
    max_iter=1000,
    random_state=RANDOM_SEED
)

X_tsne = tsne.fit_transform(
    X_pca[tsne_indices]
)

np.savez_compressed(
    RESULTS_DIR / "tsne_embedding.npz",
    embedding=X_tsne,
    indices=tsne_indices,
    y_true=y_true[tsne_indices],
    y_pred=y_pred[tsne_indices],
    clusters=clusters[tsne_indices]
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for ax, labels, title in [
    (
        axes[0],
        y_true[tsne_indices],
        "True Digit Labels"
    ),
    (
        axes[1],
        y_pred[tsne_indices],
        "Mapped Cluster Predictions"
    )
]:

    scatter = ax.scatter(
        X_tsne[:, 0],
        X_tsne[:, 1],
        c=labels,
        cmap="tab10",
        vmin=-0.5,
        vmax=9.5,
        s=9,
        alpha=0.75
    )

    ax.set_xlabel("t-SNE Component 1")
    ax.set_ylabel("t-SNE Component 2")

    ax.set_title(title)

    fig.colorbar(
        scatter,
        ax=ax,
        ticks=DIGITS,
        label="Digit"
    )

fig.suptitle(
    "t-SNE Visualization of 5,000 Test Images"
)

fig.tight_layout()

save_figure(fig, "06_tsne_visualization.png")


# ============================================================
# FIGURE 07: CLUSTER REPRESENTATIVES
# ============================================================

fig, axes = plt.subplots(
    10, 10,
    figsize=(16, 17)
)

sorted_clusters = sorted(
    cluster_details,
    key=lambda r: (
        r["mapped_digit"],
        r["cluster_id"]
    )
)

for ax, detail in zip(
    axes.ravel(),
    sorted_clusters
):

    index = detail[
        "representative_test_index"
    ]

    if index is not None:

        ax.imshow(
            X_test[index],
            cmap="gray"
        )

        purity = detail["purity"] * 100

        ax.set_title(
            f"C{detail['cluster_id']} | "
            f"D{detail['mapped_digit']}\n"
            f"Purity: {purity:.1f}%",
            fontsize=8
        )

    ax.axis("off")

fig.suptitle(
    "Representative Test Images of All 100 Clusters",
    fontsize=17
)

fig.tight_layout(
    rect=[0, 0, 1, 0.97]
)

save_figure(
    fig,
    "07_cluster_representatives.png"
)


# ============================================================
# FIGURE 08: MISCLASSIFIED IMAGES
# ============================================================

incorrect_indices = np.flatnonzero(
    y_true != y_pred
)

selected_errors = rng.choice(
    incorrect_indices,
    size=min(50, len(incorrect_indices)),
    replace=False
)

fig, axes = plt.subplots(
    5, 10,
    figsize=(15, 9)
)

for ax in axes.ravel():
    ax.axis("off")

for ax, index in zip(
    axes.ravel(),
    selected_errors
):

    ax.imshow(
        X_test[index],
        cmap="gray"
    )

    ax.set_title(
        f"True: {y_true[index]}\n"
        f"Pred: {y_pred[index]}",
        color="#b91c1c",
        fontsize=9
    )

fig.suptitle(
    "Randomly Selected Misclassified Test Images"
)

fig.tight_layout(
    rect=[0, 0, 1, 0.95]
)

save_figure(
    fig,
    "08_misclassified_images.png"
)


# ============================================================
# FIGURE 09: CLUSTER SIZES
# ============================================================

cluster_ids = [
    r["cluster_id"]
    for r in cluster_details
]

cluster_sizes = [
    r["cluster_size"]
    for r in cluster_details
]

cluster_digits = [
    r["mapped_digit"]
    for r in cluster_details
]

cmap = plt.get_cmap("tab10")

colors = [
    cmap(digit)
    for digit in cluster_digits
]

fig, ax = plt.subplots(figsize=(15, 5))

ax.bar(
    cluster_ids,
    cluster_sizes,
    color=colors,
    width=0.85
)

ax.axhline(
    np.mean(cluster_sizes),
    color="black",
    linestyle="--",
    label=f"Mean size: {np.mean(cluster_sizes):.1f}"
)

ax.set_xlabel("Cluster ID")
ax.set_ylabel("Number of test images")

ax.set_title(
    "Test Image Distribution Across 100 Clusters"
)

ax.legend()

ax.grid(axis="y", alpha=0.2)

save_figure(fig, "09_cluster_sizes.png")


# ============================================================
# FIGURE 10: CLUSTER PURITY
# ============================================================

purities = np.array([
    100 * r["purity"]
    if r["purity"] is not None
    else np.nan
    for r in cluster_details
])

fig, ax = plt.subplots(figsize=(15, 5))

ax.bar(
    cluster_ids,
    purities,
    color=colors,
    width=0.85
)

weighted_purity = (
    results["weighted_cluster_purity"] * 100
)

ax.axhline(
    weighted_purity,
    color="#b91c1c",
    linestyle="--",
    label=f"Weighted purity: {weighted_purity:.2f}%"
)

ax.set_ylim(0, 105)

ax.set_xlabel("Cluster ID")
ax.set_ylabel("Cluster purity (%)")

ax.set_title(
    "Test Cluster Purity Analysis"
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "10_cluster_purity.png")


# ============================================================
# FIGURE 11: COMPUTATIONAL BREAKDOWN
# ============================================================

pipeline_names = [
    "Normalization",
    "HOG extraction",
    "PCA transform",
    "Cluster prediction",
    "Digit mapping"
]

pipeline_times = [
    results["normalization_time_seconds"],
    results["hog_extraction_time_seconds"],
    results["pca_transform_time_seconds"],
    results["inference_time_seconds"],
    results["mapping_time_seconds"]
]

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(
    pipeline_names,
    pipeline_times,
    color="#2563eb"
)

for bar, value in zip(
    bars,
    pipeline_times
):

    ax.text(
        value + max(pipeline_times) * 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.6f} s",
        va="center",
        fontsize=10
    )

ax.set_xlim(
    0,
    max(pipeline_times) * 1.25
)

ax.invert_yaxis()

ax.set_xlabel("Execution time (seconds)")

ax.set_title(
    "Test Prediction Pipeline Breakdown"
)

ax.grid(axis="x", alpha=0.2)

save_figure(
    fig,
    "11_computational_breakdown.png"
)


# ============================================================
# FIGURE 12: LATENCY DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(
    latencies,
    bins=25,
    color="#2563eb",
    edgecolor="white",
    alpha=0.85
)

mean_latency = np.mean(latencies)

p95_latency = np.percentile(
    latencies,
    95
)

ax.axvline(
    mean_latency,
    color="#16a34a",
    linestyle="--",
    label=f"Mean: {mean_latency:.4f} ms"
)

ax.axvline(
    p95_latency,
    color="#b91c1c",
    linestyle="--",
    label=f"P95: {p95_latency:.4f} ms"
)

ax.set_xlabel("Single-image latency (ms)")
ax.set_ylabel("Frequency")

ax.set_title(
    "Single-Image Inference Latency Distribution"
)

ax.legend()

save_figure(
    fig,
    "12_latency_distribution.png"
)


# ============================================================
# FIGURE 13: EXPERIMENTAL DEVELOPMENT
# ============================================================

stages = [
    "MBK-01",
    "MBK-02",
    "MBK-03",
    "MBK-04",
    "MBK-05",
    "MBK-06",
    "MBK-07",
    "MBK-08",
    "MBK-09"
]

# Previously recorded validation results.

validation_accuracies = [
    53.120,
    57.330,
    85.610,
    85.800,
    85.800,
    86.430,
    92.700,
    93.080
]

fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(
    np.arange(8),
    validation_accuracies,
    marker="o",
    color="#2563eb",
    linewidth=2,
    label="Validation accuracy"
)

for i, value in enumerate(
    validation_accuracies
):

    ax.annotate(
        f"{value:.2f}%",
        (i, value),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=10
    )

test_accuracy = results[
    "test_accuracy_percent"
]

ax.scatter(
    8,
    test_accuracy,
    color="#16a34a",
    marker="D",
    s=85,
    label="Final test accuracy",
    zorder=5
)

ax.annotate(
    f"{test_accuracy:.2f}%",
    (8, test_accuracy),
    xytext=(0, -18),
    textcoords="offset points",
    ha="center"
)

ax.set_xticks(
    np.arange(len(stages)),
    stages
)

ax.set_ylim(45, 100)

ax.set_xlabel("Experimental stage")
ax.set_ylabel("Recognition accuracy (%)")

ax.set_title(
    "Mini-Batch K-Means Experimental Development"
)

ax.legend()
ax.grid(alpha=0.25)

save_figure(
    fig,
    "13_experimental_development.png"
)


# ============================================================
# FIGURE 14: CLUSTER DIGIT DISTRIBUTION
# ============================================================

digit_distribution = np.array([

    detail["digit_distribution"]

    for detail in sorted_clusters
])

cluster_totals = digit_distribution.sum(
    axis=1,
    keepdims=True
)

distribution_percent = (

    digit_distribution

    / np.maximum(cluster_totals, 1)

    * 100
)

fig, ax = plt.subplots(figsize=(10, 20))

im = ax.imshow(
    distribution_percent,
    cmap="Blues",
    aspect="auto",
    vmin=0,
    vmax=100
)

ax.set_xticks(DIGITS)

ax.set_yticks(
    np.arange(100),
    [
        f"C{r['cluster_id']} → D{r['mapped_digit']}"
        for r in sorted_clusters
    ],
    fontsize=7
)

fig.colorbar(
    im,
    ax=ax,
    label="Percentage within cluster (%)"
)

ax.set_xlabel("True digit")
ax.set_ylabel("Cluster and training-derived digit")

ax.set_title(
    "True Digit Composition of All Test Clusters"
)

save_figure(
    fig,
    "14_cluster_digit_distribution.png"
)


# ============================================================
# FIGURE 15: ACCURACY-TIME PARETO FRONTIER
# ============================================================

pareto = load_json(
    OPTIMIZATION_DIR / "pareto_frontier.json"
)

seed42_results = [
    r for r in optimization
    if r["random_seed"] == 42
]

fig, ax = plt.subplots(figsize=(11, 6))

ax.scatter(
    [
        r["training_time_seconds"]
        for r in seed42_results
    ],
    [
        r["validation_accuracy_percent"]
        for r in seed42_results
    ],
    color="#94a3b8",
    s=50,
    alpha=0.7,
    label="Evaluated configurations"
)

ax.plot(
    [
        r["training_time_seconds"]
        for r in pareto
    ],
    [
        r["validation_accuracy_percent"]
        for r in pareto
    ],
    color="#2563eb",
    marker="o",
    linewidth=2,
    label="Observed Pareto frontier"
)

ax.scatter(
    results["training_time_seconds"],
    results["validation_accuracy_percent"],
    marker="*",
    color="#16a34a",
    s=220,
    zorder=5,
    label="Selected Mini-Batch model"
)

# Previously recorded conventional K-Means result.

ax.scatter(
    7.108558,
    93.750,
    marker="D",
    color="#b91c1c",
    s=90,
    zorder=5,
    label="Final conventional K-Means"
)

ax.set_xlabel("Clustering fitting time (seconds)")

ax.set_ylabel("Validation accuracy (%)")

ax.set_title(
    "Accuracy–Computation Trade-off"
)

ax.legend(loc="lower right")
ax.grid(alpha=0.25)

save_figure(
    fig,
    "15_accuracy_time_pareto.png"
)


# ============================================================
# FINAL VISUALIZATION SUMMARY
# ============================================================

summary = {

    "experiment": "MBK-10",

    "test_accuracy_percent":
        results["test_accuracy_percent"],

    "number_of_figures":
        len(generated_figures),

    "figure_resolution_dpi": DPI,

    "tsne_samples": TSNE_SAMPLE_SIZE,

    "random_seed": RANDOM_SEED,

    "figures": generated_figures,

    "model_retrained": False,

    "test_dataset_used_for_visualization_only": True
}

with open(
    RESULTS_DIR / "visualization_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

assert len(generated_figures) == 15

print("\n" + "=" * 90)
print("MBK-10 COMPLETED SUCCESSFULLY")
print("=" * 90)

print(f"Figures generated: {len(generated_figures)}")

print(f"Resolution       : {DPI} DPI")

print(f"Figures directory: {FIGURES_DIR}")

print("\nGENERATED FIGURES")

for i, filename in enumerate(
    generated_figures, start=1
):

    print(f"{i:02d}. {filename}")

