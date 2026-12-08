
import csv
import json
import time
import hashlib
from pathlib import Path

import joblib
import numpy as np
import sklearn
import skimage

from skimage.feature import hog

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_score,
    completeness_score,
    v_measure_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"

MODEL_PATH = (
    ROOT / "models" / "minibatch_kmeans"
    / "mbk08" / "final_minibatch_kmeans.joblib"
)

VALIDATION_RESULTS_PATH = (
    ROOT / "results" / "minibatch_kmeans"
    / "mbk08" / "final_model_results.json"
)

RESULTS_DIR = (
    ROOT / "results" / "minibatch_kmeans" / "mbk09"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
SILHOUETTE_SAMPLE_SIZE = 5000
LATENCY_SAMPLE_SIZE = 200


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def save_json(path, data):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(data, file, indent=4)


def calculate_hash(path):

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(65536), b""
        ):

            sha.update(chunk)

    return sha.hexdigest()


# ============================================================
# 3. LOAD FROZEN MODEL
# ============================================================

print("=" * 100)
print("MBK-09: FINAL TEST EVALUATION")
print("=" * 100)

initial_model_hash = calculate_hash(MODEL_PATH)

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
pca = artifact["pca"]

cluster_mapping = artifact["cluster_mapping"]

HOG_PARAMS = artifact["hog_params"]

assert artifact["frozen_for_test"] is True

assert artifact["use_hog"] is True
assert artifact["normalization"] is True

assert model.n_clusters == 100
assert model.batch_size == 128

assert model.n_init == 10
assert model.max_iter == 50

assert model.init == "k-means++"
assert model.random_state == 42

assert model.tol == 0.0
assert model.max_no_improvement is None

assert model.reassignment_ratio == 0.01

assert pca.n_components_ == 100

assert model.cluster_centers_.shape == (100, 100)

assert artifact["sklearn_version"] == sklearn.__version__
assert artifact["skimage_version"] == skimage.__version__

assert set(cluster_mapping.keys()) == set(range(100))

mapping_array = np.array(
    [cluster_mapping[i] for i in range(100)],
    dtype=np.int64
)

assert np.isin(mapping_array, np.arange(10)).all()

with open(
    VALIDATION_RESULTS_PATH,
    encoding="utf-8"
) as file:

    validation_results = json.load(file)

assert validation_results["random_seed"] == 42

assert np.isclose(
    validation_results["validation_accuracy_percent"],
    93.080
)

print("\nFROZEN MODEL LOADED")

for key, value in model.get_params().items():

    print(f"{key:<25}: {value}")

print(f"\nModel SHA-256: {initial_model_hash}")

print(
    f"PCA explained variance: "
    f"{pca.explained_variance_ratio_.sum() * 100:.6f}%"
)

print("No model fitting will be performed.")


# ============================================================
# 4. LOAD ORIGINAL MNIST TEST DATA
# ============================================================

X_test_raw = np.load(
    DATA_DIR / "X_test.npy"
)

y_test = np.load(
    DATA_DIR / "y_test.npy"
)

assert X_test_raw.shape == (10000, 28, 28)
assert y_test.shape == (10000,)

assert X_test_raw.dtype == np.uint8
assert np.isin(y_test, np.arange(10)).all()

print("\nORIGINAL MNIST TEST DATA")

print(f"Test images : {X_test_raw.shape}")
print(f"Test labels : {y_test.shape}")

print(
    f"Class distribution: "
    f"{np.bincount(y_test, minlength=10).tolist()}"
)


# ============================================================
# 5. NORMALIZATION
# ============================================================

start = time.perf_counter()

X_test_normalized = (
    X_test_raw.astype(np.float32)
    / np.float32(255.0)
)

normalization_time = (
    time.perf_counter() - start
)

print("\nNORMALIZATION COMPLETED")

print(
    f"Normalization time: "
    f"{normalization_time:.6f} s"
)


# ============================================================
# 6. HOG FEATURE EXTRACTION
# ============================================================

print("\nEXTRACTING TEST HOG FEATURES")

X_test_hog = np.empty(
    (len(X_test_raw), 324),
    dtype=np.float32
)

start = time.perf_counter()

for i, image in enumerate(X_test_normalized):

    X_test_hog[i] = np.asarray(

        hog(
            image,
            visualize=False,
            **HOG_PARAMS
        ),

        dtype=np.float32
    )

    if (i + 1) % 2000 == 0:

        print(
            f"Processed {i + 1} / "
            f"{len(X_test_raw)}"
        )

hog_time = time.perf_counter() - start

assert np.isfinite(X_test_hog).all()

print(f"HOG feature shape: {X_test_hog.shape}")

print(f"HOG extraction time: {hog_time:.6f} s")


# ============================================================
# 7. APPLY EXISTING PCA TRANSFORMATION
# ============================================================

start = time.perf_counter()

X_test_pca = np.ascontiguousarray(

    pca.transform(X_test_hog),

    dtype=np.float32
)

pca_time = time.perf_counter() - start

assert X_test_pca.shape == (10000, 100)

assert np.isfinite(X_test_pca).all()

print("\nPCA TRANSFORMATION COMPLETED")

print(f"PCA features: {X_test_pca.shape}")

print(f"PCA transformation time: {pca_time:.6f} s")

print("Previously fitted PCA reused.")


# ============================================================
# 8. TEST PREDICTION
# ============================================================

print("\nPREDICTING TEST CLUSTERS")

start = time.perf_counter()

test_clusters = model.predict(X_test_pca)

prediction_time = time.perf_counter() - start

start = time.perf_counter()

test_predictions = mapping_array[test_clusters]

mapping_time = time.perf_counter() - start

assert len(test_predictions) == 10000

assert np.isin(
    test_predictions,
    np.arange(10)
).all()

total_prediction_time = (

    normalization_time
    + hog_time
    + pca_time
    + prediction_time
    + mapping_time
)

print(f"Cluster prediction: {prediction_time:.6f} s")

print(f"Digit mapping: {mapping_time:.6f} s")

print(
    f"Total prediction pipeline: "
    f"{total_prediction_time:.6f} s"
)


# ============================================================
# 9. TEST RECOGNITION METRICS
# ============================================================

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

macro_precision = precision_score(
    y_test,
    test_predictions,
    labels=np.arange(10),
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_test,
    test_predictions,
    labels=np.arange(10),
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    test_predictions,
    labels=np.arange(10),
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    test_predictions,
    average="weighted",
    zero_division=0
)

correct_predictions = int(
    np.sum(y_test == test_predictions)
)

incorrect_predictions = int(
    np.sum(y_test != test_predictions)
)

assert correct_predictions + incorrect_predictions == 10000


# ============================================================
# 10. INTERNAL CLUSTERING METRICS
# ============================================================

print("\nCALCULATING CLUSTERING METRICS")

occupied_clusters = np.unique(
    test_clusters
)

silhouette = None
dbi = None
ch = None

if 2 <= len(occupied_clusters) < len(X_test_pca):

    silhouette = float(
        silhouette_score(
            X_test_pca,
            test_clusters,
            sample_size=SILHOUETTE_SAMPLE_SIZE,
            random_state=RANDOM_SEED
        )
    )

    dbi = float(
        davies_bouldin_score(
            X_test_pca,
            test_clusters
        )
    )

    ch = float(
        calinski_harabasz_score(
            X_test_pca,
            test_clusters
        )
    )

test_inertia = -model.score(
    X_test_pca
)


# ============================================================
# 11. EXTERNAL CLUSTERING METRICS
# ============================================================

ari = adjusted_rand_score(
    y_test,
    test_clusters
)

nmi = normalized_mutual_info_score(
    y_test,
    test_clusters
)

homogeneity = homogeneity_score(
    y_test,
    test_clusters
)

completeness = completeness_score(
    y_test,
    test_clusters
)

v_measure = v_measure_score(
    y_test,
    test_clusters
)


# ============================================================
# 12. CONFUSION MATRIX AND CLASSIFICATION REPORT
# ============================================================

cm = confusion_matrix(

    y_test,

    test_predictions,

    labels=np.arange(10)
)

assert cm.sum() == 10000

assert np.trace(cm) == correct_predictions

assert np.isclose(
    test_accuracy,
    correct_predictions / 10000
)

normalized_cm = (
    cm / np.maximum(
        cm.sum(axis=1, keepdims=True), 1
    )
)

class_recall = np.diag(normalized_cm)

report = classification_report(

    y_test,

    test_predictions,

    labels=np.arange(10),

    output_dict=True,

    zero_division=0
)

save_json(
    RESULTS_DIR / "classification_report.json",
    report
)

with open(

    RESULTS_DIR / "classification_report.csv",

    "w",

    newline="",

    encoding="utf-8"

) as file:

    writer = csv.writer(file)

    writer.writerow([
        "class",
        "precision",
        "recall",
        "f1_score",
        "support"
    ])

    for key, value in report.items():

        if isinstance(value, dict):

            writer.writerow([

                key,

                value["precision"],

                value["recall"],

                value["f1-score"],

                value["support"]
            ])

np.savetxt(

    RESULTS_DIR / "confusion_matrix.csv",

    cm,

    fmt="%d",

    delimiter=","
)

np.savetxt(

    RESULTS_DIR / "normalized_confusion_matrix.csv",

    normalized_cm,

    fmt="%.8f",

    delimiter=","
)


# ============================================================
# 13. TEST CLUSTER ANALYSIS
# ============================================================

cluster_details = []

for cluster_id in range(model.n_clusters):

    indices = np.flatnonzero(
        test_clusters == cluster_id
    )

    size = len(indices)

    mapped_digit = int(
        cluster_mapping[cluster_id]
    )

    counts = np.bincount(
        y_test[indices],
        minlength=10
    )

    majority_digit = None
    purity = None
    mapped_digit_fraction = None

    representative_index = None

    if size > 0:

        majority_digit = int(
            np.argmax(counts)
        )

        purity = float(
            counts[majority_digit] / size
        )

        mapped_digit_fraction = float(
            counts[mapped_digit] / size
        )

        distances = np.sum(

            (
                X_test_pca[indices]
                - model.cluster_centers_[cluster_id]
            ) ** 2,

            axis=1
        )

        representative_index = int(
            indices[np.argmin(distances)]
        )

    cluster_details.append({

        "cluster_id": cluster_id,

        "cluster_size": size,

        "mapped_digit": mapped_digit,

        "test_majority_digit": majority_digit,

        "purity": purity,

        "mapped_digit_fraction":
            mapped_digit_fraction,

        "digit_distribution": counts.tolist(),

        "representative_test_index":
            representative_index
    })

save_json(
    RESULTS_DIR / "cluster_analysis.json",
    cluster_details
)

weighted_cluster_purity = float(

    sum(
        max(r["digit_distribution"])
        for r in cluster_details
    )

    / len(y_test)
)


# ============================================================
# 14. SINGLE-IMAGE INFERENCE LATENCY
# ============================================================

print("\nBENCHMARKING SINGLE-IMAGE LATENCY")


def predict_single_image(image):

    normalized = (

        image.astype(np.float32)
        / np.float32(255.0)
    )

    descriptor = np.asarray(

        hog(
            normalized,
            visualize=False,
            **HOG_PARAMS
        ),

        dtype=np.float32

    ).reshape(1, -1)

    features = np.ascontiguousarray(

        pca.transform(descriptor),

        dtype=np.float32
    )

    cluster_id = int(
        model.predict(features)[0]
    )

    return int(
        mapping_array[cluster_id]
    )


rng = np.random.default_rng(RANDOM_SEED)

latency_indices = rng.choice(

    len(X_test_raw),

    size=LATENCY_SAMPLE_SIZE,

    replace=False
)

# Warm-up calls excluded from measurements.

for index in latency_indices[:10]:

    predict_single_image(
        X_test_raw[index]
    )

single_image_latencies_ms = []

for index in latency_indices:

    start = time.perf_counter()

    prediction = predict_single_image(
        X_test_raw[index]
    )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    single_image_latencies_ms.append(
        elapsed_ms
    )

latencies = np.asarray(
    single_image_latencies_ms,
    dtype=np.float64
)

latency_summary = {

    "sample_count": len(latencies),

    "mean_ms": float(np.mean(latencies)),

    "std_ms": float(
        np.std(latencies, ddof=1)
    ),

    "median_ms": float(
        np.median(latencies)
    ),

    "p95_ms": float(
        np.percentile(latencies, 95)
    ),

    "minimum_ms": float(
        np.min(latencies)
    ),

    "maximum_ms": float(
        np.max(latencies)
    )
}

save_json(

    RESULTS_DIR / "latency_summary.json",

    latency_summary
)


# ============================================================
# 15. MODEL INTEGRITY VERIFICATION
# ============================================================

final_model_hash = calculate_hash(
    MODEL_PATH
)

assert initial_model_hash == final_model_hash, (
    "Frozen model file changed during testing."
)

print("\nMODEL INTEGRITY VERIFIED")

print("Frozen model file remains unchanged.")


# ============================================================
# 16. CONSOLIDATE FINAL TEST RESULTS
# ============================================================

results = {

    "experiment": "MBK-09",

    "algorithm": "MiniBatchKMeans",

    "dataset": "MNIST",

    "training_samples": 50000,

    "validation_samples": 10000,

    "test_samples": 10000,

    "feature_type": "hog_pca_100",

    "hog_features": 324,

    "pca_components": 100,

    "pca_explained_variance_percent": float(

        pca.explained_variance_ratio_.sum()
        * 100
    ),

    "n_clusters": int(model.n_clusters),

    "batch_size": int(model.batch_size),

    "initialization": model.init,

    "n_init": int(model.n_init),

    "max_iter": int(model.max_iter),

    "tol": float(model.tol),

    "max_no_improvement":
        model.max_no_improvement,

    "reassignment_ratio":
        float(model.reassignment_ratio),

    "random_seed": int(model.random_state),

    "training_accuracy_percent":
        validation_results[
            "training_accuracy_percent"
        ],

    "validation_accuracy_percent":
        validation_results[
            "validation_accuracy_percent"
        ],

    "test_accuracy_percent":
        float(test_accuracy * 100),

    "correct_predictions":
        correct_predictions,

    "incorrect_predictions":
        incorrect_predictions,

    "macro_precision": float(macro_precision),

    "macro_recall": float(macro_recall),

    "macro_f1": float(macro_f1),

    "weighted_f1": float(weighted_f1),

    "silhouette": silhouette,

    "davies_bouldin": dbi,

    "calinski_harabasz": ch,

    "ari": float(ari),

    "nmi": float(nmi),

    "homogeneity": float(homogeneity),

    "completeness": float(completeness),

    "v_measure": float(v_measure),

    "weighted_cluster_purity":
        weighted_cluster_purity,

    "training_inertia":
        float(model.inertia_),

    "test_inertia":
        float(test_inertia),

    "test_inertia_per_sample":
        float(test_inertia / len(y_test)),

    "training_time_seconds":
        validation_results[
            "training_time_seconds"
        ],

    "total_fitting_time_seconds":
        validation_results[
            "total_fitting_time_seconds"
        ],

    "normalization_time_seconds":
        normalization_time,

    "hog_extraction_time_seconds":
        hog_time,

    "pca_transform_time_seconds":
        pca_time,

    "inference_time_seconds":
        prediction_time,

    "mapping_time_seconds":
        mapping_time,

    "total_prediction_time_seconds":
        total_prediction_time,

    "average_batch_latency_ms":

        total_prediction_time
        / len(y_test) * 1000,

    "throughput_images_per_second":

        len(y_test) / total_prediction_time,

    "single_image_latency":
        latency_summary,

    "epochs":
        int(model.n_iter_),

    "batch_steps":
        int(model.n_steps_),

    "processed_sample_draws":

        int(model.n_steps_ * model.batch_size),

    "equivalent_dataset_passes":

        float(
            model.n_steps_
            * model.batch_size
            / 50000
        ),

    "occupied_test_clusters":
        int(len(occupied_clusters)),

    "empty_test_clusters":

        sorted(
            set(range(model.n_clusters))
            - set(occupied_clusters.tolist())
        ),

    "mapped_classes":
        int(len(np.unique(mapping_array))),

    "predicted_test_classes":
        int(len(np.unique(test_predictions))),

    "training_feature_memory_mib":

        validation_results[
            "training_feature_memory_mib"
        ],

    "test_feature_memory_mib":

        float(X_test_pca.nbytes / 1024**2),

    "batch_feature_memory_kib":

        validation_results[
            "batch_feature_memory_kib"
        ],

    "centroid_parameters":

        int(model.cluster_centers_.size),

    "centroid_memory_kib":

        float(
            model.cluster_centers_.nbytes
            / 1024
        ),

    "pca_components_memory_kib":

        float(pca.components_.nbytes / 1024),

    "pca_mean_memory_kib":

        float(pca.mean_.nbytes / 1024),

    "model_file_size_bytes":
        MODEL_PATH.stat().st_size,

    "model_file_size_kib":
        MODEL_PATH.stat().st_size / 1024,

    "class_recall":
        class_recall.tolist(),

    "confusion_matrix":
        cm.tolist(),

    "classification_report":
        report,

    "cluster_details":
        cluster_details,

    "model_path":
        str(MODEL_PATH),

    "initial_model_sha256":
        initial_model_hash,

    "final_model_sha256":
        final_model_hash,

    "model_unchanged":
        initial_model_hash == final_model_hash,

    "sklearn_version": sklearn.__version__,

    "skimage_version": skimage.__version__
}

save_json(

    RESULTS_DIR / "final_test_results.json",

    results
)


# ============================================================
# 17. SAVE DATA FOR MBK-10 VISUALIZATIONS
# ============================================================

np.savez_compressed(

    RESULTS_DIR / "test_predictions.npz",

    y_true=y_test,

    y_pred=test_predictions,

    clusters=test_clusters,

    X_hog=X_test_hog,

    X_pca=X_test_pca,

    confusion_matrix=cm,

    normalized_confusion_matrix=normalized_cm,

    single_image_latencies_ms=latencies,

    latency_indices=latency_indices
)

np.save(

    RESULTS_DIR / "misclassified_indices.npy",

    np.flatnonzero(
        y_test != test_predictions
    )
)


# ============================================================
# 18. DISPLAY FINAL TEST RESULTS
# ============================================================

print("\n" + "=" * 100)
print("FINAL MINI-BATCH K-MEANS TEST RESULTS")
print("=" * 100)

excluded = {

    "confusion_matrix",

    "classification_report",

    "cluster_details",

    "class_recall",

    "single_image_latency"
}

for key, value in results.items():

    if key in excluded:
        continue

    if isinstance(value, float):

        print(f"{key:<45}: {value:.6f}")

    else:

        print(f"{key:<45}: {value}")


# ============================================================
# 19. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 100)
print("FINAL TEST CLASSIFICATION REPORT")
print("=" * 100)

print(

    classification_report(

        y_test,

        test_predictions,

        labels=np.arange(10),

        digits=6,

        zero_division=0
    )
)

print("\nCONFUSION MATRIX")

print(cm)

print("\nCLASS-WISE RECALL")

for digit, value in enumerate(class_recall):

    print(
        f"Digit {digit}: {value * 100:.3f}%"
    )


# ============================================================
# 20. SINGLE-IMAGE LATENCY RESULTS
# ============================================================

print("\n" + "=" * 100)
print("SINGLE-IMAGE INFERENCE LATENCY")
print("=" * 100)

for key, value in latency_summary.items():

    if isinstance(value, float):

        print(f"{key:<30}: {value:.6f}")

    else:

        print(f"{key:<30}: {value}")


# ============================================================
# 21. CLUSTER ANALYSIS
# ============================================================

print("\n" + "=" * 100)
print("TEST CLUSTER ANALYSIS")
print("=" * 100)

print(

    f"{'Cluster':>10}"

    f"{'Size':>10}"

    f"{'Mapped digit':>16}"

    f"{'Test majority':>16}"

    f"{'Purity %':>14}"
)

for r in cluster_details:

    purity_text = (

        "N/A"

        if r["purity"] is None

        else f"{r['purity'] * 100:.3f}"
    )

    print(

        f"{r['cluster_id']:>10}"

        f"{r['cluster_size']:>10}"

        f"{r['mapped_digit']:>16}"

        f"{str(r['test_majority_digit']):>16}"

        f"{purity_text:>14}"
    )


# ============================================================
# 22. TRAIN-VALIDATION-TEST COMPARISON
# ============================================================

print("\n" + "=" * 100)
print("FINAL GENERALIZATION PERFORMANCE")
print("=" * 100)

train_accuracy = results[
    "training_accuracy_percent"
]

validation_accuracy = results[
    "validation_accuracy_percent"
]

test_accuracy_percent = results[
    "test_accuracy_percent"
]

print(
    f"Training accuracy   : "
    f"{train_accuracy:.3f}%"
)

print(
    f"Validation accuracy : "
    f"{validation_accuracy:.3f}%"
)

print(
    f"Test accuracy       : "
    f"{test_accuracy_percent:.3f}%"
)

print(

    f"Train-test gap      : "

    f"{train_accuracy - test_accuracy_percent:+.3f} pp"
)

print(

    f"Validation-test gap : "

    f"{validation_accuracy - test_accuracy_percent:+.3f} pp"
)


# ============================================================
# 23. COMPARISON WITH FINAL CONVENTIONAL K-MEANS
# ============================================================

KM_REFERENCE = {

    "training_accuracy_percent": 93.572,

    "validation_accuracy_percent": 93.750,

    "test_accuracy_percent": 93.390,

    "macro_precision": 0.934446,

    "macro_recall": 0.933396,

    "macro_f1": 0.933549,

    "weighted_f1": 0.934054,

    "silhouette": 0.046943,

    "davies_bouldin": 2.848158,

    "calinski_harabasz": 115.361792,

    "ari": 0.153175,

    "nmi": 0.590204,

    "training_inertia": 94273.15625,

    "test_inertia": 18834.001953,

    "training_time_seconds": 7.108558,

    "total_fitting_time_seconds": 16.955187,

    "total_prediction_time_seconds": 2.494753,

    "correct_predictions": 9339,

    "incorrect_predictions": 661,

    "model_file_size_bytes": 376542
}

comparison_metrics = list(KM_REFERENCE.keys())

comparison = []

print("\n" + "=" * 120)
print("K-MEANS VS MINI-BATCH K-MEANS")
print("=" * 120)

print(

    f"{'Metric':<40}"

    f"{'K-Means':>18}"

    f"{'Mini-Batch':>18}"

    f"{'Difference':>18}"
)

for metric in comparison_metrics:

    km_value = KM_REFERENCE[metric]

    mbk_value = results[metric]

    difference = (

        None

        if mbk_value is None

        else mbk_value - km_value
    )

    comparison.append({

        "metric": metric,

        "kmeans": km_value,

        "minibatch_kmeans": mbk_value,

        "difference_mbk_minus_km": difference
    })

    if mbk_value is None:

        continue

    print(

        f"{metric:<40}"

        f"{km_value:>18.6f}"

        f"{mbk_value:>18.6f}"

        f"{difference:>+18.6f}"
    )

save_json(

    RESULTS_DIR / "kmeans_comparison.json",

    comparison
)

with open(

    RESULTS_DIR / "kmeans_comparison.csv",

    "w",

    newline="",

    encoding="utf-8"

) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=[

            "metric",

            "kmeans",

            "minibatch_kmeans",

            "difference_mbk_minus_km"
        ]
    )

    writer.writeheader()

    writer.writerows(comparison)


# ============================================================
# 24. FINAL EXPERIMENTAL DEVELOPMENT
# ============================================================

progression = [

    ("MBK-01", 53.120),

    ("MBK-02", 57.330),

    ("MBK-03", 85.610),

    ("MBK-04", 85.800),

    ("MBK-05", 85.800),

    ("MBK-06", 86.430),

    ("MBK-07", 92.700),

    ("MBK-08", 93.080)
]

print("\nEXPERIMENTAL DEVELOPMENT")

for stage, accuracy in progression:

    print(

        f"{stage:<15}: "

        f"{accuracy:.3f}% validation accuracy"
    )

print(

    f"{'MBK-09':<15}: "

    f"{test_accuracy_percent:.3f}% test accuracy"
)


# ============================================================
# 25. COMPLETION
# ============================================================

print("\n" + "=" * 100)
print("MBK-09 COMPLETED SUCCESSFULLY")
print("=" * 100)

print(f"Results saved to: {RESULTS_DIR}")

print("\nAll 10,000 official MNIST test images evaluated.")

print("No model retraining performed.")

print("No PCA refitting performed.")

print("No test-derived cluster mapping performed.")

print("No hyperparameter changes performed.")

print("Frozen model SHA-256 unchanged.")

print("Test labels used only for evaluation.")

print(
    "Single-image latency measured using "
    "200 randomly selected test images."
)

print(
    "Comparison timings are from separately "
    "recorded experimental runs."
)

print("\nREADY FOR MBK-10: FINAL VISUALIZATIONS")
