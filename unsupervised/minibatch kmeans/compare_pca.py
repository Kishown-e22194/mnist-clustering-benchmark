
import json
import csv
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn

from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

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
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "prepared"

MODEL_DIR = (
    ROOT / "models" / "minibatch_kmeans" / "mbk02"
)

BASELINE_RESULTS_DIR = (
    ROOT / "results" / "minibatch_kmeans"
)

RESULTS_DIR = BASELINE_RESULTS_DIR / "mbk02"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

PCA_COMPONENTS = [
    10, 25, 50, 75, 100, 150, 200
]

N_CLUSTERS = 10
BATCH_SIZE = 1024
N_INIT = 10
MAX_ITER = 300
TOLERANCE = 1e-4

MAX_NO_IMPROVEMENT = 10
REASSIGNMENT_RATIO = 0.01

RANDOM_SEED = 42
SILHOUETTE_SAMPLE_SIZE = 5000

MODEL_PARAMS = {
    "n_clusters": N_CLUSTERS,
    "batch_size": BATCH_SIZE,
    "init": "k-means++",
    "n_init": N_INIT,
    "max_iter": MAX_ITER,
    "tol": TOLERANCE,
    "max_no_improvement": MAX_NO_IMPROVEMENT,
    "reassignment_ratio": REASSIGNMENT_RATIO,
    "init_size": None,
    "compute_labels": True,
    "random_state": RANDOM_SEED,
    "verbose": 0
}


# ============================================================
# 3. LOAD TRAINING AND VALIDATION DATA
# ============================================================

print("=" * 85)
print("MBK-02: PCA DIMENSIONALITY REDUCTION")
print("=" * 85)

X_train_raw = np.load(
    DATA_DIR / "X_train.npy"
)

y_train = np.load(
    DATA_DIR / "y_train.npy"
)

X_val_raw = np.load(
    DATA_DIR / "X_val.npy"
)

y_val = np.load(
    DATA_DIR / "y_val.npy"
)

assert X_train_raw.shape == (50000, 28, 28)
assert X_val_raw.shape == (10000, 28, 28)

assert y_train.shape == (50000,)
assert y_val.shape == (10000,)

print(f"Training images   : {X_train_raw.shape}")
print(f"Validation images : {X_val_raw.shape}")
print(f"Scikit-learn      : {sklearn.__version__}")


# ============================================================
# 4. NORMALIZATION AND FLATTENING
# ============================================================

start = time.perf_counter()

X_train = (
    X_train_raw.reshape(len(X_train_raw), -1)
    .astype(np.float32)
    / np.float32(255.0)
)

train_normalization_time = (
    time.perf_counter() - start
)

start = time.perf_counter()

X_val = (
    X_val_raw.reshape(len(X_val_raw), -1)
    .astype(np.float32)
    / np.float32(255.0)
)

val_normalization_time = (
    time.perf_counter() - start
)

print("\nPREPROCESSING COMPLETED")

print(f"Training features   : {X_train.shape}")
print(f"Validation features : {X_val.shape}")
print(f"Data type           : {X_train.dtype}")

print("\nMODEL PARAMETERS")

for key, value in MODEL_PARAMS.items():
    print(f"{key:<25}: {value}")


# ============================================================
# 5. LOAD EXISTING MBK-01 BASELINE
# ============================================================

with open(
    BASELINE_RESULTS_DIR
    / "mbk01_training_results.json"
) as file:

    baseline_train = json.load(file)

with open(
    BASELINE_RESULTS_DIR
    / "mbk01_validation_results.json"
) as file:

    baseline_val = json.load(file)

baseline = {
    "experiment": "MBK-01",
    "features": 784,
    "explained_variance_percent": 100.0,
    "dimensionality_reduction_percent": 0.0,

    "training_accuracy_percent":
        baseline_train["training_accuracy_percent"],

    "validation_accuracy_percent":
        baseline_val["validation_accuracy_percent"],

    "macro_precision":
        baseline_val["macro_precision"],

    "macro_recall":
        baseline_val["macro_recall"],

    "macro_f1":
        baseline_val["macro_f1"],

    "weighted_f1":
        baseline_val["weighted_f1"],

    "silhouette":
        baseline_val["silhouette"],

    "davies_bouldin":
        baseline_val["davies_bouldin"],

    "calinski_harabasz":
        baseline_val["calinski_harabasz"],

    "ari":
        baseline_val["ari"],

    "nmi":
        baseline_val["nmi"],

    "training_inertia":
        baseline_train["training_inertia"],

    "validation_inertia":
        baseline_val["validation_inertia"],

    "pca_fitting_time_seconds": 0.0,

    "training_time_seconds":
        baseline_train["training_time_seconds"],

    "total_fitting_time_seconds":
        baseline_train["training_time_seconds"],

    "pca_validation_time_seconds": 0.0,

    "inference_time_seconds":
        baseline_val["inference_time_seconds"],

    "total_prediction_time_seconds":
        baseline_val["inference_time_seconds"],

    "epochs":
        baseline_train["epochs"],

    "batch_steps":
        baseline_train["batch_steps"],

    "mapped_classes":
        len(baseline_train["mapped_classes"]),

    "occupied_training_clusters":
        baseline_train["occupied_training_clusters"],

    "occupied_validation_clusters":
        baseline_val["occupied_validation_clusters"],

    "model_file_size_bytes":
        baseline_val["model_file_size_bytes"],

    "training_feature_memory_mib":
        float(X_train.nbytes / 1024**2),

    "reused_model": True
}

all_results = [baseline]


# ============================================================
# 6. CLUSTER-TO-DIGIT MAPPING FUNCTION
# ============================================================

def create_mapping(clusters, labels, k):

    mapping = {}
    details = []
    empty_clusters = []

    global_majority = int(
        np.argmax(
            np.bincount(labels, minlength=10)
        )
    )

    for cluster_id in range(k):

        mask = clusters == cluster_id
        assigned_labels = labels[mask]

        cluster_size = len(assigned_labels)

        counts = np.bincount(
            assigned_labels,
            minlength=10
        )

        if cluster_size == 0:

            empty_clusters.append(cluster_id)
            digit = global_majority
            purity = None

        else:

            digit = int(np.argmax(counts))

            purity = float(
                counts[digit] / cluster_size
            )

        mapping[cluster_id] = digit

        details.append({
            "cluster_id": cluster_id,
            "cluster_size": cluster_size,
            "mapped_digit": digit,
            "purity": purity,
            "digit_distribution": counts.tolist()
        })

    return mapping, details, empty_clusters


# ============================================================
# 7. PCA EXPERIMENT LOOP
# ============================================================

for components in PCA_COMPONENTS:

    print("\n" + "=" * 85)
    print(f"EXPERIMENT: PCA {components}")
    print("=" * 85)

    # --------------------------------------------------------
    # 7.1 Fit PCA exclusively using training data
    # --------------------------------------------------------

    pca = PCA(
        n_components=components,
        svd_solver="randomized",
        whiten=False,
        random_state=RANDOM_SEED
    )

    start = time.perf_counter()

    pca.fit(X_train)

    X_train_pca = pca.transform(X_train)

    pca_fitting_time = (
        time.perf_counter() - start
    )

    X_train_pca = np.ascontiguousarray(
        X_train_pca,
        dtype=np.float32
    )

    # Validation transformation only

    start = time.perf_counter()

    X_val_pca = pca.transform(X_val)

    pca_val_time = (
        time.perf_counter() - start
    )

    X_val_pca = np.ascontiguousarray(
        X_val_pca,
        dtype=np.float32
    )

    explained_variance = float(
        pca.explained_variance_ratio_.sum()
        * 100
    )

    reduction_percent = (
        1 - components / 784
    ) * 100

    print("\nPCA RESULTS")

    print(
        f"Training shape       : "
        f"{X_train_pca.shape}"
    )

    print(
        f"Validation shape     : "
        f"{X_val_pca.shape}"
    )

    print(
        f"Explained variance   : "
        f"{explained_variance:.6f}%"
    )

    print(
        f"Dimension reduction  : "
        f"{reduction_percent:.6f}%"
    )

    print(
        f"PCA fitting time     : "
        f"{pca_fitting_time:.6f} s"
    )

    # --------------------------------------------------------
    # 7.2 Train Mini-Batch K-Means
    # --------------------------------------------------------

    model = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        batch_size=BATCH_SIZE,
        init="k-means++",
        n_init=N_INIT,
        max_iter=MAX_ITER,
        tol=TOLERANCE,
        max_no_improvement=MAX_NO_IMPROVEMENT,
        reassignment_ratio=REASSIGNMENT_RATIO,
        init_size=None,
        compute_labels=True,
        random_state=RANDOM_SEED,
        verbose=0
    )

    print("\nTRAINING MINI-BATCH K-MEANS")

    start = time.perf_counter()

    model.fit(X_train_pca)

    training_time = (
        time.perf_counter() - start
    )

    train_clusters = model.labels_

    # --------------------------------------------------------
    # 7.3 Training-derived mapping
    # --------------------------------------------------------

    (
        cluster_mapping,
        cluster_details,
        empty_training_clusters
    ) = create_mapping(
        train_clusters,
        y_train,
        N_CLUSTERS
    )

    mapping_array = np.array([
        cluster_mapping[k]
        for k in range(N_CLUSTERS)
    ], dtype=np.int64)

    train_predictions = (
        mapping_array[train_clusters]
    )

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    clusters_per_digit = np.bincount(
        mapping_array,
        minlength=10
    )

    mapped_classes = sorted(
        set(cluster_mapping.values())
    )

    print("\nCLUSTER MAPPING")

    for item in cluster_details:

        purity = item["purity"]

        purity_text = (
            "N/A"
            if purity is None
            else f"{100 * purity:.3f}%"
        )

        print(
            f"Cluster {item['cluster_id']:2d} "
            f"-> Digit {item['mapped_digit']} | "
            f"Size: {item['cluster_size']:5d} | "
            f"Purity: {purity_text}"
        )

    # --------------------------------------------------------
    # 7.4 Validation prediction
    # --------------------------------------------------------

    start = time.perf_counter()

    val_clusters = model.predict(X_val_pca)

    inference_time = (
        time.perf_counter() - start
    )

    val_predictions = (
        mapping_array[val_clusters]
    )

    val_accuracy = accuracy_score(
        y_val,
        val_predictions
    )

    precision = precision_score(
        y_val,
        val_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_val,
        val_predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_val,
        val_predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_val,
        val_predictions,
        average="weighted",
        zero_division=0
    )

    # --------------------------------------------------------
    # 7.5 Internal clustering metrics
    # --------------------------------------------------------

    print("\nCALCULATING CLUSTERING METRICS")

    occupied_clusters = int(
        len(np.unique(val_clusters))
    )

    silhouette = None
    dbi = None
    ch = None

    if 2 <= occupied_clusters < len(X_val):

        silhouette = float(
            silhouette_score(
                X_val_pca,
                val_clusters,
                sample_size=SILHOUETTE_SAMPLE_SIZE,
                random_state=RANDOM_SEED
            )
        )

        dbi = float(
            davies_bouldin_score(
                X_val_pca,
                val_clusters
            )
        )

        ch = float(
            calinski_harabasz_score(
                X_val_pca,
                val_clusters
            )
        )

    # --------------------------------------------------------
    # 7.6 External clustering metrics
    # --------------------------------------------------------

    ari = adjusted_rand_score(
        y_val,
        val_clusters
    )

    nmi = normalized_mutual_info_score(
        y_val,
        val_clusters
    )

    val_inertia = -model.score(
        X_val_pca
    )

    # --------------------------------------------------------
    # 7.7 Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_val,
        val_predictions,
        labels=np.arange(10)
    )

    class_recall = (
        cm.diagonal()
        / np.maximum(cm.sum(axis=1), 1)
    )

    report = classification_report(
        y_val,
        val_predictions,
        labels=np.arange(10),
        output_dict=True,
        zero_division=0
    )

    assert isinstance(report, dict)

    # --------------------------------------------------------
    # 7.8 Save trained model
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / f"pca_{components}.joblib"
    )

    artifact = {
        "model": model,
        "pca": pca,
        "cluster_mapping": cluster_mapping,

        "normalization": True,
        "use_hog": False,

        "n_features": components,
        "pca_components": components,
        "n_clusters": N_CLUSTERS,

        "batch_size": BATCH_SIZE,
        "random_seed": RANDOM_SEED,

        "model_params": MODEL_PARAMS,

        "preprocessing":
            "flatten_normalize_float32",

        "sklearn_version":
            sklearn.__version__
    }

    joblib.dump(
        artifact,
        model_path
    )

    # --------------------------------------------------------
    # 7.9 Consolidate experiment results
    # --------------------------------------------------------

    result = {
        "experiment": f"MBK-02-PCA-{components}",

        "features": components,

        "explained_variance_percent":
            explained_variance,

        "dimensionality_reduction_percent":
            float(reduction_percent),

        "training_accuracy_percent":
            float(train_accuracy * 100),

        "validation_accuracy_percent":
            float(val_accuracy * 100),

        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),

        "silhouette": silhouette,
        "davies_bouldin": dbi,
        "calinski_harabasz": ch,

        "ari": float(ari),
        "nmi": float(nmi),

        "training_inertia":
            float(model.inertia_),

        "validation_inertia":
            float(val_inertia),

        "pca_fitting_time_seconds":
            float(pca_fitting_time),

        "training_time_seconds":
            float(training_time),

        "total_fitting_time_seconds":
            float(
                pca_fitting_time + training_time
            ),

        "pca_validation_time_seconds":
            float(pca_val_time),

        "inference_time_seconds":
            float(inference_time),

        "total_prediction_time_seconds":
            float(
                pca_val_time + inference_time
            ),

        "training_normalization_time_seconds":
            train_normalization_time,

        "validation_normalization_time_seconds":
            val_normalization_time,

        "epochs":
            int(model.n_iter_),

        "batch_steps":
            int(model.n_steps_),

        "mapped_classes":
            len(mapped_classes),

        "mapped_digits":
            mapped_classes,

        "clusters_per_digit":
            clusters_per_digit.tolist(),

        "occupied_training_clusters":
            int(len(np.unique(train_clusters))),

        "occupied_validation_clusters":
            occupied_clusters,

        "empty_training_clusters":
            empty_training_clusters,

        "training_feature_memory_mib":
            float(
                X_train_pca.nbytes / 1024**2
            ),

        "centroid_memory_kib":
            float(
                model.cluster_centers_.nbytes / 1024
            ),

        "model_file_size_bytes":
            model_path.stat().st_size,

        "correct_predictions":
            int(np.sum(y_val == val_predictions)),

        "incorrect_predictions":
            int(np.sum(y_val != val_predictions)),

        "class_recall":
            class_recall.tolist(),

        "confusion_matrix":
            cm.tolist(),

        "classification_report":
            report,

        "cluster_details":
            cluster_details,

        "reused_model": False
    }

    # --------------------------------------------------------
    # 7.10 Save numerical results
    # --------------------------------------------------------

    with open(
        RESULTS_DIR
        / f"pca_{components}_results.json",
        "w"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    all_results.append(result)

    # --------------------------------------------------------
    # 7.11 Display experiment results
    # --------------------------------------------------------

    print("\nEXPERIMENT RESULTS")

    excluded = {
        "confusion_matrix",
        "classification_report",
        "cluster_details",
        "class_recall"
    }

    for key, value in result.items():

        if key in excluded:
            continue

        if isinstance(value, float):

            print(
                f"{key:<40}: {value:.6f}"
            )

        else:

            print(
                f"{key:<40}: {value}"
            )

    print("\nCONFUSION MATRIX")
    print(cm)

    print("\nCLASS-WISE RECALL")

    for digit, value in enumerate(class_recall):

        print(
            f"Digit {digit}: "
            f"{value * 100:.3f}%"
        )

    print(f"\nSaved model: {model_path}")

    # Release reduced arrays before next fit

    del X_train_pca
    del X_val_pca


# ============================================================
# 8. SAVE COMPLETE COMPARISON
# ============================================================

with open(
    RESULTS_DIR / "pca_comparison.json",
    "w"
) as file:

    json.dump(
        all_results,
        file,
        indent=4
    )

csv_fields = [
    "experiment",
    "features",
    "explained_variance_percent",
    "dimensionality_reduction_percent",
    "training_accuracy_percent",
    "validation_accuracy_percent",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "ari",
    "nmi",
    "training_inertia",
    "validation_inertia",
    "pca_fitting_time_seconds",
    "training_time_seconds",
    "total_fitting_time_seconds",
    "pca_validation_time_seconds",
    "inference_time_seconds",
    "total_prediction_time_seconds",
    "epochs",
    "batch_steps",
    "mapped_classes",
    "occupied_training_clusters",
    "occupied_validation_clusters",
    "training_feature_memory_mib",
    "model_file_size_bytes",
    "reused_model"
]

with open(
    RESULTS_DIR / "pca_comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=csv_fields,
        extrasaction="ignore"
    )

    writer.writeheader()
    writer.writerows(all_results)


# ============================================================
# 9. FINAL RECOGNITION COMPARISON
# ============================================================

print("\n" + "=" * 110)
print("FINAL PCA RECOGNITION COMPARISON")
print("=" * 110)

print(
    f"{'Features':>10}"
    f"{'Variance %':>13}"
    f"{'Train Acc %':>14}"
    f"{'Val Acc %':>14}"
    f"{'Macro F1':>12}"
    f"{'ARI':>12}"
    f"{'NMI':>12}"
)

for r in all_results:

    print(
        f"{r['features']:>10}"
        f"{r['explained_variance_percent']:>13.3f}"
        f"{r['training_accuracy_percent']:>14.3f}"
        f"{r['validation_accuracy_percent']:>14.3f}"
        f"{r['macro_f1']:>12.6f}"
        f"{r['ari']:>12.6f}"
        f"{r['nmi']:>12.6f}"
    )


# ============================================================
# 10. FINAL CLUSTERING COMPARISON
# ============================================================

print("\n" + "=" * 100)
print("FINAL PCA CLUSTERING COMPARISON")
print("=" * 100)

for r in all_results:

    print(
        f"\nFeatures: {r['features']}"
    )

    print(
        f"Silhouette         : "
        f"{r['silhouette']}"
    )

    print(
        f"Davies-Bouldin     : "
        f"{r['davies_bouldin']}"
    )

    print(
        f"Calinski-Harabasz  : "
        f"{r['calinski_harabasz']}"
    )

    print(
        f"Training inertia   : "
        f"{r['training_inertia']:.6f}"
    )

    print(
        f"Validation inertia : "
        f"{r['validation_inertia']:.6f}"
    )


# ============================================================
# 11. FINAL COMPUTATIONAL COMPARISON
# ============================================================

print("\n" + "=" * 115)
print("FINAL PCA COMPUTATIONAL COMPARISON")
print("=" * 115)

print(
    f"{'Features':>9}"
    f"{'PCA Fit(s)':>13}"
    f"{'MBK Fit(s)':>13}"
    f"{'Total Fit(s)':>15}"
    f"{'Predict(s)':>13}"
    f"{'Epochs':>9}"
    f"{'Steps':>9}"
    f"{'Speedup':>11}"
)

for r in all_results:

    speedup = (
        baseline["total_fitting_time_seconds"]
        / r["total_fitting_time_seconds"]
    )

    print(
        f"{r['features']:>9}"
        f"{r['pca_fitting_time_seconds']:>13.6f}"
        f"{r['training_time_seconds']:>13.6f}"
        f"{r['total_fitting_time_seconds']:>15.6f}"
        f"{r['total_prediction_time_seconds']:>13.6f}"
        f"{r['epochs']:>9}"
        f"{r['batch_steps']:>9}"
        f"{speedup:>11.3f}"
    )


# ============================================================
# 12. IDENTIFY CANDIDATE CONFIGURATIONS
# ============================================================

pca_results = [
    r for r in all_results
    if not r["reused_model"]
]

best_accuracy = max(
    pca_results,
    key=lambda r:
        r["validation_accuracy_percent"]
)

best_macro_f1 = max(
    pca_results,
    key=lambda r:
        r["macro_f1"]
)

fastest_model = min(
    pca_results,
    key=lambda r:
        r["total_fitting_time_seconds"]
)

print("\n" + "=" * 85)
print("PCA CANDIDATE CONFIGURATIONS")
print("=" * 85)

print(
    "Highest validation accuracy : "
    f"PCA {best_accuracy['features']} "
    f"({best_accuracy['validation_accuracy_percent']:.3f}%)"
)

print(
    "Highest macro F1            : "
    f"PCA {best_macro_f1['features']} "
    f"({best_macro_f1['macro_f1']:.6f})"
)

print(
    "Lowest total fitting time   : "
    f"PCA {fastest_model['features']} "
    f"({fastest_model['total_fitting_time_seconds']:.6f} s)"
)

print("\n" + "=" * 85)
print("MBK-02 COMPLETED SUCCESSFULLY")
print("=" * 85)

print(f"Models saved to  : {MODEL_DIR}")
print(f"Results saved to : {RESULTS_DIR}")

print("\nNo test data accessed.")
print("No HOG applied.")
print("PCA fitted using training data only.")
print("K-Means parameters remained fixed.")
print("Final PCA selection requires result analysis.")
