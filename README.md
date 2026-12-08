# MNIST Clustering Benchmark

An experimental investigation of K-Means and Mini-Batch K-Means
for handwritten digit recognition using unsupervised learning.

Developed as part of EE5130 - Artificial Intelligence and Machine Learning.

## Project Objectives

- Investigate different feature representations.
- Evaluate the impact of clustering hyperparameters.
- Improve digit recognition accuracy.
- Analyze clustering quality and computational efficiency.
- Compare conventional and Mini-Batch K-Means.

## Dataset

The original MNIST dataset contains 70,000 grayscale handwritten
digit images with a resolution of 28 x 28 pixels.

| Dataset | Samples |
|---|---:|
| Training | 50,000 |
| Validation | 10,000 |
| Testing | 10,000 |

Digit labels are not used during clustering model fitting.
Training labels are used for post-clustering digit mapping,
and validation labels are used for model selection.

## Methodology

MNIST Images -> Normalization -> HOG Feature Extraction
-> PCA -> Clustering -> Cluster-to-Digit Mapping -> Evaluation

## Experimental Investigations

- Normalized pixel baseline
- PCA dimensionality reduction
- Number of clusters
- Centroid initialization
- Convergence parameters
- Batch size optimization
- Histogram of Oriented Gradients (HOG)
- Final hyperparameter optimization
- Random seed stability analysis
- Final test evaluation

## Final Results

| Metric | K-Means | Mini-Batch K-Means |
|---|---:|---:|
| Training accuracy | 93.572% | 92.670% |
| Validation accuracy | 93.750% | 93.080% |
| Test accuracy | **93.390%** | **92.820%** |
| Macro precision | 0.934446 | 0.929394 |
| Macro recall | 0.933396 | 0.927365 |
| Macro F1-score | 0.933549 | 0.927753 |
| Silhouette score | 0.046943 | 0.044662 |
| Davies-Bouldin index | 2.848158 | 2.868704 |
| Adjusted Rand index | 0.153175 | 0.167098 |
| Normalized mutual information | 0.590204 | 0.591925 |
| Training time (s) | 7.108558 | 37.744965 |
| Correct test predictions | 9339 | 9282 |

## Experimental Development

| Experiment | K-Means | Mini-Batch K-Means |
|---|---:|---:|
| Normalized baseline | 57.690% | 53.120% |
| PCA 50 | 57.510% | 57.330% |
| Cluster count optimization | 86.880% | 85.610% |
| Pixel-based optimization | 87.220% | 86.430% |
| HOG features | 93.600% | 92.700% |
| Final optimization | 93.750% | 93.080% |

All values in this table represent validation accuracy.

## Final Model Configurations

| Parameter | K-Means | Mini-Batch K-Means |
|---|---|---|
| Feature representation | HOG + PCA | HOG + PCA |
| PCA components | 100 | 100 |
| Clusters | 100 | 100 |
| Initialization | K-Means++ | K-Means++ |
| n_init | 3 | 10 |
| max_iter | 300 | 50 |
| Batch size | Not applicable | 128 |
| Random seed | 42 | 42 |

## Visualizations

### K-Means

![Confusion Matrix](results/kmeans/km08/figures/01_confusion_matrix.png)

![Experimental Development](results/kmeans/km08/figures/13_experimental_development.png)

### Mini-Batch K-Means

![Confusion Matrix](results/minibatch_kmeans/mbk09/figures/01_confusion_matrix.png)

![Experimental Development](results/minibatch_kmeans/mbk09/figures/13_experimental_development.png)

![Accuracy-Time Trade-off](results/minibatch_kmeans/mbk09/figures/15_accuracy_time_pareto.png)

## Technical Reports

The reports summarize the research questions, experimental
methodology, numerical findings and final model selection.

- [K-Means Technical Report](report/KMeans%20Report.pdf)
- [Mini-Batch K-Means Technical Report](report/MiniBatch%20KMeans%20Report.pdf)

## Repository Structure

```text
EE5130/
├── data/
├── data preparation/
├── models/
├── report/
├── results/
├── unsupervised/
│   ├── kmeans/
│   └── minibatch kmeans/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
pip install -r requirements.txt
```

Run the data preparation scripts before executing the clustering
experiments. Large datasets, cached feature arrays and intermediate
models are excluded from version control and must be regenerated
through the corresponding experiment scripts.

## Key Findings

- Increasing the number of clusters improved digit recognition.
- HOG features substantially improved recognition accuracy.
- PCA reduced dimensionality while retaining discriminative information.
- Conventional K-Means achieved the highest final test accuracy.
- Mini-Batch K-Means achieved competitive external clustering scores.
- Mini-Batch K-Means provided faster fitting in several configurations,
  although its final accuracy-focused configuration was slower.

## Limitations

- Experiments are restricted to the MNIST dataset.
- Cluster-to-digit mapping requires labelled training examples.
- Hyperparameter optimization is sequential rather than exhaustive.
- Computational timings originate from separate experimental runs
  rather than controlled repeated benchmarks.
- Clustering quality metrics and mapped recognition accuracy
  measure different aspects of model performance.

## Technologies

Python | NumPy | Scikit-learn | Scikit-image | Matplotlib |
SciPy | PyTorch | Joblib | LaTeX

## Academic Context

EE5130 - Artificial Intelligence and Machine Learning

Faculty of Engineering, University of Peradeniya.

