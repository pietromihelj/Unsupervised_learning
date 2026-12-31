# Unsupervised Learning

Labs and exam project of the Unsupervised Learning course.

## Exam project: anomaly detection with DAGMM

A PyTorch implementation of the **Deep Autoencoding Gaussian Mixture Model**, which catches two kinds of anomaly at once: samples that reconstruct badly (projection anomalies) and samples that fall outside the dense regions of the latent space (density anomalies).

It is tested on **KDD Cup 99** network-intrusion data and compared with:

- PCA reconstruction error
- Autoencoder reconstruction error
- Autoencoder + GMM trained separately
- GMM on the raw features
- One-Class SVM

See `exam/DAGMM.ipynb`, the slides in `Exam_presentation.pdf` and the paper in `DAGMM.pdf`. The KDD data is not included: put it in `exam/Data/kddcup.data/`.

## Labs

| Notebook | Topics |
|---|---|
| `Lab0a`, `Lab0b` | Pandas and data preprocessing (course material) |
| `Lab1-DataGeneration`, `lab_1` | Synthetic data: Gaussians, Swiss roll, Klein bottle |
| `Lab_2` | PCA from scratch |
| `Algoritmi` | PCA, Kernel PCA, MDS, Isomap, Diffusion Maps, intrinsic dimension, density estimation, GMM |

Datasets used by the labs are in `Datasets/`.
