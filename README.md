# MMCTR — Multimodal Click-Through Rate Prediction

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Task](https://img.shields.io/badge/Task-CTR%20Prediction-green)
![Dataset](https://img.shields.io/badge/Dataset-MicroLens-purple)
![AUC](https://img.shields.io/badge/Validation%20AUC-0.773346-brightgreen)

## Project Overview

This project investigates multimodal learning and sequential
recommendation for Click-Through Rate (CTR) prediction, based
on the WWW 2025 MMCTR Challenge.

The objective is to improve click prediction by combining
textual features, visual features, categorical information
and historical user interactions.

Two research directions are investigated:

- Task 1: Learning multimodal item representations.
- Task 2: Improving CTR prediction using Transformer-DIN.

## Dataset

The project uses the MicroLens_1M_x2 dataset.

| Property | Value |
|---|---:|
| Users | 1,000,000 |
| Items | 91,717 |
| Training interactions | 6,155,540 |
| Validation interactions | 340,220 |
| Test interactions | 343,025 |
| Total interactions | 6,838,785 |
| BERT embedding dimension | 768 |
| CLIP embedding dimension | 1024 |
| Multimodal embedding dimension | 128 |
| Maximum history length | 50 |
| Maximum tags per item | 5 |

## Methodology

### Task 1 — Multimodal Fusion

Four multimodal fusion strategies are investigated:

1. MLP Fusion: nonlinear feature compression using an autoencoder.
2. Gated Fusion: adaptive weighting of textual and visual features.
3. Attention Fusion: four-head self-attention across modalities.
4. Contrastive Fusion: cross-modal representation alignment.

All methods generate 128-dimensional item representations.

The DIN architecture is retained for controlled comparison
of the multimodal representations.

### Task 2 — Transformer-DIN

Transformer-DIN extends the Deep Interest Network by
introducing sequential modeling of user behavior.

The architecture includes:

- Item and categorical feature embeddings.
- Learnable positional embeddings.
- Two Transformer encoder layers.
- Four self-attention heads.
- Padding masks for variable-length histories.
- Target-aware DIN attention.
- Deep neural network for CTR prediction.

### Architecture

```mermaid
flowchart TD
    A[BERT 768D] --> C[Multimodal Fusion]
    B[CLIP 1024D] --> C
    C --> D[128D Item Embedding]
    D --> E[User History]
    D --> F[Target Item]
    G[Item Tags] --> E
    G --> F
    E --> H[Transformer Encoder]
    H --> I[DIN Target-Aware Attention]
    F --> I
    F --> J[Feature Concatenation]
    I --> J
    K[Context Features] --> J
    J --> L[Deep Neural Network]
    L --> M[Click Probability]
```

## Experimental Results

The following table reports validation AUC scores from
the second Kaggle execution.

| Experiment | Fusion | CTR Model | AUC |
|---|---|---|---:|
| EXP00 | Official PCA | DIN | 0.764704 |
| EXP01 | MLP Fusion | DIN | 0.763989 |
| EXP02 | Gated Fusion | DIN | 0.762968 |
| EXP03 | Attention Fusion | DIN | 0.763844 |
| EXP04 | Contrastive Fusion | DIN | 0.763182 |
| EXP05 | Official PCA | Transformer-DIN | **0.773346** |
| EXP06 | Learned Fusion | Transformer-DIN | 0.772766 |

### AUC Comparison

![AUC Comparison](results/auc_comparison.png)

### LogLoss Comparison

![LogLoss Comparison](results/logloss_comparison.png)

### Key Findings

- Transformer-DIN achieved the highest validation AUC.
- AUC improved from 0.764704 to 0.773346.
- The absolute improvement was 0.8642 percentage points.
- Sequential modeling provided a greater improvement than
  replacing the official PCA embeddings in this execution.
- Learned multimodal fusion did not consistently outperform PCA.

These results are validation scores, not official leaderboard
scores. Further experiments with multiple random seeds are needed
to assess statistical robustness.

## Repository Structure

```text
MMCTR-Multimodal-Recommendation/
|-- notebooks/
|   `-- mmctr-01-baseline.ipynb
|-- src/
|   `-- models/
|       |-- mlp_fusion.py
|       |-- gated_fusion.py
|       |-- attention_fusion.py
|       |-- contrastive_fusion.py
|       `-- transformer_din.py
|-- results/
|   |-- experimental_results.csv
|   |-- auc_comparison.png
|   `-- logloss_comparison.png
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Installation

```bash
git clone https://github.com/Bilal51002/MMCTR-Multimodal-Recommendation.git
cd MMCTR-Multimodal-Recommendation
pip install -r requirements.txt
```

## Usage

The main experimental workflow is available in:

`notebooks/mmctr-01-baseline.ipynb`

The notebook includes data preparation, multimodal fusion,
CTR model training, validation and prediction generation.

The original execution was performed on Kaggle.
Local execution requires adapting dataset paths and configuring
the upstream MMCTR Challenge dependencies.

A CUDA-compatible GPU is recommended for training.

## Evaluation Metrics

- AUC: Area Under the ROC Curve.
- LogLoss: Binary cross-entropy evaluation metric.

## Technologies

Python, PyTorch, FuxiCTR, NumPy, Pandas, Polars,
Scikit-learn, Matplotlib and Jupyter Notebook.

## Limitations and Future Work

- Hyperparameter optimization.
- Evaluation across multiple random seeds.
- Improved multimodal representation learning.
- Alternative sequential recommendation architectures.
- Statistical significance testing.

## References and Acknowledgments

This project builds upon the official MMCTR Challenge framework
and the DIN recommendation architecture.

- [Official MMCTR Challenge](https://github.com/reczoo/WWW2025_MMCTR_Challenge)
- [FuxiCTR](https://github.com/reczoo/FuxiCTR)
- [Deep Interest Network](https://arxiv.org/abs/1706.06978)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [BERT](https://arxiv.org/abs/1810.04805)
- [CLIP](https://arxiv.org/abs/2103.00020)

The original dataset and trained checkpoints are not distributed
in this repository.

## Author

**Bilal KHALLABI**

Master Big Data and Intelligent Systems (BDSI)

Faculty of Sciences Dhar El Mehraz, Sidi Mohamed Ben Abdellah University,
Fez, Morocco.

Academic project — Multimodal Recommendation and Deep Learning.
