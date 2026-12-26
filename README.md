
# DB-MSLA-Net: Progressive Architectural Exploration for Multi-Label Chest X-ray Classification

An experimental deep learning project focused on developing and evaluating lightweight CNN architectures for multi-label chest X-ray classification using the NIH ChestX-ray14 dataset.

The project investigates how architectural improvements in multi-scale feature extraction, local-global feature learning, feature fusion, and disease-specific spatial attention can improve the classification of multiple thoracic abnormalities while maintaining computational efficiency.

Rather than relying on pretrained backbones, the study explores progressively designed CNN architectures trained from scratch.

## Project Objectives

- Develop a lightweight baseline CNN for multi-label chest X-ray classification.
- Investigate architectural improvements through progressive model experimentation.
- Explore local and global feature extraction using dual-branch architectures.
- Incorporate multi-scale and multi-resolution feature representations.
- Investigate disease-specific spatial attention for improved disease-relevant feature learning.
- Compare architectures using classification performance, computational complexity, and efficiency.
- Identify the most suitable architecture through systematic experimentation and ablation analysis.

## Dataset

**NIH ChestX-ray14**

- More than 112,000 frontal-view chest radiographs.
- 14 thoracic disease categories.
- Multi-label annotations allowing multiple abnormalities per image.
- Patient-level disjoint training, validation, and test splits to prevent patient-level data leakage.

### Dataset Splits

| Split | Images | Patients |
|---|---:|---:|
| Training | 77,897 | 25,178 |
| Validation | 8,627 | 2,830 |
| Testing | 25,596 | 2,797 |

Images are preprocessed and resized to 512 × 512 for the current experimental setup. Alternative resolutions are also considered for computational benchmarking.

The 14 disease categories are represented using multi-hot target vectors. No Finding is represented by an all-zero disease-label vector.

## Experimental Architecture Development

The project follows a progressive experimental approach in which each model introduces specific architectural modifications over the preceding baseline.

| Model | Architectural direction | Main investigation |
|---|---|---|
| E0 | Baseline CNN | Lightweight sequential feature extraction |
| E1 | Multi-scale CNN | Dilated convolutions and larger receptive fields |
| E2 | Dual-branch CNN | Local-detail and contextual feature learning |
| E3 | Multi-resolution CNN | Aggregation of features across network stages |
| E4 | Attention-enhanced dual-branch CNN | Disease-specific spatial attention and feature fusion |

### Intended Architecture: DB-MSLA-Net

The proposed advanced architecture explores the integration of:

- Dual-branch feature extraction for local and contextual information.
- Gated feature fusion to combine complementary representations.
- Multi-scale feature learning using different receptive fields.
- Multi-resolution feature aggregation.
- Disease-specific spatial attention for class-aware feature representation.
- Independent sigmoid classification outputs for 14 disease categories.

The final architecture will be determined through experimental comparisons rather than architectural complexity alone.

## Experimental Methodology

All models are evaluated under a consistent multi-label classification framework.

**Evaluation metrics**

- Macro and per-class AUROC.
- Macro and per-class AUPRC.
- Macro F1-score.
- Micro F1-score.
- Per-class precision and recall.
- Parameter count and computational efficiency.

Particular attention is given to minority disease categories and class-wise performance rather than relying exclusively on aggregate classification accuracy.

## Training Framework

- Framework: PyTorch
- Environment: Kaggle GPU
- Hardware: NVIDIA Tesla T4
- Optimizer: AdamW
- Loss function: Binary Cross-Entropy with Logits
- Mixed-precision training.
- Learning-rate scheduling and early stopping.
- Patient-level data separation.

## Repository Structure

```text
multilabel-chest-xray/
│
├── README.md
├── notebooks/
│   └── Multilabel_cheXry.ipynb
│
├── src/
│   ├── dataset.py
│   ├── models.py
│   ├── training.py
│   └── evaluation.py
│
├── configs/
│   └── e0_config.py
│
├── requirements.txt
└── .gitignore
```

The structure will evolve as the experimental framework becomes modularized.

## Current Progress

- [x] NIH ChestX-ray14 dataset preparation.
- [x] Multi-label annotation processing.
- [x] Patient-level training, validation, and test splits.
- [x] Baseline E0 architecture implementation.
- [ ] Complete baseline experimentation and evaluation.
- [ ] Implement and evaluate E1.
- [ ] Implement and evaluate E2.
- [ ] Implement and evaluate E3.
- [ ] Implement and evaluate E4.
- [ ] Conduct comparative and ablation experiments.
- [ ] Select and document the final architecture.

*Implementation status will be updated as experiments progress. Proposed architectural components are not presented as completed results.*

## Research Direction

The broader goal is to investigate efficient architectural designs for multi-label medical image classification, particularly the representation of disease-specific spatial features and the integration of local and contextual information.

The experimental findings will guide the selection of an architecture that balances predictive performance, class-wise reliability, model complexity, and computational efficiency.

---

**Note:** This repository contains the implementation and experimental development of the project. The NIH ChestX-ray14 dataset is not distributed with this repository.
