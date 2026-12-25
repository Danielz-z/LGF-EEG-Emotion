# LGF-EEG-Emotion

English | [简体中文][zh-cn]

**LGF-EEG-Emotion** is a PyTorch implementation of a **local–global feature fusion framework**
for **subject-independent EEG emotion recognition** under the **Leave-One-Subject-Out (LOSO)**
evaluation protocol.

---

## Overview

Cross-subject EEG emotion recognition is challenging due to strong inter-subject variability
and the non-stationary nature of EEG signals.  
This project proposes a **local–global feature fusion framework**, which integrates:

- **Local features**: channel-wise EEG representations
- **Global features**: graph-based connectivity descriptors
- **Auxiliary features**: multifractal characteristics capturing long-range temporal dynamics

A transformer-based architecture is adopted to effectively fuse heterogeneous modalities
and improve subject-independent generalization.

---

## Highlights & Achievements

### Awards & Recognition

- 📄 **Paper published in the Proceedings of the IEEE Engineering in Medicine and Biology Conference (EMBC 2026)** (oral presentation), pp. 157–163.
- **Local–Global Feature Fusion for Subject-Independent Electroencephalography (EEG) Emotion Recognition**  
  IEEE Xplore: https://ieeexplore.ieee.org/document/11837769/ · DOI: [10.1109/embc60369.2026.11837769](https://doi.org/10.1109/embc60369.2026.11837769)  
  Preprint: https://arxiv.org/abs/2601.08094

<p align="center">
  <img src="pics/embc_oral_presentation.jpg" width="320" alt="Oral presentation at IEEE EMBC, Metro Toronto Convention Centre" /><br>
  <sub>Oral presentation delivered by Prof. Camilo E. Valderrama at IEEE EMBC, Toronto</sub>
</p>

### Core Highlights

- **Local–global feature fusion**: combines channel-wise EEG, graph-based connectivity, and multifractal features.
- **Subject-independent evaluation**: strictly follows the LOSO protocol.
- **Transformer-based architecture** for fusing heterogeneous modalities.
- **Complete PyTorch pipeline**: feature extraction → model training → evaluation.

---

## Project Structure
```
LGF-EEG-Emotion/
│
├── datasets/
│ └── dataset_MAET.py
│
├── feature_extraction/
│ ├── extract_EEG_features.py
│ ├── extract_aux25_features.py
│ ├── compute_graph_features_per_trial.py
│ └── multifractal_features.py
│
├── preprocessing/
│ ├── aggregate_npz_to_trial25.py
│ └── generate_labels_csv.py
│
├── models/
│ └── MAET_model.py
│
├── training/
│ ├── train_MAET_LOSO.py
│ └── train_baselines_LOSO.py
│
├── evaluation/
│ ├── compute_loso_mean_confusion_and_metrics.py
│ ├── infer_metrics_from_checkpoints.py
│ ├── subject_accuracy_bar.py
│ └── summarize_baselines.py
│
├── .gitignore
├── LICENSE
└── README.md
```

---

## Dataset

This codebase is designed for **multi-subject EEG emotion datasets**
(e.g., **SEED-VII** or similar benchmarks).

⚠️ **Important Notes**:
- **No raw EEG data, extracted features, labels, or pretrained models are included** in this repository.
- Due to licensing and privacy constraints, users must obtain and preprocess datasets independently.
- Directory paths and file formats should be adapted accordingly.

---

## Feature Extraction

The framework supports multiple complementary feature types:

### Local EEG Features
- Extracted from sliding windows
- Channel-wise representations (e.g., Differential Entropy)

### Global Graph Features
- EEG channels treated as nodes
- Connectivity descriptors computed per trial

### Multifractal Features
- Capture non-linear and long-range temporal dynamics
- Used as auxiliary information to enhance robustness

All window-level features are aggregated into **trial-level representations**
before model training.

---

## Training

### Proposed Model (LOSO)

```bash
python training/train_MAET_LOSO.py
```

### Baseline Models (LOSO)

```bash
python training/train_baselines_LOSO.py
```
Each training run:
- Leaves one subject out for testing
- Trains on all remaining subjects
- Repeats for all subjects

---

## Evaluation

To compute aggregated metrics and confusion matrices:

```bash
python evaluation/compute_loso_mean_confusion_and_metrics.py
```

---

## Dependencies

```bash
pip install -r requirements.txt
```

---

## Reproducibility Guidelines

To ensure fair and reproducible results:
- Fix random seeds for all experiments
- Use consistent window length and step size across subjects
- Apply identical preprocessing and feature extraction pipelines
- Evaluate strictly under the LOSO protocol

---

## Citation

If you find this repository useful in your research, please consider citing the paper:

```bibtex
@inproceedings{zhou2026localglobal,
  title     = {Local-Global Feature Fusion for Subject-Independent Electroencephalography (EEG) Emotion Recognition},
  author    = {Zhou, Zheng and McEvoy, Isabella and Valderrama, Camilo E.},
  booktitle = {2026 48th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC)},
  pages     = {157--163},
  year      = {2026},
  doi       = {10.1109/embc60369.2026.11837769}
}
```

---

## Acknowledgements

- This implementation was developed as part of an academic research project.

- Some design inspirations are drawn from open-source transformer-based architectures.

---

## Contact

For questions, issues, or suggestions, please open an issue on GitHub.

[zh-cn]: README.zh-CN.md
