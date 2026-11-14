# Handwritten Digit Recognition Using Machine Learning

**ShadowFox Machine Learning Internship — Beginner Level Task**

---

## Project Overview

This project builds a complete machine learning pipeline that classifies handwritten digit images (0–9) using a **Support Vector Machine (SVM)** with an RBF kernel. The end-to-end workflow covers data loading, preprocessing, model training, evaluation, and visualization — all documented in a single Jupyter Notebook designed to be accessible to beginner ML students.

---

## Internship Task Level

| Field | Detail |
|---|---|
| Organisation | ShadowFox |
| Task Level | Beginner |
| Task | Image Classification – Handwritten Digit Recognition |

---

## Objective

> Train a supervised machine learning model that correctly identifies which digit (0–9) is represented in an 8×8 pixel grayscale image.

---

## Dataset

| Property | Value |
|---|---|
| Source | `sklearn.datasets.load_digits()` |
| Total Samples | 1,797 |
| Image Resolution | 8 × 8 pixels |
| Feature Dimensions | 64 (flattened pixel values) |
| Number of Classes | 10 (digits 0–9) |
| Pixel Value Range | 0–16 (integer grayscale) |
| Train / Test Split | 80 % / 20 % (stratified) |

The dataset is a preprocessed subset of the NIST handwritten digit database, included directly in Scikit-learn — no download required.

---

## Technologies Used

| Library | Version | Purpose |
|---|---|---|
| Python | 3.12 | Core language |
| NumPy | ≥ 1.24 | Numerical arrays |
| Pandas | ≥ 2.0 | Tabular data inspection |
| Matplotlib | ≥ 3.7 | Static plots |
| Seaborn | ≥ 0.12 | Statistical heatmaps |
| Scikit-learn | ≥ 1.3 | ML algorithms & metrics |
| Jupyter Notebook | ≥ 7.0 | Interactive development |

---

## ML Workflow

```
Load Dataset → Explore & Visualize → Preprocess (Flatten + Normalize + Split)
     → Train SVM → Evaluate (Accuracy / F1 / Confusion Matrix)
     → Visualize Results → Predict on New Samples → Conclusion
```

Each stage is implemented in a separate section of the notebook with Markdown explanations.

---

## Model Explanation

**Algorithm:** Support Vector Machine (SVC)  
**Kernel:** RBF (Radial Basis Function)

The RBF kernel projects data into a higher-dimensional space so that a linear decision boundary (hyperplane) can separate the 10 digit classes. SVMs maximize the **margin** between classes, making them robust even on small datasets.

| Parameter | Value | Reason |
|---|---|---|
| `kernel` | `'rbf'` | Handles non-linear class boundaries |
| `C` | `10` | Moderate regularization (avoids both under- and over-fitting) |
| `gamma` | `'scale'` | Auto-scaled to 1/(n_features × variance) |
| `probability` | `True` | Enables confidence scores |

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| **Accuracy** | Fraction of all test samples classified correctly |
| **Precision** | Of all predicted positives, how many were truly positive |
| **Recall** | Of all actual positives, how many were correctly detected |
| **F1-Score** | Harmonic mean of Precision and Recall |
| **Confusion Matrix** | Full 10×10 matrix of predicted vs actual classes |

---

## Project Structure

```
ShadowFox/
│
├── notebooks/
│   └── Handwritten_Digit_Recognition.ipynb   ← Main notebook
│
├── results/
│   ├── 01_sample_digit_images.png
│   ├── 02_class_distribution.png
│   ├── 03_confusion_matrix.png
│   ├── 04_per_class_metrics.png
│   ├── 05_actual_vs_predicted.png
│   └── 06_misclassified_samples.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Installation & Setup

### 1. Clone or download the repository

```bash
git clone <your-repo-url>
cd shadowfox
```

### 2. Create and activate a virtual environment (recommended)

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook notebooks/Handwritten_Digit_Recognition.ipynb
```

Or open the entire server:

```bash
jupyter notebook
```

Then navigate to `notebooks/Handwritten_Digit_Recognition.ipynb` in the browser.

### 5. Run all cells

Inside the notebook, use **Kernel → Restart & Run All** to execute every cell from top to bottom.

---

## Results

> The figures below are the **recorded results** from the experiment (SVM RBF kernel, `C=10`, `gamma='scale'`,
> 80/20 stratified split, `random_state=42`).
> Re-running the notebook will reproduce these numbers exactly.
> Results may differ if the model configuration or data split is changed.

| Metric | Score |
|---|---|
| **Test Accuracy** | **98.06 %** |
| **Weighted Precision** | **98.10 %** |
| **Weighted Recall** | **98.06 %** |
| **Weighted F1-Score** | **98.05 %** |
| Test samples | 360 |
| Correct predictions | 353 |
| Incorrect predictions | 7 |

All evaluation plots are automatically saved to the `results/` directory.

---

## Limitations

- Dataset contains only 1,797 samples; real-world handwriting varies far more.
- Low image resolution (8×8) loses fine-grained stroke details.
- No data augmentation — model may struggle with rotated or noisy inputs.
- SVMs do not scale well beyond ~100k samples.

## Suggested Improvements

- Train on the full **MNIST** dataset (60,000 images, 28×28 pixels).
- Apply **data augmentation** (rotation, noise, scaling).
- Tune `C` and `gamma` via **GridSearchCV**.
- Use **PCA** for dimensionality reduction before SVM.
- Experiment with a **Convolutional Neural Network (CNN)** for higher accuracy.

---

*ShadowFox Machine Learning Internship — Beginner Task*
