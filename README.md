# Homework 4 — Regularized Logistic Regression & Cross-Validation

**Course:** DATA 2060: Machine Learning — From Theory to Algorithms  
**Institution:** Brown University  
**Term:** Fall 2024

---

## Overview

This assignment focuses on binary logistic regression with L2 (Tikhonov) regularization and model selection via cross-validation, applied to a medical classification task.

### Coding Assignment: Regularized Binary Logistic Regression

A from-scratch implementation of **Binary Logistic Regression** with **Tikhonov regularization** trained via batch stochastic gradient descent. The model uses binary cross-entropy loss:
$$L_S(h) = -\frac{1}{m} \sum_{i=1}^m \left( y_i \log h(x_i) + (1-y_i) \log(1 - h(x_i)) \right)$$

with an L2 regularization term $\lambda \|\mathbf{w}\|_2^2$ added to discourage large weights and prevent overfitting. The regularized gradient update incorporates a $2\lambda w_j$ penalty term per weight.

Applied to the **UCI Breast Cancer Wisconsin (Diagnostic) Dataset** to classify tumors as malignant or benign.

Key implementations:
- **`train()`** — batch SGD with L2 regularization for a fixed number of epochs
- **`predict()`** / **`accuracy()`** — inference and evaluation
- **`runTrainTestValSplit()`** — model selection across a range of $\lambda$ values using a held-out validation set
- **`runKFold()`** — $k$-fold cross-validation for more robust hyperparameter selection

### Project Report

- **Model selection curve:** Plots training and validation error as a function of $\lambda$, identifying $\lambda = 0.01$ as the optimal regularization strength balancing under- and overfitting.
- **Regularization mechanics:** Discussion of how L2 regularization modifies the loss gradient and constrains weight magnitudes.
- **Correlated samples:** Analysis of whether train/validation/test splitting must account for patients with multiple samples in the dataset (breaking the i.i.d. assumption), and the patient-level grouping strategy needed to maintain set independence.

---

## Repository Structure

```
HW-04/               ← this public wrapper repo
├── README.md        ← you are here
└── src/             ← private submodule (source code)
```

The `src/` directory is a Git submodule pointing to a **private** repository containing the assignment notebook and submission. Navigating into `src/` on GitHub will return a 404 — this is intentional.

> **A note on academic integrity:** The source code for this assignment is kept private to protect the integrity of Brown University's DATA 2060 course. Future students may be asked to complete the same or similar problems, and making solutions publicly available would undermine that. If you are a recruiter or collaborator and would like to review the code, please reach out directly and I am happy to grant access.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.12 | Primary language |
| NumPy 2.0 | Gradient computation, matrix operations |
| scikit-learn 1.5 | Dataset loading |
| Matplotlib 3.9 | Model selection curve |
| Jupyter Notebook | Interactive development |
