# Week 3: Supervised Prediction Comparison

## Purpose and Limitations
This project compares supervised regression and classification pipelines using scikit-learn on a synthetic nonlinear numeric dataset and the built-in `wine` dataset.

- **Regression vs. classification outputs:** Regression predicts continuous numeric values (such as MSE-minimized targets), whereas classification predicts discrete category labels (such as wine cultivar classes `0`, `1`, or `2`).
- **Scope and deployment limits:** Results apply only to these teaching splits and do not imply performance on unrelated real-world deployments or production data.

## Data Provenance
- **Regression:** Self-created synthetic 40-row numeric dataset (`y = 3.0 + 2.0*x + 1.5*x^2 + noise`, `seed=42`).
- **Classification:** Built-in scikit-learn `load_wine()` dataset (178 samples, 13 numeric features, 3 classes).

## Environment Setup and Execution Order
1. Create and activate the virtual environment, then install dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install -r requirements.txt