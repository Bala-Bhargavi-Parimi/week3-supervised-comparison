from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC


def make_synthetic_regression_data(
    n_samples: int = 40, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Create a small nonlinear numeric dataset: y = 3.0 + 2.0*x + 1.5*x^2 + noise."""
    if n_samples < 6:
        raise ValueError("n_samples must be at least 6 for train/validation/test splits.")
    rng = np.random.default_rng(seed)
    x = np.linspace(-2.5, 2.5, n_samples).reshape(-1, 1)
    noise = rng.normal(0.0, 0.8, size=n_samples)
    y = 3.0 + 2.0 * x[:, 0] + 1.5 * (x[:, 0] ** 2) + noise
    return x, y


def evaluate_regressors(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compare DummyRegressor, LinearRegression, and degree-2 polynomial pipeline."""
    models = {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "Poly2_Linear": Pipeline(
            [
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("reg", LinearRegression()),
            ]
        ),
    }

    results: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        preds = model.predict(x_val)
        results[name] = {
            "mse": float(mean_squared_error(y_val, preds)),
            "r2": float(r2_score(y_val, preds)),
        }
    return results


def evaluate_classifiers(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict[str, float], dict[str, Pipeline]]:
    """Compare scaled LogisticRegression, KNN, and SVC pipelines on validation data."""
    pipelines: dict[str, Pipeline] = {
        "LogisticRegression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]
        ),
        "KNN": Pipeline(
            [("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]
        ),
        "SVC": Pipeline(
            [("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=1.0))]
        ),
    }

    val_scores: dict[str, float] = {}
    for name, pipe in pipelines.items():
        pipe.fit(x_train, y_train)
        preds = pipe.predict(x_val)
        val_scores[name] = float(accuracy_score(y_val, preds))
    return val_scores, pipelines


def save_regression_plot(
    reg_results: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    names = list(reg_results.keys())
    mses = [reg_results[n]["mse"] for n in names]

    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(names, mses, color=["#8c96a5", "#3b82f6", "#10b981"])
    plt.title("Regression Validation MSE (Synthetic Nonlinear Data)")
    plt.ylabel("Mean Squared Error (lower is better)")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, mses):
        plt.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_classification_plot(
    val_scores: dict[str, float],
    test_acc: float,
    best_name: str,
    output_path: Path,
) -> None:
    labels = [f"{k}\n(val)" for k in val_scores] + [f"{best_name}\n(held-out test)"]
    scores = list(val_scores.values()) + [test_acc]

    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(labels, scores, color=["#6366f1", "#0ea5e9", "#f59e0b", "#16a34a"])
    plt.ylim(0.0, 1.08)
    plt.title("Wine Classification Accuracy (Scaled Pipelines)")
    plt.ylabel("Accuracy")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    out_dir = Path(".")

    # 1. Regression comparison on synthetic numeric data
    x_reg, y_reg = make_synthetic_regression_data(n_samples=40, seed=42)
    x_reg_dev, _, y_reg_dev, _ = train_test_split(
        x_reg, y_reg, test_size=0.25, random_state=42
    )
    x_reg_train, x_reg_val, y_reg_train, y_reg_val = train_test_split(
        x_reg_dev, y_reg_dev, test_size=0.25, random_state=42
    )

    reg_results = evaluate_regressors(x_reg_train, y_reg_train, x_reg_val, y_reg_val)
    print("=== Regression Validation Results (Synthetic Data) ===")
    for name, metrics in reg_results.items():
        print(f"  {name}: MSE={metrics['mse']:.4f}, R2={metrics['r2']:.4f}")
    save_regression_plot(reg_results, out_dir / "regression_comparison.png")

    # 2. Classification comparison on built-in Wine dataset
    wine = load_wine()
    x_clf_dev, x_clf_test, y_clf_dev, y_clf_test = train_test_split(
        wine.data, wine.target, test_size=0.2, stratify=wine.target, random_state=42
    )
    x_clf_train, x_clf_val, y_clf_train, y_clf_val = train_test_split(
        x_clf_dev, y_clf_dev, test_size=0.25, stratify=y_clf_dev, random_state=42
    )

    val_scores, fitted_pipes = evaluate_classifiers(x_clf_train, y_clf_train, x_clf_val, y_clf_val)
    best_name = max(val_scores, key=val_scores.get)

    best_pipe = fitted_pipes[best_name]
    best_pipe.fit(x_clf_dev, y_clf_dev)
    test_preds = best_pipe.predict(x_clf_test)
    test_acc = float(accuracy_score(y_clf_test, test_preds))

    print("\n=== Classification Validation Results (Wine Dataset) ===")
    for name, acc in val_scores.items():
        print(f"  {name} (scaled pipeline): val_accuracy={acc:.4f}")
    print(f"  Selected model: {best_name} | held-out test accuracy={test_acc:.4f}")
    print(
        f"  Sample held-out predictions vs actual: "
        f"{test_preds[:8].tolist()} vs {y_clf_test[:8].tolist()}"
    )

    save_classification_plot(
        val_scores, test_acc, best_name, out_dir / "classification_comparison.png"
    )


if __name__ == "__main__":
    main()