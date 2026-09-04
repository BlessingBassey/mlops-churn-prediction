"""Thin entry point: train, evaluate, save, and register the churn model.

    uv run scripts/train.py

Production runs a script, never a notebook. All the real logic lives in
src/my_ml_project/, so this stays a few lines.
"""

from my_ml_project.train import train_model


if __name__ == "__main__":
    results = train_model()

    print("\nTraining complete.")
    print(f"Validation accuracy: {results['validation_accuracy']:.4f}")
    print(f"Validation ROC-AUC: {results['validation_auc']:.4f}")
    print(f"Test accuracy: {results['test_accuracy']:.4f}")
    print(f"Test ROC-AUC: {results['test_auc']:.4f}")
    print(f"Model: {results['model_path']}")
    print(f"MLflow run: {results['run_id']}")
    print(f"MLflow model URI: {results['model_uri']}")
    print(f"Promoted to champion: {results['promoted']}")

