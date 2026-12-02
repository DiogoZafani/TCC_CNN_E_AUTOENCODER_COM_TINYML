"""Calibrate the equal-class CNN operating threshold without using fold 10.

The model is retrained on the original selection split (folds 1--8), fold 9
is used only to choose the operating point, and fold 10 is reported as an
independent check.  The deployed equal-class model remains untouched.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

if "kagglehub" not in sys.modules:
    try:
        import kagglehub  # type: ignore  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["kagglehub"] = types.SimpleNamespace(dataset_download=None)

import urbansound8k_pipeline as pipeline
from retrain_cnn_equal import balanced_indices


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "urbansound8k" / "retrained_equal_cnn_v1"
OUT = RUN / "reports" / "threshold_calibration_v1"
SEED = 42
MAX_EPOCHS = 60
BATCH_SIZE = 64


def metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    prediction = (score >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float(np.mean(prediction == y_true)),
        "precision": float(precision),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "samples": int(len(y_true)),
    }


def choose_threshold(y_true: np.ndarray, score: np.ndarray, target_specificity: float) -> dict:
    candidates = np.unique(np.round(np.concatenate([np.linspace(0.01, 0.99, 197), score]), 6))
    rows = [metrics(y_true, score, float(t)) for t in candidates]
    constrained = [row for row in rows if row["specificity"] >= target_specificity]
    if constrained:
        constrained.sort(key=lambda row: (row["sensitivity"], row["specificity"], row["threshold"]), reverse=True)
        specificity_row = constrained[0]
    else:
        specificity_row = max(rows, key=lambda row: (row["specificity"], row["sensitivity"]))
    f2_row = max(
        rows,
        key=lambda row: (
            (5 * row["precision"] * row["sensitivity"] / (4 * row["precision"] + row["sensitivity"]))
            if (4 * row["precision"] + row["sensitivity"]) else 0.0,
            row["sensitivity"],
        ),
    )
    youden_row = max(rows, key=lambda row: (row["sensitivity"] + row["specificity"] - 1, row["sensitivity"]))
    return {
        "specificity_at_least_0_80": specificity_row,
        "max_f2": f2_row,
        "max_youden": youden_row,
        "sweep": rows,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, folds, records = pipeline.load_prepared()
    train_indices, counts = balanced_indices(records, np.isin(folds, np.arange(1, 9)), SEED)
    val_mask = folds == 9
    test_mask = folds == 10
    scaler = pipeline.standardizer(X[train_indices])
    x_train = pipeline.apply_scaler(X[train_indices], scaler)[..., None]
    x_val = pipeline.apply_scaler(X[val_mask], scaler)[..., None]
    x_test = pipeline.apply_scaler(X[test_mask], scaler)[..., None]

    tf.keras.utils.set_random_seed(SEED)
    np.random.seed(SEED)
    model = pipeline.build_cnn()
    history = model.fit(
        x_train,
        y[train_indices],
        validation_data=(x_val, y[val_mask]),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
        verbose=2,
    )
    val_score = model.predict(x_val, verbose=0)[:, 1]
    test_score = model.predict(x_test, verbose=0)[:, 1]
    choices = choose_threshold(y[val_mask], val_score, 0.80)
    selected = {name: {"validation": row, "fold10_check": metrics(y[test_mask], test_score, row["threshold"])}
                for name, row in choices.items() if name != "sweep"}

    np.savez(OUT / "selection_scores.npz", validation_score=val_score, validation_label=y[val_mask],
             test_score=test_score, test_label=y[test_mask])
    with (OUT / "threshold_sweep.jsonl").open("w") as handle:
        for row in choices["sweep"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "run_id": "urbansound8k-retrained-equal-cnn-v1",
        "purpose": "operating-threshold calibration; deployment model was not changed",
        "training": {"folds": list(range(1, 9)), "balanced_counts": counts,
                     "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
                     "epochs_completed": len(history.history["loss"])},
        "calibration": {"fold": 9, "policy": "choose the highest sensitivity with specificity >= 0.80; also report F2 and Youden candidates"},
        "independent_check": {"fold": 10, "note": "check only; no threshold was selected from this fold"},
        "selected_thresholds": selected,
    }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(OUT), "selected_thresholds": selected}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
