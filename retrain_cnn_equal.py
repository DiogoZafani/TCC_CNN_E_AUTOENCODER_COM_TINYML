"""Retrain the UrbanSound8K CNN with exactly balanced classes.

This creates a new run and never overwrites the historical UrbanSound8K
artifacts.  Folds 1--8 are used to select the training duration, fold 9 is
kept as validation, and the final model is fitted on balanced folds 1--9 with
fold 10 reserved for the final digital test.
"""
from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

if "kagglehub" not in sys.modules:
    try:
        import kagglehub  # type: ignore  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["kagglehub"] = types.SimpleNamespace(dataset_download=None)

import urbansound8k_pipeline as pipeline


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "urbansound8k" / "retrained_equal_cnn_v1"
ART = RUN / "artifacts"
REPORTS = RUN / "reports"
SEED = 42
MAX_EPOCHS = 60
BATCH_SIZE = 64


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def classification_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict:
    prediction = (score >= threshold).astype(np.int32)
    matrix = confusion_matrix(y_true, prediction, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    precision = precision_score(y_true, prediction, zero_division=0)
    sensitivity = recall_score(y_true, prediction, zero_division=0)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision),
        "sensitivity": float(sensitivity),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "auc": float(roc_auc_score(y_true, score)) if len(np.unique(y_true)) == 2 else None,
        "confusion_matrix": matrix.tolist(),
        "samples": int(len(y_true)),
    }


def proportional_sample(indices: np.ndarray, records, n: int, seed: int) -> np.ndarray:
    """Select n urban examples while preserving the original class proportions."""
    if n > len(indices):
        raise ValueError(f"Não é possível selecionar {n} exemplos de {len(indices)} disponíveis.")
    rng = np.random.default_rng(seed)
    subset = records.iloc[indices]
    classes = sorted(subset["original_class"].unique().tolist())
    class_indices = {name: indices[subset["original_class"].to_numpy() == name] for name in classes}
    totals = np.asarray([len(class_indices[name]) for name in classes], dtype=np.float64)
    exact = totals / totals.sum() * n
    quotas = np.floor(exact).astype(int)
    remainder = int(n - quotas.sum())
    for position in np.argsort(-(exact - quotas))[:remainder]:
        quotas[position] += 1
    selected = []
    for name, quota in zip(classes, quotas):
        selected.append(rng.choice(class_indices[name], size=int(quota), replace=False))
    result = np.concatenate(selected).astype(np.int64)
    rng.shuffle(result)
    if len(result) != n or len(np.unique(result)) != n:
        raise RuntimeError("A seleção balanceada não produziu amostras únicas na quantidade esperada.")
    return result


def balanced_indices(records, mask: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    available = np.flatnonzero(mask)
    siren = available[records.iloc[available]["label"].to_numpy() == 1]
    urban = available[records.iloc[available]["label"].to_numpy() == 0]
    per_class = min(len(siren), len(urban))
    if len(siren) != per_class:
        rng = np.random.default_rng(seed + 1)
        siren = rng.choice(siren, size=per_class, replace=False)
    selected_urban = proportional_sample(urban, records, per_class, seed + 2)
    result = np.concatenate([siren, selected_urban]).astype(np.int64)
    np.random.default_rng(seed + 3).shuffle(result)
    labels = records.iloc[result]["label"].to_numpy()
    counts = {"Sons_Urbanos": int(np.sum(labels == 0)), "Sirene": int(np.sum(labels == 1))}
    if counts["Sons_Urbanos"] != counts["Sirene"]:
        raise RuntimeError(f"Contagens não balanceadas: {counts}")
    return result, counts


def save_selection(path: Path, records, indices: np.ndarray, phase: str) -> None:
    columns = [
        "sample_id",
        "slice_file_name",
        "fold",
        "original_class",
        "label",
        "label_name",
        "audio_sha256",
    ]
    selected = records.iloc[indices][columns].copy()
    selected.insert(0, "phase", phase)
    selected.to_csv(path, index=False)


def fit_selection_model(X, y, folds, records):
    train_indices, counts = balanced_indices(records, np.isin(folds, np.arange(1, 9)), SEED)
    val_mask = folds == 9
    scaler = pipeline.standardizer(X[train_indices])
    x_train = pipeline.apply_scaler(X[train_indices], scaler)[..., None]
    x_val = pipeline.apply_scaler(X[val_mask], scaler)[..., None]
    y_train, y_val = y[train_indices], y[val_mask]
    tf.keras.utils.set_random_seed(SEED)
    np.random.seed(SEED)
    model = pipeline.build_cnn()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            )
        ],
        verbose=2,
    )
    val_score = model.predict(x_val, verbose=0)[:, 1]
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    write_json(
        REPORTS / "selection_metrics.json",
        {
            "train_counts": counts,
            "validation_counts": {
                "Sons_Urbanos": int(np.sum(y_val == 0)),
                "Sirene": int(np.sum(y_val == 1)),
            },
            "best_epoch": best_epoch,
            "epochs_completed": len(history.history["loss"]),
            "validation_threshold_0_5": classification_metrics(y_val, val_score, 0.5),
            "history": {key: [float(value) for value in values] for key, values in history.history.items()},
        },
    )
    (REPORTS / "selection_model.keras").unlink(missing_ok=True)
    return best_epoch, train_indices, counts


def main() -> None:
    ART.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    X, y, folds, records = pipeline.load_prepared()

    best_epoch, selection_indices, selection_counts = fit_selection_model(X, y, folds, records)
    save_selection(REPORTS / "selection_training_records.csv", records, selection_indices, "selection_folds_1_8")

    final_indices, final_counts = balanced_indices(records, folds <= 9, SEED + 10)
    save_selection(REPORTS / "final_training_records.csv", records, final_indices, "final_folds_1_9")
    test_mask = folds == 10
    scaler = pipeline.standardizer(X[final_indices])
    x_train = pipeline.apply_scaler(X[final_indices], scaler)[..., None]
    x_test = pipeline.apply_scaler(X[test_mask], scaler)[..., None]
    y_train, y_test = y[final_indices], y[test_mask]

    tf.keras.utils.set_random_seed(SEED + 10)
    np.random.seed(SEED + 10)
    model = pipeline.build_cnn()
    history = model.fit(
        x_train,
        y_train,
        epochs=best_epoch,
        batch_size=BATCH_SIZE,
        verbose=2,
    )
    float_model_path = ART / "cnn_float32.keras"
    model.save(float_model_path)
    preprocessing_path = ART / "cnn_preprocessing.npz"
    np.savez(
        preprocessing_path,
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        threshold=np.asarray(0.5, np.float32),
        input_shape=np.asarray([20, 199, 1]),
        seed=np.asarray(SEED + 10),
    )

    float_score = model.predict(x_test, verbose=0)[:, 1]
    float_report = classification_metrics(y_test, float_score, 0.5)
    int8_path = ART / "cnn_int8.tflite"
    pipeline.fixed_converter(model, x_train, int8_path)
    int8_raw, quantization = pipeline.tflite_predict(int8_path, x_test)
    int8_score = int8_raw[:, 1]
    int8_report = classification_metrics(y_test, int8_score, 0.5)
    float_prediction = float_score >= 0.5
    int8_prediction = int8_score >= 0.5

    base = records.loc[test_mask, [
        "sample_id", "slice_file_name", "fold", "original_class", "label", "label_name"
    ]].copy()
    for name, score in [("float32", float_score), ("int8", int8_score)]:
        prediction = (score >= 0.5).astype(np.int32)
        output = base.copy()
        output["prediction"] = prediction
        output["prediction_name"] = np.where(prediction == 1, "Sirene", "Sons_Urbanos")
        output["score"] = score
        output["threshold"] = 0.5
        output.to_csv(REPORTS / f"cnn_{name}_predictions.csv", index=False)

    write_json(
        REPORTS / "metrics.json",
        {
            "run_id": "urbansound8k-retrained-equal-cnn-v1",
            "parent_run": "urbansound8k",
            "dataset_manifest": str((ROOT / "runs" / "urbansound8k" / "dataset_manifest.json").relative_to(ROOT)),
            "seed": SEED,
            "selection": {
                "train_folds": list(range(1, 9)),
                "validation_fold": 9,
                "train_counts": selection_counts,
                "balanced": selection_counts["Sons_Urbanos"] == selection_counts["Sirene"],
                "method": "all siren files plus deterministic proportional urban downsampling",
                "best_epoch": best_epoch,
            },
            "final_training": {
                "train_folds": list(range(1, 10)),
                "test_fold": 10,
                "train_counts": final_counts,
                "balanced": final_counts["Sons_Urbanos"] == final_counts["Sirene"],
                "epochs": best_epoch,
                "batch_size": BATCH_SIZE,
                "threshold": 0.5,
            },
            "test": {
                "float32": float_report,
                "int8": int8_report,
                "float_int8_prediction_mismatches": int(np.sum(float_prediction != int8_prediction)),
                "float_int8_max_score_error": float(np.max(np.abs(float_score - int8_score))),
            },
            "model": {
                "parameters": int(model.count_params()),
                "float32_size_bytes": int(float_model_path.stat().st_size),
                "int8_size_bytes": int(int8_path.stat().st_size),
            },
            "quantization": quantization,
            "history": {key: [float(value) for value in values] for key, values in history.history.items()},
        },
    )
    write_json(
        RUN / "manifest.json",
        {
            "run_id": "urbansound8k-retrained-equal-cnn-v1",
            "parent_run": "urbansound8k",
            "class_names": ["Sons_Urbanos", "Sirene"],
            "fold_protocol": {"selection_train": list(range(1, 9)), "validation": [9], "final_train": list(range(1, 10)), "test": [10]},
            "balanced_final_training_counts": final_counts,
            "artifacts": {
                str(path.relative_to(RUN)): {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in sorted(RUN.rglob("*")) if path.is_file()
            },
        },
    )
    print(json.dumps({"run": str(RUN), "final_counts": final_counts, "best_epoch": best_epoch, "float32": float_report, "int8": int8_report, "mismatches": int(np.sum(float_prediction != int8_prediction))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
