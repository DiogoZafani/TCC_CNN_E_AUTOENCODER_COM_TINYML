"""Busca reprodutivel de Autoencoders TinyML sem alterar o baseline.

Protocolo:
- folds 1-7: treinamento, apenas Sons_Urbanos;
- fold 8: parada antecipada, apenas Sons_Urbanos;
- fold 9: calibracao de limiar e escolha de hiperparametros;
- fold 10: teste final, consultado somente depois da escolha pelo fold 9.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs" / "urbansound8k"
RUN = SOURCE / "retrained_autoencoder_v2"
ARTIFACTS = RUN / "artifacts"
REPORTS = RUN / "reports"
SEED = 42


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@keras.utils.register_keras_serializable(package="UrbanSound8KV2")
class Tile2x(layers.Layer):
    def call(self, inputs):
        return tf.tile(inputs, [1, 2, 1, 1])

    def get_config(self):
        return super().get_config()


def cmn(batch: np.ndarray) -> np.ndarray:
    return batch - batch.mean(axis=2, keepdims=True)


def fit_scaler(batch: np.ndarray) -> StandardScaler:
    rows = batch.transpose(0, 2, 1).reshape(-1, batch.shape[1])
    return StandardScaler().fit(rows)


def scale(batch: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return ((batch - scaler.mean_[None, :, None]) / scaler.scale_[None, :, None]).astype(np.float32)


def build_autoencoder(first: int, second: int, l1: float) -> keras.Model:
    regularizer = keras.regularizers.L1(l1) if l1 else None
    inp = keras.Input(shape=(20, 199, 1), name="mfcc")
    x = layers.Conv2D(first, 3, padding="same", activation="relu", kernel_regularizer=regularizer)(inp)
    x = layers.MaxPooling2D((2, 1), padding="same")(x)
    x = layers.Conv2D(second, 3, padding="same", activation="relu", kernel_regularizer=regularizer)(x)
    x = layers.MaxPooling2D((2, 1), padding="same", name="latent")(x)
    x = layers.Conv2D(second, 3, padding="same", activation="relu", kernel_regularizer=regularizer)(x)
    x = Tile2x(name="upsample_tile_1")(x)
    x = layers.Conv2D(first, 3, padding="same", activation="relu", kernel_regularizer=regularizer)(x)
    x = Tile2x(name="upsample_tile_2")(x)
    out = layers.Conv2D(1, 3, padding="same", activation="linear", name="reconstruction")(x)
    model = keras.Model(inp, out, name=f"autoencoder_v2_{first}_{second}_l1_{l1:g}")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model


def reconstruction_scores(model: keras.Model, batch: np.ndarray) -> np.ndarray:
    predicted = model.predict(batch[..., None], batch_size=64, verbose=0)
    return np.mean((batch[..., None] - predicted) ** 2, axis=(1, 2, 3))


def metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    prediction = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    return {
        "n": int(len(y)), "threshold": float(threshold),
        "accuracy": float((tp + tn) / len(y)), "balanced_accuracy": float((sensitivity + specificity) / 2),
        "precision": float(precision), "sensitivity": float(sensitivity),
        "specificity": float(specificity), "f1": float(f1),
        "auc": float(roc_auc_score(y, score)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def calibrate(y: np.ndarray, score: np.ndarray) -> dict:
    candidates = np.unique(score)
    evaluated = [(metrics(y, score, float(threshold)), float(threshold)) for threshold in candidates]
    youden = max(evaluated, key=lambda item: (
        item[0]["sensitivity"] + item[0]["specificity"] - 1,
        item[0]["f1"], item[0]["specificity"], -item[1]))
    fixed = [item for item in evaluated if item[0]["specificity"] >= 0.90]
    fixed_90 = max(fixed, key=lambda item: (
        item[0]["sensitivity"], item[0]["f1"], item[0]["specificity"], -item[1]))
    normal_95 = float(np.percentile(score[y == 0], 95))
    return {
        "youden": {"threshold": youden[1], "metrics": youden[0]},
        "specificity_90": {"threshold": fixed_90[1], "metrics": fixed_90[0]},
        "normal_percentile_95": {"threshold": normal_95, "metrics": metrics(y, score, normal_95)},
    }


def search() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    data = np.load(SOURCE / "data" / "mfcc.npz")
    X = cmn(data["X"].astype(np.float32))
    y = data["y"].astype(np.int32)
    fold = data["fold"].astype(np.int32)
    train = np.isin(fold, np.arange(1, 8)) & (y == 0)
    early = (fold == 8) & (y == 0)
    calibration = fold == 9
    test = fold == 10
    scaler = fit_scaler(X[train])
    X_train, X_early = scale(X[train], scaler), scale(X[early], scaler)
    X_calibration, X_test = scale(X[calibration], scaler), scale(X[test], scaler)
    np.savez(ARTIFACTS / "preprocessing.npz", mean=scaler.mean_.astype(np.float32),
             scale=scaler.scale_.astype(np.float32), use_cmn=np.asarray(True),
             input_shape=np.asarray([20, 199, 1]), seed=np.asarray(SEED))

    configurations = [
        {"first": 8, "second": 4, "l1": 0.0},
        {"first": 16, "second": 8, "l1": 0.0},
        {"first": 24, "second": 12, "l1": 0.0},
        {"first": 8, "second": 4, "l1": 1e-4},
        {"first": 16, "second": 8, "l1": 1e-4},
        {"first": 24, "second": 12, "l1": 1e-4},
    ]
    results = []
    for index, config in enumerate(configurations, 1):
        keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED + index)
        model = build_autoencoder(**config)
        history = model.fit(
            X_train[..., None], X_train[..., None],
            validation_data=(X_early[..., None], X_early[..., None]),
            epochs=60, batch_size=64, shuffle=True, verbose=2,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True, min_delta=1e-5)],
        )
        calibration_score = reconstruction_scores(model, X_calibration)
        calibrated = calibrate(y[calibration], calibration_score)
        candidate = ARTIFACTS / f"candidate_{index}.keras"
        model.save(candidate)
        result = {
            "candidate": index, "configuration": config,
            "parameters": int(model.count_params()), "epochs": len(history.history["loss"]),
            "best_val_loss": float(min(history.history["val_loss"])),
            "calibration": calibrated, "model": str(candidate.relative_to(RUN)),
            "model_sha256": digest(candidate),
            "history": {key: [float(value) for value in values] for key, values in history.history.items()},
        }
        results.append(result)
        write_json(REPORTS / "search_progress.json", results)

    selected = max(results, key=lambda item: (
        item["calibration"]["youden"]["metrics"]["balanced_accuracy"],
        item["calibration"]["youden"]["metrics"]["f1"],
        -item["parameters"]))
    selected_model = keras.models.load_model(RUN / selected["model"], safe_mode=False)
    test_score = reconstruction_scores(selected_model, X_test)
    test_reports = {
        name: metrics(y[test], test_score, values["threshold"])
        for name, values in selected["calibration"].items()
    }
    destination = ARTIFACTS / "autoencoder_float32.keras"
    selected_model.save(destination)
    preprocessing = np.load(ARTIFACTS / "preprocessing.npz")
    np.savez(ARTIFACTS / "autoencoder_preprocessing.npz",
             mean=preprocessing["mean"], scale=preprocessing["scale"],
             use_cmn=np.asarray(True),
             threshold=np.asarray(selected["calibration"]["youden"]["threshold"], np.float32),
             input_shape=np.asarray([20, 199, 1]), seed=np.asarray(SEED))
    final = {
        "selection_rule": "maximum calibration-fold Youden balanced accuracy, then F1, then smaller model",
        "selected_candidate": selected["candidate"],
        "selected_configuration": selected["configuration"],
        "parameters": selected["parameters"],
        "calibration": selected["calibration"],
        "test_fold_10": test_reports,
        "test_was_not_used_for_model_or_threshold_selection": True,
        "preprocessing": {"cmn": True, "window": "hann_periodic", "preemphasis": False},
        "fold_protocol": {"train": [1, 2, 3, 4, 5, 6, 7], "early_stopping": [8],
                          "threshold_and_model_selection": [9], "test": [10]},
    }
    write_json(REPORTS / "metrics.json", final)
    write_json(RUN / "manifest.json", {
        "run_id": RUN.name, "source_dataset_manifest_sha256": digest(SOURCE / "dataset_manifest.json"),
        "artifacts": {str(path.relative_to(RUN)): {"sha256": digest(path), "bytes": path.stat().st_size}
                      for path in sorted(ARTIFACTS.glob("*")) if path.is_file()},
        "result": final,
    })
    print(json.dumps(final, ensure_ascii=False, indent=2))


def tflite_scores(path: Path, batch: np.ndarray) -> tuple[np.ndarray, dict]:
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    input_scale, input_zero = input_detail["quantization"]
    output_scale, output_zero = output_detail["quantization"]
    scores = []
    for item in batch:
        quantized = np.clip(np.rint(item / input_scale + input_zero), -128, 127).astype(np.int8)
        interpreter.set_tensor(input_detail["index"], quantized[None, ..., None])
        interpreter.invoke()
        raw = interpreter.get_tensor(output_detail["index"])[0]
        restored = (raw.astype(np.float32) - output_zero) * output_scale
        scores.append(float(np.mean((item[..., None] - restored) ** 2)))
    return np.asarray(scores, np.float32), {
        "input_scale": float(input_scale), "input_zero_point": int(input_zero),
        "output_scale": float(output_scale), "output_zero_point": int(output_zero),
        "input_shape": input_detail["shape"].tolist(), "output_shape": output_detail["shape"].tolist(),
    }


def quantize() -> None:
    metrics_path = REPORTS / "metrics.json"
    if not metrics_path.exists():
        raise RuntimeError("Execute a busca antes da quantizacao.")
    data = np.load(SOURCE / "data" / "mfcc.npz")
    X = cmn(data["X"].astype(np.float32))
    y = data["y"].astype(np.int32)
    fold = data["fold"].astype(np.int32)
    preprocessing = np.load(ARTIFACTS / "preprocessing.npz")
    X = ((X - preprocessing["mean"][None, :, None]) / preprocessing["scale"][None, :, None]).astype(np.float32)
    train = np.isin(fold, np.arange(1, 8)) & (y == 0)
    calibration = fold == 9
    test = fold == 10
    model = keras.models.load_model(ARTIFACTS / "autoencoder_float32.keras", safe_mode=False)

    fixed_shape = [1, 20, 199, 1]
    @tf.function(input_signature=[tf.TensorSpec(shape=fixed_shape, dtype=tf.float32)])
    def serving(value):
        return model(value, training=False)

    converter = tf.lite.TFLiteConverter.from_concrete_functions([serving.get_concrete_function()])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    representative = X[train][:400]
    converter.representative_dataset = lambda: ([item[None, ..., None]] for item in representative)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    output = ARTIFACTS / "autoencoder_int8.tflite"
    output.write_bytes(converter.convert())

    int8_calibration_score, tensors = tflite_scores(output, X[calibration])
    calibrated = calibrate(y[calibration], int8_calibration_score)
    deployment = calibrated["specificity_90"]
    int8_test_score, _ = tflite_scores(output, X[test])
    float_calibration_score = reconstruction_scores(model, X[calibration])
    float_test_score = reconstruction_scores(model, X[test])
    report = {
        "deployment_rule": "highest calibration sensitivity with specificity at least 0.90",
        "deployment_threshold": deployment["threshold"],
        "calibration": calibrated,
        "test_fold_10": metrics(y[test], int8_test_score, deployment["threshold"]),
        "equivalence": {
            "calibration_max_abs_score_error": float(np.max(np.abs(float_calibration_score - int8_calibration_score))),
            "test_max_abs_score_error": float(np.max(np.abs(float_test_score - int8_test_score))),
            "test_prediction_mismatches_at_deployment_threshold": int(np.sum(
                (float_test_score >= deployment["threshold"]) != (int8_test_score >= deployment["threshold"]))),
        },
        "tensors": tensors,
        "model_bytes": output.stat().st_size,
        "model_sha256": digest(output),
        "threshold_and_model_selection_used_test_fold": False,
    }
    np.savez(ARTIFACTS / "autoencoder_preprocessing.npz",
             mean=preprocessing["mean"], scale=preprocessing["scale"],
             use_cmn=np.asarray(True), threshold=np.asarray(deployment["threshold"], np.float32),
             input_shape=np.asarray([20, 199, 1]), seed=np.asarray(SEED))
    write_json(REPORTS / "int8_metrics.json", report)
    manifest = json.loads((RUN / "manifest.json").read_text())
    manifest["int8"] = report
    manifest["artifacts"] = {
        str(path.relative_to(RUN)): {"sha256": digest(path), "bytes": path.stat().st_size}
        for path in sorted(ARTIFACTS.glob("*")) if path.is_file()
    }
    write_json(RUN / "manifest.json", manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["search", "quantize"], default="search", nargs="?")
    arguments = parser.parse_args()
    if arguments.stage == "search":
        search()
    elif arguments.stage == "quantize":
        quantize()
