"""UrbanSound8K -> MFCC -> CNN/autoencoder -> INT8 artifacts.

This file is the executable, reproducible counterpart of the four notebooks in
this directory.  It deliberately creates a new run below ``runs/`` and never
overwrites the historical ``data/`` or ``models/`` artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import kagglehub
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "urbansound8k"
DATA = RUN / "data"
ART = RUN / "artifacts"
REPORTS = RUN / "reports"
SEED = 42
SAMPLE_RATE = 16_000
DURATION_SECONDS = 3
TARGET_SAMPLES = SAMPLE_RATE * DURATION_SECONDS
N_FFT = 480
HOP_LENGTH = 240
N_MFCC = 20
EXPECTED_FRAMES = 199
CLASS_NAMES = ["Sons_Urbanos", "Sirene"]
DATASET_HANDLE = "chrisfilo/urbansound8k"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def fixed_audio(path: Path) -> np.ndarray:
    signal, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=DURATION_SECONDS)
    signal = np.asarray(signal, dtype=np.float32)
    if signal.size < TARGET_SAMPLES:
        signal = np.pad(signal, (0, TARGET_SAMPLES - signal.size))
    else:
        signal = signal[:TARGET_SAMPLES]
    if not np.isfinite(signal).all():
        raise ValueError(f"Sinal inválido: {path}")
    return signal


def extract_mfcc(path: Path) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=fixed_audio(path), sr=SAMPLE_RATE, n_mfcc=N_MFCC,
        n_fft=N_FFT, hop_length=HOP_LENGTH, center=False,
    ).astype(np.float32)
    if mfcc.shape != (N_MFCC, EXPECTED_FRAMES):
        raise ValueError(f"MFCC inesperado para {path}: {mfcc.shape}")
    return mfcc


def locate_dataset() -> Path:
    marker = RUN / "dataset_path.txt"
    if marker.exists():
        candidate = Path(marker.read_text().strip())
        if candidate.exists():
            return candidate
    root = Path(kagglehub.dataset_download(DATASET_HANDLE))
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(str(root) + "\n")
    return root


def find_csv(root: Path) -> Path:
    found = list(root.rglob("UrbanSound8K.csv"))
    if not found:
        raise FileNotFoundError(f"UrbanSound8K.csv não encontrado em {root}")
    return found[0]


def prepare() -> None:
    np.random.seed(SEED)
    root = locate_dataset()
    csv_path = find_csv(root)
    frame = pd.read_csv(csv_path)
    required = {"slice_file_name", "fold", "class", "classID"}
    if not required.issubset(frame.columns):
        raise ValueError(f"CSV sem colunas necessárias: {sorted(required - set(frame.columns))}")
    frame = frame.reset_index(drop=True)
    rows = []
    features = []
    missing = []
    for i, row in frame.iterrows():
        candidates = [
            csv_path.parent / ".." / "audio" / f"fold{int(row.fold)}" / row.slice_file_name,
            csv_path.parent / f"fold{int(row.fold)}" / row.slice_file_name,
            csv_path.parent / ".." / f"fold{int(row.fold)}" / row.slice_file_name,
        ]
        audio = next((candidate.resolve() for candidate in candidates if candidate.exists()), candidates[0].resolve())
        if not audio.exists():
            missing.append(str(audio))
            continue
        features.append(extract_mfcc(audio))
        rows.append({
            "sample_id": f"us8k_{i:05d}",
            "slice_file_name": row.slice_file_name,
            "fold": int(row.fold),
            "original_class": str(row["class"]),
            "class_id": int(row.classID),
            "label": 1 if str(row["class"]).lower() == "siren" else 0,
            "label_name": "Sirene" if str(row["class"]).lower() == "siren" else "Sons_Urbanos",
            "audio_path": str(audio),
            "audio_sha256": sha256_file(audio),
        })
        if (i + 1) % 250 == 0:
            print(f"MFCC: {i + 1}/{len(frame)}", flush=True)
    if missing:
        raise FileNotFoundError(f"{len(missing)} arquivos de áudio ausentes; primeiro: {missing[0]}")
    X = np.stack(features).astype(np.float32)
    records = pd.DataFrame(rows)
    if X.shape != (len(records), N_MFCC, EXPECTED_FRAMES):
        raise ValueError(f"Forma final inválida: {X.shape}")
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "mfcc.npz", X=X, y=records.label.to_numpy(np.int32),
                        fold=records.fold.to_numpy(np.int32),
                        original_class=records.original_class.to_numpy(str),
                        sample_id=records.sample_id.to_numpy(str))
    records.to_csv(DATA / "records.csv", index=False)
    dataset_meta = {
        "dataset_handle": DATASET_HANDLE,
        "dataset_version": 1,
        "dataset_root": str(root),
        "csv_path": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "audio_files": int(len(records)),
        "audio_bytes": int(sum(Path(p).stat().st_size for p in records.audio_path)),
        "audio_inventory_sha256": sha256_bytes("".join(f"{r.sample_id}:{r.audio_sha256}\n" for r in records.itertuples()).encode()),
        "classes_original": sorted(records.original_class.unique().tolist()),
        "class_counts_original": {k: int(v) for k, v in records.original_class.value_counts().sort_index().items()},
        "label_mapping": {"Sirene": "original UrbanSound8K class siren",
                          "Sons_Urbanos": "all original classes except siren"},
        "folds": sorted(records.fold.unique().tolist()),
        "fold_counts": {str(k): int(v) for k, v in records.fold.value_counts().sort_index().items()},
        "mfcc": {"sample_rate": SAMPLE_RATE, "duration_seconds": DURATION_SECONDS,
                 "n_fft": N_FFT, "hop_length": HOP_LENGTH, "n_mfcc": N_MFCC,
                 "center": False, "shape": [N_MFCC, EXPECTED_FRAMES, 1]},
        "prepared_at_unix": time.time(),
    }
    write_json(RUN / "dataset_manifest.json", dataset_meta)
    print(f"Preparado: {len(records)} áudios; Sirene={int(records.label.sum())}; Sons_Urbanos={int((records.label == 0).sum())}")


def load_prepared():
    npz = DATA / "mfcc.npz"
    records_path = DATA / "records.csv"
    if not npz.exists() or not records_path.exists():
        prepare()
    z = np.load(npz, allow_pickle=False)
    return z["X"].astype(np.float32), z["y"].astype(np.int32), z["fold"].astype(np.int32), pd.read_csv(records_path)


def standardizer(batch: np.ndarray) -> StandardScaler:
    rows = batch.transpose(0, 2, 1).reshape(-1, batch.shape[1])
    scaler = StandardScaler().fit(rows)
    return scaler


def apply_scaler(batch: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return ((batch - scaler.mean_[None, :, None]) / scaler.scale_[None, :, None]).astype(np.float32)


def build_cnn() -> keras.Model:
    inp = keras.Input(shape=(N_MFCC, EXPECTED_FRAMES, 1), name="mfcc")
    x = layers.Conv2D(16, (3, 3), padding="same", activation="relu")(inp)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.20)(x)
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    out = layers.Dense(2, activation="softmax", name="class_probabilities")(x)
    model = keras.Model(inp, out, name="cnn_urbansound8k")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


@keras.utils.register_keras_serializable(package="UrbanSound8K")
class Tile2x(layers.Layer):
    """Nearest-neighbour expansion on the MFCC coefficient axis using Tile."""
    def call(self, inputs):
        return tf.tile(inputs, [1, 2, 1, 1])

    def get_config(self):
        return super().get_config()


def build_autoencoder() -> keras.Model:
    inp = keras.Input(shape=(N_MFCC, EXPECTED_FRAMES, 1), name="mfcc")
    x = layers.Conv2D(16, (3, 3), padding="same", activation="relu")(inp)
    x = layers.MaxPooling2D((2, 1), padding="same")(x)
    x = layers.Conv2D(8, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 1), padding="same", name="latent")(x)
    x = layers.Conv2D(8, (3, 3), padding="same", activation="relu")(x)
    x = Tile2x(name="upsample_tile_1")(x)
    x = layers.Conv2D(16, (3, 3), padding="same", activation="relu")(x)
    x = Tile2x(name="upsample_tile_2")(x)
    out = layers.Conv2D(1, (3, 3), padding="same", activation="linear", name="reconstruction")(x)
    model = keras.Model(inp, out, name="autoencoder_urbansound8k")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model


def classification_metrics(y_true, y_pred, score):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, score)) if len(np.unique(y_true)) == 2 else None,
        "confusion_matrix": cm.tolist(),
    }


def save_predictions(path, records, y_true, y_pred, score, threshold=None):
    out = records.loc[records.fold == 10, ["sample_id", "slice_file_name", "fold", "original_class", "label", "label_name"]].copy()
    out["prediction"] = y_pred
    out["prediction_name"] = np.where(y_pred == 1, "Sirene", "Sons_Urbanos")
    out["score"] = score
    if threshold is not None:
        out["threshold"] = threshold
    out.to_csv(path, index=False)


def plot_report(name, y_true, y_pred, score, threshold=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predição"); ax.set_ylabel("Referência"); ax.set_title(f"Matriz de confusão {name}")
    for (i, j), val in np.ndenumerate(cm): ax.text(j, i, int(val), ha="center", va="center")
    fig.tight_layout(); fig.savefig(REPORTS / f"{name.lower()}_confusion_matrix.png", dpi=180); plt.close(fig)
    from sklearn.metrics import roc_curve
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, score)
        fig, ax = plt.subplots(figsize=(4.8, 4.2)); ax.plot(fpr, tpr); ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("Falso positivo"); ax.set_ylabel("Verdadeiro positivo"); ax.set_title(f"Curva ROC {name}")
        fig.tight_layout(); fig.savefig(REPORTS / f"{name.lower()}_roc.png", dpi=180); plt.close(fig)


def train() -> None:
    X, y, folds, records = load_prepared()
    ART.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(parents=True, exist_ok=True)
    train_mask = np.isin(folds, np.arange(1, 9))
    val_mask = folds == 9
    test_mask = folds == 10
    tf.keras.utils.set_random_seed(SEED); np.random.seed(SEED)

    cnn_scaler = standardizer(X[train_mask])
    Xtr = apply_scaler(X[train_mask], cnn_scaler)[..., None]
    Xval = apply_scaler(X[val_mask], cnn_scaler)[..., None]
    Xtest = apply_scaler(X[test_mask], cnn_scaler)[..., None]
    cnn = build_cnn()
    hist = cnn.fit(Xtr, y[train_mask], validation_data=(Xval, y[val_mask]), epochs=35,
                   batch_size=64, callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)], verbose=2)
    cnn.save(ART / "cnn_float32.keras")
    np.savez(ART / "cnn_preprocessing.npz", mean=cnn_scaler.mean_.astype(np.float32), scale=cnn_scaler.scale_.astype(np.float32),
             input_shape=np.asarray([20, 199, 1]), seed=np.asarray(SEED))
    cp = cnn.predict(Xtest, verbose=0); cpred = cp.argmax(1); cscore = cp[:, 1]
    cmetrics = classification_metrics(y[test_mask], cpred, cscore)
    save_predictions(REPORTS / "cnn_float32_predictions.csv", records, y[test_mask], cpred, cscore)
    plot_report("CNN_FLOAT32", y[test_mask], cpred, cscore)
    write_json(REPORTS / "cnn_float32_metrics.json", {"metrics": cmetrics, "parameters": int(cnn.count_params()), "size_bytes": (ART / "cnn_float32.keras").stat().st_size})
    write_json(REPORTS / "cnn_history.json", {k: [float(x) for x in v] for k, v in hist.history.items()})

    ae_train_mask = train_mask & (y == 0)
    ae_val_mask = val_mask & (y == 0)
    ae_scaler = standardizer(X[ae_train_mask])
    ATr = apply_scaler(X[ae_train_mask], ae_scaler)[..., None]
    Aval = apply_scaler(X[ae_val_mask], ae_scaler)[..., None]
    Atest = apply_scaler(X[test_mask], ae_scaler)[..., None]
    ae = build_autoencoder()
    ah = ae.fit(ATr, ATr, validation_data=(Aval, Aval), epochs=45, batch_size=64,
                callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True)], verbose=2)
    ae.save(ART / "autoencoder_float32.keras")
    np.savez(ART / "autoencoder_preprocessing.npz", mean=ae_scaler.mean_.astype(np.float32), scale=ae_scaler.scale_.astype(np.float32),
             threshold=np.asarray(0.0, np.float32), input_shape=np.asarray([20, 199, 1]), seed=np.asarray(SEED))
    normal_val_err = np.mean((Aval - ae.predict(Aval, verbose=0)) ** 2, axis=(1, 2, 3))
    threshold = float(np.percentile(normal_val_err, 95))
    ae_err = np.mean((Atest - ae.predict(Atest, verbose=0)) ** 2, axis=(1, 2, 3))
    apred = (ae_err >= threshold).astype(np.int32)
    ametrics = classification_metrics(y[test_mask], apred, ae_err)
    save_predictions(REPORTS / "autoencoder_float32_predictions.csv", records, y[test_mask], apred, ae_err, threshold)
    plot_report("AUTOENCODER_FLOAT32", y[test_mask], apred, ae_err, threshold)
    np.savez(ART / "autoencoder_preprocessing.npz", mean=ae_scaler.mean_.astype(np.float32), scale=ae_scaler.scale_.astype(np.float32),
             threshold=np.asarray(threshold, np.float32), input_shape=np.asarray([20, 199, 1]), seed=np.asarray(SEED))
    write_json(REPORTS / "autoencoder_float32_metrics.json", {"metrics": ametrics, "threshold": threshold,
              "threshold_source": "95th percentile of reconstruction error on non-siren validation fold 9 only",
              "parameters": int(ae.count_params()), "size_bytes": (ART / "autoencoder_float32.keras").stat().st_size})
    write_json(REPORTS / "autoencoder_history.json", {k: [float(x) for x in v] for k, v in ah.history.items()})
    write_json(RUN / "training_manifest.json", {"seed": SEED, "train_folds": list(range(1, 9)), "validation_fold": 9, "test_fold": 10,
              "cnn_train_classes": {"Sons_Urbanos": int((y[train_mask] == 0).sum()), "Sirene": int((y[train_mask] == 1).sum())},
              "autoencoder_train_samples": int(ae_train_mask.sum()), "threshold": threshold,
              "artifacts": [str(p.relative_to(RUN)) for p in ART.glob("*")], "created_at_unix": time.time()})
    print("Treinamento concluído.")


def train_autoencoder_only() -> None:
    """Retrain only the deployable AE after a kernel-compatible architecture change."""
    X, y, folds, records = load_prepared()
    ART.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(parents=True, exist_ok=True)
    train_mask = np.isin(folds, np.arange(1, 9)); val_mask = folds == 9; test_mask = folds == 10
    ae_train_mask = train_mask & (y == 0); ae_val_mask = val_mask & (y == 0)
    scaler = standardizer(X[ae_train_mask])
    ATr = apply_scaler(X[ae_train_mask], scaler)[..., None]
    Aval = apply_scaler(X[ae_val_mask], scaler)[..., None]
    Atest = apply_scaler(X[test_mask], scaler)[..., None]
    tf.keras.utils.set_random_seed(SEED); np.random.seed(SEED)
    ae = build_autoencoder()
    history = ae.fit(ATr, ATr, validation_data=(Aval, Aval), epochs=45, batch_size=64,
                     callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True)], verbose=2)
    ae.save(ART / "autoencoder_float32.keras")
    normal_val_err = np.mean((Aval - ae.predict(Aval, verbose=0)) ** 2, axis=(1, 2, 3))
    threshold = float(np.percentile(normal_val_err, 95))
    ae_err = np.mean((Atest - ae.predict(Atest, verbose=0)) ** 2, axis=(1, 2, 3))
    pred = (ae_err >= threshold).astype(np.int32)
    metrics = classification_metrics(y[test_mask], pred, ae_err)
    np.savez(ART / "autoencoder_preprocessing.npz", mean=scaler.mean_.astype(np.float32), scale=scaler.scale_.astype(np.float32),
             threshold=np.asarray(threshold, np.float32), input_shape=np.asarray([20, 199, 1]), seed=np.asarray(SEED))
    save_predictions(REPORTS / "autoencoder_float32_predictions.csv", records, y[test_mask], pred, ae_err, threshold)
    plot_report("AUTOENCODER_FLOAT32", y[test_mask], pred, ae_err, threshold)
    write_json(REPORTS / "autoencoder_float32_metrics.json", {"metrics": metrics, "threshold": threshold,
              "threshold_source": "95th percentile of reconstruction error on non-siren validation fold 9 only",
              "parameters": int(ae.count_params()), "size_bytes": (ART / "autoencoder_float32.keras").stat().st_size})
    write_json(REPORTS / "autoencoder_history.json", {k: [float(x) for x in v] for k, v in history.history.items()})
    print("Autoencoder retreinado e salvo.")


def fixed_converter(model, representative, path: Path) -> None:
    fixed_shape = [1] + list(model.input_shape[1:])
    @tf.function(input_signature=[tf.TensorSpec(shape=fixed_shape, dtype=tf.float32)])
    def fn(x): return model(x, training=False)
    converter = tf.lite.TFLiteConverter.from_concrete_functions([fn.get_concrete_function()])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    def rep():
        for item in representative[:min(len(representative), 400)]: yield [item[None].astype(np.float32)]
    converter.representative_dataset = rep
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8; converter.inference_output_type = tf.int8
    try:
        converter._experimental_disable_per_channel_quantization_for_dense_layers = True
    except Exception:
        pass
    path.write_bytes(converter.convert())


def tflite_predict(path: Path, X: np.ndarray):
    interpreter = tf.lite.Interpreter(model_path=str(path)); interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    in_scale, in_zero = inp["quantization"]
    out_scale, out_zero = out["quantization"]
    values = []
    for item in X:
        q = np.clip(np.rint(item / in_scale + in_zero), -128, 127).astype(np.int8)
        interpreter.set_tensor(inp["index"], q[None]); interpreter.invoke()
        raw = interpreter.get_tensor(out["index"])[0].copy()
        values.append((raw.astype(np.float32) - out_zero) * out_scale)
    return np.stack(values), {"input_scale": float(in_scale), "input_zero_point": int(in_zero),
                              "output_scale": float(out_scale), "output_zero_point": int(out_zero),
                              "input_shape": inp["shape"].tolist(), "output_shape": out["shape"].tolist()}


def quantize() -> None:
    X, y, folds, records = load_prepared()
    if not (ART / "cnn_float32.keras").exists(): train()
    REPORTS.mkdir(parents=True, exist_ok=True)
    test_mask = folds == 10; train_mask = np.isin(folds, np.arange(1, 9))
    cnn_pre = np.load(ART / "cnn_preprocessing.npz"); ae_pre = np.load(ART / "autoencoder_preprocessing.npz")
    cnn = keras.models.load_model(ART / "cnn_float32.keras"); ae = keras.models.load_model(ART / "autoencoder_float32.keras", safe_mode=False)
    Xcnn = apply_scaler(X, StandardScaler()) if False else ((X - cnn_pre["mean"][None, :, None]) / cnn_pre["scale"][None, :, None]).astype(np.float32)
    Xae = ((X - ae_pre["mean"][None, :, None]) / ae_pre["scale"][None, :, None]).astype(np.float32)
    fixed_converter(cnn, Xcnn[train_mask][..., None], ART / "cnn_int8.tflite")
    fixed_converter(ae, Xae[train_mask & (y == 0)][..., None], ART / "autoencoder_int8.tflite")
    raw_c, q_c_info = tflite_predict(ART / "cnn_int8.tflite", Xcnn[test_mask][..., None])
    q_c_pred = raw_c.argmax(1); q_c_score = raw_c[:, 1]
    raw_a, q_a_info = tflite_predict(ART / "autoencoder_int8.tflite", Xae[test_mask][..., None])
    q_a_err = np.mean((Xae[test_mask][..., None] - raw_a) ** 2, axis=(1, 2, 3))
    threshold = float(ae_pre["threshold"]); q_a_pred = (q_a_err >= threshold).astype(np.int32)
    cnn_float_probs = keras.models.load_model(ART / "cnn_float32.keras").predict(Xcnn[test_mask][..., None], verbose=0)
    cnn_float = cnn_float_probs.argmax(1)
    ae_float = keras.models.load_model(ART / "autoencoder_float32.keras", safe_mode=False).predict(Xae[test_mask][..., None], verbose=0)
    ae_float_err = np.mean((Xae[test_mask][..., None] - ae_float) ** 2, axis=(1, 2, 3))
    test_records = records.loc[test_mask].reset_index(drop=True)
    host_validation = {
        "cnn": {"mismatch_count": int(np.sum(cnn_float != q_c_pred)),
                "max_abs_positive_score_error": float(np.max(np.abs(cnn_float_probs[:, 1] - q_c_score))),
                "mismatches": [{"sample_id": str(test_records.iloc[i].sample_id), "float_prediction": int(cnn_float[i]),
                                "int8_prediction": int(q_c_pred[i]), "float_score": float(cnn_float_probs[i, 1]),
                                "int8_score": float(q_c_score[i])} for i in np.flatnonzero(cnn_float != q_c_pred)]},
        "autoencoder": {"mismatch_count": int(np.sum((ae_float_err >= threshold) != q_a_pred)),
                        "max_abs_reconstruction_error": float(np.max(np.abs(ae_float_err - q_a_err))),
                        "mismatches": [{"sample_id": str(test_records.iloc[i].sample_id),
                                        "float_error": float(ae_float_err[i]), "int8_error": float(q_a_err[i])}
                                       for i in np.flatnonzero((ae_float_err >= threshold) != q_a_pred)]},
        "scope": "TensorFlow Lite interpreter on host; does not prove physical ESP32 latency or RAM",
    }
    write_json(REPORTS / "host_validation.json", host_validation)
    q_metrics = {
        "cnn": classification_metrics(y[test_mask], q_c_pred, q_c_score),
        "autoencoder": classification_metrics(y[test_mask], q_a_pred, q_a_err),
        "equivalence": {"cnn_prediction_mismatch_count": int(np.sum(cnn_float != q_c_pred)),
                        "autoencoder_prediction_mismatch_count": int(np.sum((ae_float_err >= threshold) != q_a_pred)),
                        "test_samples": int(test_mask.sum())},
        "models": {"cnn_int8_bytes": (ART / "cnn_int8.tflite").stat().st_size,
                   "autoencoder_int8_bytes": (ART / "autoencoder_int8.tflite").stat().st_size,
                   "cnn_parameters": int(cnn.count_params()), "autoencoder_parameters": int(ae.count_params())},
        "tflite_tensors": {"cnn": q_c_info, "autoencoder": q_a_info},
    }
    save_predictions(REPORTS / "cnn_int8_predictions.csv", records, y[test_mask], q_c_pred, q_c_score)
    save_predictions(REPORTS / "autoencoder_int8_predictions.csv", records, y[test_mask], q_a_pred, q_a_err, threshold)
    plot_report("CNN_INT8", y[test_mask], q_c_pred, q_c_score)
    plot_report("AUTOENCODER_INT8", y[test_mask], q_a_pred, q_a_err, threshold)
    write_json(REPORTS / "int8_metrics.json", q_metrics)
    artifacts = {}
    for path in sorted(ART.glob("*")):
        if path.is_file(): artifacts[str(path.relative_to(RUN))] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    write_json(RUN / "manifest.json", {
        "run_id": "urbansound8k", "dataset": DATASET_HANDLE, "label_names": CLASS_NAMES,
        "fold_protocol": {"train": list(range(1, 9)), "validation": [9], "test": [10], "reshuffled": False},
        "mfcc_contract": {"sample_rate_hz": SAMPLE_RATE, "duration_seconds": DURATION_SECONDS,
                          "n_fft": N_FFT, "hop_length": HOP_LENGTH, "n_mfcc": N_MFCC,
                          "frames": EXPECTED_FRAMES, "input_shape": [20, 199, 1]},
        "artifacts": artifacts, "int8_metrics": q_metrics, "created_at_unix": time.time(),
    })
    print(json.dumps(q_metrics, ensure_ascii=False, indent=2))
    write_firmware_header()


def c_literal(value: float) -> str:
    s = f"{float(value):.9g}"
    return s if any(x in s for x in ".eE") else s + ".0"


def write_firmware_header() -> None:
    """Generate a header for the separately selected CNN/AE ESP32 builds."""
    targets = [RUN / "firmware" / "model_data.h", ROOT.parent / "Implementacao_ESP32" / "firmware" / "UrbanSoundLive" / "model_data.h"]
    cnn_blob = (ART / "cnn_int8.tflite").read_bytes(); ae_blob = (ART / "autoencoder_int8.tflite").read_bytes()
    cpre = np.load(ART / "cnn_preprocessing.npz"); apre = np.load(ART / "autoencoder_preprocessing.npz")
    def arr(name, values): return f"constexpr float {name}[20] = {{" + ",".join(c_literal(v) for v in values) + "};"
    def blob(data): return "alignas(16) const unsigned char kModel[] = {\n" + "\n".join(",".join(f"0x{x:02x}" for x in data[i:i+16]) + "," for i in range(0, len(data), 16)) + "\n};"
    sections = []
    for index, (kind, data, pre) in enumerate([("autoencoder", ae_blob, apre), ("cnn", cnn_blob, cpre)]):
        sections.append("#if TCC_MODEL_AE" if index == 0 else "#else")
        sections += [f'constexpr char kApproach[] = "{kind}";', f'constexpr char kModelId[] = "{sha256_bytes(data)}";',
                     f'constexpr char kPreprocessingId[] = "{sha256_file(ART / ("autoencoder_preprocessing.npz" if kind == "autoencoder" else "cnn_preprocessing.npz"))}";',
                     f"constexpr float kThreshold = {c_literal(float(pre['threshold'])) if 'threshold' in pre.files else '0.0'}f;",
                     arr("kMean", pre["mean"]), arr("kScale", pre["scale"]), blob(data)]
    text = "// Gerado por urbansound8k_pipeline.py; selecione CNN ou autoencoder, um por vez.\n#pragma once\n#include <cstddef>\n#include \"selection.h\"\nconstexpr char kTrainingRunId[] = \"urbansound8k\";\nconstexpr char kDatasetId[] = \"UrbanSound8K\";\n" + "\n".join(sections) + "\n#endif\nconstexpr size_t kModelSize = sizeof(kModel);\nconstexpr size_t kFeatureCount = 3980;\nconstexpr size_t kArenaBytes = TCC_MODEL_AE ? 256*1024 : 192*1024;\n"
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True); target.write_text(text)
    print(f"Header firmware gerado: {targets[0]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["download", "prepare", "train", "train_ae", "quantize", "all", "export"])
    a = p.parse_args()
    if a.stage == "download": print(locate_dataset())
    elif a.stage == "prepare": prepare()
    elif a.stage == "train": train()
    elif a.stage == "train_ae": train_autoencoder_only()
    elif a.stage == "quantize": quantize()
    elif a.stage == "export": write_firmware_header()
    else: prepare(); train(); quantize()


if __name__ == "__main__":
    main()
