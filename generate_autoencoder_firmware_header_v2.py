"""Generate a standalone ESP32-S3 header for the selected Autoencoder v2.

The deployment threshold comes from the INT8 calibration report, not from the
FLOAT32 model-selection threshold stored in the preprocessing archive.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "urbansound8k" / "retrained_autoencoder_v2"
ARTIFACTS = RUN / "artifacts"
REPORTS = RUN / "reports"
OUTPUT = RUN / "firmware" / "model_data.h"
ACOUSTIC_CALIBRATION = REPORTS / "acoustic_threshold_calibration.json"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def c_float(value: float) -> str:
    text = f"{float(value):.9g}"
    return text if any(character in text for character in ".eE") else text + ".0"


def array_line(name: str, values: np.ndarray) -> str:
    return (
        f"constexpr float {name}[20] = {{"
        + ",".join(c_float(value) for value in values)
        + "};"
    )


def main() -> None:
    model_path = ARTIFACTS / "autoencoder_int8.tflite"
    preprocessing_path = ARTIFACTS / "autoencoder_preprocessing.npz"
    metrics_path = REPORTS / "int8_metrics.json"
    model = model_path.read_bytes()
    preprocessing = np.load(preprocessing_path)
    metrics = json.loads(metrics_path.read_text())

    if not bool(preprocessing["use_cmn"]):
        raise RuntimeError("The selected artifact does not declare CMN.")
    expected_model_id = metrics["model_sha256"]
    if digest(model) != expected_model_id:
        raise RuntimeError("The TFLite model hash differs from the validation report.")
    threshold = float(metrics["deployment_threshold"])
    threshold_source = "reports/int8_metrics.json:deployment_threshold"
    if ACOUSTIC_CALIBRATION.exists():
        acoustic = json.loads(ACOUSTIC_CALIBRATION.read_text())
        if acoustic["model_sha256"] != expected_model_id:
            raise RuntimeError("The acoustic calibration belongs to a different model.")
        if acoustic.get("test_set_used_for_threshold_selection") is not False:
            raise RuntimeError("The acoustic threshold is not independent from the reserved test set.")
        threshold = float(acoustic["selected_threshold"])
        threshold_source = "reports/acoustic_threshold_calibration.json:selected_threshold"
    lines = [
        "// Generated from retrained_autoencoder_v2; Autoencoder only.",
        "#pragma once",
        "#include <cstddef>",
        "#include \"selection.h\"",
        'constexpr char kTrainingRunId[] = "urbansound8k-retrained-autoencoder-v2";',
        'constexpr char kDatasetId[] = "UrbanSound8K";',
        'constexpr char kApproach[] = "autoencoder";',
        f'constexpr char kModelId[] = "{digest(model)}";',
        f'constexpr char kPreprocessingId[] = "{digest(preprocessing_path.read_bytes())}";',
        f"constexpr float kThreshold = {c_float(threshold)}f;",
        "constexpr bool kUseCmn = true;",
        array_line("kMean", preprocessing["mean"]),
        array_line("kScale", preprocessing["scale"]),
        "alignas(16) const unsigned char kModel[] = {",
    ]
    lines.extend(
        ",".join(f"0x{byte:02x}" for byte in model[offset : offset + 16]) + ","
        for offset in range(0, len(model), 16)
    )
    lines.extend(
        [
            "};",
            "constexpr size_t kModelSize = sizeof(kModel);",
            "constexpr size_t kFeatureCount = 3980;",
            "constexpr size_t kArenaBytes = 256*1024;",
        ]
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n")
    print(f"generated={OUTPUT}")
    print(f"model_id={digest(model)}")
    print(f"model_bytes={len(model)}")
    print(f"threshold={threshold}")
    print(f"threshold_source={threshold_source}")


if __name__ == "__main__":
    main()
