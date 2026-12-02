"""Generate the ESP32-S3 CNN header for the equal-class retraining run."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "urbansound8k" / "retrained_equal_cnn_v1"
ART = RUN / "artifacts"
OUT = RUN / "firmware" / "UrbanSoundLive" / "model_data.h"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def c_float(value: float) -> str:
    text = f"{float(value):.9g}"
    return text if any(character in text for character in ".eE") else text + ".0"


def array_line(name: str, values: np.ndarray) -> str:
    return "constexpr float " + name + "[20] = {" + ",".join(c_float(value) for value in values) + "};"


def main() -> None:
    model_path = ART / "cnn_int8.tflite"
    preprocessing_path = ART / "cnn_preprocessing.npz"
    model = model_path.read_bytes()
    preprocessing = np.load(preprocessing_path)
    threshold = float(preprocessing["threshold"])
    lines = [
        "// Generated from retrained_equal_cnn_v1; CNN only.",
        "#pragma once",
        "#include <cstddef>",
        '#include "selection.h"',
        'constexpr char kTrainingRunId[] = "urbansound8k-retrained-equal-cnn-v1";',
        'constexpr char kDatasetId[] = "UrbanSound8K";',
        'constexpr char kApproach[] = "cnn";',
        f'constexpr char kModelId[] = "{digest(model)}";',
        f'constexpr char kPreprocessingId[] = "{digest(preprocessing_path.read_bytes())}";',
        f"constexpr float kThreshold = {c_float(threshold)}f;",
        "constexpr bool kUseCmn = false;",
        array_line("kMean", preprocessing["mean"]),
        array_line("kScale", preprocessing["scale"]),
        "alignas(16) const unsigned char kModel[] = {",
    ]
    lines.extend(
        ",".join(f"0x{byte:02x}" for byte in model[offset : offset + 16]) + ","
        for offset in range(0, len(model), 16)
    )
    lines.extend([
        "};",
        "constexpr size_t kModelSize = sizeof(kModel);",
        "constexpr size_t kFeatureCount = 3980;",
        "constexpr size_t kArenaBytes = 192*1024;",
    ])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"generated={OUT}")
    print(f"model_id={digest(model)}")
    print(f"preprocessing_id={digest(preprocessing_path.read_bytes())}")
    print(f"model_bytes={len(model)}")
    print(f"threshold={threshold}")


if __name__ == "__main__":
    main()
