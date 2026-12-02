"""Compare the UrbanSound8K Python MFCC contract with the firmware C++ implementation."""
from __future__ import annotations

import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import urbansound8k_pipeline as pipeline


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "urbansound8k"
REPORT = RUN / "reports" / "mfcc_cpp_validation.json"
BRIDGE = RUN / "mfcc_cpp_bridge.cpp"
DSP = ROOT.parent / "Implementacao_ESP32" / "firmware" / "MfccDiagnostics"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    records = pd.read_csv(RUN / "data" / "records.csv")
    indices = np.linspace(0, len(records) - 1, num=min(10, len(records)), dtype=int)
    with tempfile.TemporaryDirectory(prefix="urbansound8k-mfcc-") as temp:
        library = Path(temp) / "mfcc.dylib"
        command = [
            "clang++", "-std=c++17", "-O2", "-ffp-contract=off", "-fno-fast-math",
            "-dynamiclib", "-I" + str(DSP), str(BRIDGE), str(DSP / "mfcc_core.cpp"),
            "-o", str(library),
        ]
        subprocess.run(command, check=True, cwd=ROOT)
        function = ctypes.CDLL(str(library)).tcc_urbansound8k_mfcc
        float_ptr = ctypes.POINTER(ctypes.c_float)
        function.argtypes = [float_ptr, ctypes.c_size_t, float_ptr]
        function.restype = ctypes.c_int
        rows = []
        for index in indices:
            row = records.iloc[int(index)]
            audio_path = Path(row.audio_path)
            signal = np.ascontiguousarray(pipeline.fixed_audio(audio_path), dtype=np.float32)
            expected = pipeline.extract_mfcc(audio_path)
            actual = np.empty((20, 199), dtype=np.float32)
            status = function(
                signal.ctypes.data_as(float_ptr), signal.size,
                actual.ctypes.data_as(float_ptr),
            )
            if status != 0:
                raise RuntimeError(f"C++ MFCC rejeitou {row.sample_id}")
            delta = np.abs(actual - expected)
            rows.append({
                "sample_id": str(row.sample_id),
                "fold": int(row.fold),
                "max_abs_error": float(delta.max()),
                "mean_abs_error": float(delta.mean()),
                "within_tolerance": bool(np.all(delta <= 0.002 + 1e-5 * np.abs(expected))),
            })
    report = {
        "status": "passed_host_cpp_only" if all(r["within_tolerance"] for r in rows) else "failed",
        "sample_count": len(rows),
        "tolerance": {"absolute": 0.002, "relative": 1e-5},
        "max_abs_error": max(r["max_abs_error"] for r in rows),
        "rows": rows,
        "python_source": "urbansound8k_pipeline.fixed_audio/extract_mfcc",
        "cpp_source": "Implementacao_ESP32/firmware/MfccDiagnostics/mfcc_core.cpp",
        "cpp_source_sha256": sha256(DSP / "mfcc_core.cpp"),
        "tables_source_sha256": sha256(DSP / "generated" / "mfcc_tables.h"),
        "physical_device_tested": False,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "sample_count", "max_abs_error")}, indent=2))
    if report["status"] != "passed_host_cpp_only":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
