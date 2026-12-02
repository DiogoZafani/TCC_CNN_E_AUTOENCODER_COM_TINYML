"""Create a new Autoencoder deployment calibrated for the current speaker setup.

The model weights remain unchanged. The script selects a physical decision
threshold from a calibration run whose audio hashes are disjoint from the
reserved definitive test plan, then stages an isolated firmware copy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_RUN = ROOT / "runs" / "urbansound8k" / "retrained_autoencoder_v2"
DEFAULT_OUTPUT = ROOT / "runs" / "urbansound8k" / "retrained_autoencoder_v2_box_calibrated"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(labels: list[int], scores: list[float], threshold: float) -> dict:
    prediction = [int(score >= threshold) for score in scores]
    tn = sum(label == 0 and pred == 0 for label, pred in zip(labels, prediction))
    fp = sum(label == 0 and pred == 1 for label, pred in zip(labels, prediction))
    fn = sum(label == 1 and pred == 0 for label, pred in zip(labels, prediction))
    tp = sum(label == 1 and pred == 1 for label, pred in zip(labels, prediction))
    precision = tp / (tp + fp) if tp + fp else 0.0
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    return {
        "n": len(labels),
        "threshold": float(threshold),
        "accuracy": (tp + tn) / len(labels) if labels else 0.0,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def select_threshold(labels: list[int], scores: list[float]) -> tuple[float, dict]:
    urban = [score for label, score in zip(labels, scores) if label == 0]
    siren = [score for label, score in zip(labels, scores) if label == 1]
    if not urban or not siren:
        raise ValueError("A calibração precisa conter as duas classes.")
    max_urban = max(urban)
    min_siren = min(siren)
    if max_urban < min_siren:
        threshold = (max_urban + min_siren) / 2.0
        rule = "midpoint_between_max_urban_and_min_siren_when_calibration_separates_classes"
    else:
        candidates = []
        for candidate in sorted(set(scores)):
            report = metrics(labels, scores, candidate)
            if report["specificity"] >= 0.90:
                candidates.append((report["sensitivity"], report["f1"], report["specificity"], -candidate, candidate, report))
        if not candidates:
            raise ValueError("Nenhum limiar manteve especificidade mínima de 90%.")
        _, _, _, _, threshold, report = max(candidates)
        rule = "highest_sensitivity_with_specificity_at_least_0.90"
    return float(threshold), {"rule": rule, "metrics": metrics(labels, scores, threshold)}


def stage_firmware(output: Path, threshold: float) -> dict:
    source = SOURCE_RUN / "firmware" / "UrbanSoundLive_v2"
    destination = output / "firmware" / "UrbanSoundLive_box_calibrated"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    threshold_text = f"{threshold:.9g}"
    version = f"urbansound8k-autoencoder-v2-th{int(round(threshold * 1_000_000)):07d}-usb-marked-led16"
    model_data = destination / "model_data.h"
    text = model_data.read_text(encoding="utf-8")
    text = re.sub(r'constexpr char kTrainingRunId\[\] = "[^"]+";',
                  'constexpr char kTrainingRunId[] = "urbansound8k-retrained-autoencoder-v2-box-calibrated";', text)
    text = re.sub(r"constexpr float kThreshold = [^;]+;",
                  f"constexpr float kThreshold = {threshold_text}f;", text)
    model_data.write_text(text, encoding="utf-8")
    sketch = destination / "UrbanSoundLive_v2.ino"
    sketch_text = sketch.read_text(encoding="utf-8")
    sketch_text = sketch_text.replace("urbansound8k-autoencoder-v2-th0573251-usb-marked-led16", version)
    sketch_text = sketch_text.replace("urbansound8k-autoencoder-v2-th0573251-usb\"", version.replace("-marked-led16", "") + "\"")
    sketch.write_text(sketch_text, encoding="utf-8")
    return {
        "firmware_source": str(source),
        "firmware_staged": str(destination),
        "firmware_version": version,
        "model_sha256": sha256(SOURCE_RUN / "artifacts" / "autoencoder_int8.tflite"),
        "threshold": threshold,
        "model_data_sha256": sha256(model_data),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-run", type=Path, required=True)
    parser.add_argument("--reserved-test-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    calibration_run = args.calibration_run.resolve()
    output = args.output.resolve()
    rows = [json.loads(line) for line in (calibration_run / "trial_results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = [int(row["expected"]) for row in rows]
    scores = [float(row["mean_score"]) for row in rows]
    calibration_plan = read_json(calibration_run / "test_plan.json")
    reserved_plan = read_json(args.reserved_test_plan.resolve())
    calibration_hashes = {row.get("audio_sha256") for row in calibration_plan if row.get("audio_sha256")}
    reserved_hashes = {row.get("audio_sha256") for row in reserved_plan if row.get("audio_sha256")}
    overlap = sorted(calibration_hashes & reserved_hashes)
    if overlap:
        raise ValueError(f"A calibração reutilizou {len(overlap)} arquivo(s) do teste reservado.")
    threshold, selection = select_threshold(labels, scores)
    urban = [score for label, score in zip(labels, scores) if label == 0]
    siren = [score for label, score in zip(labels, scores) if label == 1]
    staged = stage_firmware(output, threshold)
    report = {
        "run_id": output.name,
        "source_model_run": SOURCE_RUN.name,
        "model_sha256": staged["model_sha256"],
        "calibration_run": str(calibration_run),
        "reserved_test_plan": str(args.reserved_test_plan.resolve()),
        "audio_hash_overlap_with_reserved_test": len(overlap),
        "samples": {"total": len(rows), "sirens": sum(label == 1 for label in labels), "urban_sounds": sum(label == 0 for label in labels)},
        "score_ranges": {
            "sirene": {"minimum": min(siren), "maximum": max(siren)},
            "sons_urbanos": {"minimum": min(urban), "maximum": max(urban)},
        },
        "selected_threshold": threshold,
        "selection": selection,
        "scope_note": "Calibração específica para a caixa de som, distância, volume e microfone desta bancada; não representa trânsito real.",
        "firmware": staged,
    }
    reports = output / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "physical_box_calibration.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
