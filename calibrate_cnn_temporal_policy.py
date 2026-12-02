"""Evaluate temporal decision policies on the completed physical CNN run.

This is a host-side calibration artifact. It does not change the model or the
raw ESP32 events; it only compares how three consecutive windows should be
combined into a clip-level decision.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "runs" / "urbansound8k" / "physical_tests" / "definitive_cnn_2m5m_20261109"
DB = ROOT / "runs" / "urbansound8k" / "runtime" / "results.sqlite"
OUT = ROOT / "runs" / "urbansound8k" / "physical_tests" / "temporal_policy_calibration_v1"
BOOT_IDS = [
    "5dca27fe6979baff6cbf26bd9d5b103d",
    "9e52c3f4afe106f7023cd2524f215982",
]


def metric(y: np.ndarray, p: np.ndarray) -> dict:
    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    return {
        "n": int(len(y)), "accuracy": float((p == y).mean()),
        "sensitivity_sirene": sensitivity, "specificity_sons_urbanos": specificity,
        "precision_sirene": precision, "f1_sirene": f1,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def main() -> None:
    con = sqlite3.connect(DB)
    events = []
    for boot_id in BOOT_IDS:
        events.extend(json.loads(row[0]) for row in con.execute(
            "SELECT raw_json FROM events WHERE json_extract(raw_json, '$.boot_id')=? ORDER BY seq",
            (boot_id,),
        ))
    con.close()
    plans = []
    for phase in ("2m", "5m"):
        plans.extend(json.loads((PROTOCOL / f"definitive_{phase}_plan.json").read_text(encoding="utf-8")))
    if len(events) != len(plans) * 3:
        raise RuntimeError(f"Esperados {len(plans) * 3} eventos, recebidos {len(events)}")

    rows = []
    for index, plan in enumerate(plans):
        scores = [float(event["score"]) for event in events[index * 3:(index + 1) * 3]]
        rows.append({"trial": int(plan["trial"]), "distance_m": float(plan["distance_m"]),
                     "expected": int(plan["expected"]), "scores": scores})
    y = np.asarray([row["expected"] for row in rows], dtype=np.int32)
    policies = []
    for low in (0.164063, 0.25, 0.35, 0.50):
        for high in (0.65, 0.80, 0.90):
            decisions = np.asarray([
                int(max(row["scores"]) >= high or sum(score >= low for score in row["scores"]) >= 2)
                for row in rows
            ], dtype=np.int32)
            policies.append({
                "policy": "high_score_or_two_of_three_low",
                "low_threshold": low, "high_threshold": high,
                "metrics": metric(y, decisions),
            })
    for threshold in (0.164063, 0.25, 0.35, 0.50, 0.65, 0.80, 0.90):
        for required in (1, 2, 3):
            decisions = np.asarray([
                int(sum(score >= threshold for score in row["scores"]) >= required)
                for row in rows
            ], dtype=np.int32)
            policies.append({
                "policy": f"{required}_of_3",
                "threshold": threshold,
                "metrics": metric(y, decisions),
            })
    policies.sort(key=lambda item: (
        item["metrics"]["specificity_sons_urbanos"] >= 0.60,
        item["metrics"]["f1_sirene"],
        item["metrics"]["accuracy"],
        item["metrics"]["sensitivity_sirene"],
    ), reverse=True)
    selected = policies[0]
    report = {
        "run_id": "urbansound8k-cnn-temporal-policy-calibration-v1",
        "source": "definitive_cnn_2m5m_20261109",
        "purpose": "host-side comparison of clip-level temporal rules; no raw event was modified",
        "selected_candidate": selected,
        "candidates": policies,
        "warning": "The same 30 physical trials were used for exploration only. A new independent acoustic set is required before claiming final generalization.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT / "report.json"), "selected_candidate": selected}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
