#!/usr/bin/env python3
"""Benchmark the external T-B5 artifact on saved Pi Runtime Thermal NPZ."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.thermal.t_c_pi_candidate import (
    EXPECTED_MODEL_SHA256,
    ORIENTATION_CONTRACT,
    PHYSICAL_UNIT_CONTRACT,
    ThermalTCCandidate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run non-production Thermal T-C saved-frame Pi benchmark"
    )
    parser.add_argument("--model", required=True, help="External FULL_INT8 artifact")
    parser.add_argument("--input-npz", action="append", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--orientation-contract", required=True)
    parser.add_argument("--physical-unit-contract", required=True)
    return parser.parse_args()


def load_frames(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as payload:
            required = {"frames", "timestamps", "frame_sequences"}
            missing = required - set(payload.files)
            if missing:
                raise ValueError(f"{path}: missing keys {sorted(missing)}")
            frames = payload["frames"]
            timestamps = payload["timestamps"]
            sequences = payload["frame_sequences"]
            if frames.dtype != np.uint16 or frames.ndim != 3 or frames.shape[1:] != (62, 80):
                raise ValueError(f"{path}: frames must be uint16 (N,62,80)")
            if timestamps.ndim != 1 or not np.all(np.isfinite(timestamps)) or np.any(timestamps < 0):
                raise ValueError(f"{path}: timestamps must be finite non-negative vector")
            if sequences.ndim != 1 or not np.issubdtype(sequences.dtype, np.integer):
                raise ValueError(f"{path}: frame_sequences must be integer vector")
            if np.any(sequences < 0) or np.any(sequences > 0xFFFFFFFF):
                raise ValueError(f"{path}: frame_sequences must fit uint32")
            if len(frames) != len(timestamps) or len(frames) != len(sequences):
                raise ValueError(f"{path}: inconsistent NPZ array lengths")
            for index, frame in enumerate(frames):
                rows.append({
                    "source_file": path.as_posix(),
                    "frame_index": index,
                    "timestamp": float(timestamps[index]),
                    "frame_sequence": int(sequences[index]),
                    "frame": np.array(frame, copy=True),
                })
    if not rows:
        raise ValueError("no Thermal frames loaded")
    return rows


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.orientation_contract != ORIENTATION_CONTRACT:
        raise ValueError("orientation contract is not approved")
    if args.physical_unit_contract != PHYSICAL_UNIT_CONTRACT:
        raise ValueError("physical-unit contract is not approved")
    if args.warmup < 0 or args.repeat < 1:
        raise ValueError("warmup/repeat values are invalid")
    frames = load_frames([Path(value).resolve() for value in args.input_npz])
    model = ThermalTCCandidate(
        model_path=args.model,
        orientation_contract=args.orientation_contract,
        physical_unit_contract=args.physical_unit_contract,
    )
    for _ in range(args.warmup):
        model.predict(frames[0]["frame"])

    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    before = resource_snapshot()
    records: list[dict[str, Any]] = []
    for repetition in range(args.repeat):
        for item in frames:
            base = {key: item[key] for key in (
                "source_file", "frame_index", "timestamp", "frame_sequence"
            )}
            try:
                prediction = model.predict(item["frame"])
                records.append({
                    **base,
                    "repetition": repetition,
                    "valid": True,
                    "error": None,
                    "class_name": prediction.class_name,
                    "confidence": prediction.confidence,
                    "latency_ms": prediction.latency_ms,
                    "low_saturation_ratio": prediction.metadata["input_low_saturation_ratio"],
                    "high_saturation_ratio": prediction.metadata["input_high_saturation_ratio"],
                })
            except Exception as error:
                records.append({
                    **base,
                    "repetition": repetition,
                    "valid": False,
                    "error": f"{type(error).__name__}: {error}",
                    "class_name": None,
                    "confidence": None,
                    "latency_ms": None,
                    "low_saturation_ratio": None,
                    "high_saturation_ratio": None,
                })
    cpu_seconds = time.process_time() - cpu_started
    wall_seconds = time.perf_counter() - wall_started
    after = resource_snapshot()
    valid = [row for row in records if row["valid"]]
    latency = np.asarray([row["latency_ms"] for row in valid], dtype=np.float64)
    low = np.asarray([row["low_saturation_ratio"] for row in valid], dtype=np.float64)
    high = np.asarray([row["high_saturation_ratio"] for row in valid], dtype=np.float64)
    return {
        "schema": "safenest.thermal.t_c.pi_saved_frame_benchmark.v1",
        "status": "EXECUTED_SAVED_FRAME_DIAGNOSTIC",
        "production_selected": False,
        "live_sensor_execution": False,
        "end_to_end_latency_measured": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_sha256": EXPECTED_MODEL_SHA256,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version,
            "cpu_count": os.cpu_count(),
            "interpreter_type": type(model.interpreter).__name__,
        },
        "source_frame_count": len(frames),
        "measurement_count": len(records),
        "valid_count": len(valid),
        "invalid_count": len(records) - len(valid),
        "invalid_rate": (len(records) - len(valid)) / len(records),
        "transport_drop_rate": None,
        "latency_ms": percentiles(latency),
        "input_low_saturation_ratio": percentiles(low),
        "input_high_saturation_ratio": percentiles(high),
        "resource": {
            "before": before,
            "after": after,
            "wall_seconds": wall_seconds,
            "process_cpu_seconds": cpu_seconds,
            "process_cpu_percent_of_one_core": (
                100.0 * cpu_seconds / wall_seconds if wall_seconds > 0 else None
            ),
        },
        "records": records,
        "limitations": [
            "saved Runtime NPZ replay, not live sensor E2E",
            "transport drop rate requires live receiver counters",
            "HUMAN_FALL is a LYING-derived posture proxy",
        ],
    }


def percentiles(values: np.ndarray) -> dict[str, float] | None:
    if not len(values):
        return None
    return {
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "maximum": float(values.max()),
    }


def resource_snapshot() -> dict[str, float | int | None]:
    rss = None
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1])
                break
    temperature = None
    thermal = Path("/sys/class/thermal/thermal_zone0/temp")
    if thermal.is_file():
        temperature = float(thermal.read_text(encoding="utf-8").strip()) / 1000.0
    return {"process_rss_kb": rss, "soc_temperature_c": temperature}


def write_outputs(result: dict[str, Any], json_path: Path, csv_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fields = [
        "source_file", "frame_index", "timestamp", "frame_sequence", "repetition",
        "valid", "error", "class_name", "confidence", "latency_ms",
        "low_saturation_ratio", "high_saturation_ratio",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["records"])


def main() -> int:
    args = parse_args()
    result = benchmark(args)
    write_outputs(result, Path(args.output_json), Path(args.output_csv))
    print(json.dumps({key: result[key] for key in (
        "status", "measurement_count", "valid_count", "invalid_count", "latency_ms"
    )}, ensure_ascii=False, indent=2))
    return 0 if result["invalid_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
