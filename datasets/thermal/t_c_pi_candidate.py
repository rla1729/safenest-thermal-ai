"""Fail-closed T-C adapter for the externally stored Thermal T-B5 candidate.

This research-side adapter never selects a production model and never bundles
the TFLite binary. It verifies the tracked T-B4/T-B5 manifests, an external
artifact, the physical-unit/orientation evidence, P1 preprocessing, and the
INT8 tensor contract before diagnostic inference.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Final

import numpy as np

from datasets.thermal.label_semantics import RUNTIME_CLASS_MAP


REPO_ROOT: Final = Path(__file__).resolve().parents[2]
TB4_ROOT: Final = (
    REPO_ROOT
    / "datasets"
    / "thermal"
    / "manifests"
    / "T-B4_tflite_int8_equivalence"
)
TB5_ROOT: Final = (
    REPO_ROOT
    / "datasets"
    / "thermal"
    / "manifests"
    / "T-B5_robustness_latency_candidate_lock"
)

EXPECTED_MODEL_SHA256: Final = (
    "fa9730c29535477a3994c11e664474a0ca0116afaaa172889f47446ab2ac46be"
)
EXPECTED_MODEL_SIZE: Final = 318_280
EXPECTED_INPUT_SHAPE: Final = (1, 62, 80, 1)
EXPECTED_OUTPUT_SHAPE: Final = (1, 3)
EXPECTED_INPUT_SCALE: Final = 0.31791284680366516
EXPECTED_INPUT_ZERO_POINT: Final = -125
EXPECTED_OUTPUT_SCALE: Final = 0.00390625
EXPECTED_OUTPUT_ZERO_POINT: Final = -128
P1_PROFILE_ID: Final = "P1_TRAIN_FITTED_GLOBAL_ZSCORE"
PHYSICAL_UNIT_CONTRACT: Final = "MI48_UINT16_0P1_KELVIN"
ORIENTATION_CONTRACT: Final = "NATIVE_ROWS_62_COLS_80_MATCHES_TRAINING_CANONICAL"
PHYSICAL_CONVERSION: Final = "C = raw_uint16 / 10.0 - 273.15"


class ThermalTCContractError(RuntimeError):
    """A T-C artifact, input, or interpreter violated a frozen contract."""


@dataclass(frozen=True)
class PreparedThermalFrame:
    quantized: np.ndarray
    celsius_minimum: float
    celsius_maximum: float
    low_saturation_count: int
    high_saturation_count: int

    @property
    def low_saturation_ratio(self) -> float:
        return self.low_saturation_count / (62 * 80)

    @property
    def high_saturation_ratio(self) -> float:
        return self.high_saturation_count / (62 * 80)


@dataclass(frozen=True)
class ThermalTCPrediction:
    class_index: int
    class_name: str
    confidence: float
    probabilities: tuple[float, ...]
    latency_ms: float
    metadata: dict[str, object]


def validate_tracked_locks(repo_root: str | Path = REPO_ROOT) -> dict[str, object]:
    root = Path(repo_root).resolve()
    tb4 = root / "datasets" / "thermal" / "manifests" / TB4_ROOT.name
    tb5 = root / "datasets" / "thermal" / "manifests" / TB5_ROOT.name
    p1 = _read_json(tb4 / "p1_lock.json")
    quant = _read_json(tb4 / "tensor_quantization_contract.json")
    lock = _read_json(tb5 / "candidate_lock.json")
    registry = _read_json(tb5 / "artifact_registry.json")

    if p1.get("profile_id") != P1_PROFILE_ID or p1.get("fit_role") != "TRAIN":
        raise ThermalTCContractError("P1 lock is not TRAIN-fitted canonical P1")
    if not math.isclose(float(p1.get("mean")), 22.769290618485442, abs_tol=1e-12):
        raise ThermalTCContractError("P1 mean lock mismatch")
    if not math.isclose(
        float(p1.get("effective_std")), 2.8684523405441222, abs_tol=1e-12
    ):
        raise ThermalTCContractError("P1 standard-deviation lock mismatch")
    if lock.get("selected_candidate_id") != "FULL_INT8":
        raise ThermalTCContractError("T-B5 selected candidate is not FULL_INT8")
    if lock.get("candidate_sha256") != EXPECTED_MODEL_SHA256:
        raise ThermalTCContractError("T-B5 model SHA lock mismatch")
    if lock.get("candidate_size_bytes") != EXPECTED_MODEL_SIZE:
        raise ThermalTCContractError("T-B5 model size lock mismatch")
    if lock.get("offline_only") is not True:
        raise ThermalTCContractError("T-B5 candidate is no longer offline-only")
    if lock.get("thermal44_deployment_validated") is not False:
        raise ThermalTCContractError("unexpected Thermal-44 deployment claim")

    artifact = next(
        (
            item
            for item in registry.get("artifacts", [])
            if item.get("candidate_id") == "FULL_INT8"
        ),
        None,
    )
    if not isinstance(artifact, dict):
        raise ThermalTCContractError("FULL_INT8 registry entry missing")
    if (
        artifact.get("sha256") != EXPECTED_MODEL_SHA256
        or artifact.get("size_bytes") != EXPECTED_MODEL_SIZE
        or artifact.get("eligible") is not True
    ):
        raise ThermalTCContractError("FULL_INT8 registry identity mismatch")

    _validate_tensor_document("input", quant.get("input"), EXPECTED_INPUT_SHAPE,
                              EXPECTED_INPUT_SCALE, EXPECTED_INPUT_ZERO_POINT)
    _validate_tensor_document("output", quant.get("output"), EXPECTED_OUTPUT_SHAPE,
                              EXPECTED_OUTPUT_SCALE, EXPECTED_OUTPUT_ZERO_POINT)
    if RUNTIME_CLASS_MAP != {0: "NOT_HUMAN", 1: "HUMAN_NORMAL", 2: "HUMAN_FALL"}:
        raise ThermalTCContractError("runtime class map mismatch")
    return {
        "status": "TRACKED_LOCKS_VERIFIED",
        "model_sha256": EXPECTED_MODEL_SHA256,
        "model_size_bytes": EXPECTED_MODEL_SIZE,
        "p1_profile": P1_PROFILE_ID,
        "production_selected": False,
        "thermal44_deployment_validated": False,
    }


def verify_external_artifact(path: str | Path) -> dict[str, object]:
    artifact = Path(path).resolve()
    if not artifact.is_file():
        raise ThermalTCContractError(f"external T-B5 artifact missing: {artifact}")
    size = artifact.stat().st_size
    if size != EXPECTED_MODEL_SIZE:
        raise ThermalTCContractError(
            f"external T-B5 size mismatch: {size} != {EXPECTED_MODEL_SIZE}"
        )
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if digest != EXPECTED_MODEL_SHA256:
        raise ThermalTCContractError(
            f"external T-B5 SHA mismatch: {digest} != {EXPECTED_MODEL_SHA256}"
        )
    return {"path": str(artifact), "size_bytes": size, "sha256": digest}


def prepare_raw_frame(
    raw_frame: object,
    *,
    physical_unit_contract: str | None,
    orientation_contract: str | None,
    repo_root: str | Path = REPO_ROOT,
) -> PreparedThermalFrame:
    validate_tracked_locks(repo_root)
    if physical_unit_contract != PHYSICAL_UNIT_CONTRACT:
        raise ThermalTCContractError("THERMAL_PHYSICAL_UNIT_NOT_VERIFIED")
    if orientation_contract != ORIENTATION_CONTRACT:
        raise ThermalTCContractError("THERMAL_ORIENTATION_NOT_VERIFIED")
    raw = np.asarray(raw_frame)
    if raw.shape != (62, 80):
        raise ThermalTCContractError(f"raw frame shape must be (62,80), got {raw.shape}")
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise ThermalTCContractError("raw frame must contain numeric uint16 words")
    if not np.all(np.isfinite(raw)):
        raise ThermalTCContractError("raw frame contains non-finite values")
    if np.any(raw < 0) or np.any(raw > 0xFFFF) or not np.all(raw == np.rint(raw)):
        raise ThermalTCContractError("raw frame values are outside uint16 integer contract")
    raw_u16 = raw.astype(np.uint16)
    if np.any(raw_u16 == np.uint16(0xFFFF)):
        raise ThermalTCContractError("THERMAL_INVALID_PIXEL_SENTINEL_0XFFFF")

    p1 = _read_json(
        Path(repo_root).resolve()
        / "datasets"
        / "thermal"
        / "manifests"
        / TB4_ROOT.name
        / "p1_lock.json"
    )
    celsius = raw_u16.astype(np.float64) / 10.0 - 273.15
    zscore = (celsius - float(p1["mean"])) / float(p1["effective_std"])
    prequant = np.rint(zscore / EXPECTED_INPUT_SCALE + EXPECTED_INPUT_ZERO_POINT)
    low = int(np.count_nonzero(prequant < -128))
    high = int(np.count_nonzero(prequant > 127))
    quantized = np.clip(prequant, -128, 127).astype(np.int8)[None, ..., None]
    return PreparedThermalFrame(
        quantized=quantized,
        celsius_minimum=float(celsius.min()),
        celsius_maximum=float(celsius.max()),
        low_saturation_count=low,
        high_saturation_count=high,
    )


class ThermalTCCandidate:
    """External T-B5 candidate for T-C diagnostic execution only."""

    def __init__(
        self,
        *,
        model_path: str | Path,
        physical_unit_contract: str | None,
        orientation_contract: str | None,
        repo_root: str | Path = REPO_ROOT,
        interpreter_factory: Callable[[Path], object] | None = None,
        artifact_verifier: Callable[[Path], object] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.model_path = Path(model_path).resolve()
        self.physical_unit_contract = physical_unit_contract
        self.orientation_contract = orientation_contract
        validate_tracked_locks(self.repo_root)
        (artifact_verifier or verify_external_artifact)(self.model_path)
        if physical_unit_contract != PHYSICAL_UNIT_CONTRACT:
            raise ThermalTCContractError("THERMAL_PHYSICAL_UNIT_NOT_VERIFIED")
        if orientation_contract != ORIENTATION_CONTRACT:
            raise ThermalTCContractError("THERMAL_ORIENTATION_NOT_VERIFIED")
        self.interpreter = (interpreter_factory or _make_interpreter)(self.model_path)
        allocate = getattr(self.interpreter, "allocate_tensors", None)
        if callable(allocate):
            allocate()
        self.input_info = self.interpreter.get_input_details()[0]
        self.output_info = self.interpreter.get_output_details()[0]
        _validate_interpreter_tensor("input", self.input_info, EXPECTED_INPUT_SHAPE,
                                     EXPECTED_INPUT_SCALE, EXPECTED_INPUT_ZERO_POINT)
        _validate_interpreter_tensor("output", self.output_info, EXPECTED_OUTPUT_SHAPE,
                                     EXPECTED_OUTPUT_SCALE, EXPECTED_OUTPUT_ZERO_POINT)

    def predict(self, raw_frame: object) -> ThermalTCPrediction:
        prepared = prepare_raw_frame(
            raw_frame,
            physical_unit_contract=self.physical_unit_contract,
            orientation_contract=self.orientation_contract,
            repo_root=self.repo_root,
        )
        started = time.perf_counter()
        self.interpreter.set_tensor(self.input_info["index"], prepared.quantized)
        self.interpreter.invoke()
        raw_output = np.asarray(self.interpreter.get_tensor(self.output_info["index"]))
        latency_ms = (time.perf_counter() - started) * 1000.0
        if raw_output.shape != EXPECTED_OUTPUT_SHAPE or raw_output.dtype != np.int8:
            raise ThermalTCContractError("T-B5 output tensor contract changed")
        values = (
            raw_output.astype(np.float64) - EXPECTED_OUTPUT_ZERO_POINT
        ) * EXPECTED_OUTPUT_SCALE
        values = np.clip(values.reshape(-1), 0.0, None)
        if not np.all(np.isfinite(values)) or float(values.sum()) <= 0:
            raise ThermalTCContractError("T-B5 output is invalid")
        probabilities = values / float(values.sum())
        class_index = int(np.argmax(probabilities))
        return ThermalTCPrediction(
            class_index=class_index,
            class_name=RUNTIME_CLASS_MAP[class_index],
            confidence=float(probabilities[class_index]),
            probabilities=tuple(float(value) for value in probabilities),
            latency_ms=float(latency_ms),
            metadata={
                "runtime_role": "T_C_DIAGNOSTIC_ONLY",
                "production_selected": False,
                "model_sha256": EXPECTED_MODEL_SHA256,
                "model_size_bytes": EXPECTED_MODEL_SIZE,
                "preprocessing_identity": P1_PROFILE_ID,
                "physical_unit_identity": PHYSICAL_UNIT_CONTRACT,
                "physical_conversion": PHYSICAL_CONVERSION,
                "orientation_identity": ORIENTATION_CONTRACT,
                "orientation_transform": "NONE",
                "validity": "VALID",
                "input_low_saturation_ratio": prepared.low_saturation_ratio,
                "input_high_saturation_ratio": prepared.high_saturation_ratio,
                "celsius_minimum": prepared.celsius_minimum,
                "celsius_maximum": prepared.celsius_maximum,
                "human_fall_semantic": "LYING_DERIVED_POSTURE_PROXY",
            },
        )


def _make_interpreter(model_path: Path) -> object:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            try:
                from tensorflow.lite.python.interpreter import Interpreter
            except ImportError as error:
                raise ThermalTCContractError(
                    "approved LiteRT/TFLite interpreter is unavailable"
                ) from error
    return Interpreter(model_path=str(model_path), num_threads=1)


def _validate_tensor_document(
    label: str,
    document: object,
    shape: tuple[int, ...],
    scale: float,
    zero_point: int,
) -> None:
    if not isinstance(document, dict):
        raise ThermalTCContractError(f"{label} quantization document missing")
    if tuple(document.get("shape", [])) != shape or document.get("dtype") != "int8":
        raise ThermalTCContractError(f"{label} dtype/shape lock mismatch")
    if not math.isclose(float(document.get("scale")), scale, abs_tol=1e-12):
        raise ThermalTCContractError(f"{label} scale lock mismatch")
    if int(document.get("zero_point")) != zero_point:
        raise ThermalTCContractError(f"{label} zero-point lock mismatch")


def _validate_interpreter_tensor(
    label: str,
    details: dict[str, Any],
    shape: tuple[int, ...],
    scale: float,
    zero_point: int,
) -> None:
    actual_shape = tuple(int(value) for value in details["shape"])
    actual_dtype = np.dtype(details["dtype"]).name
    actual_scale, actual_zero = _quantization(details)
    if actual_shape != shape or actual_dtype != "int8":
        raise ThermalTCContractError(f"{label} interpreter dtype/shape mismatch")
    if not math.isclose(actual_scale, scale, abs_tol=1e-12):
        raise ThermalTCContractError(f"{label} interpreter scale mismatch")
    if actual_zero != zero_point:
        raise ThermalTCContractError(f"{label} interpreter zero-point mismatch")


def _quantization(details: dict[str, Any]) -> tuple[float, int]:
    parameters = details.get("quantization_parameters") or {}
    scales = parameters.get("scales")
    zero_points = parameters.get("zero_points")
    if scales is not None and len(scales) == 1:
        return float(scales[0]), int(zero_points[0])
    scale, zero_point = details["quantization"]
    return float(scale), int(zero_point)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ThermalTCContractError(f"tracked lock missing: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ThermalTCContractError(f"tracked lock is not a JSON object: {path}")
    return document
