from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from datasets.thermal.t_c_pi_candidate import (
    EXPECTED_INPUT_SCALE,
    EXPECTED_INPUT_SHAPE,
    EXPECTED_INPUT_ZERO_POINT,
    EXPECTED_OUTPUT_SCALE,
    EXPECTED_OUTPUT_SHAPE,
    EXPECTED_OUTPUT_ZERO_POINT,
    ORIENTATION_CONTRACT,
    PHYSICAL_UNIT_CONTRACT,
    ThermalTCCandidate,
    ThermalTCContractError,
    prepare_raw_frame,
    validate_tracked_locks,
    verify_external_artifact,
)
from scripts.run_thermal_t_c_pi_benchmark import load_frames
from scripts.validate_thermal_t_c0_readiness import validate_evidence


class FakeInterpreter:
    def __init__(self) -> None:
        self.input_tensor = None

    def allocate_tensors(self) -> None:
        pass

    def get_input_details(self):
        return [{
            "index": 0,
            "shape": np.asarray(EXPECTED_INPUT_SHAPE),
            "dtype": np.int8,
            "quantization": (EXPECTED_INPUT_SCALE, EXPECTED_INPUT_ZERO_POINT),
        }]

    def get_output_details(self):
        return [{
            "index": 1,
            "shape": np.asarray(EXPECTED_OUTPUT_SHAPE),
            "dtype": np.int8,
            "quantization": (EXPECTED_OUTPUT_SCALE, EXPECTED_OUTPUT_ZERO_POINT),
        }]

    def set_tensor(self, index, value) -> None:
        self.input_tensor = np.asarray(value).copy()

    def invoke(self) -> None:
        if self.input_tensor is None:
            raise AssertionError("input missing")

    def get_tensor(self, index):
        return np.asarray([[-128, -128, 127]], dtype=np.int8)


class ThermalTCPiCandidateTests(unittest.TestCase):
    def model(self, *, unit=PHYSICAL_UNIT_CONTRACT, orientation=ORIENTATION_CONTRACT):
        fake = FakeInterpreter()
        model = ThermalTCCandidate(
            model_path="external_candidate.tflite",
            physical_unit_contract=unit,
            orientation_contract=orientation,
            artifact_verifier=lambda _path: None,
            interpreter_factory=lambda _path: fake,
        )
        return model, fake

    def test_tracked_t_b4_t_b5_locks_are_consistent(self) -> None:
        result = validate_tracked_locks()
        self.assertEqual(result["status"], "TRACKED_LOCKS_VERIFIED")
        self.assertFalse(result["production_selected"])

    def test_p1_int8_prediction_emits_t_c_identity(self) -> None:
        model, fake = self.model()
        prediction = model.predict(np.full((62, 80), 2950, dtype=np.uint16))
        self.assertEqual(fake.input_tensor.shape, EXPECTED_INPUT_SHAPE)
        self.assertEqual(prediction.class_name, "HUMAN_FALL")
        self.assertEqual(prediction.metadata["runtime_role"], "T_C_DIAGNOSTIC_ONLY")
        self.assertFalse(prediction.metadata["production_selected"])
        self.assertEqual(
            prediction.metadata["human_fall_semantic"],
            "LYING_DERIVED_POSTURE_PROXY",
        )

    def test_unit_orientation_and_invalid_pixel_are_fail_closed(self) -> None:
        with self.assertRaisesRegex(ThermalTCContractError, "PHYSICAL_UNIT"):
            prepare_raw_frame(
                np.full((62, 80), 2950, dtype=np.uint16),
                physical_unit_contract=None,
                orientation_contract=ORIENTATION_CONTRACT,
            )
        with self.assertRaisesRegex(ThermalTCContractError, "ORIENTATION"):
            prepare_raw_frame(
                np.full((62, 80), 2950, dtype=np.uint16),
                physical_unit_contract=PHYSICAL_UNIT_CONTRACT,
                orientation_contract=None,
            )
        frame = np.full((62, 80), 2950, dtype=np.uint16)
        frame[0, 0] = 0xFFFF
        model, fake = self.model()
        with self.assertRaisesRegex(ThermalTCContractError, "0XFFFF"):
            model.predict(frame)
        self.assertIsNone(fake.input_tensor)

    def test_external_artifact_mismatch_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.tflite"
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(ThermalTCContractError, "size mismatch"):
                verify_external_artifact(path)

    def test_runtime_npz_contract_loads_and_rejects_nonfinite_time(self) -> None:
        with TemporaryDirectory() as directory:
            good = Path(directory) / "good.npz"
            np.savez(
                good,
                frames=np.full((2, 62, 80), 2950, dtype=np.uint16),
                timestamps=np.asarray([100.0, 100.1], dtype=np.float64),
                frame_sequences=np.asarray([1, 2], dtype=np.uint32),
            )
            self.assertEqual(len(load_frames([good])), 2)
            bad = Path(directory) / "bad.npz"
            np.savez(
                bad,
                frames=np.full((1, 62, 80), 2950, dtype=np.uint16),
                timestamps=np.asarray([np.nan], dtype=np.float64),
                frame_sequences=np.asarray([1], dtype=np.uint32),
            )
            with self.assertRaisesRegex(ValueError, "finite"):
                load_frames([bad])

    def test_t_c0_compact_handoff_bundle_passes(self) -> None:
        evidence = (
            Path(__file__).resolve().parents[1]
            / "datasets"
            / "thermal"
            / "manifests"
            / "T-C0_pi_production_readiness_handoff"
        )
        self.assertEqual(
            validate_evidence(evidence)["evidence_validation"],
            "PASS",
        )

    def test_t_c0_validator_rejects_production_overclaim(self) -> None:
        source = (
            Path(__file__).resolve().parents[1]
            / "datasets"
            / "thermal"
            / "manifests"
            / "T-C0_pi_production_readiness_handoff"
        )
        with TemporaryDirectory() as directory:
            target = Path(directory)
            for path in source.iterdir():
                if path.is_file():
                    (target / path.name).write_bytes(path.read_bytes())
            readiness = json.loads(
                (target / "readiness_checklist.json").read_text(encoding="utf-8")
            )
            readiness["classification"] = "PASS"
            (target / "readiness_checklist.json").write_text(
                json.dumps(readiness), encoding="utf-8"
            )
            result = validate_evidence(target, check_checksums=False)
        self.assertTrue(any(item["code"] == "READINESS_OVERCLAIM" for item in result["errors"]))


if __name__ == "__main__":
    unittest.main()
