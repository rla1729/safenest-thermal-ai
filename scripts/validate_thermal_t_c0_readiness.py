#!/usr/bin/env python3
"""Validate the compact Thermal T-C0 production-readiness handoff bundle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Final


REQUIRED_FILES: Final = {
    "command_results.json",
    "proposed_acceptance_criteria.json",
    "quantization_audit_summary.json",
    "raspberry_pi_benchmark.csv",
    "raspberry_pi_benchmark.json",
    "readiness_checklist.json",
    "scenario_evidence.csv",
    "team_integration_handoff.json",
}


def validate_evidence(
    evidence_dir: str | Path,
    *,
    check_checksums: bool = True,
) -> dict[str, Any]:
    root = Path(evidence_dir).resolve()
    errors: list[dict[str, str]] = []
    missing = sorted(name for name in REQUIRED_FILES if not (root / name).is_file())
    if missing:
        errors.append({"code": "REQUIRED_FILE_MISSING", "detail": ",".join(missing)})
        return _result(errors)

    readiness = _read_json(root / "readiness_checklist.json")
    quant = _read_json(root / "quantization_audit_summary.json")
    criteria = _read_json(root / "proposed_acceptance_criteria.json")
    benchmark = _read_json(root / "raspberry_pi_benchmark.json")
    handoff = _read_json(root / "team_integration_handoff.json")

    if (
        readiness.get("classification") != "BLOCKED"
        or readiness.get("production_default_change_allowed") is not False
    ):
        errors.append({"code": "READINESS_OVERCLAIM", "detail": "must remain BLOCKED"})
    if (
        quant.get("status") != "INT8_QUANTIZATION_REVIEW_REQUIRED"
        or quant.get("accuracy_claim_allowed") is not False
    ):
        errors.append({"code": "QUANTIZATION_OVERCLAIM", "detail": "review gate changed"})
    if (
        criteria.get("status") != "PROPOSED_NOT_APPROVED"
        or criteria.get("must_not_be_used_for_production_until_approved") is not True
    ):
        errors.append({"code": "CRITERIA_APPROVAL_INVALID", "detail": "criteria are not approved"})
    if benchmark.get("status") != "NOT_RUN_HARDWARE_REQUIRED":
        errors.append({"code": "PI_BENCHMARK_SCOPE_INVALID", "detail": "hardware result not present"})
    if (
        handoff.get("final_classification") != "BLOCKED"
        or handoff.get("human_fall_semantic")
        != "LYING_DERIVED_POSTURE_PROXY_NOT_TEMPORAL_FALL_EVENT"
    ):
        errors.append({"code": "HANDOFF_OVERCLAIM", "detail": "semantic or status changed"})

    with (root / "scenario_evidence.csv").open(encoding="utf-8", newline="") as handle:
        scenarios = list(csv.DictReader(handle))
    if len(scenarios) != 8 or {row.get("scenario_id") for row in scenarios} != {
        f"{index:02d}" for index in range(1, 9)
    }:
        errors.append({"code": "SCENARIO_REGISTRY_INVALID", "detail": "exactly 8 scenarios required"})
    if any(row.get("team_pi_hil_status") != "NOT_RUN" for row in scenarios):
        errors.append({"code": "SCENARIO_HIL_OVERCLAIM", "detail": "Pi HIL was not run"})

    if check_checksums:
        errors.extend(_checksum_errors(root))
    return _result(errors)


def _checksum_errors(root: Path) -> list[dict[str, str]]:
    path = root / "checksums.sha256"
    if not path.is_file():
        return [{"code": "CHECKSUM_FILE_MISSING", "detail": str(path)}]
    observed: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        observed[name] = digest
    if set(observed) != REQUIRED_FILES:
        return [{"code": "CHECKSUM_COVERAGE_INVALID", "detail": "bundle coverage mismatch"}]
    errors: list[dict[str, str]] = []
    for name, expected in observed.items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            errors.append({"code": "CHECKSUM_MISMATCH", "detail": name})
    return errors


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _result(errors: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "schema": "safenest.thermal.t_c0.validation_result.v1",
        "evidence_validation": "PASS" if not errors else "FAIL",
        "classification": "BLOCKED",
        "production_default_change_allowed": False,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Thermal T-C0 readiness bundle")
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--output")
    parser.add_argument("--skip-checksums", action="store_true")
    args = parser.parse_args()
    result = validate_evidence(
        args.evidence_dir,
        check_checksums=not args.skip_checksums,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if result["evidence_validation"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
