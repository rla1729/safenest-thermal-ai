# Thermal T-B5 Raspberry Pi 운영 준비도 인수인계

작성일: 2026-08-21 (KST)

개인 저장소 브랜치: `experiment/thermal-v1-contract-sync`

최종 운영 판정: **BLOCKED**

## 1. 목적과 저장소 경계

이 문서는 팀 통합 저장소에서 수행한 Thermal B5 Raspberry Pi 운영 준비도 검토를 개인 Thermal AI 저장소의 T-C 검증 흐름으로 인계한다. 개인 저장소에는 모델/전처리/실장치 도메인 검증 코드와 비식별 근거만 둔다.

다음 항목은 개인 저장소 범위 밖이므로 복사하지 않았다.

- 제품용 Raw V1→SNTU adapter와 팀 gateway
- Runtime AI pipeline 및 상태 메타데이터 배선
- mmWave/PIR/CO2 Risk Engine과 경보 정책
- production selector, 서비스 재시작, rollback 실행

이 항목들의 구현 소유자는 `team-safenest-embedded`다. 개인 저장소는 해당 결과를 handoff evidence로만 참조한다.

## 2. 개인 저장소에 추가한 항목

- `datasets/thermal/t_c_pi_candidate.py`
  - 추적된 T-B4 P1/INT8 계약과 T-B5 candidate lock을 먼저 검증한다.
  - 외부 TFLite가 정확히 318,280 bytes 및 SHA-256 `fa9730c2…46be`인지 검사한다.
  - 승인된 단위 `MI48_UINT16_0P1_KELVIN`과 방향 `NATIVE_ROWS_62_COLS_80_MATCHES_TRAINING_CANONICAL`이 모두 없으면 fail-closed한다.
  - `raw/10−273.15`→TRAIN-fitted P1→INT8과 입력 포화율을 기록한다.
  - `HUMAN_FALL`을 `LYING_DERIVED_POSTURE_PROXY`로만 표시한다.
- `scripts/run_thermal_t_c_pi_benchmark.py`
  - 팀 Runtime `sensor_logger`와 동일한 NPZ 계약을 읽는다.
  - 실제 Pi에서 p50/p95/p99, invalid rate, saturation, process CPU, RSS, SoC 온도를 JSON/CSV로 기록한다.
  - saved-frame replay를 live end-to-end latency로 주장하지 않는다.
- `tests/test_thermal_t_c_pi_candidate.py`
  - manifest lock, P1/INT8, 단위/방향, `0xFFFF`, 외부 artifact mismatch, NPZ 무결성을 검사한다.

모델 바이너리와 원본 프레임은 추가하지 않았다.

## 3. 현재 확인된 수치

| 항목 | 값 | 판정 |
|---|---:|---|
| FULL_INT8 size | 318,280 bytes | PASS |
| FULL_INT8 SHA-256 | `fa9730c29535477a3994c11e664474a0ca0116afaaa172889f47446ab2ac46be` | PASS |
| input | `[1,62,80,1]`, INT8, scale `0.31791284680366516`, zp `-125` | PASS |
| output | `[1,3]`, INT8, scale `0.00390625`, zp `-128` | PASS |
| 개인 저장소 집중 테스트 | 58/58 | PASS |
| 기존 현장 FLOAT↔INT8 top-1 | 139/154 = 90.26% | BLOCKED |
| mismatch | 15 | BLOCKED |
| low-side saturation | median 43.4%, p95 83.1% | BLOCKED |
| 독립 라벨 locked test | 없음 | BLOCKED |
| 실제 Pi benchmark/live HIL | 미실행 | BLOCKED |

154개 현장 프레임에는 정답 라벨이 없으므로 이 수치를 정확도라고 표현하지 않는다. 전체 confidence delta도 기존 요약에 보존되지 않아 FLOAT와 원본 snapshot을 확보한 뒤 재실행해야 한다.

## 4. 운영 차단 사유

1. 독립 subject/session locked test와 승인된 정확도 기준이 없다.
2. FLOAT↔INT8 불일치와 low-side saturation 연관성이 크다.
3. 개인 Raw V1 blind chunk에는 frame ID/index/offset/wire CRC가 없어 손실·중복·재정렬 뒤 무결성을 증명할 수 없다.
4. 실제 장치의 물리 단위와 canonical orientation 근거가 승인되지 않았다.
5. Pi latency/FPS/CPU/RAM/온도, 30분 soak, 재부팅 복구, 8개 시나리오가 미측정이다.
6. `HUMAN_FALL`은 시간축 낙상 event가 아니라 LYING 자세 proxy다.

따라서 개인 저장소에서도 `THERMAL44_DEPLOYMENT_VALIDATED` 또는 `PRODUCTION_READY`를 선언하지 않는다.

## 5. 재현 명령

로컬 계약 테스트:

```powershell
python -m pytest tests/test_thermal_t_b5.py tests/test_thermal_real_capture_validator.py tests/test_thermal_t_c_pi_candidate.py -q
python -m compileall -q datasets scripts tests
python scripts/run_thermal_t_c_pi_benchmark.py --help
```

승인 후 Raspberry Pi saved-frame benchmark:

```bash
cd /home/pi/safenest-thermal-ai
python3 scripts/run_thermal_t_c_pi_benchmark.py \
  --model /var/lib/safenest/artifacts/thermal/SMALL_CNN_BASELINE_V1_P1_full_int8.tflite \
  --input-npz /var/lib/safenest/validation/thermal_b5/saved_runtime_frames.npz \
  --output-json /var/lib/safenest/validation/thermal_b5/results/personal_repo_pi_benchmark.json \
  --output-csv /var/lib/safenest/validation/thermal_b5/results/personal_repo_pi_benchmark.csv \
  --warmup 20 --repeat 10 \
  --orientation-contract NATIVE_ROWS_62_COLS_80_MATCHES_TRAINING_CANONICAL \
  --physical-unit-contract MI48_UINT16_0P1_KELVIN
```

입력 NPZ 계약:

- `frames`: `uint16[N,62,80]`
- `timestamps`: finite non-negative seconds `[N]`
- `frame_sequences`: uint32-compatible `[N]`

## 6. 다음 승인과 입력

- FLOAT: `/var/lib/safenest/artifacts/thermal/SMALL_CNN_BASELINE_V1_P1_float32.tflite`
  - SHA-256 `fbe891520f07e0534b1a7074dc819d8ed44bca58b27e35c78916c3ddae73a779`
  - 1,252,048 bytes
- INT8: `/var/lib/safenest/artifacts/thermal/SMALL_CNN_BASELINE_V1_P1_full_int8.tflite`
- 실제 snapshot: `/var/lib/safenest/validation/thermal_b5/mi48_real_snapshot/`
- 독립 라벨 manifest: `/var/lib/safenest/validation/thermal_b5/locked_test/manifest.json`
- Pi/실센서 읽기 및 HIL 실행 승인
- 정확도·양자화·Pi 성능 기준에 대한 Thermal/안전/운영 책임자 승인

모든 필수 게이트가 PASS되기 전에는 팀 production selector 변경을 요청하지 않는다.

## 7. Git 상태

이 인계 작업은 사용자의 기존 dirty 변경을 유지한 상태에서 새 파일만 추가했다. commit, push, PR은 수행하지 않았다.
