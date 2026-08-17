# Thermal-90 header word 0 의미론 보정

## 적용 범위

이 변경은 `THERMAL_TEST_UDP_RAW_V1` 수집기와 real-capture validator에만 적용한다. SNTR UDP V2는 별도의 firmware·collector·validator 계약이므로 이 저장소의 V1 수집기와 혼합하지 않는다.

## 보정 내용

- header word 0은 `sensor_header_word_0_observed`로만 보존한다.
- 물리적 센서 frame counter 의미가 검증되기 전까지 `sensor_frame_counter`를 확정하지 않는다.
- word 0의 gap·중복·역순은 `OBSERVED_HEADER_WORD_0_*` warning으로 보고한다.
- word 0 gap을 근거로 `MISSING` 프레임이나 원본 파일을 합성하지 않는다.
- 완전한 10,080-byte 논리 프레임은 word 0 anomaly가 있어도 raw/native evidence를 보존하고 `VALID`로 기록한다. 실제 datagram 길이 오류·decode 실패·재조립 미완료는 계속 별도의 invalid evidence로 남긴다.
- 시간 순서는 `sequence_index`와 Pi host monotonic timestamp를 사용한다. header word 0만으로 temporal provenance를 검증하지 않는다.

## 기존 파일의 처리

이전 pilot 세션과 validator 결과는 당시의 원본 증거와 결과를 보존하기 위해 수정하지 않는다. 이 보정 이후 새로 수집하는 세션부터 observation-only 필드와 warning 의미론을 사용한다.

이 변경은 T-C 수행이나 모델 학습 승인을 의미하지 않는다. Thermal-90 물리 단위, orientation, 실제 FPS, 센서 counter 의미는 실제 장치 검증에서 별도로 확인해야 한다.
