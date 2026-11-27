# 실행 기록

제출 압축파일(KAMP 원본 포함)을 새 가상환경(`requirements.txt` 만 설치)에서 실행한 기록, 2026-10-08, Python 3.11.15, CPU.

| 실행 조건 | 본 과정 | 외부 데이터 검증 | 전체 |
|---|---|---|---|
| UTF-8 locale | 518 초 | 70 초 | 588 초 |
| CP949 locale(한국어 Windows 기본 인코딩) | 565 초 | 71 초 | 636 초 |

본 과정은 전처리부터 학습·추론·예측결과·그림 생성까지(`raw diag exp assets stream figs results`), 외부 데이터 검증은 `external` 단계다. 두 실행 모두 `outputs/results.json` 수치와 `data/processed/`·예측 CSV 가 제출본과 같다.

`python run_all.py` 는 실행마다 `outputs/last_run.md` 에 단계와 소요 시간(본 과정·외부 데이터 검증)을 남기고, 단계별 초는 `outputs/results.json` 의 `_run.seconds_by_part` 에 남긴다.
