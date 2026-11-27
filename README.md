# KAMP_injection_molding_project — Inspection Priority for Injection Molding Defects

사출성형기가 샷마다 기록하는 24개 변수만으로, 최종검사 전에 불량 위험이 높은
샷을 골라 검사 순서를 정하는 모델입니다. 대회 라벨 파일의 행 두 개가 같은 샷의
좌·우 부품이라는 점을 KAMP 원본으로 확인해 분석 단위를 샷으로 다시 정의했고,
무작위 분할의 높은 성능이 생산 날짜를 학습한 결과임을 확인한 뒤 시간 순방향
테스트로 평가했습니다.

> 제6회 K-인공지능 제조데이터 분석 경진대회 (2026) · 사출성형기 AI 데이터셋 · 방윤지

## Data

650톤 사출성형기 1대에서 자동차 앞유리 사이드 몰딩 2품목(CN7, RG3)을 성형한
기록입니다. 1샷에 금형의 좌(LH)·우(RH) 캐비티에서 부품 2개가 나옵니다. 기계 변수
24개는 샷마다 한 번 기록되고, 검수 라벨은 부품마다 붙습니다.

| 구분 | CN7 | RG3 |
|---|---|---|
| 대회 라벨 파일 | 1,211행 | 1,182행 |
| 대회 비라벨 파일 | 35,239행 | 35,941행 |
| 원본 복원 후 라벨 샷 (불량 샷) | 1,995 (20) | 629 (32) |
| 시간 순방향 테스트 샷 (불량 샷) | 1,389 (6) | 38 (7) |

- 대회 파일은 파일별로 z-표준화되어 있고 시각과 캐비티 정보가 없습니다. KAMP 원본 행을 열별로 표준화하면 대회 값과 1e-6 이내로 일치하는 것을 확인해 행 매핑을 확정하고, 물리 단위·시각·캐비티·검수 사유를 복원했습니다 (`src/raw.py`).
- 같은 시각의 LH·RH 부품을 한 샷으로 묶고, 10분 넘게 멈추면 새 세션으로 나눴습니다.
- 원본에만 있는 이후 기간의 검수 기록은 학습에 쓰지 않고 시간 순방향 테스트에만 썼습니다.

## Method

1. **검증 방식**: 무작위 5-fold, 날짜 홀드아웃, 세션 홀드아웃, 시간 순방향 테스트를 모두 계산해 비교 (`src/cv.py`)
2. **편차 점수**: 세션 안에서 각 변수가 직전 샷들의 중앙값에서 벗어난 정도를 MAD 단위로 계산. 라벨 없이 계산됨 (`src/features.py`)
3. **샷-캐비티 힌지 모델**: 부품 불량 확률을 공정 이탈 확률 π(샷 단위)와 캐비티 확률 q(좌·우별)로 나눠 1 − (1 − π)(1 − q)로 두고, 편차가 학습된 임계값을 넘을 때만 위험이 커지도록 단조 제약을 둔 모델. numpy·scipy로 구현 (`src/hier.py`)
4. **확률 보정**: Venn-ABERS로 보정 확률과 구간을 계산하고, 순위 지표는 bootstrap 신뢰구간과 함께 제시 (`src/calibrate.py`)
5. **비라벨 71,180행 예측**: 설비 대기 로그는 예측에서 제외, 학습 때 없던 레시피는 판단 보류, 나머지 행에 검사 순서와 보정 확률을 부여 (`src/deploy.py`)

## Results

무작위 분할에서 높게 나온 성능은 날짜를 통째로 빼면 사라집니다 (CN7, 샷 단위 AUC).

| 모델 | 무작위 5-fold | 날짜 홀드아웃 | 시간 순방향 |
|---|---|---|---|
| 베이스라인 RF (절대값) | 0.95 | 0.24 | 0.53 |
| 베이스라인 LightGBM (절대값) | 0.96 | 0.18 | 0.58 |
| 편차 점수 (라벨 없음) | 0.75 | 0.75 | 0.91 |
| 샷-캐비티 힌지 (제안) | 0.78 | 0.46 | 0.91 |

![validation protocols](outputs/figures/leakage_cn7_auc.png)

시간 순방향 테스트에서 위험 상위 2%(1,389샷 중 28샷)만 검사하면 CN7 불량 샷
6개 중 5개를 찾습니다. 같은 조건에서 베이스라인 RF는 하나도 찾지 못합니다.

| 시간 순방향 테스트 | 불량 샷 / 전체 샷 | AUC (95% CI) | 상위 2% 검사 | 상위 10% 검사 |
|---|---|---|---|---|
| CN7 | 6 / 1,389 | 0.91 (0.74–1.00) | 5 / 6 | 5 / 6 |
| RG3 | 7 / 38 | 0.92 (0.79–1.00) | 1 / 7 | 4 / 7 |

![inspection budget](outputs/figures/budget_cn7.png)

모델 × 검증 방식 전체 표는 `outputs/tables/experiments.csv`, 집계 수치는
`outputs/results.json`, 분석 과정과 해석은 `docs/report.pdf`(대회 결과보고서)에 있습니다.

## Limitations

- 기계 변수에 흔적이 남지 않는 한쪽 캐비티 불량은 찾지 못합니다. 두 부품을 샷 단위로 함께 검사하는 방식으로 보완했습니다.
- 학습 기간에 불량이 없던 캐비티(RG3 LH)의 불량은 예측하지 못합니다.
- 시간 순방향 테스트의 불량 샷이 CN7 6개, RG3 7개로 적어 신뢰구간이 넓습니다.
- 외부 데이터 8종에 같은 계산을 적용했을 때, 편차 점수는 독일 사출 데이터에서 AUC 0.70–0.74였고 만성 결함과 반도체 공정에는 맞지 않았습니다.

## Repository structure

```
├── run_all.py              # 전체 파이프라인
├── run_all.ipynb           # Jupyter 실행용 (run_all.py 호출)
├── src/
│   ├── load.py             # 대회 CSV 로드, 샷 단위 접기
│   ├── raw.py              # 원본 파일에서 샷 표 생성 (LH/RH 쌍, 세션, 대회 행 매핑 검증)
│   ├── features.py         # 절대값 / 맥락 / 세션 내 편차 / 제조지식 피처
│   ├── cv.py               # 검증 방식 4종과 지표
│   ├── models.py           # 비교 모델 (베이스라인 포함)
│   ├── hier.py             # 샷-캐비티 힌지 모델
│   ├── parts.py            # 샷 → 부품(LH/RH) 전개
│   ├── experiments.py      # 모델 × 검증 방식 실험
│   ├── calibrate.py        # Venn-ABERS 보정, bootstrap 신뢰구간
│   ├── errors.py           # FN/FP 분해 (검수 사유·캐비티·정지 후 위치)
│   ├── deploy.py           # 비라벨 행 채점, 검사 예산, 경보 시뮬레이션
│   ├── external*.py        # 외부 데이터 8종 검증
│   ├── diagnosis.py        # 데이터 진단 수치
│   ├── figures.py          # 그림 (plotly)
│   └── sweep.py            # 힌지 모델 구성 탐색 (선택 실행)
├── data/
│   ├── raw/                # 대회 제공 파일 4개
│   ├── processed/          # 원본 복원 후 샷·부품 표
│   └── external/           # 외부 검증용 공개 데이터 (airtlab, open/)
├── outputs/                # 예측 파일, 표, 그림, results.json
├── docs/report.pdf         # 대회 결과보고서
└── scripts/fetch_external.md   # KAMP 포털 원본과 외부 데이터 받는 경로
```

## Reproduce

Python 3.11이 필요합니다.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

레포에 들어 있는 `data/processed/`에서 시작해 진단, 학습, 검증, 비라벨 예측, 그림,
`outputs/results.json`까지 한 번에 실행됩니다. CPU만 쓰고 시드는 고정했습니다
(`src/cv.py: SEED`). 실행 시간 기록은 `RUNTIME.md`에 있습니다.

단계 이름을 인자로 주면 그 단계만 다시 실행합니다 (예: `python run_all.py figs`).

| 단계 | 내용 | 산출물 |
|---|---|---|
| raw | 대회 CSV에 KAMP 원본을 붙여 물리 단위·시각·캐비티·검수 사유 복원, 샷 단위 표 생성 | `data/processed/` |
| diag | 중복 구조, 행 단위 F1 상한, 표준화 점검 | `outputs/tables/scaling_*.csv` |
| exp | 모델 × 검증 방식 표와 out-of-fold 점수 | `outputs/tables/experiments.csv`, `outputs/oof/` |
| assets | 힌지 모델 규칙, 확률 보정, 검사 예산 곡선, 경보 시뮬레이션 | `outputs/hinge_rules_*.json`, `outputs/calibration_*.json` |
| stream | 대회 비라벨 71,180행 예측 | `outputs/predictions_unlabeled_*.csv` |
| external | 외부 데이터 검증 | `outputs/tables/external_*` |
| figs | 그림 | `outputs/figures/` |
| results | 수치 집계 | `outputs/results.json` |

- KAMP 포털 원본(로그인 후 무료 다운로드, 최대 226MB)은 레포에 넣지 않았습니다. 이 파일이 없으면 `raw` 단계와 KAMP 데이터를 쓰는 외부 검증 3종은 건너뛰고 레포의 `data/processed/`에서 시작합니다. `scripts/fetch_external.md`의 경로대로 받아 `data/external/kamp_raw/`에 두면 원본 복원부터 실행됩니다.
- 그림 단계는 plotly(kaleido)가 Chrome으로 PNG를 그립니다. Chrome이 없으면 레포의 그림을 그대로 둡니다.
- 예측 파일의 열 설명은 `outputs/README.md`에 있습니다.

## Data sources

| 파일 | 출처 |
|---|---|
| `data/raw/moldset_*.csv` | 제6회 K-인공지능 제조데이터 분석 경진대회 제공 파일 |
| `data/processed/*.csv` | 위 파일과 KAMP 포털 「사출성형기 AI 데이터셋」 원본으로 만든 `raw` 단계 산출물 |
| `data/external/airtlab/` | github.com/airtlab (Polenta et al. 2022) |
| `data/external/open/` | scatimdata, ProBayes, ImPure, SECOM (CC BY 4.0). 출처와 인용은 `data/external/open/SOURCES.md` |
