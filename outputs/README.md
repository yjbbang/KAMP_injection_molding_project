# 예측 결과 파일

## predictions_unlabeled_{cn7,rg3}.csv

대회 비라벨 파일의 행 하나당 한 행(`row_id` = `Unnamed: 0`).

| 열 | 내용 |
|---|---|
| `row_id`, `side`, `shot_id`, `ts` | 대회 행 번호, 캐비티(LH/RH), 복원한 샷 번호, 시각 |
| `status` | `placeholder`(설비 대기 로그, 예측 제외: CN7 18,138행·RG3 13,121행) / `out_of_recipe`(학습 레시피 밖, 판단 보류: 4,877·15,628행) / `scored`(12,224·7,192행) |
| `in_training` | True 면 학습에 쓴 라벨 샷과 같은 샷(같은 시각·같은 기계 값). 대회 비라벨 파일에 CN7 1,211행·RG3 774행 |
| `deviation_score`, `ewma_deviation_score` | 순간·EWMA 편차 점수(MAD 단위, ±50 에서 절단, 라벨 불필요). `placeholder` 행은 빈칸 |
| `process_prob`, `cavity_prob`, `part_prob`, `shot_prob` | 힌지 모델의 공정 이탈 확률 π, 캐비티 확률 q, 부품 불량 확률 1-(1-π)(1-q), 샷 불량 확률 1-(1-p_LH)(1-p_RH). `scored` 행에만 있음 |
| `shot_prob_calibrated`, `shot_prob_low`, `shot_prob_high` | Venn-ABERS 로 보정한 샷 불량 확률과 구간(`scored` 행) |
| `interval_wide` | 구간 폭이 0.1 을 넘으면 True(`scored` 행). 확률 크기를 그대로 읽지 않고 순위대로 검사하며, 판단 보류가 아니다 |
| `priority` | 검사 순서(`scored` 행, 1 부터 연속). 샷 확률 순, 같은 샷의 두 부품은 부품 확률 순 |
| `pred_fail` | 1 이면 검사 대상(채점 샷 상위 2% 의 부품: CN7 251행·RG3 143행), 0 이면 정기 검사(`scored` 행) |

## oof/*_forward.csv

시간 순방향 테스트(대회 라벨 파일 이후 원본 세션)의 샷별 out-of-fold 확률. 학습 기간 행은 빈칸이다.

## tables/

`tried_not_adopted.csv` 는 채택하지 않은 모델의 탐색 단계 기록이며 생성 코드는 포함하지 않는다. 힌지 모델 구성 탐색(`hinge_sweep.csv`)은 `run_all.py` 와 별도로 `python -m src.sweep` 으로 다시 만든다(약 3분).
