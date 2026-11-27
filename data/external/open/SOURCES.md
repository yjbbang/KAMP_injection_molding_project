# 공개 외부 데이터 출처

네 데이터 모두 Creative Commons Attribution 4.0 International(CC BY 4.0)이다. 출처를 밝히면 재배포와 가공을 할 수 있다. 보고서 5.3절의 외부 검증에 쓴다.

| 폴더 | 데이터 | 출처 | 레포에 넣은 것 |
|---|---|---|---|
| `scatimdata/` | 사출성형(Arburg 사출기, 단일 캐비티), 샷 1,167개(ds1)·1,332개(ds3), 품질치: 무게·치수 | Bogedale, L.; Doerfel, S.; Schrodt, A.; Heim, H.-P. Online Prediction of Molded Part Quality in the Injection Molding Process Using High-Resolution Time Series. *Polymers* 2023, 15, 978. https://doi.org/10.3390/polym15040978 , 데이터 https://github.com/sc4t1m/scatimdata | 원본의 스칼라·품질 파일 2개(시계열 파일은 쓰지 않아 제외), README |
| `secom/` | 반도체 공정 1,567건, 센서 590개, 합불 라벨과 시각 | McCann, M.; Johnston, A. SECOM. UCI Machine Learning Repository, 2008. https://doi.org/10.24432/C54305 | 원본 2개 그대로 |
| `impure/` | 사출성형(2캐비티 금형, imPURE 과제의 PASCOE 사출 라인), 시험 3일(2022-05-12·16·17) 886사이클, 사이클마다 캐비티 1·2 양불 라벨, 부품별 치수·무게와 공정 변경 메모 | Bakas, G. ImPure Injection Molding Sensor Data - Trial 12th May, Trial 16th May, Trial 17th May. Zenodo, 2022. https://doi.org/10.5281/zenodo.6913687 , https://doi.org/10.5281/zenodo.6913666 , https://doi.org/10.5281/zenodo.6913660 | 날짜별 라벨 파일(`*_ires-labels.csv`)과 부품 표(`* all stages.csv`) 각 3개. 사이클별 센서 파일은 쓰지 않아 제외 |
| `probayes/` | 사출성형(KraussMaffei 사출기), 사이클 564개, 실험 조건 30개, 불량 라벨(미성형·싱크마크) | Lambers, J.; Schüder, J.; Krauß, J. Injection-Molding Production Data with Quality Labels. B2SHARE, 2022. https://b2share.eudat.eu/records/k0v7s-jf859 | `dataset_V2.parquet`에서 스칼라 열(MET·SET·QUA·ENV·SCA·LBL)만 뽑은 CSV. 사이클 안 배열 열은 제외 |
