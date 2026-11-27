# 외부 데이터 받기

KAMP 포털 원본(1·2·4번)은 레포에 들어 있지 않다. 아래 경로에 두면 `raw` 단계와 KAMP 외부 데이터 검증이 실행된다. 3·5번 파일은 레포에 들어 있고, 아래는 처음부터 받을 때의 경로다.

1. KAMP 포털(https://www.kamp-ai.kr) 로그인 → 제조AI데이터셋 → 「사출성형기 AI 데이터셋」 다운로드.
   압축 안의 `dataset/` 폴더에서 아래 세 파일을 `data/external/kamp_raw/molding/` 에 둔다.
   - `labeled_data.csv` (7,996행)
   - `unlabeled_data.csv` (795,315행)
   - `moldset_labeled.csv` (2,607행)
2. 같은 포털에서 「사출성형 예지보전 AI 데이터셋」의 `InjectionMolding_Raw_Data.csv` 를 `data/external/kamp_raw/pdm/` 에,
   「주조 품질보증 AI 데이터셋」의 `DieCasting_Quality_Raw_Data.csv` 를 `data/external/kamp_raw/diecast_qa/data/` 에 둔다.
3. airtlab 사출 데이터: `git clone https://github.com/airtlab/machine-learning-for-quality-prediction-in-plastic-injection-molding data/external/airtlab`
4. KAMP 포털 「생산공정 최적화 AI 데이터셋」의 `raw_data.csv` 를 `data/external/kamp_raw/opt_process/` 에 둔다.
5. 공개 데이터(CC BY 4.0, 출처·인용은 `data/external/open/SOURCES.md`)
   - scatimdata: https://github.com/sc4t1m/scatimdata 의 `dataset1.zip`·`dataset3.zip` 에서 `ds1_scalar_and_quality.csv`·`ds3_scalar_and_quality.csv` 를 `data/external/open/scatimdata/` 에 둔다.
   - SECOM: https://archive.ics.uci.edu/dataset/179/secom 의 `secom.data`·`secom_labels.data` 를 `data/external/open/secom/` 에 둔다.
   - ImPure: Zenodo 6913687·6913666·6913660(https://zenodo.org/records/6913666 등)의 zip 에서 `Trial … all stages_ires-labels.csv`·`Trial … all stages.csv` 를 `data/external/open/impure/` 에 둔다.
   - ProBayes: https://b2share.eudat.eu/records/k0v7s-jf859 의 `dataset_V2.parquet` 에서 이름이 MET_·SET_·QUA_·ENV_·SCA_·LBL_ 로 시작하는 스칼라 열을 사이클 시작 시각 순으로 `data/external/open/probayes/probayes_scalars.csv` 에 저장한다(parquet 을 읽으려면 pyarrow 필요).
