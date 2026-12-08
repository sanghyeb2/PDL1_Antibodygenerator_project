# PDL1_Antibodygenerator_project — 사람 단백질 표적 MAGE

PD-L1 항체 생성 프로젝트의 **조건 2** 기록이다. 실측 양성 항체 106쌍을 학습 85쌍·검증 21쌍으로 나누어 MAGE를 LoRA 미세조정하고 검증 NLL과 생성 항체의 서열 특성을 비교하는 파이프라인은 `main`과 같다. **사전학습 데이터만 바이러스 항원이 아닌 사람 단백질 표적–항체 18,507쌍으로 바꿨다.** 그 밖의 분할·시드·생성 조건·선별 규칙은 모두 동일하다.

- `main` — 조건 1. 공개 원본 MAGE(바이러스 항원 사전학습)에서 출발.
- `MAGE_human` — 조건 2. 사람 단백질 표적으로 재학습한 MAGE에서 출발. 이 브랜치.

두 브랜치는 같은 순서의 실험 1·2·3으로 구성된다. 수치를 비교할 때는 같은 번호의 절끼리 본다.

## 조원이 먼저 확인할 진행 상황 — 2026-12-08

- **사전학습 완료:** 사람 단백질 표적 18,507쌍으로 ProGen2-base를 전체 미세조정했다. 테스트 874쌍/표적 51개에서 token-weighted NLL **0.6881 → 0.5446**으로 원본 MAGE보다 낮다. 표적 51개 중 **46개**에서 원본 MAGE를 앞섰다.
- **EOS 수정 재학습 완료 (12월 7일):** 1차 학습 모델은 NLL은 좋았으나 **생성이 전혀 종료되지 않았다(0/1000)**. 종료 감독을 추가해 재학습했고 정상 종료율이 **97.5%(39/40)**로 회복됐다. NLL은 사실상 변하지 않았다. [상세](항체실험/인간항체학습/README.md)
- **실험 1 완료:** PD-L1 LoRA 적용 전후 검증 NLL **0.6670 → 0.5724**, **14.18%** 감소. 검증 21쌍 전부에서 감소했다.
- **실험 2 완료:** LoRA 전후 각 1,000회 생성 → IMGT·FR4 완전성 → OASis 선별 → 각 **20쌍** 후보 확정.
- **실험 2의 전제 주의:** 생성에는 EOS 수정 **전** 체크포인트 `best_epoch_2`를 썼다. 종료가 감독되지 않은 모델이므로 기본 검사 통과 수(947/847)는 12월 7일 체크포인트로 다시 생성하면 달라진다. 서열 품질 지표의 해석은 유지되지만 단계별 수치는 잠정이다.
- **실험 3 미실행:** 선별한 40쌍의 ColabFold 구조 예측과 도킹은 아직 시작하지 않았다. `main`의 실험 3과 같은 조건으로 진행할 예정이다.
- **결과를 바로 보려면:** 아래 실험 1·2 그림과 [실험 2 공유 폴더](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/결과_읽는법.md)를 확인한다. 그림·FASTA·CSV 열람에는 모델이나 OASis DB 설치가 필요 없다.

## 먼저 볼 파일

- [train_human_targets.py](항체실험/인간항체학습/train_human_targets.py): 사람 단백질 표적 18,507쌍으로 ProGen2-base 전체 미세조정.
- [train_human_lora.py](항체실험/인간항체학습/train_human_lora.py): 재학습 체크포인트 위에 PD-L1 LoRA 학습.
- [eval_test.py](항체실험/인간항체학습/eval_test.py) · [compare_mage.py](항체실험/인간항체학습/compare_mage.py) · [mage_report.py](항체실험/인간항체학습/mage_report.py): 테스트 NLL 측정, 원본 MAGE 대조, 그림 생성.
- [MAGE.py](항체실험/MAGE.py) · [LoRA.py](항체실험/LoRA.py): `main`과 같은 PD-L1 생성·NLL·시각화 코드.
- [구조평가.py](항체실험/구조평가.py): 실험 3용. 후보·대조군 준비, ColabFold, HADDOCK3, 접촉면·PRODIGY 분석.
- [인간항체학습 기록](항체실험/인간항체학습/README.md) · [작업 일지](항체실험/인간항체학습/worklog.md)

## 저장소에 포함한 자료

- 사람 단백질 표적 18,507쌍 CSV와 uniprot 단위 분할(train 15,476 / valid 730 / test 874).
- 사전학습 epoch별 지표, 테스트 NLL, 원본 MAGE 대조 결과와 그림.
- 재학습 체크포인트의 토크나이저·설정·SHA-256 기록. **가중치 본체는 포함하지 않는다.**
- 선별한 PD-L1 항원–VH/VL 106쌍과 고정 학습 85쌍 / 검증 21쌍 분할.
- 실험 1의 epoch별 로그, 검증 서열별 NLL, 전후 비교 그림.
- 실험 2의 2,000회 생성 시도별 지표, 최종 후보 각 20쌍, 분석 PNG/SVG와 실행 설정.

가상환경·캐시·대용량 모델 가중치·임시 생성 결과는 Git에 포함하지 않는다. 완료된 결과만 `항체실험/공유결과`에 공유한다.

## 처음 실행하는 조원: Windows / Python 3.11

`main`과 같은 절차다. 다른 점은 **공개 원본 MAGE 가중치 대신 사람 단백질 표적 재학습 체크포인트를 쓴다**는 것뿐이다.

```powershell
git clone --branch MAGE_human https://github.com/sanghyeb2/PDL1_Antibodygenerator_project.git
cd PDL1_Antibodygenerator_project

# 원본 코드와 같은 위치에 가상환경 생성
py -3.11 -m venv MAGE_ab_generation/.venv-mage-gpu
$magePython = Join-Path (Get-Location) 'MAGE_ab_generation/.venv-mage-gpu/Scripts/python.exe'
& $magePython -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& $magePython -m pip install -r 항체실험/requirements-lock.txt

# ProGen 구현을 이 실험이 사용한 commit으로 고정
git clone https://github.com/enijkamp/progen2.git 항체실험/외부코드/progen2
git -C 항체실험/외부코드/progen2 checkout 3953077baf87c8afb3fb6c15ecbeda160c9d8533
```

재학습 체크포인트 `pytorch_model.bin`(3,172,551,599 바이트)은 저장소 방침에 따라 Git에 넣지 않는다. 별도로 받아 `항체실험/인간항체학습/결과/본학습_20261126_시드42/`에 두고 해시를 확인한다. 기대 SHA-256은 `e51dfb35af2291f3978af6a60ff73c21d0f32a495fdd477e6a50fb26d016b515`이다.

```powershell
Get-FileHash 항체실험/인간항체학습/결과/본학습_20261126_시드42/pytorch_model.bin -Algorithm SHA256
```

토크나이저는 ProGen2 원본에 `[SEP]`(항원–항체 경계)와 `[LC]`(VH–VL 경계)를 추가한 버전이다. 원본 ProGen2 토크나이저로는 입력을 만들 수 없으므로 이 폴더의 `tokenizer.json`을 반드시 쓴다. 입력 형식은 `항원서열[SEP]VH서열[LC]VL서열`이고, 손실은 `[SEP]` 다음 토큰부터 계산한다. [가중치 배포 안내](항체실험/인간항체학습/결과/본학습_20261126_시드42/가중치_안내.md)

## 평소 실행

```powershell
# 기존 결과 요약·시각화 (모델 추론이나 재학습 없음)
python 항체실험/LoRA.py --mode summary
python 항체실험/LoRA.py --mode plot --show

# 동일 검증셋의 NLL 측정
python 항체실험/MAGE.py --mode evaluate
python 항체실험/LoRA.py --mode evaluate
```

사전학습·테스트 평가·원본 MAGE 대조는 서버에서 실행한 기록이다. 경로가 서버 기준이므로 그대로는 동작하지 않는다. 재현 명령은 [인간항체학습 README](항체실험/인간항체학습/README.md)에 있다.

## 실험 0. 사람 단백질 표적 MAGE 재학습

MAGE의 입력 형식과 학습 방식을 그대로 두고 학습집합만 **사람 단백질 표적–항체 18,507쌍**으로 바꿨다. ProGen2-base 전체 미세조정이며 LoRA가 아니다. seed 42, lr 1e-5, gradient accumulation 8, bf16, 길이 1024 이하, uniprot 단위 분할.

테스트 874쌍 / 표적 51개. NLL은 낮을수록 좋다.

| 모델 | token_weighted_nll | target_macro_nll |
|---|---|---|
| ProGen2-base (학습 전) | 1.3248 | 1.3221 |
| 원본 MAGE | 0.6881 | 0.7123 |
| 1차 학습 (best_epoch_2, 11/26) | 0.5408 | 0.5506 |
| **EOS 수정 재학습 (best_epoch_1, 12/07)** | **0.5446** | **0.5483** |

표적 51개 중 **46개**에서 이 실험 모델이 원본 MAGE보다 낮은 NLL을 보였다. 두 학습 모두 같다.

**종료 감독 문제와 수정.** 1차 학습은 패딩을 끄고 EOS도 붙이지 않아 **어디서 멈추는지가 한 번도 감독되지 않았다.** 그 결과 NLL은 정상이지만 생성은 250토큰 한도까지 아미노산을 계속 내보냈다(정상 종료 0/1000). 각 행 끝에 `<|eos|>` 1개를 붙여 재학습한 뒤 정상 종료율이 **97.5%(39/40)**가 됐다.

| | 1차 (11/26) | EOS 수정 (12/07) |
|---|---:|---:|
| best epoch | 2 | **1** |
| best valid NLL | 0.5105 | 0.5101 |
| test token_weighted_nll | 0.5408 | 0.5446 |
| test target_macro_nll | 0.5506 | 0.5483 |
| 원본 MAGE 대비 표적 승 | 46 / 51 | 46 / 51 |
| **생성 정상 종료율** | **0 / 1000 (0%)** | **39 / 40 (97.5%)** |

EOS 1토큰 추가가 모델링 성능을 떨어뜨리지 않으면서 종료 문제만 해결했다. 생성이 필요한 실험에는 12월 7일 체크포인트를 쓴다.

[전체 기록](항체실험/인간항체학습/README.md) · [epoch별 지표](항체실험/인간항체학습/결과/본학습_20261207_시드42/metrics.jsonl) · [테스트 평가](항체실험/인간항체학습/결과/테스트평가_20261207/summary.json) · [원본 MAGE 대조](항체실험/인간항체학습/결과/MAGE비교_20261207/summary.json)

## 실험 1. LoRA 학습과 검증 NLL 변화

사람 단백질 표적 MAGE `best_epoch_2`를 출발점으로 PD-L1 LoRA를 학습했다. `main`과 같은 학습 85쌍·검증 21쌍, 같은 시드 42를 쓴다.

- split seed / training seed: 각각 **42**.
- VH 또는 VL의 정규화 편집거리 유사도 90% 이상이면 같은 연결 그룹에 배치.
- 학습 85쌍 / 검증 21쌍, 양쪽 사이 기준 위반 0건.
- rank 8, alpha 16, dropout 0.05, lr 1e-4, gradient accumulation 8.
- 선택된 checkpoint는 **epoch 3**.
- 검증 token-weighted NLL: **0.6670 → 0.5724** (**14.18%** 감소).

![사람 표적 MAGE의 LoRA 전후 NLL](항체실험/학습결과/인간항체_실험1_20261203_시드42/시각화/lora_validation_comparison.png)

**그림 1. 표본과 분포.** A는 학습 85쌍과 고정 검증 21쌍의 epoch별 NLL이다. B의 연결선 하나는 같은 검증 항체의 LoRA 전후 NLL이고, C는 검증 21쌍의 쌍별 NLL 변화다. **21쌍 모두 감소했다.**

검증셋은 checkpoint 선택에도 사용했다. 따라서 독립 test 성능, 실제 PD-L1 결합력이나 개발 가능성을 입증하는 결과는 아니다.

[실험 설정과 재현 명령](항체실험/학습결과/인간항체_실험1_20261203_시드42/README.md) · [항체별 NLL CSV](항체실험/학습결과/인간항체_실험1_20261203_시드42/시각화/paired_nll.csv)

## 실험 2. 생성 항체 분석과 후보 선별

사람 단백질 표적 MAGE `best_epoch_2`의 LoRA 적용 전후에 같은 PD-L1 세포외 도메인을 입력해 **각 1,000회** 생성했다. 시드 42, 배치 4, top-p 0.9, temperature 1.0, 최대 생성 토큰 250. 배치별 시드는 `42 + 배치 시작 인덱스`다.

두 군에 동일하게 **EOS 유무와 별개로 IMGT에서 VH 128번·VL 127번까지 확인된 가변영역**을 사용했다. LoRA 전 945쌍은 VL의 FR4 뒤에 이어진 잔기를 제외한 뒤 점수를 계산했다. 생성 원본은 그대로 보존했고, [정상 종료를 요구한 최초 분석](항체실험/공유결과/인간항체_실험2_시드42/README.md)도 함께 확인할 수 있다.

| 단계 | LoRA 전 | LoRA 후 |
|---|---:|---:|
| 생성 시도 | 1,000 | 1,000 |
| 기본 검사 (EOS 선택) | 947 | 847 |
| IMGT·FR4 완전성 통과 | 945 | 818 |
| OASis ≥ 0.70 | 576 | 548 |
| OASis 통과 후 고유 VH·VL 쌍 | 575 | 548 |
| 추가 선별 통과 고유 쌍 | 508 | 469 |
| 최종 선별 | **20** | **20** |

![사람 표적 MAGE의 생성 단계와 서열 품질](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/생성항체_주요분석.png)

**그림 2A. 표본과 분포.** A는 모델당 1,000회 생성의 단계별 통과 수다. B는 IMGT·FR4를 통과한 LoRA 전 **945쌍**과 후 **818쌍**의 OASis 히스토그램이며 점선은 기준 0.70이다. C–F는 OASis를 통과한 LoRA 전 **576회**와 후 **548회**를 사용한다. C는 학습 85쌍 대비 최소 VH·VL 편집거리의 누적분포, D는 학습 85쌍에 대한 HCDR3 최대 유사도의 누적분포, E는 VH·VL V 유전자 조합의 비율, F는 영역별 편집거리의 평균과 표준편차다.

![두 군의 CDR3 길이와 서열 다양성](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/생성항체_보충분석.png)

**그림 2B. 표본과 분포.** LoRA 전 **576회**와 후 **548회**를 비교했다. CDR3 길이, 집단 내부의 쌍별 서열 거리, 공개 원본 MAGE 참조 18,507행 대비 최소 편집거리, 알려진 PD-L1 양성 106쌍에 대한 HCDR3 유사도를 보여준다. OASis 통과 후 완전히 같은 VH·VL 중복은 LoRA 전 1건, 후 0건이었고, 학습 85쌍과 동일한 HCDR3는 양쪽 모두 0건이었다.

![FR4가 완전한 VH·VL의 OASis 누적분포와 통과율](항체실험/공유결과/인간항체_실험2_시드42/FR4_OASis_comparison.png)

**그림 2C. OASis 분포와 통과율.** FR4 평가 집단 안에서 OASis ≥ 0.70 통과율은 **61.0% (576/945) → 67.0% (548/818)**였고, 중앙값은 **0.7757 → 0.7799**였다. 전체 생성 1,000회 기준 OASis 통과 수는 **576 → 548**이다. 평가 집단 내 비율과 생성 시도당 통과율은 분모가 다르다.

선별에는 OASis paired percentile ≥ 0.70(공여자 10%), VH V-germline identity 0.85 이상 1 미만, 공개 원본 MAGE 및 학습 85쌍과 동일한 HCDR3 제외, VH·VL 쌍 중복 제거를 적용했다. 각 군에서 **V 유전자별 20/80% 위치 10쌍 + 알려진 양성 HCDR3 근접 5쌍 + VH 근접 5쌍**을 선정했다.

**전제 주의.** 이 생성은 EOS 수정 **전** 체크포인트로 수행했다. 종료가 감독되지 않은 모델이므로 기본 검사 단계의 수(947/847)는 12월 7일 체크포인트로 재생성하면 달라진다. 실험 3을 시작하기 전에 재생성 여부를 정해야 한다.

- [LoRA 전 20쌍 FASTA](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/MAGE_최종후보.fasta) / [CSV](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/MAGE_최종후보.csv)
- [LoRA 후 20쌍 FASTA](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/LoRA_최종후보.fasta) / [CSV](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/LoRA_최종후보.csv)
- [전체 2,000회 시도별 지표](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/전체후보_단계별지표.csv) / [단계별 집계](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/stage_summary.json)
- [주요 그림 SVG](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/생성항체_주요분석.svg) / [보충 그림 SVG](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/생성항체_보충분석.svg) / [그림 읽는 방법](항체실험/공유결과/인간항체_실험2_시드42/FR4_전체분석/결과_읽는법.md)

## 실험 3. 구조 예측과 도킹 — 아직 시작하지 않음

`main`의 실험 3과 같은 조건으로 진행할 계획이다. 현재 이 브랜치에는 구조 예측·도킹 결과가 없다.

예정 조건은 `main`과 동일하다. ColabFold `alphafold2_multimer_v3`·시드 42·모델 5개·recycle 3으로 Fv를 예측하고, HADDOCK3 rigidbody 1,000 → 정제 100 → FCC 0.6 클러스터 → 접촉면·PRODIGY 분석을 적용한다. 대상은 실험 2에서 선별한 **LoRA 전 20쌍 + LoRA 후 20쌍**과, LoRA 학습에서 제외된 **검증 21쌍**이다. 실행 코드는 [구조평가.py](항체실험/구조평가.py)이고 환경 고정은 [구조평가_환경](항체실험/구조평가_환경/README.md)에 있다.

실험 2의 후보가 EOS 수정 전 체크포인트에서 나왔으므로, 재생성 여부를 먼저 결정해야 한다.

## 협업

조원은 `MAGE_human`에서 조건 2의 결과를, `main`에서 조건 1의 결과를 확인한다. 기존 저장소를 받은 경우 아래 명령으로 최신 커밋을 가져온다.

```powershell
git fetch origin
git switch MAGE_human
git pull --ff-only
git status
```

테스트:

```powershell
& MAGE_ab_generation/.venv-mage-gpu/Scripts/python.exe -X utf8 -m unittest discover -s 항체실험/검사 -p 'test_*.py' -v
```

## 원본 자료와 권리

- [MAGE 코드](https://github.com/IGlab-VUMC/MAGE_ab_generation), [MAGE 원본 모델](https://huggingface.co/perrywasdin/MAGE_V1), [MAGE 논문](https://doi.org/10.1016/j.cell.2025.10.006).
- [ProGen2 코드](https://github.com/enijkamp/progen2): BSD 3-Clause. 별도로 내려받는 원본 라이선스를 따른다.
- 사람 단백질 표적 학습 데이터와 PD-L1 데이터 CSV의 출처 열을 보존했다. 데이터와 원본 모델의 사용·재배포 조건은 각각의 원 출처를 따른다.

이 저장소를 공개했다고 해서 외부 데이터·모델에 새로운 사용 허가가 부여되는 것은 아니다.
