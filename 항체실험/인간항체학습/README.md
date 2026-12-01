# 인간 항체 학습: MAGE 방식을 사람 단백질 표적 데이터로 재학습

MAGE의 입력 형식과 학습 방식을 그대로 두고, 학습집합만 **바이러스 항원이 아닌 사람 단백질 표적–항체 쌍 18,507개**로 바꿔 학습한 기록이다. `항체실험/MAGE.py`·`LoRA.py`의 PD-L1 106쌍 실험과는 별개의 실험이며, 기존 파일을 수정하지 않는다.

이 폴더는 **서버에서 실행한 결과를 옮겨온 기록**이다. 스크립트는 당시 실행한 상태 그대로 두었다. 경로가 서버 기준이므로 그대로는 실행되지 않는다. 아래 "실행 환경"을 참고한다.

## 한눈에 보는 결과

테스트 874쌍 / 표적 51개. NLL은 낮을수록 좋다.

| 모델 | token_weighted_nll | target_macro_nll |
|---|---|---|
| ProGen2-base (학습 전) | 1.3248 | 1.3221 |
| 원본 MAGE | 0.6881 | 0.7123 |
| **이 실험 (best_epoch_2)** | **0.5408** | **0.5506** |

표적 51개 중 **46개**에서 이 실험 모델이 원본 MAGE보다 낮은 NLL을 보였다 (`결과/MAGE비교/summary.json`의 `trained_wins`).

## 중요: LoRA 단계는 성능을 개선하지 못했다

이 폴더에는 본학습 뒤 LoRA 어댑터를 얹어본 기록(`train_human_lora.py`)도 있다. **검증 성능이 나빠져 어댑터는 채택되지 않았다.**

| 단계 | token_weighted_nll | target_macro_nll |
|---|---|---|
| 어댑터 없음 (best_epoch_2) | 0.5105 | **0.4854** |
| LoRA epoch 1 | 0.5498 | 0.5175 |
| LoRA epoch 2 | 0.5503 | 0.5168 |

`worklog.md` 마지막 기록의 `selected`는 어댑터가 아니라 본학습 체크포인트(`best_epoch_2`)를 가리킨다. `baseline_macro`와 `best_macro`가 둘 다 0.4854로 같다.

따라서 **위 표의 테스트 성능 향상은 LoRA가 아니라 본학습(full fine-tuning) 결과다.** 보고서에 쓸 때 이 둘을 구분해야 한다.

## 본학습 설정

`train_human_targets.py`

- 시작 가중치: **ProGen2-base** (`models/progen2-base`). 원본 MAGE 가중치에서 이어 학습한 것이 **아니다.** MAGE와 같은 방식으로 데이터만 바꿔 처음부터 미세조정했다.
- 입력: `antigen_seq[SEP]VH_AA[LC]VL_AA`, 최대 1,024토큰. 손실은 `[SEP]` 다음 토큰부터, 즉 **항체 부분에만** 적용한다.
- seed 42, epoch 5, lr 1e-5, AdamW (weight_decay 0.01), gradient accumulation 8, grad clip 1.0, CUDA bf16 autocast.
- GPU: NVIDIA GeForce RTX 5090.
- 참고한 MAGE 원본 코드 커밋: `3953077baf87c8afb3fb6c15ecbeda160c9d8533` (`upstream_commit.txt`).

epoch별 검증 NLL (`결과/본학습_20261126_시드42/metrics.jsonl`):

| epoch | train_nll | valid_nll |
|---|---|---|
| 1 | 0.1973 | 0.5122 |
| **2** | 0.1308 | **0.5105** |
| 3 | 0.1024 | 0.5555 |
| 4 | 0.0844 | 0.6170 |
| 5 | 0.0721 | 0.6864 |

epoch 2가 최적이고 이후는 과적합이다. train NLL은 계속 내려가지만 valid NLL이 올라간다.

## LoRA 설정

`train_human_lora.py` — 베이스는 본학습의 `best_epoch_2`.

- r 8, alpha 16, dropout 0.05, lr 1e-5, accumulation 8, epoch 2, seed 42.
- 대상 모듈: `transformer.h.*.attn.qkv_proj`, `transformer.h.*.attn.out_proj` — 54개 레이어.
- 학습 파라미터 1,990,656개. 어댑터 외 파라미터가 학습되지 않는지 검증하는 코드가 들어 있다.

## 평가 방식

두 가지 NLL을 함께 본다.

- `token_weighted_nll`: 전체 토큰 기준 평균. 쌍이 많은 표적의 영향이 크다.
- `target_macro_nll`: 표적(uniprot)별 NLL을 먼저 구하고 그 평균. 표적 간 쌍 수 불균형을 보정한다.

데이터 분할이 표적 단위로 나뉘어 있으므로(아래) `target_macro_nll`이 처음 보는 표적에 대한 일반화를 더 잘 반영한다.

`compare_mage.py`는 원본 MAGE와 이 실험 모델을 같은 테스트 행에 대해 비교한다. 두 토크나이저의 토큰 분할이 행마다 동일한지, 기존 평가 결과와 행 ID·토큰 수·uniprot이 일치하는지 확인한 뒤 진행한다.

## 데이터 분할

`데이터분할_시드42/` — seed 42, **표적(uniprot) 단위로 분리**했다.

| 분할 | 행 | 표적 |
|---|---|---|
| train | 15,476 | 406 |
| valid | 730 | 51 |
| test | 874 | 51 |
| 길이 초과 제외 | 1,427 | — |

세 분할은 표적을 공유하지 않는다(교집합 0). 즉 검증·테스트는 **학습에서 본 적 없는 표적**에 대한 평가다. 행 수 합계는 원본 18,507과 일치한다.

전체 SHA-256과 확인 방법은 `데이터분할_시드42/manifest.json`에 있다.

## 파일

```
train_human_targets.py          본학습 (ProGen2-base → 사람 표적 데이터)
train_human_lora.py             본학습 체크포인트에 LoRA 시도
compare_mage.py                 원본 MAGE와 테스트셋 비교
mage_report.py                  그림·표 생성
worklog.md                      전체 실행 이력 (시작부터 비교까지)
upstream_commit.txt             참고한 MAGE 원본 코드 커밋
실행출력_본학습.txt             본학습 표준출력 (서버 nohup.out)

데이터분할_시드42/              train/valid/test/excluded_length CSV + manifest.json
결과/본학습_20261126_시드42/    epoch별 지표, 최적 체크포인트 경로
결과/LoRA_20261127/             LoRA 단계별 지표
결과/테스트평가/                ProGen2-base vs 본학습 (서열별 NLL + 요약)
결과/MAGE비교/                  원본 MAGE vs 본학습 (서열별·표적별 NLL + 요약)
그림/                           test·validation·target_differences PNG/SVG + comparison.csv
실행기록/                       서버 로그 (원본은 .log, 저장소 규칙상 .txt로 확장자만 변경)
```

원본 학습 데이터는 `datasets/2안_사람단백질_18507쌍_MAGE_2번쨰_실험용.csv`에 있다.

## 저장소에 넣지 않은 것

기존 저장소 방침에 따라 제외했다.

- 본학습 체크포인트 `best_epoch_1`, `best_epoch_2` (ProGen2-base 크기)
- LoRA 어댑터 `adapter_epoch_1`, `adapter_epoch_2` — 채택되지 않았다
- `models/progen2-base`, `progen2-base.tar.gz` (약 1.4GB)
- ProGen2 구현 소스 (`항체실험/외부코드/`), 가상환경, 캐시

## 실행 환경

스크립트는 서버 디렉터리 구조를 전제로 작성되어 있고, **그 상태 그대로 보존했다.** 다시 실행하려면 경로를 바꿔야 한다.

| 스크립트 안의 경로 | 뜻 |
|---|---|
| `~/genAI/MAGE_human_targets` | 작업 루트 (`train_human_lora.py`, `compare_mage.py`, `mage_report.py`의 `root`) |
| `~/genAI/PDL1_Antibodygenerator_project/항체실험/외부코드/progen2` | ProGen2 구현. 이 저장소의 `항체실험/외부코드/progen2`에 해당한다 |
| `models/progen2-base` | ProGen2-base 가중치 |
| `data/split_seed42_z4y18d35` | 이 폴더의 `데이터분할_시드42` |
| `runs/human_targets_20261126_124050/best_epoch_2` | 본학습 최적 체크포인트 (저장소에 없음) |
| `MAGE_ab_generation/model_epoch4` | 원본 MAGE 가중치. 루트 README의 준비 절차를 따른다 |

`mage_report.py`는 수치가 코드 안에 하드코딩되어 있다. 지표가 바뀌면 함께 수정해야 한다.

## 남은 공백

재현에 필요한데 이 저장소에 없는 것들이다.

1. **분할 생성 스크립트가 없다.** 터미널에서 직접 실행했고 파일로 저장되지 않았다. 표적 단위로 나뉘었다는 사실은 결과 CSV에서 확인했지만(위), 표적을 세 분할에 배정한 기준은 재현할 수 없다.
2. **테스트 평가 스크립트가 없다.** `결과/테스트평가/`를 만든 코드도 터미널 heredoc으로 실행됐다. `실행기록/터미널_20261125.txt`에 그 코드가 남아 있다.
3. 두 번 실행된 본학습 중 `runs/human_targets_20261126_124029`는 21초 먼저 시작됐고 결과물이 없다. 사용된 것은 `..._124050`이다.
