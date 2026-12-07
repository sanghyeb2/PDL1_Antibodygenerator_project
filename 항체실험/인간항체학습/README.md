# 인간 항체 학습: MAGE 방식을 사람 단백질 표적 데이터로 재학습

MAGE의 입력 형식과 학습 방식을 그대로 두고, 학습집합만 **바이러스 항원이 아닌 사람 단백질 표적–항체 쌍 18,507개**로 바꿔 학습한 기록이다. `항체실험/MAGE.py`·`LoRA.py`의 PD-L1 106쌍 실험과는 별개의 실험이며, 기존 파일을 수정하지 않는다.

이 폴더는 **서버에서 실행한 결과를 옮겨온 기록**이다. 스크립트는 당시 실행한 상태 그대로 두었다. 경로가 서버 기준이므로 그대로는 실행되지 않는다. 아래 "실행 환경"을 참고한다.

## 한눈에 보는 결과

테스트 874쌍 / 표적 51개. NLL은 낮을수록 좋다.

| 모델 | token_weighted_nll | target_macro_nll |
|---|---|---|
| ProGen2-base (학습 전) | 1.3248 | 1.3221 |
| 원본 MAGE | 0.6881 | 0.7123 |
| 1차 학습 (best_epoch_2, 11/26) | 0.5408 | 0.5506 |
| **EOS 수정 재학습 (best_epoch_1, 12/07)** | **0.5446** | **0.5483** |

표적 51개 중 **46개**에서 이 실험 모델이 원본 MAGE보다 낮은 NLL을 보였다 (두 학습 모두 동일, `결과/MAGE비교*/summary.json`의 `trained_wins`).

1차 학습 모델은 NLL은 좋았지만 **생성이 전혀 종료되지 않았다(0/1000)**. 아래 "EOS 수정 재학습"을 먼저 읽는다. 생성이 필요한 실험에는 12/07 체크포인트를 쓴다.

## EOS 수정 재학습 — 2026-12-07

### 문제

1차 학습 모델로 PD-L1 항체를 1,000회 생성했을 때 **정상 종료가 0건**이었다. 원인은 종료 감독의 부재다.

- 원본 MAGE(`Fine_tuning/full_model_training_24-03-12.py`)는 서열을 `max_length=1024`까지 `<|pad|>`로 채우고 `labels`를 `input_ids` 그대로 복사한다. **패딩을 마스킹하지 않으므로** 모델은 VL이 끝난 뒤 패딩 토큰을 내도록 학습된다. 이것이 MAGE의 종료 학습 경로다.
- 1차 학습 스크립트는 `tok.no_padding()`으로 패딩을 끄고 EOS도 붙이지 않았다. 손실은 실제 토큰에만 걸리므로 **어디서 멈추는지는 한 번도 감독되지 않았다.** NLL은 정상으로 보이지만 생성은 250토큰 한도까지 아미노산을 계속 뱉는다.

### 수정

`train_human_targets.py`에서 각 행 끝에 **`<|eos|>` 1개**를 붙였다. 1,024까지 패딩하는 원본 방식 대신 EOS 1토큰을 고른 이유:

- 생성 코드가 `{pad_token_id, eos_token_id}` 양쪽에서 멈추므로 EOS로도 종료가 성립한다.
- 패딩 방식은 행마다 수백 개의 패딩 토큰에 손실이 걸려 학습 신호의 대부분이 패딩 예측이 된다. EOS 1개는 종료만 감독한다.
- 데이터가 보존된다. 최대 토큰 수는 train 1,023 / valid 1,022로 1,024 한도 안이고, **길이 초과로 빠지는 행이 0개**다. 분할 크기 15,476 / 730이 1차와 동일하다 (`smoke_eos.py`로 확인).

### 결과

| | 1차 (11/26) | EOS 수정 (12/07) |
|---|---:|---:|
| best epoch | 2 | **1** |
| best valid NLL | 0.5105 | 0.5101 |
| test token_weighted_nll | 0.5408 | 0.5446 |
| test target_macro_nll | 0.5506 | 0.5483 |
| 원본 MAGE 대비 표적 승 | 46 / 51 | 46 / 51 |
| **생성 정상 종료율** | **0 / 1000 (0%)** | **39 / 40 (97.5%)** |

epoch별 검증 NLL (`결과/본학습_20261207_시드42/metrics.jsonl`):

| epoch | train_nll | valid_nll |
|---|---|---|
| **1** | 0.1968 | **0.5101** |
| 2 | 0.1302 | 0.5125 |
| 3 | 0.1020 | 0.5506 |
| 4 | 0.0841 | 0.6164 |
| 5 | 0.0717 | 0.6665 |

학습 품질은 1차와 사실상 같다. 1차의 epoch 1·2 valid NLL이 0.5122·0.5105였고 재학습은 0.5101·0.5125로, 두 epoch가 뒤바뀐 수준의 차이다. 그 결과 best epoch가 2에서 1로 바뀌었고 test token_weighted_nll이 0.7% 올랐다. `target_macro_nll`은 오히려 내려갔다. **EOS 1토큰 추가가 모델링 성능을 떨어뜨리지 않으면서 종료 문제만 해결했다.**

### 생성 점검

`smoke_generate.py` — PD-L1 세포외 도메인을 입력해 40회 생성했다. 시드 `42 + 배치 시작 인덱스`, 배치 4, top-p 0.9, temperature 1.0, 최대 250토큰, `{<|pad|>, <|eos|>}`에서 중단 — `항체실험/LoRA.py`의 생성 설정과 같다.

- 정상 종료 **39/40 (97.5%)**.
- 종료까지 토큰 수: 최소 223, 중앙 230, 최대 239. VH+VL 길이와 맞는 범위다.

이는 **종료 학습 여부만 확인한 점검**이다. 서열 품질·IMGT 완전성·OASis 휴먼성은 평가하지 않았으므로, 실험 2에 해당하는 선별은 별도로 돌려야 한다.

### 평가 채점 규약

`eval_test.py`와 `compare_mage.py`는 채점할 때 **EOS를 붙이지 않는다.** EOS는 학습 시 종료를 감독하려고 넣은 것이고, 평가 입력에 넣으면 EOS를 배우지 않은 원본 MAGE·ProGen2-base와의 비교가 불공정해진다. 이 규약 덕분에 재계산한 ProGen2-base **1.3248**과 원본 MAGE **0.6881**이 1차 공개 수치와 소수점까지 일치한다 — 즉 위 표의 두 열은 같은 기준으로 비교된 값이다.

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
train_human_targets.py          본학습 (ProGen2-base → 사람 표적 데이터). EOS 감독 포함
train_human_lora.py             본학습 체크포인트에 LoRA 시도
eval_test.py                    ProGen2-base vs 학습 체크포인트 테스트 평가
compare_mage.py                 원본 MAGE와 테스트셋 비교
mage_report.py                  그림·표 생성
smoke_eos.py                    EOS 추가 후 데이터 보존·1-step 학습 점검
smoke_generate.py               생성 종료율 점검
worklog.md                      전체 실행 이력 (시작부터 비교까지)
upstream_commit.txt             참고한 MAGE 원본 코드 커밋
실행출력_본학습.txt             1차 본학습 표준출력 (서버 nohup.out)

데이터분할_시드42/              train/valid/test/excluded_length CSV + manifest.json
결과/본학습_20261126_시드42/    1차 본학습 epoch별 지표, 최적 체크포인트 경로
결과/본학습_20261207_시드42/    EOS 수정 재학습 epoch별 지표, 최적 체크포인트 경로
결과/LoRA_20261127/             LoRA 단계별 지표
결과/테스트평가/                1차: ProGen2-base vs 본학습 (서열별 NLL + 요약)
결과/테스트평가_20261207/       재학습: ProGen2-base vs 본학습 (서열별 NLL + 요약)
결과/MAGE비교/                  1차: 원본 MAGE vs 본학습 (서열별·표적별 NLL + 요약)
결과/MAGE비교_20261207/         재학습: 원본 MAGE vs 본학습 (서열별·표적별 NLL + 요약)
그림/                           1차: test·validation·target_differences PNG/SVG + comparison.csv
그림_20261207/                  재학습: 같은 구성
실행기록/                       서버 로그 (원본은 .log, 저장소 규칙상 .txt로 확장자만 변경)
```

1차(11월) 결과는 지우지 않고 보존했다. 두 학습의 차이는 **학습 입력에 EOS 1토큰을 붙였는지**뿐이고, 데이터 분할·시드·하이퍼파라미터·평가 채점 규약은 모두 같다.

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
| `runs/human_targets_20261126_124050/best_epoch_2` | 1차 본학습 최적 체크포인트 (저장소에 없음) |
| `runs/human_targets_20261207_134208/best_epoch_1` | EOS 수정 재학습 최적 체크포인트 (저장소에 없음) |
| `MAGE_ab_generation/model_epoch4` | 원본 MAGE 가중치. 루트 README의 준비 절차를 따른다 |

`eval_test.py`·`compare_mage.py`·`mage_report.py`는 **run 디렉터리를 인자로 받는다.** 하드코딩된 run 경로와 지표를 없앴으므로 다른 학습 결과에도 그대로 쓸 수 있다.

```bash
export PYTHONPATH=$HOME/genAI/PDL1_Antibodygenerator_project/항체실험/외부코드/progen2
export MPLBACKEND=Agg            # Jupyter 커널에서 상속되는 inline 백엔드를 덮어쓴다
R=runs/human_targets_20261207_134208
python eval_test.py $R                        # → $R/test_eval_*/
python compare_mage.py $R/test_eval_*         # → $R/mage_comparison_*/
python mage_report.py $R/test_eval_* $R/mage_comparison_*   # → mage_report/
python smoke_generate.py                      # 생성 종료율
```

`mage_report.py`는 평가·비교 출력이 서로 어긋나면 멈춘다. 학습 체크포인트 지표가 두 출력에서 일치하는지, 행·표적 수가 일치하는지, 그림의 승수가 `summary.json`의 `trained_wins`와 같은지 검사한다.

## 남은 공백

재현에 필요한데 이 저장소에 없는 것들이다.

1. **분할 생성 스크립트가 없다.** 터미널에서 직접 실행했고 파일로 저장되지 않았다. 표적 단위로 나뉘었다는 사실은 결과 CSV에서 확인했지만(위), 표적을 세 분할에 배정한 기준은 재현할 수 없다.
2. 두 번 실행된 1차 본학습 중 `runs/human_targets_20261126_124029`는 21초 먼저 시작됐고 결과물이 없다. 사용된 것은 `..._124050`이다.
3. **생성 점검이 종료율까지만 본다.** `smoke_generate.py`는 40회 생성으로 멈추는지만 확인한다. 서열 품질·IMGT 완전성·OASis 휴먼성 선별은 돌리지 않았다.

### 메워진 공백

- **테스트 평가 스크립트가 없었다.** 1차의 `결과/테스트평가/`를 만든 코드는 터미널 heredoc으로 실행돼 파일로 남지 않았다. 출력 형식에서 역설계해 `eval_test.py`로 복원했고, ProGen2-base 재계산값 **1.3248**이 1차 공개 수치와 일치하는 것으로 복원이 맞음을 확인했다. 원래 코드는 `실행기록/터미널_20261125.txt`에 남아 있다.
