# 사람 표적 MAGE 실험 1 · PD-L1 LoRA

조원이 전달한 사람 단백질 표적 학습 체크포인트 `best_epoch_2`에서 시작해, 기존 실험 1과 같은 PD-L1 학습 85쌍·검증 21쌍과 시드 42로 새 LoRA를 학습했다. 기존 MAGE 토크나이저와 전달본 토크나이저는 이 106쌍의 입력에서 동일한 토큰 ID 배열을 만들었다. 실제 학습에는 전달본을 사용했다.

![LoRA 전후 검증 NLL 비교](시각화/lora_validation_comparison.png)

왼쪽은 epoch별 학습·검증 NLL, 가운데는 동일 항체의 LoRA 전후 비교, 오른쪽은 항체별 NLL 차이다. 차이는 LoRA 후 NLL에서 적용 전 NLL을 뺀 값이다. NLL은 VH, `[LC]`, VL, EOS를 대상으로 토큰 가중 집계했다. 체크포인트 선정과 이 그림에 같은 검증셋을 사용했다.

| 모델 | LoRA 전 검증 NLL | 최적 LoRA 검증 NLL | 최적 epoch |
|---|---:|---:|---:|
| 원본 MAGE (기존 실험) | 0.8034 | 0.6587 | 3 |
| 사람 표적 MAGE | 0.6670 | 0.5724 | 3 |

사람 표적 MAGE는 검증 토큰 4,803개에서 NLL이 14.18% 감소했고, 검증 항체 21쌍 모두의 NLL이 감소했다. PPL은 1.9483에서 1.7725로 감소했다. 조기 종료 기준에 따라 7 epoch에서 종료했으며, epoch 3 어댑터를 다시 로드해 점수를 확인했다.

[항체별 NLL CSV](시각화/paired_nll.csv) · [지표 요약](시각화/plot_summary.json) · [epoch별 기록](history.csv) · [실행 설정](settings.json) · [입력 체크섬](input_hashes.json)

## 재현

저장소 루트에서 아래 명령을 실행한다. `--checkpoint`에는 조원이 전달한 가중치와 `config.json`, `tokenizer.json`이 있는 폴더를 지정한다. 출력은 새 경로로 지정한다.

```powershell
python -X utf8 항체실험/LoRA.py --mode train --checkpoint "<best_epoch_2 폴더>" --base-label "Human-target MAGE" --seed 42 --output "<새 출력 폴더>"
```
