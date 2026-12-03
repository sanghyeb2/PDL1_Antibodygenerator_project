# 사람 표적 MAGE · 실험 1

사람 단백질 표적으로 미세조정한 ProGen2 체크포인트 `best_epoch_2`를 출발점으로 PD-L1 LoRA를 학습했다. 기존 PD-L1 학습 85쌍·검증 21쌍과 시드 42를 사용했다.

## LoRA 전후 검증 NLL

![사람 표적 MAGE의 LoRA 전후 NLL](항체실험/학습결과/인간항체_실험1_20261203_시드42/시각화/lora_validation_comparison.png)

토큰 가중 검증 NLL은 **0.6670 → 0.5724**로 **14.18%** 감소했다. 검증 항체 21쌍 모두에서 NLL이 낮아졌고, 최적 체크포인트는 epoch 3이었다. 그림은 학습 곡선과 동일 검증 항체의 전후 점수 및 차이를 보여준다. 최적 epoch 선정에도 같은 검증셋을 사용했다.

[실험 설정과 재현 명령](항체실험/학습결과/인간항체_실험1_20261203_시드42/README.md) · [항체별 NLL CSV](항체실험/학습결과/인간항체_실험1_20261203_시드42/시각화/paired_nll.csv) · [사람 표적 모델의 1차 학습 기록](항체실험/인간항체학습/README.md)

원본 MAGE 프로젝트의 결과와 실행 환경은 [main의 README](https://github.com/sanghyeb2/PDL1_Antibodygenerator_project/blob/main/README.md)에서 확인할 수 있다.
