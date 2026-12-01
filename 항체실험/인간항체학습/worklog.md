
[2026-11-25T16:45:49+09:00] 실험 기록 시작
목표: ProGen2-base에서 사람 단백질 표적 데이터로 항체 생성 학습
CSV 확인 결과: 18507행, 고유 ID 18507개, 빈 서열 0행
문자열 기준 예상 길이: 1024 이하 17080행, 초과 1427행
입력 파일 SHA-256:
b34a0f7be329fab1033f4afcbc2938028302873a6d4b00bf4d643d1e677fa82f  data/2안_사람단백질_18507쌍_MAGE_2번쨰_실험용.csv
MAGE 원본 코드 커밋: 3953077baf87c8afb3fb6c15ecbeda160c9d8533

- [2026-11-26T12:33:11+09:00] pdl1-mage에서 ProGen2 import 경로 수정 및 확인 완료

- [2026-11-26T12:34:37+09:00] ProGen2 import 성공

- [2026-11-26T12:37:55+09:00] GPU 1-step 점검 성공 | loss=1.5712 | 행=train:4941 | 토큰=859 | 분할=data/split_seed42_z4y18d35/train.csv | 저장=runs/smoke_gkvrghfp

- [2026-11-26T12:40:33+09:00] 본학습 시작 | run=runs/human_targets_20261126_124029 | base=models/progen2-base | split=data/split_seed42_z4y18d35 | train=15476 valid=730 | seed=42 | epochs=5 lr=1e-05 accumulation=8 | GPU=NVIDIA GeForce RTX 5090

- [2026-11-26T12:40:54+09:00] 본학습 시작 | run=runs/human_targets_20261126_124050 | base=models/progen2-base | split=data/split_seed42_z4y18d35 | train=15476 valid=730 | seed=42 | epochs=5 lr=1e-05 accumulation=8 | GPU=NVIDIA GeForce RTX 5090

- [2026-11-26T12:58:02+09:00] epoch=1 | train NLL=0.1973 | valid NLL=0.5122

- [2026-11-26T12:58:03+09:00] 최적 모델 저장 | runs/human_targets_20261126_124050/best_epoch_1 | valid NLL=0.5122

- [2026-11-26T13:15:15+09:00] epoch=2 | train NLL=0.1308 | valid NLL=0.5105

- [2026-11-26T13:15:16+09:00] 최적 모델 저장 | runs/human_targets_20261126_124050/best_epoch_2 | valid NLL=0.5105

- [2026-11-26T13:32:24+09:00] epoch=3 | train NLL=0.1024 | valid NLL=0.5555

- [2026-11-26T13:49:32+09:00] epoch=4 | train NLL=0.0844 | valid NLL=0.6170

- [2026-11-26T14:06:40+09:00] epoch=5 | train NLL=0.0721 | valid NLL=0.6864

- [2026-11-26T14:06:40+09:00] 본학습 완료 | run=runs/human_targets_20261126_124050 | best valid NLL=0.5105

- [2026-11-27T13:22:06+09:00] 테스트 평가 완료 | 결과=runs/human_targets_20261126_124050/test_eval_v468k91b | base NLL=1.3248 | trained NLL=0.5408

- [2026-11-27T13:32:41.097121+09:00] 원본 MAGE 비교 완료 | /home/yuntae/genAI/MAGE_human_targets/runs/human_targets_20261126_124050/mage_comparison_ye1odq7d | {"original_MAGE": {"token_weighted_nll": 0.6881116114908351, "target_macro_nll": 0.712260770660364}, "trained": {"token_weighted_nll": 0.5407562567135675, "target_macro_nll": 0.5506256773783003}, "rows": 874, "targets": 51, "trained_wins": 46}
- {"stage": "start", "base": "/home/yuntae/genAI/MAGE_human_targets/runs/human_targets_20261126_124050/best_epoch_2", "split": "/home/yuntae/genAI/MAGE_human_targets/data/split_seed42_z4y18d35", "seed": 42, "rank": 8, "alpha": 16, "dropout": 0.05, "lr": 1e-05, "accumulation": 8, "epochs": 2, "target_layers": 54, "time": "2026-11-27T13:38:30.222679+09:00", "run": "/home/yuntae/genAI/MAGE_human_targets/runs/lora_9m5z07y3"}
- {"stage": "baseline", "target_macro_nll": 0.4854150259111316, "token_weighted_nll": 0.5105185254480272, "time": "2026-11-27T13:38:43.442810+09:00", "run": "/home/yuntae/genAI/MAGE_human_targets/runs/lora_9m5z07y3"}
- {"stage": "freeze_verified", "trainable_parameters": 1990656, "time": "2026-11-27T13:38:44.504276+09:00", "run": "/home/yuntae/genAI/MAGE_human_targets/runs/lora_9m5z07y3"}
- {"stage": "validation", "epoch": 1, "adapter": "/home/yuntae/genAI/MAGE_human_targets/runs/lora_9m5z07y3/adapter_epoch_1", "target_macro_nll": 0.5175255740457265, "token_weighted_nll": 0.5498351112380049, "time": "2026-11-27T13:52:36.116636+09:00", "run": "/home/yuntae/genAI/MAGE_human_targets/runs/lora_9m5z07y3"}
- {"stage": "validation", "epoch": 2, "adapter": "/home/yuntae/genAI/MAGE_human_targets/runs/lora_9m5z07y3/adapter_epoch_2", "target_macro_nll": 0.5168348535926078, "token_weighted_nll": 0.5503024355493672, "time": "2026-11-27T14:06:27.876936+09:00", "run": "/home/yuntae/genAI/MAGE_human_targets/runs/lora_9m5z07y3"}
- {"stage": "completed", "selected": "/home/yuntae/genAI/MAGE_human_targets/runs/human_targets_20261126_124050/best_epoch_2", "baseline_macro": 0.4854150259111316, "best_macro": 0.4854150259111316, "time": "2026-11-27T14:06:27.877021+09:00", "run": "/home/yuntae/genAI/MAGE_human_targets/runs/lora_9m5z07y3"}
