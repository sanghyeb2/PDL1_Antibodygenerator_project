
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

## EOS 수정 재학습 — 2026-12-07

- [2026-12-07T13:36+09:00] 종료 감독 추가 | train_human_targets.py | 각 행 끝에 `<|eos|>` 1개 | 백업 train_human_targets.py.bak_noeos
- [2026-12-07T13:39+09:00] 데이터 보존 점검 (smoke_eos.py) | 전 행 EOS 부착 확인 | 최대 토큰 train=1023 valid=1022 (한도 1024, 초과 0행) | 분할 15476/730 = 1차와 동일 | 1-step NLL=1.5045
- [2026-12-07T13:42:13+09:00] 본학습 시작 | run=runs/human_targets_20261207_134208 | base=models/progen2-base | split=data/split_seed42_z4y18d35 | train=15476 valid=730 | seed=42 | epochs=5 lr=1e-05 accumulation=8 | GPU=NVIDIA GeForce RTX 5090
- [2026-12-07T13:58:10+09:00] epoch=1 | train NLL=0.1968 | valid NLL=0.5101 | 최적 모델 저장 best_epoch_1
- [2026-12-07T14:14:09+09:00] epoch=2 | train NLL=0.1302 | valid NLL=0.5125
- [2026-12-07T14:30:06+09:00] epoch=3 | train NLL=0.1020 | valid NLL=0.5506
- [2026-12-07T14:46:03+09:00] epoch=4 | train NLL=0.0841 | valid NLL=0.6164
- [2026-12-07T15:02:00+09:00] epoch=5 | train NLL=0.0717 | valid NLL=0.6665
- [2026-12-07T15:02:00+09:00] 본학습 완료 | run=runs/human_targets_20261207_134208 | best valid NLL=0.5101 (epoch 1)
- [2026-12-07T15:06:30+09:00] 테스트 평가 완료 (eval_test.py 복원본) | 결과=runs/human_targets_20261207_134208/test_eval_cayn3cwf | base NLL=1.3248 (1차 공개 수치와 일치) | trained NLL=0.5446
- [2026-12-07T15:07:40+09:00] 원본 MAGE 비교 완료 | 결과=runs/human_targets_20261207_134208/mage_comparison_tr648wp_ | {"original_MAGE": {"token_weighted_nll": 0.6881116114908351, "target_macro_nll": 0.712260770660364}, "trained": {"token_weighted_nll": 0.5445851417847294, "target_macro_nll": 0.5482631578790272}, "rows": 874, "targets": 51, "trained_wins": 46}
- [2026-12-07T15:12+09:00] 리포트 생성 완료 (mage_report.py 파라미터화) | out=mage_report | 교차검증 3건 통과 (평가↔비교 지표 일치, 행·표적 수 일치, 그림 승수=trained_wins)
- [2026-12-07T15:26+09:00] 생성 종료 점검 완료 (smoke_generate.py) | 40회 중 정상 종료 39회 (97.5%) | 종료 토큰 수 최소 223 중앙 230 최대 239 | 1차 학습은 0/1000 (0%)
