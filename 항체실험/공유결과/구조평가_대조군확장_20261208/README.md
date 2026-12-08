# 실측 양성 대조군 확장 — 2026-12-08

## 왜 했나

기존 실험 3의 대조군은 승인 약물 atezolizumab·durvalumab **2쌍**뿐이었다. 그런데 이 두 항체는 **LoRA 학습 85쌍 안에 들어 있다.**

| 대조군 | HCDR3 | train(85) | validation(21) |
|---|---|---|---|
| atezolizumab | `RHWPGGFDY` | **2** | 0 |
| durvalumab | `EGGWFGELAFDY` | **1** | 0 |

LoRA가 외워서 재현할 수 있는 서열을 LoRA의 비교 기준으로 쓴 셈이라, 기존 2쌍은 대조군 조건을 만족하지 못했다. 표본이 2개뿐이라 분포 비교도 성립하지 않았다.

**해결:** LoRA 학습에서 제외된 **검증 21쌍**을 실측 양성 대조군(`known_positive`)으로 추가했다. 결합이 확인된 실측 항체이면서 LoRA가 학습하지 않았으므로 대조군 조건을 만족한다. 시드 42 분할 기준으로 train과 validation의 VH 교집합은 0이다.

## 무엇을 돌렸나

- **신규 계산은 21쌍뿐이다.** 기존 MAGE 20 + LoRA 20 + 대조군 2 = 42쌍은 11월 결과를 그대로 재사용했다(`merge-report`로 병합).
- 항원 PD-L1 ECD 구조는 11월 실행의 캐시를 그대로 썼다. 캐시 서명(`input_sha256`, 시드 42, `antigen_monomer`)이 일치해 좌표가 동일함을 확인했다.
- 조건은 11월 실행과 동일하다: ColabFold `alphafold2_multimer_v3`·시드 42·모델 5·recycle 3, HADDOCK3 rigidbody 1,000 → 정제 100, FCC 0.6/최소 4, PRODIGY 25 °C·5.5 Å. 후보당 코어 수 6개도 바꾸지 않았고, 대신 후보 4개를 동시에 돌렸다.
- 전체 **63/63 분석 완료**, 미분류 0개.

## 결과

| 집단 | n | HADDOCK 점수 중앙값 (a.u.) | 범위 | PRODIGY ΔG 중앙값 (kcal/mol) |
|---|---|---|---|---|
| MAGE | 20 | −84.12 | −120.58 ~ −64.69 | −10.38 |
| LoRA | 20 | −100.45 | −112.78 ~ −75.82 | −10.89 |
| **known_positive** | **21** | **−89.84** | −120.82 ~ −75.06 | **−10.32** |
| control (기존) | 2 | −92.25 | −105.90 ~ −78.60 | −9.61 |

**Mann–Whitney U 양측 검정 결과, 어느 쌍도 유의하지 않다.**

| 비교 | HADDOCK 점수 | PRODIGY ΔG |
|---|---|---|
| MAGE vs known_positive | p = 0.235 | p = 0.328 |
| LoRA vs known_positive | p = 0.725 | p = 0.744 |
| MAGE vs LoRA | p = 0.229 | p = 0.194 |

## 어떻게 읽어야 하나

- **생성 후보는 실측 양성 항체와 구분되지 않는다.** MAGE도 LoRA도 21쌍의 실측 결합 항체와 통계적으로 다르지 않다. 이것은 생성 항체가 실제로 결합한다는 증거가 아니라, **이 도킹 지표가 실측 양성과 생성 후보를 구별하지 못한다**는 뜻이다. 즉 지표의 변별력 한계를 보여준다.
- **기존 README의 "LoRA 중앙값이 MAGE보다 낮다"는 서술은 유의한 차이가 아니다.** 같은 검정에서 p = 0.229다.
- **DockQ·접촉면 recall은 계산하지 않았다.** 21쌍은 실험 복합체 구조가 없다. 그래서 `control`과 집단을 분리했다. 11월 검증에서 드러난 한계 — 예측 Fv 입력의 최상 DockQ가 0.167·0.079에 그쳤다는 점 — 은 이번 21쌍에도 그대로 적용된다고 보아야 한다.
- **표본의 작은 결함:** 검증 21쌍의 (VH, VL) 조합은 모두 고유하지만, VH 하나를 두 항목이 공유한다(`6e158af1`, `f92a3b6d`; VL이 1잔기 다르다). 사실상 근접 중복에 가깝다.

## 파일

- `docking_main/docking_summary.png` · `.svg` — 네 집단 63쌍의 점수·ΔG·접촉 빈도
- `docking_main/representative_poses.png` · `.svg` — 집단별 상위 대표 포즈
- `docking_main/all_results.json` — 63쌍 전체 지표. `sources` 블록에 11월 42쌍과 이번 21쌍의 출처를 기록했다
- `docking_main/candidate_summary.csv` · `ranking_all.csv` · `shortlist_top5_per_group.csv`
- `docking_main/KNOWN_*/` — 신규 21쌍의 지표·상위 4개 포즈 PDB·PRODIGY 결과·PyMOL 코드
- `folding_summary.json` — 21쌍 Fv의 pLDDT·VH–VL PAE

기존 42쌍의 후보별 원본은 `구조평가_20261115/docking_main/`에 그대로 있다. 중복 보관하지 않았다.

## 재현

```bash
python 구조평가.py prepare   --profile main
python 구조평가.py run-main  --profile main
python 구조평가.py analyze   --profile main
python 구조평가.py merge-report --profile main \
  --prior 항체실험/공유결과/구조평가_20261115/docking_main/all_results.json
```

`merge-report`는 병합 전에 ID 중복·프로파일 일치·manifest 포함 여부·집단 라벨 일치·분석 서명 단일성·정제 포즈 수 단일성을 모두 검사하고, 하나라도 어긋나면 중단한다.
