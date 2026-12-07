import csv
import json
import math
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

root = Path.home() / "genAI/MAGE_human_targets"
project = root.parent / "PDL1_Antibodygenerator_project"
sys.path.insert(0, str(project / "항체실험/외부코드/progen2"))
from progen.modeling_progen import ProGenForCausalLM

# 평가 디렉터리를 인자로 받는다(구 하드코딩 경로를 교체).
prior = Path(sys.argv[1])
checkpoint = project / "MAGE_ab_generation/model_epoch4"
test = root / "data/split_seed42_z4y18d35/test.csv"

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

data = rows(test)
saved = rows(prior / "trained_per_row.csv")
ref = {r["id"]: r for r in saved}
if len(data) != 874 or len(ref) != len(saved) or len(ref) != 874 or set(ref) != {r["id"] for r in data}:
    raise ValueError("기존 평가와 테스트 행 ID가 일치하지 않습니다.")
old = PreTrainedTokenizerFast.from_pretrained(str(checkpoint), local_files_only=True)
# 최적 체크포인트는 best_checkpoint.txt에서 읽는다(epoch 번호 하드코딩 제거).
trained = Tokenizer.from_file(str(Path((prior.parent / "best_checkpoint.txt").read_text().strip()) / "tokenizer.json"))
model, info = ProGenForCausalLM.from_pretrained(str(checkpoint), local_files_only=True, output_loading_info=True)
if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
    raise ValueError(f"체크포인트 확인 필요: {info}")
model.cuda().eval()
groups = defaultdict(lambda: [0, 0., 0.])
out = Path(tempfile.mkdtemp(prefix="mage_comparison_", dir=prior.parent))
with (out / "paired_rows.csv").open("w", newline="") as f, torch.inference_mode():
    w = csv.writer(f)
    w.writerow(["id","uniprot","tokens","mage_nll","trained_nll"])
    for i, r in enumerate(data, 1):
        ag, vh, vl = (r[k].strip() for k in ("antigen_seq","VH_AA","VL_AA"))
        seq = ag + "[SEP]" + vh + "[LC]" + vl
        ids = old.encode(seq, add_special_tokens=False)
        tokens = old.convert_ids_to_tokens(ids)
        if tokens != trained.encode(seq).tokens or tokens.count("[SEP]") != 1 or tokens.count("[LC]") != 1:
            raise ValueError(f"토큰 분할 불일치: {r['id']}")
        sep = tokens.index("[SEP]")
        x = torch.tensor([ids], device="cuda")
        y = x[0, sep+1:]
        n = y.numel()
        prev = ref[r["id"]]
        if int(prev["tokens"]) != n or prev["uniprot"] != r["uniprot"]:
            raise ValueError(f"기존 평가와 불일치: {r['id']}")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x, use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(logits[0, sep:-1].float(), y, reduction="sum").item()
        new = float(prev["nll"])
        if not all(map(math.isfinite, (loss,new))):
            raise ValueError(f"유한하지 않은 점수: {r['id']}")
        g = groups[r["uniprot"].strip()]
        g[0] += n
        g[1] += loss
        g[2] += n * new
        w.writerow([r["id"],r["uniprot"],n,loss/n,new])
        if i % 100 == 0:
            print(f"{i}/{len(data)}", flush=True)

with (out / "paired_targets.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["uniprot","tokens","mage_nll","trained_nll"])
    for target,(n,a,b) in sorted(groups.items()):
        w.writerow([target,n,a/n,b/n])

scores = {}
for j,name in enumerate(("original_MAGE","trained"),1):
    scores[name] = {
        "token_weighted_nll": sum(g[j] for g in groups.values()) / sum(g[0] for g in groups.values()),
        "target_macro_nll": sum(g[j]/g[0] for g in groups.values()) / len(groups)
    }
scores.update(rows=len(data), targets=len(groups), trained_wins=sum(b<a for n,a,b in groups.values()))
report = json.dumps(scores, indent=2)
(out / "summary.json").write_text(report)
with (root / "logs/worklog.md").open("a") as f:
    f.write(f"\n- [{datetime.now().astimezone().isoformat()}] 원본 MAGE 비교 완료 | {out} | {json.dumps(scores)}\n")
print(report, "\n저장:", out)
