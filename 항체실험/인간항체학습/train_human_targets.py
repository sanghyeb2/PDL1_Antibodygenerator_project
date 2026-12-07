
import csv
import json
import math
import random
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from progen.modeling_progen import ProGenForCausalLM

SEED = 42
EPOCHS = 5
ACCUM = 8
LR = 1e-5
SPLIT = Path("data/split_seed42_z4y18d35")
BASE = Path("models/progen2-base")
SOURCE = Path.home() / "genAI/PDL1_Antibodygenerator_project/항체실험/외부코드/progen2"
RUN = Path("runs") / datetime.now().strftime("human_targets_%Y%m%d_%H%M%S")
RUN.mkdir(parents=True)
Path("logs").mkdir(exist_ok=True)

def log(message):
    line = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    with Path("logs/worklog.md").open("a", encoding="utf-8") as f:
        f.write(f"\n- {line}\n")

tok = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
tok.no_truncation()
tok.no_padding()
tok.add_special_tokens(["[LC]", "[SEP]"])
sep_id = tok.token_to_id("[SEP]")
lc_id = tok.token_to_id("[LC]")
# 종료 토큰 감독: 원본 MAGE는 VL 뒤를 <|pad|>로 채워 종료를 학습했으나
# 1차 사전학습은 패딩도 EOS도 없어 멈추는 법을 배우지 못했다.
# 생성 코드가 {pad, eos} 양쪽에서 멈추므로 EOS 1개를 감독한다.
eos_id = tok.token_to_id("<|eos|>")
if eos_id is None:
    raise ValueError("토크나이저에 <|eos|>가 없습니다")

def load_split(name):
    records = []
    with (SPLIT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ag, vh, vl = (row[k].strip() for k in ("antigen_seq", "VH_AA", "VL_AA"))
            ids = tok.encode(f"{ag}[SEP]{vh}[LC]{vl}").ids + [eos_id]
            sep = ids.index(sep_id)
            lc = ids.index(lc_id)
            if not (0 < sep < lc < len(ids) - 1 and len(ids) <= 1024):
                raise ValueError(f"입력 형식 또는 길이 오류: {row['id']}")
            records.append((ids, sep))
    if not records:
        raise ValueError(f"빈 분할: {name}")
    return records

def loss_sum(record):
    ids, sep = record
    x = torch.tensor([ids], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=x, use_cache=False).logits
        # [SEP] 위치의 출력부터 그다음 항체 토큰을 예측한다.
        pred = logits[0, sep:-1].float()
        target = x[0, sep + 1:]
        loss = F.cross_entropy(pred, target, reduction="sum")
    return loss, target.numel()

@torch.no_grad()
def validation_nll():
    model.eval()
    total_loss, tokens = 0.0, 0
    for record in valid:
        loss, n = loss_sum(record)
        total_loss += loss.item()
        tokens += n
    return total_loss / tokens

torch.manual_seed(SEED)
rng = random.Random(SEED)
train = load_split("train")
valid = load_split("valid")
model = ProGenForCausalLM.from_pretrained(str(BASE), local_files_only=True).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, foreach=False)
log(f"본학습 시작 | run={RUN} | base={BASE} | split={SPLIT} | "
    f"train={len(train)} valid={len(valid)} | seed={SEED} | "
    f"epochs={EPOCHS} lr={LR} accumulation={ACCUM} | GPU={torch.cuda.get_device_name(0)}")

best = float("inf")
for epoch in range(1, EPOCHS + 1):
    model.train()
    order = list(range(len(train)))
    rng.shuffle(order)
    total_loss, total_tokens = 0.0, 0

    for start in range(0, len(order), ACCUM):
        group = order[start:start + ACCUM]
        group_tokens = sum(len(train[i][0]) - train[i][1] - 1 for i in group)
        optimizer.zero_grad(set_to_none=True)

        for i in group:
            loss, n = loss_sum(train[i])
            (loss / group_tokens).backward()
            total_loss += loss.detach().item()
            total_tokens += n

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if (start // ACCUM + 1) % 50 == 0:
            print(f"epoch {epoch} | {start + len(group)}/{len(train)}행 | "
                  f"train NLL {total_loss / total_tokens:.4f}", flush=True)

    score = validation_nll()
    if not math.isfinite(score):
        raise RuntimeError(f"검증 NLL 오류: {score}")
    metrics = {"epoch": epoch, "train_nll": total_loss / total_tokens, "valid_nll": score}
    with (RUN / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(metrics) + "\n")
    log(f"epoch={epoch} | train NLL={metrics['train_nll']:.4f} | valid NLL={score:.4f}")

    if score < best:
        dest = RUN / f"best_epoch_{epoch}"
        model.save_pretrained(str(dest), safe_serialization=False)
        tok.save(str(dest / "tokenizer.json"))
        (RUN / "best_checkpoint.txt").write_text(str(dest.resolve()) + "\n")
        best = score
        log(f"최적 모델 저장 | {dest} | valid NLL={best:.4f}")

log(f"본학습 완료 | run={RUN} | best valid NLL={best:.4f}")
