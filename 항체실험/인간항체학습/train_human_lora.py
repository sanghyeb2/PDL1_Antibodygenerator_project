import csv
import json
import math
import random
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer

root = Path.home() / "genAI/MAGE_human_targets"
source = root.parent / "PDL1_Antibodygenerator_project/항체실험/외부코드/progen2"
sys.path.insert(0, str(source))
from progen.modeling_progen import ProGenForCausalLM

base = root / "runs/human_targets_20261126_124050/best_epoch_2"
split = root / "data/split_seed42_z4y18d35"
out = Path(tempfile.mkdtemp(prefix="lora_", dir=root / "runs"))
(root / "logs").mkdir(exist_ok=True)
rng = random.Random(42)
torch.manual_seed(42)
tok = Tokenizer.from_file(str(base / "tokenizer.json"))
tok.no_truncation()
tok.no_padding()

def record(**fields):
    fields.update(time=datetime.now().astimezone().isoformat(), run=str(out))
    line = json.dumps(fields, ensure_ascii=False, allow_nan=False)
    print(line, flush=True)
    with (out / "metrics.jsonl").open("a") as f:
        print(line, file=f)
    with (root / "logs/worklog.md").open("a") as f:
        print("- " + line, file=f)

def read(name):
    data = []
    with (split / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ag, vh, vl = (row[k].strip() for k in ("antigen_seq","VH_AA","VL_AA"))
            ids = tok.encode(f"{ag}[SEP]{vh}[LC]{vl}").ids
            sep = ids.index(tok.token_to_id("[SEP]"))
            lc = ids.index(tok.token_to_id("[LC]"))
            if not 0 < sep < lc < len(ids)-1 or len(ids)>1024:
                raise ValueError(row["id"])
            data.append((ids, sep, row["uniprot"].strip()))
    return data

def loss_sum(model, row):
    ids, sep, _ = row
    x = torch.tensor([ids], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=x, use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits[0,sep:-1].float(), x[0,sep+1:], reduction="sum")

@torch.inference_mode()
def evaluate(model):
    model.eval()
    targets = defaultdict(lambda: [0., 0])
    for row in valid:
        loss = loss_sum(model,row).item()
        if not math.isfinite(loss):
            raise ValueError("Nonfinite validation loss")
        group = targets[row[2]]
        group[0] += loss
        group[1] += len(row[0])-row[1]-1
    pairs = list(targets.values())
    return dict(target_macro_nll=sum(s/n for s,n in pairs)/len(pairs),
                token_weighted_nll=sum(s for s,n in pairs)/sum(n for s,n in pairs))

train, valid = read("train"), read("valid")
if (len(train),len(valid)) != (15476,730):
    raise ValueError("Unexpected split sizes")
model = ProGenForCausalLM.from_pretrained(str(base), local_files_only=True).cuda()
model.requires_grad_(False)
targets = [n for n,m in model.named_modules() if n.startswith("transformer.h.") and
           n.endswith((".attn.qkv_proj",".attn.out_proj"))]
if not targets:
    raise ValueError("Attention projections missing")
record(stage="start", base=str(base), split=str(split), seed=42, rank=8, alpha=16,
       dropout=0.05, lr=1e-5, accumulation=8, epochs=2, target_layers=len(targets))
baseline = evaluate(model)
record(stage="baseline", **baseline)
model = get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=targets,bias="none"))
params = []
for name,p in model.named_parameters():
    if p.requires_grad:
        if ".lora_A." not in name and ".lora_B." not in name:
            raise RuntimeError("Unexpected trainable parameter: "+name)
        params.append(p)
if len(params) != 2*len(targets):
    raise RuntimeError("Unexpected adapter parameter count")
record(stage="freeze_verified", trainable_parameters=sum(p.numel() for p in params))
opt = torch.optim.AdamW(params,lr=1e-5,weight_decay=.01)
best = baseline["target_macro_nll"]
selected = str(base)
for epoch in (1,2):
    model.train()
    rng.shuffle(train)
    for i in range(0,len(train),8):
        batch = train[i:i+8]
        tokens = sum(len(ids)-sep-1 for ids,sep,_ in batch)
        opt.zero_grad(set_to_none=True)
        for row in batch:
            (loss_sum(model,row)/tokens).backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if (i//8+1)%100 == 0:
            print(f"epoch {epoch}: {i+len(batch)}/{len(train)}",flush=True)
    scores = evaluate(model)
    folder = out / f"adapter_epoch_{epoch}"
    model.save_pretrained(str(folder),safe_serialization=True)
    if scores["target_macro_nll"] < best:
        best = scores["target_macro_nll"]
        selected = str(folder)
    record(stage="validation",epoch=epoch,adapter=str(folder),**scores)
record(stage="completed",selected=selected,baseline_macro=baseline["target_macro_nll"],best_macro=best)
