import csv, sys, time
from pathlib import Path
import torch, torch.nn.functional as F
from tokenizers import Tokenizer

root = Path.home()/'genAI/MAGE_human_targets'
SOURCE = Path.home()/'genAI/PDL1_Antibodygenerator_project/항체실험/외부코드/progen2'
sys.path.insert(0, str(SOURCE))
from progen.modeling_progen import ProGenForCausalLM

SPLIT = root/'data/split_seed42_z4y18d35'
BASE = root/'models/progen2-base'

tok = Tokenizer.from_file(str(SOURCE/'tokenizer.json'))
tok.no_truncation(); tok.no_padding()
tok.add_special_tokens(['[LC]','[SEP]'])
sep_id = tok.token_to_id('[SEP]')
lc_id  = tok.token_to_id('[LC]')
eos_id = tok.token_to_id('<|eos|>')
print('특수토큰 sep=%s lc=%s eos=%s' % (sep_id, lc_id, eos_id), flush=True)

def load(name):
    recs = []; mx = 0
    with (SPLIT/(name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            ag, vh, vl = (row[k].strip() for k in ('antigen_seq','VH_AA','VL_AA'))
            ids = tok.encode('%s[SEP]%s[LC]%s' % (ag, vh, vl)).ids + [eos_id]
            mx = max(mx, len(ids))
            if ids[-1] != eos_id: raise SystemExit('EOS 누락: ' + row['id'])
            sep = ids.index(sep_id); lc = ids.index(lc_id)
            if not (0 < sep < lc < len(ids) - 1 and len(ids) <= 1024):
                raise SystemExit('길이/형식 위반: %s (len=%d)' % (row['id'], len(ids)))
            recs.append((ids, sep))
    print('%-6s 행 %6d  최대 토큰 %4d  (1024 한도 통과)' % (name, len(recs), mx), flush=True)
    return recs

train = load('train'); valid = load('valid')
if (len(train), len(valid)) != (15476, 730):
    raise SystemExit('분할 크기가 바뀌었습니다: %d/%d' % (len(train), len(valid)))
print('분할 크기 유지 확인: train 15476 / valid 730', flush=True)

torch.manual_seed(42)
t0 = time.time()
model = ProGenForCausalLM.from_pretrained(str(BASE), local_files_only=True).cuda()
print('모델 로드 %.1f초' % (time.time()-t0), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01, foreach=False)

def loss_sum(rec):
    ids, sep = rec
    x = torch.tensor([ids], device='cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(input_ids=x, use_cache=False).logits
        pred = logits[0, sep:-1].float()
        target = x[0, sep+1:]
        loss = F.cross_entropy(pred, target, reduction='sum')
    return loss, target.numel()

# 실제 학습 루프와 같은 형태: accumulation 8
model.train()
group = list(range(8))
gt = sum(len(train[i][0]) - train[i][1] - 1 for i in group)
opt.zero_grad(set_to_none=True)
tot = 0.0; ntok = 0
t0 = time.time()
for i in group:
    l, n = loss_sum(train[i])
    (l / gt).backward()
    tot += l.detach().item(); ntok += n
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
opt.step()
torch.cuda.synchronize()
dt = time.time() - t0

print()
print('1 optimizer step (8 시퀀스) 완료')
print('  train NLL         %.4f' % (tot/ntok))
print('  감독 토큰          %d' % ntok)
print('  소요               %.2f초' % dt)
print('  peak allocated    %.2f GiB' % (torch.cuda.max_memory_allocated()/2**30))
print('  peak reserved     %.2f GiB' % (torch.cuda.max_memory_reserved()/2**30))
free, total = torch.cuda.mem_get_info(0)
print('  GPU 여유          %.2f / %.2f GiB' % (free/2**30, total/2**30))
steps_per_epoch = (15476 + 7)//8
print()
print('추정: epoch당 %d step, step당 %.2f초 -> epoch %.1f분, 5 epoch %.1f시간'
      % (steps_per_epoch, dt, steps_per_epoch*dt/60, steps_per_epoch*dt*5/3600))
print('SMOKE_OK')
