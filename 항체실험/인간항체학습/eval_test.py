# 테스트 평가: progen2-base(기준) vs 재학습 체크포인트
# 원본 1차 평가(11/27)는 스크립트가 파일로 남지 않아 출력 형식에서 역설계해 복원했다.
# 채점 규약은 기존과 동일하게 유지한다: 입력은 ag[SEP]vh[LC]vl 이고 EOS를 붙이지 않는다.
# EOS는 학습 시 종료를 감독하려고 추가한 것이며, 평가에 넣으면 EOS를 배우지 않은
# 원본 MAGE/progen2-base와 비교가 불공정해지고 기존 공개 수치와도 어긋난다.
import csv, json, math, sys, tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import torch
from tokenizers import Tokenizer

root = Path.home()/'genAI/MAGE_human_targets'
SOURCE = Path.home()/'genAI/PDL1_Antibodygenerator_project/항체실험/외부코드/progen2'
sys.path.insert(0, str(SOURCE))
from progen.modeling_progen import ProGenForCausalLM

run = Path(sys.argv[1])
trained = Path((run/'best_checkpoint.txt').read_text().strip())
base = root/'models/progen2-base'
test = root/'data/split_seed42_z4y18d35/test.csv'

tok = Tokenizer.from_file(str(SOURCE/'tokenizer.json'))
tok.no_truncation(); tok.no_padding()
tok.add_special_tokens(['[LC]','[SEP]'])
sep_id = tok.token_to_id('[SEP]'); lc_id = tok.token_to_id('[LC]')

rows = []
with test.open(encoding='utf-8-sig', newline='') as f:
    for r in csv.DictReader(f):
        ag, vh, vl = (r[k].strip() for k in ('antigen_seq','VH_AA','VL_AA'))
        ids = tok.encode('%s[SEP]%s[LC]%s' % (ag, vh, vl)).ids
        sep = ids.index(sep_id); lc = ids.index(lc_id)
        if not (0 < sep < lc < len(ids) - 1 and len(ids) <= 1024):
            raise ValueError('형식/길이 오류: ' + r['id'])
        rows.append((r['id'], r['uniprot'].strip(), r.get('source',''), ids, sep))
if len(rows) != 874:
    raise ValueError('테스트 행 수가 874가 아닙니다: %d' % len(rows))

out = Path(tempfile.mkdtemp(prefix='test_eval_', dir=run))
summary = {}

@torch.inference_mode()
def score(ckpt, label, filename):
    model, info = ProGenForCausalLM.from_pretrained(str(ckpt), local_files_only=True, output_loading_info=True)
    bad = {k: v for k, v in info.items() if k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs') and v}
    if bad:
        raise ValueError('체크포인트 로딩 확인 필요: %s' % bad)
    model.cuda().eval()
    groups = defaultdict(lambda: [0.0, 0])
    with (out/filename).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['id','uniprot','source','tokens','nll'])
        for i, (rid, uni, srcname, ids, sep) in enumerate(rows, 1):
            x = torch.tensor([ids], device='cuda')
            y = x[0, sep+1:]
            n = y.numel()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(input_ids=x, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(logits[0, sep:-1].float(), y, reduction='sum').item()
            if not math.isfinite(loss):
                raise ValueError('유한하지 않은 손실: ' + rid)
            g = groups[uni]; g[0] += loss; g[1] += n
            w.writerow([rid, uni, srcname, n, loss/n])
            if i % 200 == 0: print('%s %d/%d' % (label, i, len(rows)), flush=True)
    pairs = list(groups.values())
    res = {
        'checkpoint': str(ckpt),
        'rows': len(rows),
        'targets': len(pairs),
        'token_weighted_nll': sum(s for s, n in pairs)/sum(n for s, n in pairs),
        'target_macro_nll': sum(s/n for s, n in pairs)/len(pairs),
    }
    del model; torch.cuda.empty_cache()
    return res

summary['base'] = score(base, 'base', 'base_per_row.csv')
summary['trained'] = score(trained, 'trained', 'trained_per_row.csv')
(out/'summary.json').write_text(json.dumps(summary, indent=2))

with (root/'logs/worklog.md').open('a', encoding='utf-8') as f:
    f.write('\n- [%s] 테스트 평가 완료(EOS 재학습) | 결과=%s | base NLL=%.4f | trained NLL=%.4f\n'
            % (datetime.now().astimezone().isoformat(timespec='seconds'), out,
               summary['base']['token_weighted_nll'], summary['trained']['token_weighted_nll']))
print(json.dumps(summary, indent=2))
print('저장:', out)
