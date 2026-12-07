# 종료 학습 확인용 생성 점검: 재학습 체크포인트가 멈추는지 본다
import sys, torch
from pathlib import Path
from tokenizers import Tokenizer
root = Path.home()/'genAI/MAGE_human_targets'
SOURCE = Path.home()/'genAI/PDL1_Antibodygenerator_project/항체실험/외부코드/progen2'
sys.path.insert(0, str(SOURCE))
from progen.modeling_progen import ProGenForCausalLM
ckpt = Path((root/'runs/human_targets_20261207_134208/best_checkpoint.txt').read_text().strip())
tok = Tokenizer.from_file(str(SOURCE/'tokenizer.json'))
tok.no_truncation(); tok.no_padding(); tok.add_special_tokens(['[LC]','[SEP]'])
PAD = tok.token_to_id('<|pad|>'); EOS = tok.token_to_id('<|eos|>')
AG = 'FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNAPYNKINQRILVVDPVTSEHELTCQAEGYPKAEVIWTSSDHQVLSGKTTTTNSKREEKLFNVTSTLRINTTTNEIFYCTFRRLDPEENHTAELVIPELPLAHPPNER'
ids = tok.encode(AG + '[SEP]').ids
model = ProGenForCausalLM.from_pretrained(str(ckpt), local_files_only=True).cuda().eval()
N = 40; BATCH = 4; stopped = 0; lens = []
with torch.inference_mode():
    for s in range(0, N, BATCH):
        torch.manual_seed(42 + s)
        inp = torch.tensor([ids]*BATCH, device='cuda')
        out = model.generate(inp, do_sample=True, top_p=0.9, temperature=1.0,
                             max_new_tokens=250, pad_token_id=PAD, eos_token_id=[PAD, EOS])
        for row in out:
            gen = row[len(ids):].tolist()
            hit = [i for i,t in enumerate(gen) if t in (PAD, EOS)]
            if hit: stopped += 1; lens.append(hit[0])
print('생성 %d회 중 정상 종료: %d (%.1f%%)' % (N, stopped, 100.0*stopped/N))
if lens: print('종료까지 토큰 수: 최소 %d 중앙 %d 최대 %d' % (min(lens), sorted(lens)[len(lens)//2], max(lens)))
