# 그림·요약 생성. 수치를 소스에 하드코딩하지 않고 평가 산출물에서 읽는다.
# 사용법: python mage_report.py <test_eval 디렉터리> <mage_comparison 디렉터리> [출력 디렉터리]
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

test_eval = Path(sys.argv[1])
comparison = Path(sys.argv[2])
out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path('mage_report')
out.mkdir(parents=True, exist_ok=True)

ev = json.loads((test_eval/'summary.json').read_text())
cmp_ = json.loads((comparison/'summary.json').read_text())

# 두 산출물의 trained 수치가 어긋나면 서로 다른 실행을 섞은 것이다.
for key in ('token_weighted_nll','target_macro_nll'):
    a, b = ev['trained'][key], cmp_['trained'][key]
    if abs(a - b) > 1e-12:
        raise SystemExit('trained %s 불일치: 평가 %r vs 비교 %r (다른 실행의 산출물)' % (key, a, b))
if ev['base']['rows'] != cmp_['rows'] or ev['base']['targets'] != cmp_['targets']:
    raise SystemExit('행/표적 수 불일치')
rows_n, targets_n = cmp_['rows'], cmp_['targets']

test = [
    ('ProGen2-base',            ev['base']['token_weighted_nll'],          ev['base']['target_macro_nll']),
    ('Original MAGE',           cmp_['original_MAGE']['token_weighted_nll'], cmp_['original_MAGE']['target_macro_nll']),
    ('Human-target (selected)', ev['trained']['token_weighted_nll'],       ev['trained']['target_macro_nll']),
]

with (out/'comparison.csv').open('w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['split','model_or_stage','token_weighted_nll','target_macro_nll'])
    for row in test:
        w.writerow(['test', *row])

def save(fig, name):
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(out/('%s.%s' % (name, ext)), dpi=180)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(7,4))
for j, label, color in ((1,'Token weighted','#245389'), (2,'Target macro','#ba581f')):
    y = [r[j] for r in test]
    ax.bar([i + (j-1.5)*0.36 for i in range(len(test))], y, width=0.35, label=label, color=color)
    for i, v in enumerate(y):
        ax.text(i + (j-1.5)*0.36, v, '%.4f' % v, ha='center', va='bottom', fontsize=7)
ax.set_xticks(range(len(test)), [r[0] for r in test])
ax.set_ylabel('NLL (lower is better)')
ax.set_title('Held-out test: %d pairs, %d targets' % (rows_n, targets_n))
ax.legend()
save(fig, 'test')

paired = comparison/'paired_targets.csv'
with paired.open(encoding='utf-8-sig') as f:
    deltas = sorted((float(r['mage_nll']) - float(r['trained_nll']), r['uniprot']) for r in csv.DictReader(f))
wins = sum(1 for d, _ in deltas if d > 0)
if wins != cmp_['trained_wins']:
    raise SystemExit('표적 승수 불일치: 그림 %d vs summary %d' % (wins, cmp_['trained_wins']))
fig, ax = plt.subplots(figsize=(8,10))
ax.barh(range(len(deltas)), [d for d, _ in deltas],
        color=['#245389' if d > 0 else '#ba581f' for d, _ in deltas])
ax.set_yticks(range(len(deltas)), [u for _, u in deltas], fontsize=7)
ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel('Original MAGE NLL minus human-target NLL')
ax.set_title('Held-out targets: positive favors human-target (%d/%d)' % (wins, len(deltas)))
save(fig, 'target_differences')

print(json.dumps({'out': str(out), 'rows': rows_n, 'targets': targets_n,
                  'trained_wins': wins,
                  'test': {r[0]: {'token_weighted_nll': r[1], 'target_macro_nll': r[2]} for r in test}},
                 indent=2, ensure_ascii=False))
