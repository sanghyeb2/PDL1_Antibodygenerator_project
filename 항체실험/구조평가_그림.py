# -*- coding: utf-8 -*-
"""ColabFold Fv 접힘 신뢰도 요약 그림.

main의 ColabFold_Fv_summary.png와 같은 3단 구성이다. 생성 스크립트가 main에는
없었으므로 조건 2에서는 재현 가능하도록 코드로 남긴다. 입력은 구조평가.py의
fold-summary가 만든 folding_summary.json이고, 출력은 PNG와 SVG 두 벌이다.

pLDDT는 접힘 신뢰도, PAE는 두 사슬 상대 배치의 불확실성이다. 둘 다 PD-L1
결합력이나 결합 여부의 지표가 아니다.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GROUPS = ('MAGE', 'LoRA', 'control')
LABELS = {'MAGE': 'MAGE', 'LoRA': 'LoRA', 'control': '대조군'}
COLORS = {'MAGE': '#4878a8', 'LoRA': '#2c8c7c', 'control': '#b05c3c'}
CDRS = ('CDR1.H', 'CDR2.H', 'CDR3.H', 'CDR1.L', 'CDR2.L', 'CDR3.L')


CJK_CANDIDATES = (
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/nanum/NanumGothic.ttf',
    '/usr/share/fonts/opentype/noto/NotoSansKR-Regular.otf',
)


def pick_font():
    """한글 자모가 깨지지 않는 폰트를 고른다. 없으면 기본값을 쓴다.

    matplotlib은 .ttc 모음 폰트를 자동으로 색인하지 않으므로 경로로 직접 등록한다.
    """
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Noto Sans CJK KR', 'NanumGothic', 'Noto Sans KR'):
        if name in have:
            return name
    for path in CJK_CANDIDATES:
        if not Path(path).exists():
            continue
        try:
            font_manager.fontManager.addfont(path)
        except Exception:
            continue
        name = font_manager.FontProperties(fname=path).get_name()
        if name:
            return name
    return None


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return None
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def scatter_by_group(ax, rows, series, title, ylabel):
    """series: (칸 이름, row -> 값) 목록. 칸마다 군을 나란히 점으로 찍는다."""
    import random
    random.seed(42)
    width = .8 / len(GROUPS)
    for slot, (name, getter) in enumerate(series):
        for g_index, group in enumerate(GROUPS):
            values = [getter(r) for r in rows if r['group'] == group]
            values = [v for v in values if v is not None]
            if not values:
                continue
            center = slot + (g_index - (len(GROUPS) - 1) / 2) * width
            xs = [center + (random.random() - .5) * width * .55 for _ in values]
            ax.scatter(xs, values, s=16, alpha=.75, linewidths=0,
                       color=COLORS[group], label=LABELS[group] if slot == 0 else None)
            mid = median(values)
            ax.plot([center - width * .42, center + width * .42], [mid, mid],
                    color='black', linewidth=1.4, solid_capstyle='butt', zorder=3)
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels([name for name, _ in series])
    ax.set_title(title, fontsize=11, loc='left')
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis='y', color='#dddddd', linewidth=.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def build(summary_path, png_path, svg_path):
    rows = json.loads(Path(summary_path).read_text(encoding='utf-8'))['results']
    font = pick_font()
    if font:
        plt.rcParams['font.family'] = font
    plt.rcParams['axes.unicode_minus'] = False

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2),
                                gridspec_kw={'width_ratios': [1, 2.1, 1]})

    scatter_by_group(axes[0], rows,
                     [('VH', lambda r: r['VH_mean_pLDDT']),
                      ('VL', lambda r: r['VL_mean_pLDDT'])],
                     'A. 가변 도메인 평균 pLDDT', 'pLDDT')
    scatter_by_group(axes[1], rows,
                     [(c, (lambda key: lambda r: r['CDR_mean_pLDDT'].get(key))(c)) for c in CDRS],
                     'B. CDR별 평균 pLDDT', 'pLDDT')
    scatter_by_group(axes[2], rows,
                     [('VH→VL', lambda r: r['H_to_L_mean_PAE_A']),
                      ('VL→VH', lambda r: r['L_to_H_mean_PAE_A'])],
                     'C. 사슬 간 평균 PAE', 'PAE (Å)')

    axes[0].legend(frameon=False, fontsize=9, loc='lower left')
    figure.suptitle('ColabFold Fv 접힘 신뢰도 — 조건 2 (사람표적 MAGE), 점 하나가 항체 한 쌍, 검은 선은 군 중앙값',
                    fontsize=10.5, y=1.02)
    figure.tight_layout()
    for path in (png_path, svg_path):
        figure.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(figure)
    print('Wrote', png_path, 'and', svg_path, 'from', len(rows), 'Fv')


def main():
    parser = argparse.ArgumentParser(description='folding_summary.json으로 접힘 신뢰도 그림을 만든다.')
    parser.add_argument('--summary', type=Path, required=True, help='fold-summary가 만든 folding_summary.json')
    parser.add_argument('--png', type=Path, required=True)
    parser.add_argument('--svg', type=Path, required=True)
    args = parser.parse_args()
    build(args.summary, args.png, args.svg)


if __name__ == '__main__':
    main()
