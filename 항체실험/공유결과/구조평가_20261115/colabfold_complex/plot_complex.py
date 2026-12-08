"""Summarize rank-1 ColabFold VH:VL:PD-L1 scores and plot the three groups."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def score_row(candidate, lengths, folder):
    files = sorted(folder.glob(f"{candidate}_scores_rank_001_*.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one rank-1 score file for {candidate}, found {len(files)}")
    source = files[0]
    raw = source.read_bytes()
    scores = json.loads(raw)
    h, l, antigen = lengths
    pae = np.asarray(scores["pae"], dtype=float)
    n = h + l + antigen
    if pae.shape != (n, n) or len(scores["plddt"]) != n:
        raise ValueError(f"Score dimensions disagree with three-chain input for {candidate}")
    if not np.isfinite(pae).all() or (pae < 0).any():
        raise ValueError(f"Invalid PAE for {candidate}")
    h_slice, l_slice, antigen_slice = slice(0, h), slice(h, h + l), slice(h + l, n)
    vh_pa, pa_vh = pae[h_slice, antigen_slice].mean(), pae[antigen_slice, h_slice].mean()
    vl_pa, pa_vl = pae[l_slice, antigen_slice].mean(), pae[antigen_slice, l_slice].mean()
    iptm, ptm = float(scores["iptm"]), float(scores["ptm"])
    if not (0 <= iptm <= 1 and 0 <= ptm <= 1):
        raise ValueError(f"Invalid confidence scores for {candidate}")
    return dict(id=candidate, group=candidate.split("_", 1)[0], vh_length=h, vl_length=l,
                pdl1_length=antigen, iptm=iptm, ptm=ptm, mean_plddt=np.mean(scores["plddt"]),
                vh_rows_pdl1_cols_pae=vh_pa, pdl1_rows_vh_cols_pae=pa_vh,
                vl_rows_pdl1_cols_pae=vl_pa, pdl1_rows_vl_cols_pae=pa_vl,
                vh_pdl1_bidirectional_mean_pae=(vh_pa + pa_vh) / 2,
                vl_pdl1_bidirectional_mean_pae=(vl_pa + pa_vl) / 2,
                score_file=source.name, score_sha256=hashlib.sha256(raw).hexdigest())


def plot(rows, output):
    groups = ("MAGE", "LoRA", "CTRL")
    colors = ("#64768d", "#008778", "#e48721")
    panels = (
        ("iptm", "A  |  Complex interface confidence", "ipTM (higher is better)"),
        ("vh_pdl1_bidirectional_mean_pae", "B  |  VH–PD-L1 alignment", "Mean cross-chain PAE (Å)"),
        ("vl_pdl1_bidirectional_mean_pae", "C  |  VL–PD-L1 alignment", "Mean cross-chain PAE (Å)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.9), layout="constrained")
    rng = np.random.default_rng(42)
    for axis, (key, title, label) in zip(axes, panels):
        for x, (group, color) in enumerate(zip(groups, colors)):
            values = [r[key] for r in rows if r["group"] == group]
            axis.scatter(x + rng.uniform(-0.14, 0.14, len(values)), values, color=color,
                         s=40, alpha=0.88, edgecolors="white", linewidths=0.5, zorder=3)
            axis.hlines(median(values), x - 0.20, x + 0.20, color="#252525", linewidth=2, zorder=2)
        axis.set(title=title, ylabel=label, xticks=range(3),
                 xticklabels=["MAGE\n(n=20)", "LoRA\n(n=20)", "Control\n(n=2)"], xlim=(-0.45, 2.45))
        axis.set_ylim(0, 1 if key == "iptm" else 32)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.24)
    fig.suptitle("ColabFold VH + VL + PD-L1 complexes | 42/42 analyzed",
                 fontsize=16, fontweight="bold")
    fig.supxlabel("Rank 1 per complex. Black lines mark medians. PAE averages both directions; lower is better.",
                  fontsize=10)
    fig.savefig(output / "colabfold_complex_summary.png", dpi=220, facecolor="white")
    fig.savefig(output / "colabfold_complex_summary.svg", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="ColabFold input CSV with id and VH:VL:PD-L1")
    parser.add_argument("scores", type=Path, help="Directory containing the 42 rank-1 JSON files")
    args = parser.parse_args()
    with args.inputs.open(encoding="utf-8-sig", newline="") as handle:
        inputs = list(csv.DictReader(handle))
    ids = [r["id"] for r in inputs]
    if len(ids) != len(set(ids)) or Counter(i.split("_", 1)[0] for i in ids) != {"MAGE": 20, "LoRA": 20, "CTRL": 2}:
        raise ValueError("Expected 42 distinct candidates across the three groups")
    rows = [score_row(r["id"], [len(s) for s in r["sequence"].split(":")], args.scores) for r in inputs]
    output = Path(__file__).resolve().parent
    with (output / "colabfold_complex_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {g: {k: median(r[k] for r in rows if r["group"] == g) for k in
                   ("iptm", "vh_pdl1_bidirectional_mean_pae", "vl_pdl1_bidirectional_mean_pae")}
               for g in ("MAGE", "LoRA", "CTRL")}
    (output / "colabfold_complex_medians.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                         encoding="utf-8", newline="\n")
    plot(rows, output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
