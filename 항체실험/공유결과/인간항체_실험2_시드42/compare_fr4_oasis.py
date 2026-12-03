"""Score IMGT-numbered VH/VL domains from the completed FR4 audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from LoRA import score_oasis_pair, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key_for(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = args.output
    result.mkdir(parents=True, exist_ok=True)
    run = args.run
    work = run / "완전성_점검"
    analysis = run / "분석"
    settings = read_json(analysis / "oasis_settings.json")
    db = Path(settings["database_path"])
    assert db.stat().st_size == settings["database_bytes"] and settings["min_fraction_subjects"] == 0.10
    with (work / "fr4_audit.csv").open(encoding="utf-8-sig", newline="") as f:
        audit = {r["id"]: r for r in csv.DictReader(f) if r["both_canonical_ends"] == "True"}
    scores = read_json(analysis / "oasis_pair_cache.json")
    extra = work / "fr4_oasis_cache.json"
    new_scores = read_json(extra) if extra.exists() else {}
    scores.update(new_scores)
    tasks, rows = {}, []
    for group in ("MAGE", "LoRA"):
        for row in read_json(run / group / "raw_candidates.json"):
            if row["id"] not in audit:
                continue
            vh, vl = row["vh"], row["vl"]
            key = key_for(vh + "|" + vl)
            if key not in scores and key not in tasks:
                annotations = [read_json(analysis / "ANARCI_고유서열" / (key_for(s) + ".json"))
                               for s in (vh, vl)]
                tasks[key] = (key, *annotations, str(db))
            rows.append(dict(id=row["id"], model=group, key=key,
                             vl_extra_residues=int(audit[row["id"]]["vl_tail"])))
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("fork")) as pool:
        for n, (key, score) in enumerate(pool.map(score_oasis_pair, tasks.values()), 1):
            new_scores[key] = scores[key] = score
            if n % 25 == 0:
                write_json(extra, new_scores)
                print(f"OASis {n}/{len(tasks)}", flush=True)
    write_json(extra, new_scores)
    for r in rows:
        r.update(scores[r.pop("key")])
        r["oasis_pass"] = r["oasis_percentile"] >= 0.70
    with (result / "fr4_oasis_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for group in ("MAGE", "LoRA"):
        subset = [r for r in rows if r["model"] == group]
        summary[group] = dict(n=len(subset), median=median(r["oasis_percentile"] for r in subset),
                              pass_count=sum(r["oasis_pass"] for r in subset))
    assert [summary[g]["n"] for g in ("MAGE", "LoRA")] == [945, 818]
    write_json(result / "fr4_oasis_summary.json", summary)
    plot(result, rows, summary)
    print(json.dumps(summary), flush=True)


def plot(result, rows, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for i, (group, label, color) in enumerate([
        ("MAGE", "Before LoRA", "#64768d"), ("LoRA", "After LoRA", "#008778")
    ]):
        values = sorted(r["oasis_percentile"] for r in rows if r["model"] == group)
        n = len(values)
        axes[0].step([0, *values, 1], [0, *[j/n for j in range(1, n+1)], 1],
                     where="post", label=f"{label} (n={n})", color=color, linewidth=2)
        k = summary[group]["pass_count"]
        axes[1].bar(i, 100*k/n, color=color, width=.55)
        axes[1].text(i, 100*k/n + 2, f"{k}/{n} ({k/n:.1%})", ha="center")
    axes[0].axvline(.70, linestyle="--", color="#333333", label="OASis ≥ 0.70")
    axes[0].set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Paired OASis percentile",
                ylabel="Cumulative fraction", title="A  |  Score distribution")
    axes[0].legend(frameon=False)
    axes[1].set(xticks=[0, 1], xticklabels=["Before LoRA", "After LoRA"], ylim=(0, 100),
                ylabel="Passing fraction (%)", title="B  |  Passes OASis ≥ 0.70")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Humanness of FR4-complete VH–VL domains", fontsize=16, fontweight="bold")
    fig.supxlabel("IMGT-numbered domains scored after excluding residues beyond FR4. "
                 "Percentages are conditional on domain completeness.", fontsize=9)
    fig.savefig(result / "FR4_OASis_comparison.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
