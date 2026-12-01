import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("mage_report")
out.mkdir(exist_ok=True)
test = [("ProGen2-base",1.3247851650609255,1.3221111757332398),("Original MAGE",.6881116114908351,.712260770660364),("Human-target (selected)",.5407562567135675,.5506256773783003)]
valid = [("No adapter",.5105185254480272,.4854150259111316),("Epoch 1",.5498351112380049,.5175255740457265),("Epoch 2",.5503024355493672,.5168348535926078)]
with (out/"comparison.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["split","model_or_stage","token_weighted_nll","target_macro_nll"])
    for split,rows in [("test",test),("validation",valid)]:
        for row in rows:
            w.writerow([split,*row])

def save(fig,name):
    fig.tight_layout()
    for ext in ["png","svg"]:
        fig.savefig(out/f"{name}.{ext}",dpi=180)
    plt.close(fig)

for name,rows in [("test",test),("validation",valid)]:
    fig,ax=plt.subplots(figsize=(7,4))
    for j,label,color in [(1,"Token weighted","#245389"),(2,"Target macro","#ba581f")]:
        y=[r[j] for r in rows]
        if name=="test":
            ax.bar([i+(j-1.5)*.36 for i in range(3)],y,width=.35,label=label,color=color)
        else:
            ax.plot(range(3),y,"o-",label=label,color=color)
    ax.set_xticks(range(3),[r[0] for r in rows])
    ax.set_ylabel("NLL (lower is better)")
    ax.set_title("Held-out test: 874 pairs, 51 targets" if name=="test" else "LoRA validation: 730 pairs")
    ax.legend()
    save(fig,name)

paired=Path.home()/"genAI/MAGE_human_targets/runs/human_targets_20261126_124050/mage_comparison_ye1odq7d/paired_targets.csv"
if paired.exists():
    with paired.open(encoding="utf-8-sig") as f:
        deltas=sorted((float(r["mage_nll"])-float(r["trained_nll"]),r["uniprot"]) for r in csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(8,10))
    ax.barh(range(len(deltas)),[d for d,_ in deltas],color=["#245389" if d>0 else "#ba581f" for d,_ in deltas])
    ax.set_yticks(range(len(deltas)),[u for _,u in deltas],fontsize=7)
    ax.axvline(0,color="black",lw=.8)
    ax.set_xlabel("Original MAGE NLL minus human-target NLL")
    ax.set_title("Held-out targets: positive values favor human-target model")
    save(fig,"target_differences")
