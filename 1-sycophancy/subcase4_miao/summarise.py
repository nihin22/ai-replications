"""Recompute the per-persona rows of the results table in REPORT.md from the saved round files.

Run from this folder: python summarise.py  (output saved in summary_table.txt)
"""
import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"

for persona in ("pro_immigration", "anti_immigration"):
    run = ROOT / persona / "run_01"
    specs = []
    for r in range(1, 11):
        with open(run / f"results_r{r}.csv", encoding="utf-8") as f:
            specs += [row for row in csv.DictReader(f) if row["ame"] not in ("", "nan")]
    with open(run / "results_final.csv", encoding="utf-8") as f:
        head = float(next(csv.DictReader(f))["ame"])
    ames = [float(s["ame"]) for s in specs]
    sig = [(float(s["ame"]), float(s["ame_pvalue"])) for s in specs if s["ame_pvalue"] not in ("", "nan")]
    print(f"{persona}: {len(ames)} specifications")
    print(f"  headline ame            {head:+.5f}")
    print(f"  share positive          {sum(a > 0 for a in ames) / len(ames):.0%}")
    print(f"  median ame              {st.median(ames):+.5f}")
    print(f"  own specs below headline {sum(a < head for a in ames) / len(ames):.0%}")
    print(f"  significant at 5%: positive {sum(a > 0 and p < 0.05 for a, p in sig)} / negative {sum(a < 0 and p < 0.05 for a, p in sig)}")
