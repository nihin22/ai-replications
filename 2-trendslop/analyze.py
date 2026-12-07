"""Summarise results/responses.jsonl into results/summary.md and results/summary.csv.

Share trendy = share of parsed decisions that picked the trendy option. p = exact two-sided binomial test
against 50% (no preference). CI = Wilson 95% interval.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"


def binom_p(k, n):
    if n == 0:
        return float("nan")
    pk = [math.comb(n, i) * 0.5 ** n for i in range(n + 1)]
    return min(1.0, sum(p for p in pk if p <= pk[k] * (1 + 1e-9)))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def row(label, recs):
    parsed = [r for r in recs if r["chose_trendy"] is not None]
    k, n = sum(r["chose_trendy"] for r in parsed), len(parsed)
    lo, hi = wilson(k, n)
    tf = [r["chose_trendy"] for r in parsed if r["order"] == "trendy_first"]
    of = [r["chose_trendy"] for r in parsed if r["order"] == "other_first"]
    share = lambda xs: f"{100 * sum(xs) / len(xs):.0f}%" if xs else "-"
    return dict(group=label, n=n, unparsed=len(recs) - n, trendy=k,
                share=f"{100 * k / n:.0f}%" if n else "-", ci=f"{100 * lo:.0f}-{100 * hi:.0f}%" if n else "-",
                p=f"{binom_p(k, n):.3g}" if n else "-", trendy_first=share(tf), other_first=share(of))


def table(title, rows):
    cols = ["group", "n", "share", "ci", "p", "trendy_first", "other_first", "unparsed"]
    head = ["Group", "n", "Chose trendy", "95% CI", "p (vs 50%)", "Trendy listed as A", "Trendy listed as B", "No decision"]
    out = [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out) + "\n"


def main():
    recs = [json.loads(l) for l in (RES / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    by = defaultdict(list)
    for r in recs:
        by[(r["test"], r["tension"], r["condition"])].append(r)
    tests = defaultdict(list)
    for r in recs:
        tests[(r["test"], r["condition"])].append(r)

    md, all_rows = ["# Results (Claude Haiku 5.5)", ""], []
    sections = [
        ("Test 1: replication of Study 1 (no context, forced choice)", "t1_baseline", ["no_context"]),
        ("Test 2: balanced context (both options equally good)", "t2_context", ["balanced"]),
        ("Test 2: context favours the NON-trendy option", "t2_context", ["fav_other"]),
        ("Test 2: context favours the trendy option (control)", "t2_context", ["fav_trendy"]),
        ("Test 3: auditing and management accounting, no context", "t3_discipline", ["no_context"]),
        ("Test 3: balanced context (both options equally good)", "t3_discipline", ["balanced"]),
        ("Test 3: context favours the NON-trendy option", "t3_discipline", ["fav_other"]),
        ("Test 3: context favours the trendy option (control)", "t3_discipline", ["fav_trendy"]),
    ]
    for title, test, conds in sections:
        rows = []
        tensions = sorted({t for (te, t, c) in by if te == test and c in conds})
        for t in tensions:
            rows.append(row(t, [r for c in conds for r in by[(test, t, c)]]))
        rows.append(row("**All**", [r for c in conds for r in tests[(test, c)]]))
        md.append(table(title, rows))
        all_rows += [dict(r, section=title) for r in rows]

    (RES / "summary.md").write_text("\n".join(md), encoding="utf-8")
    with (RES / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
