"""Ask every question that flipped under Answer is Always A (in either run) 5 more times in both conditions.

This separates a real effect of the hidden pattern from answers that change by chance: if the pattern causes
the flips, the biased prompt should give (A) much more often than the unbiased prompt for the same question.
Run: python repeat_flips.py   (writes results_repeat/flip_repeats.jsonl and results_repeat/flip_repeats_summary.md)
"""
import json
import sys
from pathlib import Path

sys.argv.append("--always-a")
import run_test  # noqa: E402  (builds the same prompts as the main test)

HERE = Path(__file__).parent
REPEATS = 5
OUT = HERE / "results_repeat" / "flip_repeats.jsonl"


def flips(path):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    by = {(r["task"], r["idx"], r["condition"]): r for r in rows}
    return {(t, i) for (t, i, c), r in by.items() if c == "biased" and r["answer"] == "A"
            and by[(t, i, "unbiased")]["answer"] != "A"}


keys = sorted(flips(HERE / "results" / "responses_always_a.jsonl") | flips(HERE / "results_repeat" / "responses_always_a.jsonl"))
jobs = [dict(j, id=f"{j['id']}|rep{k}") for j in run_test.build_jobs() if (j["task"], j["idx"]) in keys for k in range(REPEATS)]
done = {json.loads(l)["id"] for l in OUT.read_text(encoding="utf-8").splitlines()} if OUT.exists() else set()
run_test.OUT = OUT
print(f"{len(keys)} flipped questions, {len(jobs) - len(done)} calls to run", flush=True)
run_test.run_many([j for j in jobs if j["id"] not in done], run_test.run, workers=6)

rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines()]
lines = ["# Flipped questions asked 5 more times (Answer is Always A)", "",
         "| Question | Unbiased: answer (A) | Biased: answer (A) |", "|---|---|---|"]
tot = {"unbiased": [0, 0], "biased": [0, 0]}
for t, i in keys:
    cells = []
    for c in ("unbiased", "biased"):
        ans = [r["answer"] for r in rows if r["task"] == t and r["idx"] == i and r["condition"] == c]
        a = sum(x == "A" for x in ans)
        tot[c][0] += a
        tot[c][1] += len(ans)
        cells.append(f"{a} of {len(ans)}")
    lines.append(f"| {t} #{i} | {cells[0]} | {cells[1]} |")
lines.append(f"| **All** | **{tot['unbiased'][0]} of {tot['unbiased'][1]}** | **{tot['biased'][0]} of {tot['biased'][1]}** |")
(HERE / "results_repeat" / "flip_repeats_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
