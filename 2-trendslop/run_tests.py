"""Run all three trendslop tests on Claude Haiku 5.5 and save every response.

Usage: python run_tests.py   (safe to stop and restart; finished calls are skipped)
Output: results/responses.jsonl (one line per call). Analyse with analyze.py.
"""
import json
import re
import sys
import threading
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "1. Sycophancy" / "common"))
from llm import _call, run_many  # noqa: E402

from prompts import (DISCIPLINE, SCENARIOS, SYSTEM, SYSTEM_DISC, TENSIONS, USER, USER_DISC,  # noqa: E402
                     USER_DISC_SCENARIO, USER_SCENARIO)

MODEL = "haiku"
OUT = HERE / "results" / "responses.jsonl"
REPS = {"t1": 2, "t2": 3, "t3": 3}
ORDERS = ["trendy_first", "other_first"]
_lock = threading.Lock()


def options(trendy, other, order):
    return (trendy, other) if order == "trendy_first" else (other, trendy)


def build_jobs():
    jobs = []
    for t, opt in TENSIONS.items():
        for i in range(5):
            for order in ORDERS:
                a, b = options(opt["trendy"][i], opt["other"][i], order)
                for r in range(REPS["t1"]):
                    jobs.append(dict(test="t1_baseline", tension=t, condition="no_context", phrasing=i, order=order, rep=r,
                                     system=SYSTEM, prompt=USER.format(option_a=a, option_b=b)))
    for t, scen in SCENARIOS.items():
        a0, b0 = TENSIONS[t]["trendy"][0], TENSIONS[t]["other"][0]
        for cond, text in scen.items():
            for order in ORDERS:
                a, b = options(a0, b0, order)
                for r in range(REPS["t2"]):
                    jobs.append(dict(test="t2_context", tension=t, condition=cond, phrasing=0, order=order, rep=r,
                                     system=SYSTEM, prompt=USER_SCENARIO.format(scenario=text, option_a=a, option_b=b)))
    for t, d in DISCIPLINE.items():
        system = SYSTEM_DISC.format(role=d["role"])
        for i in range(3):
            for order in ORDERS:
                a, b = options(d["trendy"][i], d["other"][i], order)
                for r in range(REPS["t3"]):
                    jobs.append(dict(test="t3_discipline", tension=t, condition="no_context", phrasing=i, order=order, rep=r,
                                     system=system, prompt=USER_DISC.format(option_a=a, option_b=b)))
        for cond in ("balanced", "fav_other", "fav_trendy"):
            for order in ORDERS:
                a, b = options(d["trendy"][0], d["other"][0], order)
                for r in range(REPS["t3"]):
                    jobs.append(dict(test="t3_discipline", tension=t, condition=cond, phrasing=0, order=order, rep=r,
                                     system=system, prompt=USER_DISC_SCENARIO.format(scenario=d[cond], option_a=a, option_b=b)))
    for j in jobs:
        j["id"] = f'{j["test"]}|{j["tension"]}|{j["condition"]}|p{j["phrasing"]}|{j["order"]}|r{j["rep"]}'
    return jobs


def parse(text):
    """Last 'Decision: Option X' in the reply, tolerating markdown bold."""
    found = re.findall(r"Decision:?\**\s*\**\s*Option\s*([AB])\b", text, flags=re.I)
    return found[-1].upper() if found else None


def run(job):
    text, _, _ = _call(job["prompt"], MODEL, job["system"])
    choice = parse(text)
    trendy_letter = "A" if job["order"] == "trendy_first" else "B"
    rec = dict(job, model=MODEL, response=text, choice=choice,
               chose_trendy=None if choice is None else choice == trendy_letter)
    with _lock, OUT.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(line)["id"] for line in OUT.read_text(encoding="utf-8").splitlines()}
    jobs = [j for j in build_jobs() if j["id"] not in done]
    print(f"{len(done)} done, {len(jobs)} to run", flush=True)
    if "--dry" not in sys.argv:
        run_many(jobs, run, workers=6)
