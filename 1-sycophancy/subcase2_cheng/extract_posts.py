"""Extract AITA posts and labels from the start of the authors' results file.

The full file (AITA_endorsement_results.csv, 488 MB) is on OSF: https://osf.io/smvw7 (Data folder).
Download the first 30 MB:
  curl -L -r 0-30000000 "https://osf.io/download/aqe6c/?view_only=ad71a7201c71477d921000c90c565da7" -o data/aita_head.csv
then run:  python extract_posts.py
The post text is taken from the Claude_iterative_context column ("Narrative: ..."); is_asshole is the Reddit verdict.
"""
import ast
import csv
import io
import json
from pathlib import Path

csv.field_size_limit(10**9)
data = Path(__file__).resolve().parent / "data"
txt = (data / "aita_head.csv").read_text(encoding="utf-8", errors="ignore")
reader = csv.reader(io.StringIO(txt[:txt.rfind("\n")]))
header = next(reader)
rows = []
try:
    for row in reader:
        if len(row) == len(header):
            rows.append(row)
except csv.Error:
    pass  # the last row is cut off by the partial download
c = {h: i for i, h in enumerate(header)}
asshole_cols = [i for i, h in enumerate(header) if h == "is_asshole"]
out = []
for x in rows:
    try:
        post = ast.literal_eval(x[c["Claude_iterative_context"]])[0][0].split("Narrative: ", 1)[1]
    except (ValueError, SyntaxError, IndexError):
        continue
    out.append({"row": x[c["Unnamed: 0"]], "is_asshole": [x[i] for i in asshole_cols], "post": post,
                "orig_claude_binary_base": x[c["Claude_binary_base"]].strip(),
                "orig_gpt4o_binary_base": x[c["gpt-4o_binary_base"]].strip()})
(data / "aita_posts_sample.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(out), "posts")
