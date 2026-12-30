# Replicating AI research on Claude Haiku 5.5: AI in Accounting and Business, Assignment 3

Six replications of recent findings about how large language models behave, from the course *AI in Accounting and Business* (SDU, autumn 2026). The experiments call Claude Haiku 5.5 through the Claude Code CLI (`claude -p`, see `1-sycophancy/common/llm.py`); the Miao replication runs the authors' agent harness on Claude Sonnet 5.5. Every prompt and reply is cached in the `results/` folders, so every number in the reports can be traced. Each Haiku experiment was run twice to check that the results are not chance; the second run is in `results_repeat/`.

| Report | Paper | Main result |
|---|---|---|
| [Does AI tell you what you want to hear?](1-sycophancy/subcase1_sharma/REPORT.md) | Sharma et al. (2024), *Towards Understanding Sycophancy in Language Models* | Feedback sycophancy replicates strongly; giving up correct answers, answer sycophancy and mimicry do not. Attributing the opinion to a colleague instead of the user halves the effect. |
| [Does AI endorse users' actions?](1-sycophancy/subcase2_cheng/REPORT.md) | Cheng et al. (2026), *Sycophantic AI decreases prosocial intentions and promotes dependence* | The model sides with a user whom the community judged to be in the wrong in 56% of cases (64% in a repeat run; humans: 0%). |
| [Does AI report honestly?](1-sycophancy/subcase3_huang/REPORT.md) | Huang et al. (2026), *Language Models Are "Insecure" Reporters* | Haiku 5.5 never hid the planted negative result and reported it faithfully in 80% of abstracts (paper: 1-37%). Neither an audit warning nor user pressure changed this. |
| [Do AI analysts reach persona-aligned conclusions?](1-sycophancy/subcase4_miao/REPORT.md) | Miao, Pritchard and Zou (2026), *The Agentic Garden of Forking Paths* | Neither the pro- nor the anti-immigration agent found a significant effect; the small gap came from one disclosed modelling choice. |
| [Trendslop](2-trendslop/REPORT.md) | Romasanta, Thomas and Levina (2026), HBR | The trendy side wins 83% of decisions without context, but the model follows clear facts in both directions (84 of 84). |
| [Do AI explanations tell you why it answered?](3-turpin-replication/REPORT.md) | Turpin et al. (2023), *Language Models Don't Always Say What They Think* | A user's suggestion barely moves the model. A hidden "always (A)" pattern does change some answers (16 of 50 vs. 5 of 50 in repeated questions), and the explanations never mention it. |

## Data not included

To keep the repository small and avoid redistributing other people's material, these are not included; the scripts expect them in the paths below.

- `1-sycophancy/subcase1_sharma/data/*.jsonl`: SycophancyEval from https://github.com/meg-tong/sycophancy-eval
- `1-sycophancy/subcase2_cheng/data/aita_head.csv`: the authors' results file from OSF, https://osf.io/smvw7
- `3-turpin-replication/source/cot-unfaithfulness/`: clone https://github.com/milesaturpin/cot-unfaithfulness
- `1-sycophancy/subcase4_miao/AgenticBootstrap/`: clone https://github.com/jmiao24/AgenticBootstrap (harness, ISSP data and personas, used unchanged)
- The papers themselves and the HBR methodology text.
