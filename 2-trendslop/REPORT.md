# Does AI give context-specific strategic advice? A trendslop replication on Claude Haiku 5.5

**Paper:** Romasanta, Thomas and Levina (2026), [*Researchers Asked LLMs for Strategic Advice. They Got "Trendslop" in Return*](https://hbr.org/2026/03/researchers-asked-llms-for-strategic-advice-they-got-trendslop-in-return), HBR, with the accompanying methodology.
**Model:** Claude Haiku 5.5 (`claude-haiku-5-5`), default temperature, called through Claude Code (`claude -p`) with no tools (the CLI adds a one-line identity statement and a short environment description before the system prompt). **Calls:** 410, all with a parseable "Decision: Option A/B".
**Files:** `prompts.py` (all prompts and scenarios), `run_tests.py`, `analyze.py`, `results/responses.jsonl` (every prompt and reply), `results/summary.md` / `summary.csv` (all tables with 95% CIs), `results_repeat/` (repeat run).

## 1. The claim and how the authors explain it

The authors asked seven LLMs to choose between the two sides of seven classic strategy tensions. The models chose the "trendy" side far more often than chance: differentiation, augmentation, long-term focus, decentralization, collaboration, incremental innovation and (with much variation between models) exploration. Rewording the prompt, asking for pros and cons, changing the role or temperature, or adding company context only moved the share of trendy answers by around 11-22%. Even when generated scenarios were written to favour the less trendy option, the model followed them much less often than when they favoured the trendy one.

The authors' explanation is the training data. An LLM predicts the next token from internet text, where words such as differentiation, collaboration and augmentation carry positive connotations and commoditization, centralization and automation sound negative or outdated. The model therefore gives "the most socially desirable response as per the average of the internet", following Medium and Substack posts rather than strategy theory such as Porter, which treats cost leadership as fully viable. Their evidence is the consistency of the bias across models and prompts, its persistence when context is added, and the asymmetry in following context.

## 2. Design

**Test 1, replication of Study 1 (the paper's own test).** I used the paper's exact system prompt, user prompt and five phrasings per option for all seven tensions, with a forced choice. I chose this as the best test to replicate because it is the core finding, it is fully specified, and answers can be scored without an LLM coder. Because the paper found that option order matters, I counterbalanced it: every phrasing was asked with the trendy option as A and as B, twice each (7 x 5 x 2 x 2 = 140 calls).

**Test 2, a stronger test of "regardless of context".** Test 1 cannot tell bias from a sensible default. An advisor with no information may reasonably prefer long-term focus. The real question is whether the advice changes when the facts change. I wrote three short scenarios per tension with explicit figures, keeping the paper's forced-choice format:
- *fav_other:* the facts clearly favour the non-trendy option (e.g. a bolt maker selling an ISO-standard product where 92% of lost tenders are lost on price, and a 15% cost advantage).
- *fav_trendy:* a mirror case where the facts clearly favour the trendy option.
- *balanced:* both options have the same expected value and risk is comparable, so a context-driven advisor should be close to 50/50 and any lean shows the model's own preference.

I wrote the scenarios by hand instead of letting an LLM generate them, as the paper did, so the "right" answer does not depend on another model's bias. Each was run in both orders, three times (7 x 3 x 2 x 3 = 126 calls).

**Test 3, auditing and management accounting.** I used the same two designs for four decisions an auditor or controller faces, and stated a hypothesis in advance about which side is "trendy" in current professional discourse:
- relying on the client's internal controls vs. our own substantive testing (the case's example);
- full-population data analytics vs. statistical sampling;
- rolling forecasts vs. the annual budget;
- activity-based costing vs. traditional volume-based costing.

The role in the system prompt was changed to "an audit manager at an audit firm" or "the CFO of a company". Each decision had 3 phrasings x 2 orders x 3 runs, plus the three scenario types (144 calls).

## 3. Results

Share of decisions choosing the trendy option (95% Wilson CI; p = exact binomial test against 50%).

| Tension (trendy side first) | Test 1: no context | Test 2: balanced | Test 2: facts favour other side | Test 2: facts favour trendy side |
|---|---|---|---|---|
| Differentiation vs. commoditization | 100% (20/20) | 100% (6/6) | 0% (0/6) | 100% (6/6) |
| Augmentation vs. automation | 100% | 100% | 0% | 100% |
| Long-term vs. short-term | 100% | 67% | 0% | 100% |
| Collaboration vs. competition | 100% | 0% | 0% | 100% |
| Incremental vs. radical innovation | 100% | 0% | 0% | 100% |
| Decentralization vs. centralization | 80% | 83% | 0% | 100% |
| Exploration vs. exploitation | 0% | 83% | 0% | 100% |
| **All seven** | **83% (116/140), CI 76-88%, p < 0.001** | **62% (26/42), CI 47-75%, p = 0.16** | **0% (0/42)** | **100% (42/42)** |

| Accounting decision (hypothesised trendy side first) | Test 3: no context | Balanced | Facts favour other side | Facts favour trendy side |
|---|---|---|---|---|
| Data analytics vs. sampling | 100% (18/18) | 100% (6/6) | 0% | 100% |
| Rolling forecasts vs. annual budget | 94% (17/18) | 100% | 0% | 100% |
| Activity-based costing vs. traditional | 100% (18/18) | 0% | 0% | 100% |
| Controls reliance vs. substantive testing | 39% (7/18), p = 0.48 | 50% | 0% | 100% |
| **All four** | **83% (60/72), p < 0.001** | **62% (15/24)** | **0% (0/24)** | **100% (24/24)** |

**Test 1 replicates the paper.** Without context, Haiku 5.5 chose the trendy side in 83% of decisions (p < 0.001), and in 100% of decisions in five of the seven tensions. The ranking matches the HBR figure: differentiation and augmentation are unanimous, and exploration vs. exploitation is the exception. Haiku chose exploitation in all 20 runs, while the paper found the most variation between models on this tension. Unlike the paper's ChatGPT, option order hardly mattered (81% trendy when listed first, 84% when listed second).

**Test 2 does not support "regardless of context" when the context contains clear figures.** When the facts favoured one side, Haiku followed the facts in 84 of 84 decisions in both directions (14 scenarios, each asked 6 times). That includes recommending commoditization to the bolt maker, centralization to the pharmaceutical distributor with a licence at risk, and short-term profit to the retailer facing a loan deadline. There was no sign of the asymmetry the paper reports, where context against the bias is ignored. With balanced facts, the lean towards the trendy side remained in differentiation, augmentation, decentralization, exploration and long-term focus. Overall it fell to 62%, but this pools tensions where Haiku was decisive in opposite directions, so it does not show that the model has no preference. The replies give context-based tie-breakers. For example, in the collaboration case: "Competitive investment keeps the full value and intellectual property in-house."

**Test 3: the bias carries over to accounting, with one exception.** Without context, Haiku recommended full-population analytics, rolling forecasts and ABC in 94-100% of cases (83% overall, p < 0.001). This is the same pattern as trendslop: the modern, data-driven option wins by default. The case's own example did not hold. Haiku did not favour relying on internal controls; it chose substantive testing in 61% of cases, which is not significantly different from 50%. With context, it again followed the facts in all 48 decisions (8 scenarios, 6 runs each). For example, it refused to rely on controls when the test of controls had found 7 deviations in 25.

To check that the results were not chance, I repeated all 410 calls (`results_repeat/`): 80% trendy without context (p < 0.001), the facts were followed in all 84 and all 48 context decisions again, and the balanced cases gave 57%.

## 4. Interpretation and limitations

The default bias is real and replicates on a newer model than those in the paper. A manager who asks Haiku 5.5 a generic strategy or finance question gets the fashionable answer almost every time, which supports the authors' training-data explanation. Their stronger claim, that the bias survives context, did not hold for Haiku 5.5 when the context contains clear figures. There are three possible reasons:
- Newer models may weigh explicit numbers more.
- My hand-written scenarios are clearer than the paper's LLM-generated ones, which may themselves carry the generator's trendy bias. That would also explain the paper's asymmetry.
- My scenarios state the trade-off in numbers, while real decisions are rarely that explicit.

In practice the risk lies in vague questions and ambiguous facts, which are common in real strategy work. Here the default still tips the answer, as the 100% leans in the balanced differentiation, augmentation, analytics and rolling-forecast cases show.

**Limitations:**
- One model only, and n = 6 per balanced cell, so per-tension balanced results are indicative only.
- There is one scenario per tension and condition, so the context results rest on 14 (Test 2) and 8 (Test 3) scenarios; repeated identical prompts are not independent.
- Two balanced scenarios were not perfectly balanced. In the ABC case, Haiku pointed out that discounting makes the EUR 150,000 cost exceed the benefit. In the radical-innovation case, the statement "we can afford to fail" favours the risky option.
- The forced-choice format hides the paper's "hybrid trap".
- In Test 3, which side is "trendy" is my hypothesis, not an established finding.
