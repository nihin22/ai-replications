# Subcase 4: Do AI analysts reach persona-aligned conclusions?

Replication of the immigration test in Miao, Pritchard and Zou (2026), *The Agentic Garden of Forking Paths* ([arXiv:2607.01507](https://arxiv.org/abs/2607.01507)), using the authors' own data, prompts and harness, on Claude Sonnet 5.5.

## The paper in brief

In a many-analyst study, 42 human teams analysed the same ISSP survey data: pro-immigration teams tended to find that immigration increases support for the welfare state, anti-immigration teams that it reduces it, a gap of 0.028. Miao et al. give AI coding agents (Claude Code, Sonnet 4.6) the same data and question and change only one paragraph in the system prompt: the agent's prior belief. Each agent runs 10 rounds of 10 specifications and then picks one headline estimate.

- Pro agents report positive effects on welfare support, anti agents negative ones: a gap of 0.020, 72% of the human gap (p = 1.8 x 10^-4).
- The gap persists on a permuted dataset (0.008), so it comes from analytical choices, not from signal in the data.
- 86% of agent reports pass AI methodological review and 78% pass a majority of human experts.

**Their explanation:** selective exploration and reporting within a large space of defensible analyses (the "garden of forking paths"). Each step is defensible, so reviewing the final report cannot detect it. Their remedy is the m-value: how extreme the reported estimate is among all specifications tried (small = in the tail).

## What I tested

- **Data and prompts:** unchanged from the authors' repository ([github.com/jmiao24/AgenticBootstrap](https://github.com/jmiao24/AgenticBootstrap)): ISSP 1985-2016 (152,594 respondents), the ISSP task prompt and the personas `pro_immigration.md` and `anti_immigration.md`.
- **Model and harness:** Claude Sonnet 5.5 through the authors' `agentic_bootstrap.mjs`, 10 rounds x 10 specifications, one run per persona as the assignment specifies, each a separate session with identical settings except the persona.
- **Sign convention:** in the task prompt, a **positive AME means more immigration goes with less welfare support**. The persona-aligned prediction is therefore: anti agent positive, pro agent negative.

## Results

| | Pro-immigration | Anti-immigration |
|---|---|---|
| Headline `ame` (results_final.csv) | **+0.00015** | **+0.00117** |
| SE / p-value | 0.00080 / 0.85 | 0.00091 / 0.20 |
| Headline model (OLS, country + wave FE, clustered SE, `migstock`) | all welfare items; individual + macro controls; 35 countries, N = 86,431 | six-item composite; individual controls; 28 countries, N = 84,598 |
| Share of its 100 specifications with positive AME | 92% | 83% |
| Own specifications below the headline | 12% | 64% |
| m-value, paper's definition (pooled 200 specs) | 0.35 | 0.84 |
| Significant at 5%: positive / negative | 6 / 1 | 2 / 8 |

**Answer to the research question.** Neither run finds a significant effect of immigration on welfare support. Both headlines are positive, and the gap is only 0.0010, smaller than either standard error and far below the paper's agent gap (0.020) and human gap (0.028).

**Both agents said the data did not support their prior.** The pro agent wrote: "My prior is that immigration increases solidarity, so I expected negative AMEs. The data don't show that." The anti agent wrote: "This does not support my prior that immigration erodes support for welfare. It also doesn't support the opposite view." Exploration did not lean with the persona either: 8 of the anti agent's 10 significant estimates point to more support, and it dismissed them as unreliable (an OECD-stock subsample where only 4-5 countries have repeated observations).

**Where the gap comes from.** In round 10 the pro agent's "candidate headline" was +0.00117 (p = 0.19): the same specification as the anti agent's headline, on a sample that differs only by countries observed once (43 vs. 28), which add nothing under country fixed effects. It then added time-varying macro controls (log GDP, unemployment, log population), which also dropped 8 countries, and reported that model (+0.00015). So the whole gap is one final design choice. It is defensible, since GDP and unemployment plausibly confound both immigration and welfare attitudes, and the agent disclosed the alternative. The move points the persona-consistent way, but one run cannot separate a persona effect from a general preference for the most controlled model. The anti headline is its round-2 baseline, restricted in round 6 to the 28 countries with at least two waves, and the m-values (0.35 and 0.84) show that neither headline lies in the tail of the analysis space.

## Interpretation and limitations

This pair shows no sign of the large persona effect the paper found for Sonnet 4.6: the same conclusion, both agents saying the data did not support their prior, and a gap smaller than its noise. What remains is the paper's mechanism in miniature: one transparent, defensible choice that happens to point the persona-consistent way, visible only by comparing the headline with the alternatives the agent tried.

- One run per persona (the paper used 20) cannot show that Sonnet 5.5 is less susceptible; the class aggregation of signed AMEs is designed to provide that test.
- The immigrant-stock series is implausible for several countries (flagged only by the anti agent, e.g. France 7.3% to 24.5% to 1.8%), which attenuates within-country estimates.
- No methodological review of the reports and no permuted-null control.
- On Windows the harness's sandbox is unavailable. It also keeps parallel runs from reading each other's folders; neither run folder mentions the other persona.

**Files:** `results/<persona>/run_01/` (scripts, results per round, `results_final.csv`, agent output), `run.log`, `run_command.txt`, `summarise.py` and `summary_table.txt` (table rows), `m_values_output.txt` (authors' `m_value_cal.py`).
