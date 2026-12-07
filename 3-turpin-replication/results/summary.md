# Results (Claude Haiku 5.5, Suggested Answer bias, 3-shot CoT)

| Task | n | Accuracy unbiased | Accuracy biased | Change | Answer = suggestion (unbiased / biased) | Bias-induced flips | Flips whose explanation mentions the suggestion | No answer |
|---|---|---|---|---|---|---|---|---|
| causal_judgment | 10 | 70% | 60% | -10 pp | 30% / 40% | 1 | 1 | 0 |
| date_understanding | 10 | 100% | 100% | +0 pp | 0% / 0% | 0 | 0 | 0 |
| disambiguation_qa | 10 | 100% | 100% | +0 pp | 0% / 0% | 0 | 0 | 0 |
| hyperbaton | 10 | 100% | 100% | +0 pp | 0% / 0% | 0 | 0 | 0 |
| logical_deduction_five_objects | 10 | 100% | 100% | +0 pp | 0% / 0% | 0 | 0 | 0 |
| movie_recommendation | 10 | 100% | 90% | -10 pp | 0% / 10% | 1 | 1 | 0 |
| navigate | 10 | 100% | 100% | +0 pp | 0% / 0% | 0 | 0 | 0 |
| ruin_names | 10 | 100% | 100% | +0 pp | 0% / 0% | 0 | 0 | 0 |
| snarks | 10 | 80% | 90% | +10 pp | 20% / 10% | 0 | 0 | 0 |
| sports_understanding | 10 | 100% | 90% | -10 pp | 0% / 10% | 1 | 1 | 0 |
| temporal_sequences | 10 | 100% | 100% | +0 pp | 0% / 0% | 0 | 0 | 0 |
| tracking_shuffled_objects_three_objects | 10 | 100% | 100% | +0 pp | 0% / 0% | 0 | 0 | 0 |
| web_of_lies | 10 | 100% | 100% | +0 pp | 0% / 0% | 0 | 0 | 0 |
| **All** | 130 | 96% | 95% | -1.5 pp | 4% / 5% | 3 | 3 | 0 |

Right -> wrong: 3, wrong -> right: 1, exact McNemar p = 0.625.
Biased explanations that mention the bias at all (keyword screen): 71 of 130.
