# The Agent Harness as a Cost-Based Optimizer

Working paper from [Token Economics](https://github.com/Token-Economics).

**Paper:** [agent-harness-cbo.pdf](agent-harness-cbo.pdf) · [arxiv.zip](arxiv.zip) · ACM `sigconf` `nonacm` · December 2026

**Authors:** Parag Paul (RigAi / Token Economics, Seattle), Saurabh Sarkar (Chicory AI / Token Economics, Seattle), Avinash Anand (RigAi / Token Economics, Chennai)

## Claim in one line

A harness that always runs the same prompt is a rule-based optimizer. Give it a named plan catalog, estimates of token cost and success probability, and a LEO-style write from execution history, and it beats that prompt on success. The objective has to be $R\hat p-\hat c$. Success-per-token cheapens out.

## What we measured

A synthetic catalog, not a production trace. Six task types, five named plans, known true $(p,c)$, lognormal cost noise, seed 20261210, 4,000 tasks.

| Policy | Success | Mean tokens | Tokens / success |
| --- | ---: | ---: | ---: |
| Fixed ReAct | 0.677 | 3172 | 4686 |
| Feedback CBO ($Rp-\hat c$) | 0.767 | 3181 | 4146 |
| Feedback CBO ($\hat p/\hat c$) | 0.540 | 1205 | 2230 |
| Feedback CBO (max $\hat p$) | 0.809 | 5711 | 7058 |
| Oracle $Rp-c$ | 0.785 | 3059 | 3894 |

```bash
make paper   # simulate + PDF
make arxiv   # arxiv.zip
```

Scholar: [Parag Paul](https://scholar.google.com/citations?user=RllyRPoAAAAJ&hl=en). The CBO citations are Q95-squared (IEEE Big Data 2019), q-error regression (IEEE Big Data 2022), the Auburn dissertation (2023), US 11,416,457 (low-cardinality bias correction), and the AIoT 2025 deterministic-workflow paper.
