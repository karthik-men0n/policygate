# PolicyGate evaluation summary

| Domain | Arm | pass^1 | pass^2 | Wrong writes / 100 | False blocks | Turn p95 (s) | Gate p95 (ms) | % closed-model turns |
|---|---|---|---|---|---|---|---|---|
| retail | base | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| airline | base | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| retail | gated | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| airline | gated | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

- τ²-bench commit: `9daa383b5fe51615248e320759c86a9e100ba5fa`
- User-simulator model: `glm-latest`
- Communicate scorer: `substring`; default seed 300.
- This is not a leaderboard submission.
- Missing result files are shown as `n/a`; no value is estimated or hand-entered.
