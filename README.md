# makefun-undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/0xbardia/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/0xbardia/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Undervisited Radar — rank the Roblox games under 25,000 visits most likely to pass 100,000 visits within 30 days. A make.fun program/v1 entry (Node 22, `main.ts` at the repo root, no dependencies, no network, deterministic).

## How it works

`main.ts` reads one snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` (at most 10 eligible game ids, likeliest first) to `/output/<id>.out`. It scores every eligible game with a small logistic model fitted on the kit's 12 public practice snapshots (2,325 eligible games, 68 breakouts). The features are built to separate genuine sustained growth from one-day spikes:

- **Level** — median of the last 3 daily visits (a median, so one huge day can't inflate it), plus a physical 30-day projection that extrapolates the game's block-median growth rate, damped.
- **Growth** — log ratios of recent vs early daily visits, computed over the game's *active* window only (days since its first non-zero day), so a new launch isn't credited with "growth" from its pre-release zeros.
- **Staying power** — share of visits that became favorites, and average session length, which the rules say show, noisily, whether growth lasts.
- **Spike guards** — jump-then-fall (a jump to a peak followed by decay), biggest single-day jump after launch, and the last-day vs recent-median trend, which catch the spike-then-fade archetype that never breaks out.
- **Age and total visits** — a game needs ~75k more visits in 30 days, so where it starts matters.

**The week itself matters.** In a viral week the whole platform drifts up; in a week where nothing breaks out it drifts down. The drift is measured from the *established* games (25k+ visits, never eligible) as the median 7-day and 3-day log growth of their daily visits. On the practice weeks the drift separates the kinds cleanly (no-breakout ≈ −0.15, quiet ≈ −0.05, normal ≈ 0, viral ≈ +0.2). The drift feeds the model and predicts the expected breakout count (≈ 5.97 + 16.56·drift7 + 17.67·drift3). When ~0 breakouts are expected, the answer is the empty list unless some game is very likely (p ≥ 0.6) — any pick scores 0 on a no-breakout week. Otherwise the list length is chosen to maximise the expected checker score given the ranked probabilities and the expected breakout count.

## Local grading

Kit's checker + `grade-local --driver process` (Docker isn't available on this machine; the server grades in its Node 22 sandbox):

- **Dev grade: 84 / 100 — 11 of 13 cases pass.** ex1 scores 1.0 (4/4); all 12 practice snapshots pass at the 0.4 bar except the two quietest weeks, p01 (0.296) and p02 (0.339), which have only 2 breakouts each and are the hardest cases. All three no-breakout weeks (p10–p12) correctly answer the empty list (1.0 each).
- Leave-one-snapshot-out validation of the same model (trained on 11 weeks, tested on the held-out week): mean score 0.675, 10/12 practice weeks pass at 0.4.
- Deterministic: two runs write identical bytes (grade-local L1 regrade reproduced byte for byte). Runtime ≈ 0.2 s per case, far inside the 2 s cap. Compressed size ≈ 4 KB, far under the 1 MiB limit.

## Run it

```sh
node main.ts <snapshot.in> <answer.out>
```

With no arguments it reads the single `<id>.in` under `/input` and writes `/output/<id>.out`, as the grader runs it.
