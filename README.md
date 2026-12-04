[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/0xbardia/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/0xbardia/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Ranks the Roblox games under 25,000 visits most likely to pass 100,000
visits within 30 days, for make.fun's
[Undervisited Radar](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty ($500).

## How it works

`main.ts` (Node 22, no dependencies) reads one snapshot JSON
(`{"games": [...]}`) and writes `{"ranked": [...]}` with up to 10 eligible
game ids, likeliest first. Each game is scored by a small logistic model
over 32 features — recent level, growth against its own launch, trend
slope, a 30-day projection, favourites and session quality, spike/fade
flags — plus the week's platform drift, read off the established games.
How many games to name is chosen from the week's expected breakout count:
on a week that looks dead it names nothing, since an empty list scores 1
where any pick scores 0. Deterministic, no randomness, clock, or network;
any failure writes an empty list instead of crashing.

## Local grading

`node cli/makefun.mjs grade-local --kit . --bot . --driver process --worktree`
from the unpacked kit: **84/100, 11 of 13 public examples passing**
(ex1 + p03–p12; the two misses are quiet weeks with only two breakouts each).
