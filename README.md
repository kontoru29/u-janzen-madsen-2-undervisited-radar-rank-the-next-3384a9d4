# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kontoru29/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kontoru29/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that ranks undervisited Roblox games by their chance of breaking out past 100,000 visits in the next 30 days. Each eligible game (under 25,000 visits) is scored by a rank-average ensemble of two fitted models over its 14-day visit history: a logistic regression over 14 features (recent volume, log-linear growth slope and fit, median growth, spikes, favorites ratio, session length, age, headroom to 100k, and the week-wide drift) and a ridge regression over 20 features that predicts log future visits and converts it to the probability of reaching 100k. The 20-feature set adds late-acceleration signals (share of rising days, last-3-days vs mid-history, last-3-days vs early peak) and young-game interactions. The ensemble ranks by 0.4 * rank(logistic) + 0.6 * rank(ridge). A week-kind gate first checks whether the whole board is flat; on a no-breakout week it answers with an empty list instead of guessing. The number of games to list is chosen by expected discounted score, so quiet weeks stay short and hot weeks list more.

## Run it

```sh
python3 main.py
```

Reads every `*.in` snapshot from `MAKEFUN_INPUT_DIR` (default `/input`) and writes a `<stem>.out` answer with a `ranked` list of game ids to `MAKEFUN_OUTPUT_DIR` (default `/output`). Input and output paths can also be given as arguments: `python3 main.py <input_dir> <output_dir>`. Standard library only, no network, deterministic.

## Revision history

- Round 1 (4 Dec 2026): 14-feature logistic forecaster, 68/100 dev points, 9 of 13 practice cases pass at bar 0.4.
- Round 3 (6 Dec 2026, final round): logreg + ridge rank-average ensemble (ridge share 0.6) over 20 features. Leave-one-week-out improves to 7.12 total nDCG and 68 dev points (from 6.81 / 60); full-fit practice total rises to 8.35 nDCG (from 8.05), with quiet weeks p01 0.25 (from 0.23), p02 0.20 (from 0.17), p04 0.49 (from 0.34), p07 0.36 (from 0.32). The no-breakout gate is unchanged and still perfect on practice.

<sub>Entered on [make.fun](https://make.fun/?ref=2vvnat31&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
