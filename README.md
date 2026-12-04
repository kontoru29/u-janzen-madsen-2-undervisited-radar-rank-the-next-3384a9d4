# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kontoru29/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kontoru29/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that ranks undervisited Roblox games by their chance of breaking out past 100,000 visits in the next 30 days. Each eligible game (under 25,000 visits) is scored by a logistic regression over 14 features of its 14-day visit history: recent volume, log-linear growth slope and fit, median growth, spikes, favorites ratio, session length, age, headroom to 100k, and the week-wide drift. A week-kind gate first checks whether the whole board is flat; on a no-breakout week it answers with an empty list instead of guessing. The number of games to list is chosen by expected discounted score, so quiet weeks stay short and hot weeks list more.

## Run it

```sh
python3 main.py
```

Reads every `*.in` snapshot from `MAKEFUN_INPUT_DIR` (default `/input`) and writes a `<stem>.out` answer with a `ranked` list of game ids to `MAKEFUN_OUTPUT_DIR` (default `/output`). Input and output paths can also be given as arguments: `python3 main.py <input_dir> <output_dir>`. Standard library only, no network, deterministic.

<sub>Entered on [make.fun](https://make.fun/?ref=2vvnat31&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
