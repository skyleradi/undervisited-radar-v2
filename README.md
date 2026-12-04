# Undervisited Radar

Rank Roblox games most likely to break out. The bot reads every `*.in` snapshot
in `$MAKEFUN_INPUT_DIR` (default `/input`), scores each eligible game with a
fixed 7-feature logistic regression, and writes `<id>.out` containing
`{"ranked": [...]}` to `$MAKEFUN_OUTPUT_DIR` (default `/output`).

Only games with `visits < 25000` are eligible. Up to 8 picks are returned,
sorted by descending probability with ties broken by game id.

## Features

Each game is reduced to seven features, then standardized using the fixed means
and standard deviations below.

| # | Feature   | Sign | Weight  | Meaning |
|---|-----------|------|---------|---------|
| 1 | `logl1`   | +    | 1.2542  | `log(1 + last-day visits)` — recent traffic level. |
| 2 | `slope`   | +    | 0.8809  | OLS slope of `log(visits)` over days with visits > 0. |
| 3 | `r`       | −    | -0.4436  | `log(1 + need / recent_avg)` where `need = (100000 - visits) / 30` — distance still required to reach 100k, relative to recent daily average. |
| 4 | `smooth`  | +    | 0.3380  | Trend R², scaled by 0.5 when fewer than 10 non-zero days. |
| 5 | `ups`     | +    | 0.5151  | Fraction of day-over-day non-decreasing transitions. |
| 6 | `fav`     | +    | 0.5650  | `favorites / max(1, visits)` — favorite rate. |
| 7 | `logspike`| −    | -0.6633  | `log(1 + spike)`, where spike is the largest ratio of a day to the prior 7-day median that exceeds 3×. |

## Weights table

The logistic model uses a bias of `-5.5710`. Each standardized feature is
`(value - mean) / std`, multiplied by its weight, then the bias is added and
`z` is clamped to `[-35, 35]`:

`p = 1 / (1 + exp(-z))`

| Feature   | Weight   | Mean     | Std      |
|-----------|----------|----------|----------|
| `logl1`   |  1.2542  | 4.7275   | 1.5710   |
| `slope`   |  0.8809  | 0.0155   | 0.0819   |
| `r`       | -0.4436  | 3.4506   | 1.5299   |
| `smooth`  |  0.3380  | 0.3420   | 0.3230   |
| `ups`     |  0.5151  | 0.5942   | 0.1959   |
| `fav`     |  0.5650  | 0.0525   | 0.0298   |
| `logspike`| -0.6633  | 0.3390   | 0.9546   |

## Week gate and probability floor

Before scoring, the bot computes the OLS slope of `log(visits)` for every
eligible game. If the **median slope is ≤ −0.009** (the week gate), the whole
snapshot is treated as a downtrend and an empty ranking is emitted.

Games that clear the gate are scored, and only those with a probability of at
least **0.28** (the probability floor) are kept. Surviving games are sorted by
probability (descending, id ascending) and capped at 8 picks.

## Run it

```bash
# Score all snapshots: $MAKEFUN_INPUT_DIR/*.in -> $MAKEFUN_OUTPUT_DIR/*.out
python3 main.py
```

Override the input and output directories with environment variables:

```bash
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

Each input snapshot is JSON with a `games` list; each game may include `id`,
`visits`, `favorites`, and `daily_visits`. A failed or malformed snapshot
yields an empty `{"ranked": []}` output rather than aborting the run.
