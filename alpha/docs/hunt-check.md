# The long check of the edge hunt

Date: 2026-12-28.
In short: on markets without any skill, 0 of 60 hunts gave an idea a corrected number of 10% or less; on a list of survivors without skill, 2 of 12 did.

Written by `alpha/tests/oracles/hunt_check.py`. Every market here is made up. Run it again after a change of `reading.py` or `correct.py`.

- Each world: 120 linked stocks, 1600 days, fat tails; 436 ideas and 100 coin tosses in each hunt. The two switches on the VIX are left out, because a made-up market has none.
- Seeds: 0 to 59 for the markets without skill, and from 0 on for each other world.
- 10% is where this page counts. The hunt draws no line.

## Markets without skill

- Hunts: 60; second looks in a hunt: 7.3.
- Hunts with at least one idea at 10% or less: 0 (0%).
- Theory gives about 10 in 100 such hunts when ideas are read before costs. They are read after costs, so luck has to beat the costs too, and fewer are named.
- Ideas at 10% or less, all hunts together: 0.
- Coin tosses that looked better than 1 in 20 luck: 5.8% (5% are expected).

## A planted edge: more money is traded in a stock before it rises

| Its size | Hunts | Its second look, a year after costs | It stands first | It has 10% or less | Other ideas at 10% or less |
|---|---|---|---|---|---|
| 0.03% a day | 12 | 3% | 3 | 0 | 0 |
| 0.06% a day | 12 | 8% | 10 | 6 | 4 |
| 0.12% a day | 12 | 23% | 12 | 12 | 6 |

## Survivors only, without skill

The list is the 120 of 600 stocks with the most money traded on the last day.

- Hunts: 12; with at least one idea at 10% or less: 2.
- Ideas at 10% or less, all hunts together: 2.
