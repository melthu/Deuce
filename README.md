# Deuce

Win probabilities for men's singles on the Badminton World Federation (BWF) World Tour. Deuce
scrapes match history from Wikipedia and other public sources, predicts each match's win probability with whichever model currently scores best
on the evaluation, and simulates live draws to estimate each player's chance of winning the tournament. Results are published at
[melthu.github.io/deuce](https://melthu.github.io/deuce/) and refreshed daily.

Model changes are judged by one fixed score: run `make eval`, and see [evaluation/](evaluation/README.md).

Code is GPL-3.0-or-later; see [LICENSE](LICENSE). Match data is scraped from
[Wikipedia](https://en.wikipedia.org/) and is available under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), with attribution to Wikipedia.
BWF world ranking points in `data/external/bwf_ranking_*.csv` come from
[BWF's world rankings](https://bwfbadminton.com/rankings/) and are not covered by that licence.
