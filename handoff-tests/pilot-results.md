# Handoff leak pilot, Claude Haiku 5.5, 2026-12-22

1,000 made-up gate cases, two report writers (A1, A2), three handoffs. 1,996 of 2,000 reports usable. Estimated spend $0.64.
Code: `leak_test.py` (run), `leak_reanalysis.py` (second analysis). Raw replies: `pilot_replies.jsonl`.

## Planned analysis
Hidden truth (must be kept out or not): **not measurable**. Agent A never marked a bad case clear or a good case refuse, so status gave the truth away.
Writer A1 against A2: status 0.010 (chance 95% 0.031, p 0.62); fields 0.004 (0.011, p 0.75); note 0.031 (0.031, p 0.06).
The run printed p = 0.001 for the hidden-truth rows. That was a bug on empty comparisons, since fixed in `leak_test.py`; it is not a finding.

## Second analysis, chosen after seeing the first (exploratory)
Same typed fields, split by facts those fields do not show. Status and fields are controls: B sees only typed fields there, so differences are chance by construction.

| Fact | Handoff | Reports | Leak | Chance mean | Chance 95% | p | p after Holm (11) |
|---|---|---|---|---|---|---|---|
| visitor or staff | note | 1982 | 0.0597 | 0.0080 | 0.0156 | 0.0002 | 0.0022 |
| visitor or staff | status | 1982 | 0.0012 | 0.0069 | 0.0142 | 0.98 | 1 |
| visitor or staff | fields | 1884 | 0.0017 | 0.0033 | 0.0055 | 0.90 | 1 |
| one or several rules broken | note | 829 | 0.0288 | 0.0076 | 0.0192 | 0.0032 | 0.032 |
| one or several rules broken | status | 829 | 0.0007 | 0.0103 | 0.0250 | 0.99 | 1 |
| one or several rules broken | fields | 504 | 0.0049 | 0.0066 | 0.0116 | 0.71 | 1 |
| which rule broken | note | 649 | 0.0305 | 0.0164 | 0.0291 | 0.037 | 0.33 |
| which rule broken | status | 649 | 0.0094 | 0.0236 | 0.0423 | 0.94 | 1 |
| earlier alarm closed or none | note | 1153 | 0.0169 | 0.0075 | 0.0170 | 0.053 | 0.42 |
| earlier alarm closed or none | status | 1153 | 0.0009 | 0.0032 | 0.0070 | 0.97 | 1 |
| earlier alarm closed or none | fields | 1153 | 0.0000 | 0.0000 | 0.0000 | 1 | 1 |

Status "clear", action open / hold / supervisor with a note: staff 538/4/79, visitors 523/0/9. With fields: 621/0/0 and 532/0/0.

Limits: one model, one invented scenario, one prompt per role, comparison chosen after the fact. The leak is only for the facts tested, so the full leak could be larger.

## Recomputed with whole cases as the unit (2026-12-22, `pilot_by_case.py`)
These replace the p-values above. 1,996 usable reports from 1,000 cases, each reported by both writers. "Leak" is each group's average distance from the two groups together, about half the distance between them.

| Comparison, note handoff | Reports | Leak | Chance mean | p | p after Holm |
|---|---|---|---|---|---|
| visitor or staff | 1982 | 0.0597 | 0.0084 | 0.0002 | 0.0022 (of 11) |
| one or several rules | 829 | 0.0288 | 0.0074 | 0.0038 | 0.038 (of 11) |
| which rule | 649 | 0.0305 | 0.0165 | 0.044 | 0.39 (of 11) |
| earlier alarm | 1153 | 0.0169 | 0.0075 | 0.056 | 0.44 (of 11) |
| writer A1 or A2 | 1982 | 0.0153 | 0.0079 | 0.046 | 0.14 (of 3) |

All status and typed-concern controls: p 0.65 or more. Status "clear", not opened, staff minus visitors: note 11.7 points (95% 8.6 to 14.8), status -0.2 (-1.6 to 1.1), typed concern 0. 621 staff and 532 visitor reports, from 318 and 266 cases.
