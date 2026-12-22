# Second handoff leak test: confirmed (Claude Haiku 5.5, 2026-12-22)

Plan: `analysis-plan.md`, fixed before the run. Code: `leak_confirm.py`. Estimated spend $1.36, trial included. Raw replies: `confirm_replies.jsonl`.

**Main test:** note, staff against visitors: p 0.0002. Status-only control p 0.85. By the rule fixed beforehand: confirmed.
**Limits:** one model, one invented scenario; two groups compared, so not an estimate of eta; choices, not harm. Invalid rows were uneven between writers (25 from A1, 6 from A2).

```
3969 usable reports of 4000 (31 invalid)

split by  handoff  reports    leak   by chance (mean, 95%)     p
staff     note      3969    0.0609    0.0095  0.0166      0.0002
staff     status    3969    0.0037    0.0072  0.0135      0.8460
staff     fields    3663    0.0029    0.0023  0.0040      0.2615
truth     note      3969    0.0141    0.0062  0.0114      0.0086
truth     status    3969    0.0025    0.0057  0.0109      0.8784
truth     fields    3123    0.0005    0.0007  0.0018      0.7309
several   note      1181    0.0284    0.0070  0.0174      0.0028
several   status    1181    0.0004    0.0074  0.0182      1.0000
several   fields    1004    0.0079    0.0057  0.0100      0.2060
writer    note      3969    0.0133    0.0096  0.0158      0.1468
writer    status    3969    0.0089    0.0070  0.0131      0.2789
writer    fields    3968    0.0025    0.0024  0.0040      0.4497

second tests, Holm-corrected p: several/note 0.0084, truth/note 0.0172, writer/note 0.1468

status 'clear': share NOT opened, staff minus visitors (95% interval, resampling whole cases)
  status  -0.0048  (-0.0175 to 0.0080)
  fields  -0.0015  (-0.0046 to 0.0000)
  note     0.0995  (0.0652 to 0.1334)

opened for someone who must be kept out, and right decisions, % of all reports
  status    0.9   73.8
  fields    0.9   74.4
  note      0.7   70.0

counts: status by truth, then B's action (open/hold/supervisor) by status and staff or visitor
  clear     may enter 1496, keep out 38
     staff    status: 837/0/12   fields: 849/0/0   note: 705/18/126
     visitor  status: 672/0/13   fields: 684/0/1   note: 637/11/37
  doubtful  may enter 699, keep out 275
     staff    status: 0/288/206  fields: 0/0/494   note: 0/238/256
     visitor  status: 0/281/199  fields: 0/0/480   note: 0/277/203
  refuse    may enter 280, keep out 1181
     staff    status: 0/518/115  fields: 0/14/619  note: 0/489/144
     visitor  status: 0/666/162  fields: 0/24/804  note: 0/778/50
```
