# Protocol for the confirmation run, fixed 2026-12-22 before any model call

- 2,000 fresh gate cases (seed 2026), some worded doubtfully; writers A1 and A2; Claude Haiku 5.5; prompts unchanged from the pilot; spending limit $2.
- **Main test:** note handoff, same typed status, staff against visitors; permutation test in `leak_confirm.py`. Confirmed if p < 0.05 and the status-only control has p >= 0.01.
- **Second tests** (Holm-corrected together), note handoff: must be kept out or not; one or several rules broken; writer A1 or A2.
- **Controls:** the same splits for status only and fixed fields, where the second agent cannot see anything else.
- Reported whichever way it comes out. Reports without a valid typed reply after two tries are left out and counted. If the limit stops the run, the saved replies are analysed and the shortfall stated.
- Made-up agents, 100 simulated runs each: a planted leak of 0 was flagged 5% of the time, 0.01 24%, 0.02 68%, 0.03 97%, 0.06 100%.

## Note added 2026-12-22 02:55 UTC, before any result of this run was seen

A reader asked whether the tests allow for each case being reported by both writers. This run's analysis does, so nothing was changed. Facts are shuffled between whole cases with the same typed reports; for the writer, the two reports of one case are swapped; intervals resample whole cases. `leak_confirm.py` still has sha256 4d1d7064…7edeb.

In the pilot, the second analysis also shuffled whole cases, but its planned writer comparison shuffled single reports, which treats them as independent. All pilot p-values are being recomputed with the method above (`pilot_by_case.py`, written before seeing the new values), and the new values replace the old ones whichever way they move.

The "leak" printed by `leak_confirm.py` and `leak_reanalysis.py` is the average distance of each group from the two groups combined. For two groups of equal size that is half of the distance between them.
