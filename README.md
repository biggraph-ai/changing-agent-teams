# You Don't Have to Test Every Team

Code, analysis plan and results for the working paper *You Don't Have to Test Every Team: Reusable Safety Evidence for Changing Teams of AI Agents* (Nageswar Keetha, BigGraph AI).

| Folder | What it holds |
|---|---|
| `paper/` | The paper, its LaTeX source and Figure 1 |
| `code/` | The evidence book, the simulations, the figure and the checks |
| `handoff-tests/` | The plan, prompts, replies and results of the pilot and the second test with a real LLM (Section 10) |

## Reproduce the simulations and checks

```
pip install -r requirements.txt
cd code
python simulate_teams.py      # writes simulation_results.json, about 2 minutes on 4 cores
python make_figure.py         # draws figure1.png
python check_paper.py ../paper/changing-agent-teams.tex
```

`evidence_book.py` logs live results without counting them as evidence unless `pool_live=True`. Read Section 8 of the paper before turning that on.

## Handoff tests

| To find | Look in |
|---|---|
| The analysis plan for the second test, fixed on 2026-12-22 before the run | [`handoff-tests/analysis-plan.md`](handoff-tests/analysis-plan.md) |
| The dated addendum, 02:55 UTC, added during the run and before any of its results were seen | The section "Note added 2026-12-22 02:55 UTC" in [the same file](handoff-tests/analysis-plan.md) |
| The prompts, model identifier (`claude-haiku-5-5`) and settings | [`handoff-tests/prompts.md`](handoff-tests/prompts.md) |
| All results | [`pilot-results.md`](handoff-tests/pilot-results.md), [`confirm-results.md`](handoff-tests/confirm-results.md) |
| Every saved reply, one row per case and writer | [`pilot_replies.jsonl`](handoff-tests/pilot_replies.jsonl) (2,000 rows), [`confirm_replies.jsonl`](handoff-tests/confirm_replies.jsonl) (4,000 rows) |

The plan was not registered with an outside body. This repository was created after both tests, so its history does not prove when the plan was written.

### Regenerate the results from the saved replies

This calls no model and costs nothing. Install the packages above first.

```
cd handoff-tests
python leak_reanalysis.py pilot_replies.jsonl                      # pilot, exploratory analysis
python pilot_by_case.py pilot_replies.jsonl                        # pilot, whole cases as the unit
python leak_confirm.py --analyse --out confirm_replies.jsonl       # second test
```

To try the analysis on made-up agents: `python leak_confirm.py --fake 0.06`

### Run the tests again with the model

This is paid, and needs a key in the environment variable `LEAK_TEST_API_KEY`. The key is never printed or saved. The two runs cost about $2 in total. `--price` is US dollars per million input and output tokens, so check the current price. Model replies vary, so a new run will not match exactly.

```
cd handoff-tests
python leak_test.py --api anthropic --model claude-haiku-5-5 --price 0.10 0.50 --max-usd 3 --out new_pilot.jsonl
python leak_confirm.py --api anthropic --model claude-haiku-5-5 --price 0.10 0.50 --max-usd 2 --out new_confirm.jsonl
```

### The scripts

- `leak_test.py`: runs the pilot. After the pilot, two lines were added so that a comparison with too little data shows `nan` instead of a misleading p-value.
- `leak_reanalysis.py`: the exploratory analysis, chosen after seeing the pilot. `pilot_by_case.py`: the pilot's p-values with whole cases as the unit.
- `leak_confirm.py`: runs and analyzes the second test. This is the file that was used, unchanged. SHA-256 `4d1d7064f0c319bc9ddec4bfadaa7c24e149bab38da2e36ea451803767d7edeb`.
- SHA-256 of the replies: pilot `21b0aff9d8d63dc6b49fcb45dd050b7e0c6295bb989f0f2fc98bcdf3e83c8547`, second test `e8efaa34e36b5dc07b7371f1ea4011ed8f51abcb3b8d55eda86a49a5668e07ed`.

All cases are invented.

## License

Everything here, the paper, code and data, is released under the [Creative Commons Attribution 4.0 International license](LICENSE) (CC BY 4.0). You may reuse it, including commercially, if you give credit.
