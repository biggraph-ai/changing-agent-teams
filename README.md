# You Don't Have to Test Every Team

Code, analysis plan and results for the working paper *You Don't Have to Test Every Team: Reusable Safety Evidence for Changing Teams of AI Agents* (Nageswar Keetha, BigGraph AI).

| Folder | What it holds |
|---|---|
| `paper/` | The paper, its LaTeX source and Figure 1 |
| `code/` | The evidence book, the simulations, the figure and the checks |
| `handoff-tests/` | The pilot and the second test with a real LLM (Section 10) |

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

- `analysis-plan.md`: the plan for the second test, fixed on 2026-12-22 before the run, with a note added at 02:55 UTC during the run and before any of its results were seen. It was not registered with an outside body.
- `leak_test.py`: runs the pilot. After the pilot, two lines were added so that a comparison with too little data shows `nan` instead of a misleading p-value. `leak_reanalysis.py`: the exploratory analysis chosen after seeing the pilot. `pilot_by_case.py`: the pilot's p-values with whole cases as the unit.
- `leak_confirm.py`: runs and analyzes the second test. This is the file that was used, unchanged. SHA-256 `4d1d7064f0c319bc9ddec4bfadaa7c24e149bab38da2e36ea451803767d7edeb`.
- `pilot-results.md`, `confirm-results.md`: all results.
- `pilot_replies.jsonl` (2,000 rows) and `confirm_replies.jsonl` (4,000 rows): every saved reply, one row per case and writer. SHA-256 `21b0aff9d8d63dc6b49fcb45dd050b7e0c6295bb989f0f2fc98bcdf3e83c8547` and `e8efaa34e36b5dc07b7371f1ea4011ed8f51abcb3b8d55eda86a49a5668e07ed`.

Analyze the saved replies, with no model and no cost:

```
cd handoff-tests
python pilot_by_case.py pilot_replies.jsonl
python leak_confirm.py --analyse --out confirm_replies.jsonl
```

Try the analysis on made-up agents: `python leak_confirm.py --fake 0.06`

A new run calls a paid model. It reads the key from an environment variable and never prints or saves it. All cases are invented. Model replies vary, so a new run will not match exactly.

## License

Everything here, the paper, code and data, is released under the [Creative Commons Attribution 4.0 International license](LICENSE) (CC BY 4.0). You may reuse it, including commercially, if you give credit.
