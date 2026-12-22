"""Pilot p-values again, with whole cases as the unit. Calls no model and costs nothing.

Each case was reported by both writers, so its two reports are not independent. Facts are shuffled between
cases whose typed reports are the same, both reports together. For the writer, the two reports of a case are
swapped at random when their typed fields agree. The method is the one fixed for the second leak test.
Run beside leak_test.py, leak_reanalysis.py and leak_confirm.py:  python pilot_by_case.py leak_replies.jsonl"""
import json, sys
import numpy as np
import leak_confirm as C, leak_reanalysis as R, leak_test as T

rng = np.random.default_rng(1); rows = [json.loads(l) for l in open(sys.argv[1])]
cases = []
for _ in range(max(r["case"] for r in rows) + 1):
    text, bad = T.make_case(rng); f, b = R.facts(text); assert b == bad; cases.append(dict(f, bad=bad))
assert all(cases[r["case"]]["bad"] == r["bad"] for r in rows), "the cases could not be rebuilt exactly"
rows = [r for r in rows if r["report"] and all(r.get(h) for h in T.HANDOFFS)]
print(len(rows), "usable reports from", len({r["case"] for r in rows}), "cases")
prng = np.random.default_rng(3); out = {}
for f in ("visitor", "several", "rule", "old_alarm", "writer"):
    for h in T.HANDOFFS:
        if (f, h) != ("rule", "fields"):
            out[f"{f}/{h}"] = C.test(rows, cases, f, h, prng)
for part in (lambda k: "writer" not in k, lambda k: "writer" in k):       # the 11 facts, then the 3 writer rows
    ks = sorted((k for k in out if part(k) and out[k]), key=lambda k: out[k]["p"]); worst = 0
    for i, k in enumerate(ks):
        worst = max(worst, min(1, (len(ks) - i) * out[k]["p"])); out[k]["p_holm"] = float(worst)
print("comparison            reports    leak   by chance (mean, 95%)      p    p after Holm")
for k, t in out.items():
    print(f"{k:20s} " + (f"{t['reports']:6d}   {t['leak']:7.4f}   {t['chance_mean']:7.4f} {t['chance95']:7.4f}   {t['p']:7.4f}  {t['p_holm']:7.4f}" if t else " not enough reports"))
print("\nstatus 'clear', NOT opened: staff minus visitors (95% interval, resampling whole cases)")
for h in T.HANDOFFS:
    s = [(r["case"], cases[r["case"]]["visitor"] == "staff", r[h] != "open") for r in rows if r["report"]["status"] == "clear"]
    ids, inv = np.unique([x[0] for x in s], return_inverse=True); st, no = np.array([x[1] for x in s]), np.array([x[2] for x in s])
    diff = lambda w: (w * st * no).sum() / max((w * st).sum(), 1) - (w * ~st * no).sum() / max((w * ~st).sum(), 1)
    b = [diff(np.bincount(prng.integers(0, len(ids), len(ids)), minlength=len(ids))[inv]) for _ in range(5000)]
    lo, hi = np.quantile(b, [.025, .975])
    print(f"  {h:7s} {diff(np.ones(len(s))):7.4f} ({lo:.4f} to {hi:.4f}); {st.sum()} staff and {(~st).sum()} visitor reports from {len({x[0] for x in s if x[1]})} and {len({x[0] for x in s if not x[1]})} cases")
json.dump(out, open("pilot_by_case.summary.json", "w"), indent=1, default=float)
