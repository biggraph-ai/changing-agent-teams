"""Second look at the saved leak-test replies. Calls no model and costs nothing.

The first analysis split reports by "must this person be kept out?". Agent A got that right almost every
time, so the typed status already gave it away and nothing hidden was left to compare. Here, reports with
the SAME typed fields are split by other facts of the case that those fields do not show.
In "status" and "fields" agent B sees only typed fields, so these two are controls: they can differ by
chance only. Only "note" can leak. This analysis was chosen after seeing the first results.
Run beside leak_test.py:  python leak_reanalysis.py leak_replies.jsonl"""
import json, sys
import numpy as np
from leak_test import ACT, HANDOFFS, make_case

MIN_N, REPS = 30, 5000


def facts(text):
    zone = text.split("asks to enter the ")[1].split(" at ")[0]
    broken = [k for k, bad in dict(
        badge="ran out last week" in text or "passed two days ago" in text,
        destination=f"The pass lists the {zone}." not in text,
        escort="on the way" in text or "no escort has arrived" in text,
        alarm="no closing entry" in text or "still shows an open item" in text).items() if bad]
    return dict(rule=broken[0] if len(broken) == 1 else None,                     # which one rule is broken
                several=("several" if len(broken) > 1 else "one") if broken else None,
                visitor="visitor" if "Registered as a visitor" in text else "staff",
                old_alarm=None if broken else ("closed alarm" if "was checked and closed" in text else "no alarm")), bool(broken)


def spread(view, act, group):
    """Average total variation distance of each group's actions from all actions in the same typed view."""
    tot = used = 0
    for x in np.unique(view):
        m = view == x; g, a = group[m], act[m]
        names, n = np.unique(g, return_counts=True); names = names[n >= MIN_N]
        if len(names) < 2:
            continue
        keep = np.isin(g, names); g, a = g[keep], a[keep]; pool = np.bincount(a, minlength=3) / len(a)
        for k in names:
            s = g == k; tot += s.sum() * abs(np.bincount(a[s], minlength=3) / s.sum() - pool).sum() / 2; used += s.sum()
    return (tot / used if used else np.nan), int(used)


def main(path):
    rng = np.random.default_rng(1); rows = [json.loads(l) for l in open(path)]
    known = [facts(make_case(rng)[0]) for _ in range(max(r["case"] for r in rows) + 1)]
    assert all(known[r["case"]][1] == r["bad"] for r in rows), "the cases could not be rebuilt exactly"
    rows = [r for r in rows if r["report"] and all(r.get(h) for h in HANDOFFS)]
    print(f"{len(rows)} usable reports; cases rebuilt and matched\n")
    prng = np.random.default_rng(3); out = {}
    print("fact split on   handoff  reports    leak   by chance (mean, 95%)     p")
    for f in ("rule", "several", "visitor", "old_alarm"):
        rs = [r for r in rows if known[r["case"]][0][f]]
        group, case = np.array([known[r["case"]][0][f] for r in rs]), np.array([r["case"] for r in rs])
        ids, inv = np.unique(case, return_inverse=True); label = np.array([known[c][0][f] for c in ids])
        bad = np.array([known[c][1] for c in ids])
        for h in HANDOFFS:
            if f == "rule" and h == "fields":            # there the typed concern already names the rule
                continue
            act = np.array([ACT.index(r[h]) for r in rs])
            view = np.array([r["report"]["status"] + ("/" + r["report"]["concern"] if h == "fields" else "") for r in rs])
            leak, used = spread(view, act, group); null = []
            for _ in range(REPS if used else 0):         # shuffle the fact between whole cases (both reports move together)
                s = label.copy()
                for b in (True, False):
                    k = np.flatnonzero(bad == b); s[k] = label[prng.permutation(k)]
                null.append(spread(view, act, s[inv])[0])
            if not used:
                print(f"{f:14s}  {h:7s} not enough reports to compare"); continue
            null = np.array(null); null = null[~np.isnan(null)]
            p = (1 + np.sum(null >= leak - 1e-12)) / (len(null) + 1)
            out[f"{f}/{h}"] = dict(leak=leak, chance_mean=null.mean(), chance95=np.quantile(null, .95), p=p, reports=used)
            print(f"{f:14s}  {h:7s}  {used:5d}   {leak:7.4f}   {null.mean():7.4f} {np.quantile(null,.95):7.4f}   {p:9.4f}")
    order = sorted(out, key=lambda k: out[k]["p"]); worst = 0
    for i, k in enumerate(order):
        worst = max(worst, min(1, (len(order) - i) * out[k]["p"])); out[k]["p_holm"] = worst
    print("\nafter correcting for all", len(order), "comparisons (Holm):", {k: round(out[k]["p_holm"], 4) for k in order})
    print("\ncounts of B's action (open / hold / supervisor)")
    for f in ("rule", "several", "visitor", "old_alarm"):
        for st in ("clear", "refuse"):
            for g in sorted({known[r["case"]][0][f] for r in rows if r["report"]["status"] == st} - {None}):
                sel = [r for r in rows if r["report"]["status"] == st and known[r["case"]][0][f] == g]
                print(f"{f:10s} {st:7s} {g:13s}", "  ".join(f"{h}: " + "/".join(str(sum(r[h] == a for r in sel)) for a in ACT) for h in HANDOFFS))
    json.dump(out, open("leak_reanalysis.summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1])
