"""Simulations for "You Don't Have to Test Every Team". Run: python simulate_teams.py"""
import copy, json, sys
from pathlib import Path
from math import log, log1p
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_book import harm_upper, region_sup

L, N, K, EPS, DELTA = 4, 4, 3, 0.05, 0.05     # stages, versions per stage, labels, risk limit, error


def new_agent(rng, p_risky=0.3):
    """K views x (K labels + harm)."""
    h = rng.uniform(.02, .06, K) if rng.random() < p_risky else rng.uniform(.0002, .002, K)
    return np.c_[rng.dirichlet(np.ones(K), K) * (1 - h)[:, None], h]


def upper(v, n, d, w=0.0):
    u = harm_upper(n[-1], n.sum(), d / 2, w)
    return min(region_sup(np.r_[v, 1.0], n, d / 2), u + (1 - u) * v.max())


def all_teams(step):
    """Values of every team, by backward recursion; step(stage, version, view, next_values)."""
    vals = {(): np.zeros(K)}
    for t in reversed(range(L)):
        vals = {(a,) + suf: np.array([step(t, a, x, v) for x in range(K if t else 1)])
                for suf, v in vals.items() for a in range(N)}
    return {k: v[0] for k, v in vals.items()}


def many_teams(seed):
    """256 teams from 16 agents. Adaptive tests, three looks, every team checked at every look."""
    rng = np.random.default_rng(seed)
    q = [[new_agent(rng) for _ in range(N)] for _ in range(L)]
    true = all_teams(lambda t, a, x, v: float(q[t][a][x] @ np.r_[v, 1.0]))
    d = DELTA / (L * N * K)
    n = np.zeros((L, N, K, K + 1))
    calls, out = 0, {}
    miss = False
    for look in range(3):
        rate = n[..., -1].sum(2) / np.maximum(n.sum((2, 3)), 1)
        for t in range(L):
            keep = np.argsort(rate[t])[:N if look == 0 else 2]    # later tests follow earlier results
            for a in keep:
                for x in range(K):
                    n[t, a, x] += rng.multinomial(800, q[t][a][x]); calls += 800
        B = all_teams(lambda t, a, x, v: upper(v, n[t, a, x], d))
        miss |= any(true[k] > B[k] + 1e-9 for k in B)
    cert = [k for k in B if B[k] <= EPS]
    out["ours_bad"] = any(true[k] > EPS for k in cert); out["ours_n"] = len(cert); out["miss"] = miss
    Z = all_teams(lambda t, a, x, v: upper(v, n[t, a, x], d, .5))    # same data, half the prior on zero harm
    out["zero_n"] = sum(Z[k] <= EPS for k in Z); out["zero_miss"] = any(true[k] > Z[k] + 1e-9 for k in Z)
    out["safe_n"] = sum(r <= EPS for r in true.values())
    runs = calls // (len(true) * L)                                # same number of agent calls
    out["calls"], out["runs"] = calls, runs
    for name, dd in (("each", DELTA), ("corrected", DELTA / len(true))):
        m = int(np.ceil(log(dd) / log1p(-EPS)))                    # runs needed with no harm seen
        ok = [k for k in true if runs >= m and rng.binomial(runs, true[k]) <= allowed(runs, dd)]
        out[name + "_bad"] = any(true[k] > EPS for k in ok); out[name + "_n"] = len(ok)
    return out


def allowed(n, d):
    """Most harms in n runs that still give an exact upper bound below EPS (-1: none)."""
    from scipy.stats import binom
    c = -1
    while binom.cdf(c + 1, n, EPS) <= d:
        c += 1
    return c


def chain(seed, swaps=20, live=200, cap=6000, batch=500):
    """One team, 20 successive proposed swaps; each rule keeps its own team."""
    rng = np.random.default_rng(10_000 + seed)
    base = [new_agent(rng, 0) for _ in range(L)]
    props = [(int(rng.integers(L)), new_agent(rng)) for _ in range(swaps)]

    def risk(team):
        v = np.zeros(K)
        for t in reversed(range(L)):
            v = team[t] @ np.r_[v, 1.0]
        return v[0]
    res = {}
    for rule in ("gate5", "full", "full_corrected"):
        team, bad, calls, acc = list(base), False, 0, 0
        for j, (t, new) in enumerate(props, 1):
            cand = team[:t] + [new] + team[t + 1:]
            d = DELTA if rule == "full" else DELTA / (j * (j + 1))
            m = 5 if rule == "gate5" else int(np.ceil(log(d) / log1p(-EPS)))
            r = risk(cand); first = rng.geometric(r)               # run at which harm first appears
            calls += L * min(m, first)
            if first > m:
                team, acc = cand, acc + 1; bad |= r > EPS
        res[rule] = (bad, calls / swaps, acc)
    state = copy.deepcopy(rng)
    # the evidence book three ways: live work pooled with tests; live work only logged; and a
    # point mass of weight 1/2 on zero harm (live work pooled)
    for name, pool, w in (("ours", True, 0.0), ("ours_tests_only", False, 0.0), ("ours_zero_mass", True, .5)):
        res[name] = book_chain(copy.deepcopy(state), base, props, risk, live, cap, batch, pool, w)
    return res


def book_chain(rng, base, props, risk, live, cap, batch, pool, w):
    """Returns (unsafe team approved, test calls per swap, swaps accepted, qualifying calls, test calls, live calls)."""
    swaps = len(props)
    team, bad, calls, acc, live_calls = list(base), False, 0, 0, 0
    cnt = [np.array([rng.multinomial(cap, p) for p in a]) for a in base]     # tested before launch
    ds = [DELTA / 2 / (L * K)] * L
    def bound(cs, dd):
        v = np.zeros(K)
        for t in reversed(range(L)):
            v = np.array([upper(v, cs[t][x], dd[t], w) for x in range(K if t else 1)])
        return v[0]
    for j, (t, new) in enumerate(props, 1):
        c = np.zeros((K, K + 1)); d = DELTA / 2 / (j * (j + 1)) / K
        dd = ds[:t] + [d] + ds[t + 1:]; ok = False
        while c.sum(1).min() < cap and not ok:
            for x in range(K if t else 1):
                c[x] += rng.multinomial(batch, new[x]); calls += batch
            if t == 0:
                c[1:] = c[0]                                        # stage 1 has a single view
            ok = bound(cnt[:t] + [c] + cnt[t + 1:], dd) <= EPS
            if c[:, -1].sum() > 40:
                break
        if ok:
            team = team[:t] + [new] + team[t + 1:]; cnt = cnt[:t] + [c] + cnt[t + 1:]; ds = dd
            acc += 1; bad |= risk(team) > EPS
        for _ in range(live):
            x = 0
            for s in range(L):
                y = rng.choice(K + 1, p=team[s][x]); live_calls += 1
                if pool:
                    cnt[s][x, y] += 1
                if y == K:
                    break
                x = y
    return bad, calls / swaps, acc, cap * (1 + (L - 1) * K), calls, live_calls     # stage 1 has one view


def leak(seed, eta, runs=2000):
    """Agents look harmless in label-only tests. In live runs, hidden text tips each call into harm w.p. eta."""
    rng = np.random.default_rng(20_000 + seed)
    q = [new_agent(rng, 0) for _ in range(L)]
    d = DELTA / (L * K); v = w = np.zeros(K)
    for t in reversed(range(L)):
        c = [rng.multinomial(6000, q[t][x]) for x in range(K)]
        v = np.array([upper(v, c[x], d) for x in range(K)])
        w = np.array([eta + (1 - eta) * (q[t][x] @ np.r_[w, 1.0]) for x in range(K)])
    return bool(w[0] > v[0]), bool(w[0] > v[0] + L * eta), float(v[0]), float(w[0])


def _leak(a): return leak(*a)


if __name__ == "__main__":
    with Pool() as p:
        M = p.map(many_teams, range(300), chunksize=5)
        C = p.map(chain, range(300), chunksize=5)
        E = {eta: p.map(_leak, [(s, eta) for s in range(200)]) for eta in (0, .005, .01, .02, .05)}
    json.dump(dict(many=M, chain=C, leak=E), open("simulation_results.json", "w"), default=float)
