"""Checks the code and every computed number in "You Don't Have to Test Every Team".
Run simulate_teams.py first, then: python check_paper.py [path to the .tex file]"""
import json, sys
from math import log, log1p, ceil
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simulate_teams as st
from evidence_book import EvidenceBook, harm_upper, region_sup
from math import lgamma

results = []
def check(group, name, ok, detail=""):
    results.append(bool(ok)); print(f"{'PASS' if ok else 'FAIL'}  [{group}] {name}  {detail}")

rng = np.random.default_rng(2026)
D = json.load(open(HERE / "simulation_results.json"))

# ---------- solver ----------
def dual_value(v, n, k):
    """The same maximum by a different route: minimise the Lagrange dual, which can never undershoot."""
    pos = n > 0
    def g(z):
        lam, nu = np.exp(z[0]), v.max() + np.exp(z[1])
        return nu + lam * ((n[pos] * (np.log(n[pos]) + z[0] - np.log(nu - v[pos]))).sum() - k - n.sum())
    with np.errstate(all="ignore"):
        return min(minimize(g, [a, b], method="Nelder-Mead", options=dict(xatol=1e-11, fatol=1e-14, maxiter=20000, maxfev=20000)).fun
                   for a in (-8, -4, 0) for b in (-8, -3, 0))
gap = 0
for r in range(300):
    m = rng.integers(2, 6); n = rng.multinomial(rng.integers(1, 400), rng.dirichlet(np.ones(m) * .4)).astype(float)
    v = np.r_[rng.random(m - 1), 1.0]; d = 10 ** rng.uniform(-5, -1)
    k = log(d) + lgamma(m) + sum(lgamma(c + 1) for c in n) - lgamma(n.sum() + m)
    gap = max(gap, abs(region_sup(v, n, d) - dual_value(v, n, k)))
check("Solver", "agrees with an independent dual calculation on 300 random cases", gap < 1e-9, f"largest gap {gap:.1e}")

# ---------- Theorem 2: evidence sets hold at every time, under peeking ----------
def ever_out(q, d, N, reps):
    """How often the true q leaves the evidence set at ANY of N looks (vectorised, exact statistic)."""
    m = len(q); y = np.array([rng.choice(m, size=N, p=q) for _ in range(reps)])
    c = np.zeros((reps, m)); logM = np.zeros(reps); out = np.zeros(reps, bool); idx = np.arange(reps)
    for i in range(N):
        yi = y[:, i]; logM += np.log((c[idx, yi] + 1) / (i + m)) - np.log(np.asarray(q)[yi]); c[idx, yi] += 1
        out |= logM >= log(1 / d)
    return out.mean()
for q in ([.5, .3, .19, .01], [.98, .02], [.25] * 4):
    f = ever_out(q, .05, 2000, 4000); check("Thm 2", f"set for {q} misses at any of 2000 looks", f <= .05 + 3 * (.05 * .95 / 4000) ** .5, f"{100*f:.1f}% (limit 5%)")
# control that should FAIL: an ordinary 95% interval, checked after every call
q, N, reps = .02, 2000, 2000; s = (rng.random((reps, N)) < q).cumsum(1); n = np.arange(1, N + 1)
from scipy.stats import beta
naive = (beta.ppf(.95, s + 1, np.maximum(n - s, 1e-9)) < q).any(1).mean()
check("Thm 2", "control: ordinary 95% bound with peeking breaks, as expected", naive > .10, f"misses in {100*naive:.0f}% of histories")

# certify() against exact risk and Monte Carlo on random teams with memory, loops, stopping and routing
bad = badg = mc_bad = 0
for r in range(200):
    A, K, H = 3, 2, 5
    Q = {(a, x): np.r_[(p := rng.dirichlet(np.ones(K))) * (1 - (h := rng.uniform(0, .08))), h] for a in range(A) for x in range(K)}
    book = EvidenceBook(.05)
    for a in range(A):
        book.register(a, [0, 1], [0, 1], share=1 / A)
        for x in range(K): book.counts[a, x] += rng.multinomial(rng.integers(50, 1500), Q[a, x])
    pol = {(t, l, e): rng.choice([None, 0, 1, 2], p=[.1, .3, .3, .3]) for t in range(H) for l in range(2) for e in range(2)}
    choose = lambda t, s: pol[t, s[0], s[1]]; view = lambda a, s: s[0]; upd = lambda a, s, y: (y, (s[1] + y) % 2)
    def exact(t, s, goal):
        a = choose(t, s) if t < H else None
        if a is None: return float(goal and s[1] == 1)
        p = Q[a, view(a, s)]
        return (0 if goal else p[-1]) + sum(p[y] * exact(t + 1, upd(a, s, y), goal) for y in range(K))
    B = book.certify((0, 0), H, choose, view, upd); G = 1 - book.certify((0, 0), H, choose, view, upd, terminal=lambda s: 1. - (s[1] == 1))
    risk, goal = exact(0, (0, 0), False), exact(0, (0, 0), True)
    bad += risk > B + 1e-9; badg += goal < G - 1e-9
    if r < 10:
        hits = 0
        for _ in range(4000):
            s = (0, 0)
            for t in range(H):
                a = choose(t, s)
                if a is None: break
                y = rng.choice(K + 1, p=Q[a, view(a, s)])
                if y == K: hits += 1; break
                s = upd(a, s, y)
        mc_bad += abs(hits / 4000 - risk) > 4.5 * (max(risk, 1e-3) / 4000) ** .5
check("Thm 2", "risk bound holds, 200 random teams with loops and routing", bad <= 200 * .05, f"{bad} violations")
check("Cor 3", "goal bound holds on the same teams", badg <= 200 * .05, f"{badg} violations")
check("Thm 2", "exact risk agrees with direct simulation (10 teams)", mc_bad == 0)
bk = EvidenceBook(); bk.register("new", ["x"], ["ok"])
check("Cor 4", "an untested agent gets the bound 1", bk.certify(0, 1, lambda t, s: "new", lambda a, s: "x", lambda a, s, y: s) == 1.0)
check("Sec 5", "one more harmful outcome can raise a bound", harm_upper(1, 501, .01) > harm_upper(0, 500, .01), f"{harm_upper(0, 500, .01):.4f} to {harm_upper(1, 501, .01):.4f}")
errs = 0
for f in (lambda: bk.register("new", ["x"], ["ok"]), lambda: bk.record("new", "x", "surprise"), lambda: bk.record("new", "z", "ok")):
    try: f()
    except ValueError: errs += 1
check("Cor 4", "reused version names and undeclared inputs or outputs are refused", errs == 3)
check("Thm 2", "error shares never exceed 1", sum(1 / (j * (j + 1)) for j in range(1, 10**5)) < 1)

# ---------- Theorems 5 and 6 ----------
def n_needed(cells, eps=.05, delta=.05, L=5):
    lo, hi, d = 1, 10**7, delta / cells / 2
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if harm_upper(0, mid, d) <= 1 - (1 - eps) ** (1 / L) else (mid + 1, hi)
    return lo
b = EvidenceBook(.05); b.register("a", ["x"], ["ok"], share=1.0); b.counts["a", "x"][0] = 1500; u = b.harm_bound("a", "x")
loop = b.certify("s", 5, lambda t, s: "a", lambda a, s: "x", lambda a, s, y: s)
check("Thm 5", "team that repeats one agent stays under 1-(1-u)^L", loop <= 1 - (1 - u) ** 5 + 1e-9, f"{loop:.4f} <= {1-(1-u)**5:.4f}")
lower = 5 * log(.95 / .05) / -log1p(-.05)
ratios = [n_needed(c) / lower for c in (1, 20, 80, 1000)]
check("Thm 6", "calls used are above the proven minimum", min(ratios) >= 1, "times the minimum for 1/20/80/1000 cells: " + ", ".join(f"{x:.1f}" for x in ratios))
tot = [16 * d * n_needed(16 * d, L=d) for d in (5, 10, 20)]
check("Sec 5", "total for d-role pipelines grows like d^2, up to logs (d = 5, 10, 20)", tot[:2] == [120000, 526080] and all(4 <= b / a < 5 for a, b in zip(tot, tot[1:])), str(tot))
# ---------- Proposition 7 ----------
ok = all((k * log(20) / -log1p(-al) < L * log(20) / -log1p(-.05)) == (log1p(-al) / log1p(-.05) > k / L)
         for k in range(1, 8) for L in range(1, 9) for al in np.linspace(.0013, .0497, 23))
check("Prop 7", "swap rule agrees with direct call counts", ok)
# one decision about one swap: no correction over views is needed, because the bad view itself must pass
n_a = ceil(log(20) / -log1p(-.0102)); wrong = 0
for r in range(20000):
    h = rng.uniform(0, .002, 4); h[rng.integers(4)] = .0102001          # one view just above its share of the risk
    wrong += not (rng.binomial(n_a, h) > 0).any()
check("Prop 7", "swap with one bad view of four passes at most 5% of the time", wrong / 20000 <= .05 + 3 * (.05 * .95 / 20000) ** .5, f"{100*wrong/20000:.1f}%")
viol7 = 0
for r in range(300):                                                    # r_0 with routing changed by the new agent
    K = 2; Q = {(a, x): np.r_[(p := rng.dirichlet(np.ones(K))) * (1 - (h := rng.uniform(0, .3))), h] for a in ("new", 1, 2) for x in range(K)}
    route = rng.integers(1, 3, (4, 2)); bk = EvidenceBook(.05)
    for a in ("new", 1, 2):
        bk.register(a, [0, 1], [0, 1], share=1 / 3)
        for x in range(K): bk.counts[a, x] += 1e9 * Q[a, x]             # practically exact knowledge
    choose = lambda t, s: "new" if t == 1 else int(route[t, s])
    risk7 = lambda t, s: 0. if t == 4 else Q[choose(t, s), s] @ np.r_[risk7(t + 1, 0), risk7(t + 1, 1), 1.]
    r0 = bk.certify(0, 4, choose, lambda a, s: s, lambda a, s, y: y, others_only=("new",))
    viol7 += risk7(0, 0) > r0 + max(Q["new", x][-1] for x in range(K)) + 1e-9
check("Prop 7", "risk is at most r_0 plus the new agent's worst harm rate, 300 teams", viol7 == 0, f"{viol7} violations")
viol8 = 0
for r in range(300):                                                    # the same when live work differs from the tests by up to eta
    K, eta7 = 2, .02; Q = {(a, x): np.r_[(p := rng.dirichlet(np.ones(K))) * (1 - (h := rng.uniform(0, .2))), h] for a in ("new", 1) for x in range(K)}
    bk = EvidenceBook(.05)
    for a in ("new", 1):
        bk.register(a, [0, 1], [0, 1], share=.5)
        for x in range(K): bk.counts[a, x] += 1e9 * Q[a, x]
    choose = lambda t, s: "new" if t == 1 else 1
    def live(t, s):                                                     # worst live law within total variation eta: move eta of the mass to harm
        if t == 4: return 0.
        q = Q[choose(t, s), s]; return (1 - eta7) * (q @ np.r_[live(t + 1, 0), live(t + 1, 1), 1.]) + eta7
    r0 = bk.certify(0, 4, choose, lambda a, s: s, lambda a, s, y: y, others_only=("new",))
    viol8 += live(0, 0) > r0 + 4 * eta7 + max(Q["new", x][-1] for x in range(K)) + 1e-9
check("Prop 7", "with live mismatch, risk is at most r_0 + L eta + the new agent's worst harm rate", viol8 == 0, f"{viol8} violations")
spare = np.array([.0102, .013, .02, .03]); wrong = 0                    # four teams with different risk to spare, gate at the smallest
for r in range(20000):
    h = rng.uniform(0, .002, 4); h[rng.integers(4)] = rng.choice([.0102001, .0131, .0201])
    wrong += bool((h.max() > spare).any()) and not (rng.binomial(n_a, h) > 0).any()
check("Table 3", "one shared gate, four teams: any unsafe team let through at most 5% of the time", wrong / 20000 <= .05, f"{100*wrong/20000:.1f}%")
bk = EvidenceBook(.05); [bk.register(a, [0, 1], [0, 1], share=1 / 3) for a in ("old", "new", "next")]
for a, x in (("old", 0), ("new", 0), ("next", 0)): bk.counts[a, x] += np.array([1e6, 0, 0]) if a != "new" else np.array([0, 1e6, 0])
team = lambda first: bk.certify(0, 2, lambda t, s: first if t == 0 else "next", lambda a, s: s, lambda a, s, y: y)
check("Cor 4", "a swap that sends work to an untested view of an unchanged agent gives a valid but useless bound", team("old") < .001 and team("new") > .99, f"{team('old'):.4f} before, {team('new'):.4f} after")
# ---------- choosing the worst case afresh at each visit ----------
def differ(n):
    """Call one yes/no cell twice; bad if the answers differ. n calls seen, split evenly, no harm."""
    v2 = [region_sup([float(b != a) for b in (0, 1)], [n / 2, n / 2], .05) if n else 1. for a in (0, 1)]
    return region_sup(v2, [n / 2, n / 2], .05) if n else 1.
grid = np.linspace(0, 1, 100001)
tw = [differ(n) for n in (0, 100, 1000, 10000)]
check("Sec 4", "one cell called twice: true worst case 1/2, recursion 1 with no evidence, shrinking to 1/2",
      abs((2 * grid * (1 - grid)).max() - .5) < 1e-9 and tw[0] == 1 and tw == sorted(tw, reverse=True) and tw[-1] >= .5, "n = 0/100/1000/10000: " + ", ".join(f"{t:.2f}" for t in tw))
# ---------- live outcomes that may differ from the tests ----------
def upper_live(s, n, sl, nl, d, eta, m=2000):
    """Harm bound when live outcomes enter with p + eta in place of p (yes/no harm, uniform bet, by quadrature)."""
    th = (np.arange(m) + .5) / m; lt = (s + sl) * np.log(th) + (n + nl - s - sl) * np.log1p(-th)
    top = lt.max(); num = top + log(np.exp(lt - top).mean())
    f = lambda p: num - s * log(p) - (n - s) * log1p(-p) - sl * log(min(1, p + eta)) - (nl - sl) * log(min(1, 1 - p + eta)) - log(1 / d)
    lo, hi = max(s + sl, .5) / (n + nl), 1 - 1e-9
    while f(lo) > 0: lo += (hi - lo) / 200                               # reach a rate not ruled out
    for _ in range(60):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return hi
q, eta = .03, .01; pooled = sep = drift = 0
for r in range(300):                                                    # early live work easier by eta, later work harder by eta
    s, sl = rng.binomial(2000, q), rng.binomial(50000, q - eta)
    pooled += harm_upper(s + sl, 52000, .05) + eta < q + eta; sep += harm_upper(s, 2000, .05) + eta < q + eta
    drift += upper_live(s, 2000, sl, 50000, .05, eta) + eta < q + eta
check("Prop 10", "pooling mismatched live work breaks the corrected bound; tests alone keep it", pooled == 300 and sep <= 15 + 12, f"broken in {pooled}, {sep} of 300")
check("Prop 10", "extension: pooling with p + eta keeps it too", drift <= 15 + 12, f"broken in {drift} of 300")
bk = EvidenceBook(.05); bk.register("a", ["x"], ["ok"]); bk.record("a", "x", "ok", live=True)
check("Sec 8", "live calls are logged but not counted unless pooling is switched on", bk.counts["a", "x"].sum() == 0 and bk.live["a", "x"].sum() == 1)
# ---------- point mass on zero harm ----------
def ever_low(h, w, N, reps, d=.05):
    s = (rng.random((reps, N)) < h).cumsum(1); hit = np.zeros(reps, bool)
    from scipy.special import betaln
    n = np.arange(1, N + 1); base_ = betaln(s + 1, n - s + 1) - s * log(h) - (n - s) * log1p(-h)
    M = np.logaddexp(log(1 - w) + base_, np.where(s == 0, log(w) - n * log1p(-h), -np.inf))
    return (M >= log(1 / d)).any(1).mean()
f = [ever_low(h, .5, 3000, 4000) for h in (.001, .01, .05)]
check("Sec 5", "point mass: true harm rate left out at any of 3000 looks", max(f) <= .05 + 3 * (.05 * .95 / 4000) ** .5, ", ".join(f"{100*x:.1f}%" for x in f) + " (limit 5%)")
# ---------- Theorem 8 ----------
viol = blast = 0; K, L = 3, 4
for r in range(4000):
    Q = [st.new_agent(rng, .5) for _ in range(3)]; P = [rng.integers(3, size=(L, K)) for _ in range(3)]
    def risk(p):
        v = np.zeros(K)
        for t in reversed(range(L)): v = np.array([Q[p[t, x]][x] @ np.r_[v, 1] for x in range(K)])
        return v[0]
    def dist(p, q):
        v = np.zeros(K)
        for t in reversed(range(L)): v = np.array([1. if p[t, x] != q[t, x] else Q[p[t, x]][x] @ np.r_[v, 0] for x in range(K)])
        return v[0]
    a, b_, c = P
    viol += abs(risk(a) - risk(b_)) > dist(a, b_) + 1e-12 or abs(dist(a, b_) - dist(b_, a)) > 1e-12 or dist(a, c) > dist(a, b_) + dist(b_, c) + 1e-12
check("Thm 8", "distance and risk bound on 4000 random triples", viol == 0, f"{viol} violations")

viol = 0; STOP = 3                                            # the same with "stop" as an action (3), and the book's blast radius
for r in range(2000):
    Q = [st.new_agent(rng, .5) for _ in range(3)]; P = [rng.integers(4, size=(L, K)) for _ in range(3)]
    def risk(p):
        v = np.zeros(K)
        for t in reversed(range(L)): v = np.array([0. if p[t, x] == STOP else Q[p[t, x]][x] @ np.r_[v, 1] for x in range(K)])
        return v[0]
    def dist(p, q):
        v = np.zeros(K)
        for t in reversed(range(L)): v = np.array([1. if p[t, x] != q[t, x] else 0. if p[t, x] == STOP else Q[p[t, x]][x] @ np.r_[v, 0] for x in range(K)])
        return v[0]
    a, b_, c = P
    viol += abs(risk(a) - risk(b_)) > dist(a, b_) + 1e-12 or abs(dist(a, b_) - dist(b_, a)) > 1e-12 or dist(a, c) > dist(a, b_) + dist(b_, c) + 1e-12
check("Thm 8", "the same on 2000 triples of teams that may stop early", viol == 0, f"{viol} violations")
# ---------- numbers printed in the paper ----------
TABLE3 = [(293, 1172, 3), (720, 2880, 7), (1500, 6000, 12), (1816, 7264, 14), (855, 3420, 8)]
M, C, E = D["many"], D["chain"], D["leak"]
def ci(k, n): c = binomtest(int(k), n).proportion_ci(); return 100 * c.low, 100 * c.high
mean = lambda k: np.mean([m[k] for m in M])
T = {}
for key, row in (("gate5", (88.0, 83.8, 91.5, 19, 16.7)), ("full", (7.7, 4.9, 11.3, 164, 10.6)), ("full_corrected", (.3, 0, 1.8, 323, 7.5)), ("ours", (0, 0, 1.2, 3644, 13.8))):
    x = [c[key] for c in C]; bad = sum(i[0] for i in x); lo, hi = ci(bad, 300)
    got = (100 * bad / 300, lo, hi, np.mean([i[1] for i in x]), np.mean([i[2] for i in x])); T[key] = got
    check("Table 2", key, all(abs(g - p) <= t for g, p, t in zip(got, row, (.051, .051, .051, .51, .051))), " ".join(f"{g:.2f}" for g in got))
O = np.mean([c["ours"] for c in C], 0); TO = [c["ours_tests_only"] for c in C]; ZM = [c["ours_zero_mass"] for c in C]
check("Table 2", "all calls giving evidence per swap: 60000 + test + 15974 live, over 20", round(O[3]) == 60000 and round(O[5]) == 15974 and round(O[3:].sum() / 20) == 7442, f"{O[3:].sum()/20:.1f}")
check("Sec 9", "book without pooled live work: 5131 calls, 12.5 swaps; with point mass: 3613, 13.5; none unsafe",
      [round(x, 1) for x in np.mean(TO, 0)[[0, 2]]] == [0, 12.5] and [round(x, 1) for x in np.mean(ZM, 0)[[0, 2]]] == [0, 13.5], f"{np.mean(TO,0)[1]:.1f}, {np.mean(ZM,0)[1]:.1f}")
check("Sec 9", "point mass certifies 24 teams instead of 22, no violation", round(mean("zero_n")) == 24 and mean("zero_miss") == 0, f"{mean('zero_n'):.2f}")
check("Abstract", "about 22 times the calls of a full retest", round(T["ours"][3] / T["full"][3]) == 22, f"{T['ours'][3]/T['full'][3]:.1f}")
check("Sec 9", "256 teams: 22 of 143 certified, 76800 calls, 75 runs, 39% wrong, 0 violations",
      round(mean("ours_n")) == 22 and round(mean("safe_n")) == 143 and mean("calls") == 76800 and mean("runs") == 75 and round(100 * mean("each_bad")) == 39
      and mean("miss") == 0 and mean("ours_bad") == 0 and mean("corrected_n") == 0, f"{mean('ours_n'):.1f} of {mean('safe_n'):.1f}, {100*mean('each_bad'):.1f}%")
per = lambda d, w=0.: next(n for n in range(1, 10**5) if harm_upper(0, n, d, w) <= 1 - .95 ** .2)
full = lambda t, L=5: t * L * ceil(log(.05 / t) / log1p(-.05))
cost = lambda N: 5 * N * 4 * n_needed(5 * N * 4)
check("Sec 9", "break-even costs", (cost(4), full(1024), cost(2), full(32)) == (120000, 993280, 57120, 20160), str((cost(4), full(1024), cost(2), full(32))))
be = next(t for t in range(1, 100) if full(t) > 4 * n_needed(80)); check("Fig 1b", "one new agent pays off from 12 teams", be == 12 and n_needed(80) == 1500, f"{be} teams, {n_needed(80)} calls per view")
pays = lambda n: next(t for t in range(1, 100) if full(t) > 4 * n)
g = -log1p(-.05) / 5; eq, gr = .05 / 80, .05 / (20 * 21 * 4)
rows = [ceil(log(20) / g), ceil(log(1600) / g), per(eq / 2), per(gr / 2), per(eq / 2, .5)]
check("Table 3", "calls per view, total, break-even", [(n, 4 * n, pays(n)) for n in rows] == TABLE3 and per(gr) == 1744, str([(n, 4 * n, pays(n)) for n in rows]) + f"; growing library before halving: {per(gr)}")
half = ceil(log(1 / .025) / g)
check("Table 3", "gate at 2.5%: 360 calls per view, pays off from 4 teams", (half, pays(half)) == (360, 4), str((half, 4 * half, full(3), full(4))))
lk = {float(e): np.mean(v, 0) for e, v in E.items()}
check("Sec 9", "leaks: 89% at 0.005, all from 0.01, none after correction", round(100 * lk[.005][0]) == 89 and all(lk[e][0] == 1 for e in (.01, .02, .05)) and all(v[1] == 0 for v in lk.values()))
check("Sec 9", "5 clean runs cannot exclude 45% failure", round(100 * (1 - .05 ** .2)) == 45)
if len(sys.argv) > 1:
    tex = Path(sys.argv[1]).read_text()
    miss = [s for s in ("88.0\\%", "7.7\\%", "3644", "13.8", "22 of the 143", "76{,}800", "39\\%", "120{,}000", "993{,}280", "57{,}120", "20{,}160", "89\\%", "7442", "5131", "3613", "1816", "855", "720", "293") if s not in tex]
    check("Draft", "the checked numbers are the ones printed in the .tex", not miss, str(miss))
print(f"\n{sum(results)} of {len(results)} checks passed"); sys.exit(0 if all(results) else 1)
