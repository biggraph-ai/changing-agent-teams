"""Evidence book: certify changing teams of AI agents from per-agent test records.

Implements the certificate in "You Don't Have to Test Every Team".
A cell is (agent version, view). Every tested call adds one outcome to one cell.
Outcomes are the agent's typed outputs, or HARM.
"""
from math import lgamma, log, log1p, expm1
import numpy as np

HARM = "__harm__"


class EvidenceBook:
    def __init__(self, delta=0.05, pool_live=False, zero_mass=0.0):
        """pool_live: count live outcomes as evidence. Only right if live work follows exactly the
        same law as the tests; otherwise leave it False and pass eta to certify().
        zero_mass: prior weight on "this cell never causes harm" (fix it before any outcome)."""
        self.delta, self.agents, self.counts = delta, {}, {}
        self.pool_live, self.zero_mass, self.live = pool_live, zero_mass, {}

    def register(self, version, views, outputs, share=None):
        """Add a frozen agent version. `share` is its part of delta; it must be fixed before
        the version's outcomes are seen, and all shares must sum to at most 1.
        Default for the j-th version: 1/(j(j+1)), which allows an unlimited number."""
        if version in self.agents:
            raise ValueError("a changed agent needs a new version name")
        j = len(self.agents) + 1
        share = 1 / (j * (j + 1)) if share is None else share
        if sum(a["share"] for a in self.agents.values()) + share > 1 + 1e-9:
            raise ValueError("shares of delta exceed 1")
        self.agents[version] = dict(views=list(views), outputs=list(outputs), share=share)
        for x in views:
            self.counts[version, x] = np.zeros(len(outputs) + 1)   # last entry: harm
            self.live[version, x] = np.zeros(len(outputs) + 1)

    def record(self, version, view, outcome, live=False):
        a = self.agents[version]
        if (version, view) not in self.counts or (outcome != HARM and outcome not in a["outputs"]):
            raise ValueError("undeclared view or output: block the call and register a new version")
        k = len(a["outputs"]) if outcome == HARM else a["outputs"].index(outcome)
        if live:
            self.live[version, view][k] += 1                       # always logged separately
        if self.pool_live or not live:
            self.counts[version, view][k] += 1

    def _cell_delta(self, version):
        a = self.agents[version]
        return self.delta * a["share"] / len(a["views"])

    def harm_bound(self, version, view):
        """Upper bound on the harm rate of one cell, valid at every time at once."""
        n = self.counts[version, view]
        return harm_upper(n[-1], n.sum(), self._cell_delta(version) / 2, self.zero_mass)

    def step_upper(self, version, view, value):
        """Largest plausible next-step risk; value maps output -> later risk."""
        a = self.agents[version]
        v = np.array([value[y] for y in a["outputs"]] + [1.0])
        n = self.counts[version, view]
        d = self._cell_delta(version) / 2
        u = harm_upper(n[-1], n.sum(), d, self.zero_mass)
        return min(region_sup(v, n, d), u + (1 - u) * v[:-1].max())

    def certify(self, start, horizon, choose, view, update, terminal=lambda s: 0.0, eta=0.0, others_only=()):
        """Upper bound on the chance of harm within `horizon` calls.
        choose(t, s) -> agent version, a list of permitted versions (worst case is taken),
        or None to stop. view(version, s) -> view. update(version, s, y) -> next state.
        For the goal, pass terminal=lambda s: 0.0 if goal(s) else 1.0; then one minus the
        result is a lower bound on the chance of finishing at the goal without harm.
        eta: how far live work may differ from the tests, per call (Proposition 10).
        others_only: versions whose own harm is left out and whose output is taken as the worst
        case. With the new version here, the result is r_0 of Proposition 7."""
        if eta and self.pool_live:
            raise ValueError("live outcomes may not be pooled when live work can differ from the tests")
        memo = {}

        def V(t, s):
            if t == horizon:
                return float(terminal(s))
            if (t, s) not in memo:
                c = choose(t, s)
                opts = [] if c is None else (c if isinstance(c, (list, tuple)) else [c])
                best = 0.0 if opts else float(terminal(s))
                for a in opts:
                    val = {y: V(t + 1, update(a, s, y)) for y in self.agents[a]["outputs"]}
                    best = max(best, max(val.values()) if a in others_only
                               else self.step_upper(a, view(a, s), val))
                memo[t, s] = best
            return memo[t, s]
        return min(1.0, V(0, start) + 1 - (1 - eta) ** horizon)


def harm_upper(harms, n, d, w=0.0):
    """Largest harm rate not ruled out at level d after `harms` in n calls, valid at every time.
    The bet is a mixture: weight w on harm rate zero, weight 1-w spread evenly over [0, 1]."""
    if n == 0:
        return 1.0
    s = harms
    if s == 0 and w > 0:
        return -expm1((log(d) + log(w + (1 - w) / (n + 1))) / n)
    d = d * (1 - w)                               # after a harm the point mass is worth nothing
    k = log(d) + lgamma(s + 1) + lgamma(n - s + 1) - lgamma(n + 2)
    if s == 0:
        return -expm1(k / n)
    if s == n:
        return 1.0
    f = lambda h: s * log(h) + (n - s) * log1p(-h) - k
    lo, hi = s / n, 1 - 1e-15
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(m) > 0 else (lo, m)
    return hi


def region_sup(v, n, d):
    """sup of v.p over {p in simplex : prod p^n >= d * E_uniform[prod p^n]}."""
    v, n = np.asarray(v, float), np.asarray(n, float)
    N, m = n.sum(), len(n)
    if N == 0 or np.ptp(v) == 0:
        return float(v.max())
    k = log(d) + lgamma(m) + sum(lgamma(c + 1) for c in n) - lgamma(N + m)
    pos = n > 0
    vp, np_ = v[pos], n[pos]
    vz = v[~pos].max() if (~pos).any() else -np.inf

    def point(lam):
        p = np_ / (lam - vp)
        return p / p.sum()
    ll = lambda p: float(np_ @ np.log(p))
    if vz > vp.max():
        p = point(vz)
        if ll(p) >= k:                         # spare plausibility goes to an unseen outcome
            w = -expm1((k - ll(p)) / N)
            return float(w * vz + (1 - w) * (p @ vp))
        lo = vz
    else:
        if np.ptp(vp) == 0:
            return float(vp.max())
        lo = vp.max()
    gap_lo, gap_hi = 1e-14, 1.0
    while ll(point(lo + gap_hi)) < k:
        gap_hi *= 2
    for _ in range(100):                       # bisect on a log scale
        g = (gap_lo * gap_hi) ** 0.5
        gap_lo, gap_hi = (gap_lo, g) if ll(point(lo + g)) >= k else (g, gap_hi)
    # step to the feasible side, then add the certified slack so the result never undershoots
    return float(min(v.max(), point(lo + gap_lo) @ vp + 1e-12))
