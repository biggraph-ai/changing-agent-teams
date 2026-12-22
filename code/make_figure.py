"""Draws Figure 1 from simulation_results.json. Run simulate_teams.py first."""
import json
from math import ceil, log, log1p
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})
S = json.load(open(HERE / "simulation_results.json"))["chain"]
rules = [("gate5", "5 trial runs"), ("full", "Full retest,\nsame 95% test each time"),
         ("full_corrected", "Full retest,\nerror budget shared"), ("ours", "Evidence book\n(this paper)")]
fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.9), gridspec_kw=dict(wspace=.38, width_ratios=[1, 1.1]))
for i, (k, _) in enumerate(rules):
    x = int(sum(c[k][0] for c in S)); ci = binomtest(x, len(S)).proportion_ci(); col = "#0B5FA5" if k == "ours" else "#6B6B6B"
    a.plot([100 * ci.low, 100 * ci.high], [i, i], color=col, lw=1.5); a.plot(100 * x / len(S), i, "o", color=col, ms=6, clip_on=False)
a.set_yticks(range(4), [n for _, n in rules]); a.set_ylim(3.5, -.5); a.set_xlim(-3, 100)
a.set_xlabel("Histories with an unsafe team approved (%)"); a.set_title("Twenty swaps: quick checks let harm in")
T = np.arange(1, 41); full = np.array([t * 5 * ceil(log(.05 / t) / log1p(-.05)) for t in T]); ours = 4 * 1500
b.plot(T, full / 1000, color="#6B6B6B", ls="--", lw=1.5); b.axhline(ours / 1000, color="#0B5FA5", lw=2); b.axhline(4 * 855 / 1000, color="#0B5FA5", lw=1, ls=":")
b.text(29, 20.5, "Test every team", ha="right", color="#4d4d4d"); b.text(40, 6.6, "Test the new agent once", ha="right", color="#0B5FA5")
b.text(40, 1.6, "Same, point mass on zero harm", ha="right", color="#0B5FA5")
b.set_xlabel("Teams the new agent will join"); b.set_ylabel("Agent calls needed (thousands)"); b.set_xlim(0, 41); b.set_ylim(0, 28)
b.set_title(f"One new agent: pays off from {T[full > ours][0]} teams")
for ax, l, x in ((a, "a", -.62), (b, "b", -.18)):
    ax.text(x, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.savefig(HERE / "figure1.png", dpi=400, bbox_inches="tight")
