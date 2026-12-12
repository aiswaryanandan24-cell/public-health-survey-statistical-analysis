"""
02_descriptives.py
Table 1: sample characteristics (unweighted n, weighted %, JK1 SE).
Overall weighted prevalence of difficulty understanding online records.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from survey_utils import weighted_dist, prop_ci, weighted_prop, FULL_WT, REP_WTS, jk_cov

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "outputs/tables", ROOT / "outputs/figures"
FIG.mkdir(parents=True, exist_ok=True)
d = pd.read_pickle(ROOT / "data/processed/analytic_sample.pkl")

LABELS = {
    "stats4": "Understanding medical statistics", "forms_conf": "Confidence completing medical forms",
    "educ": "Education", "view_notes": "Viewed clinical notes", "multi_portal": "Number of portals",
    "device": "Devices owned", "access_mode": "How records were accessed", "access_freq": "Portal access frequency",
    "agegrp": "Age group", "sex": "Sex at birth", "race": "Race/ethnicity", "income": "Household income",
}

t1 = pd.concat([weighted_dist(d, v) for v in LABELS], ignore_index=True)
t1.insert(0, "characteristic", t1["variable"].map(LABELS))
t1.to_csv(TAB / "T1_sample_characteristics.csv", index=False)

# overall prevalence (binary + 4-category)
overall = pd.DataFrame([dict(estimate="Somewhat/Very difficult (primary outcome)", **prop_ci(d, "difficult"))])
cats = ["Very easy", "Somewhat easy", "Somewhat difficult", "Very difficult"]
rows = []
for k, lab in enumerate(cats):
    d["_tmp"] = (d["understand4"] == k).astype(int)
    rows.append(dict(estimate=lab, **prop_ci(d, "_tmp")))
d.drop(columns="_tmp", inplace=True)
prev = pd.concat([overall, pd.DataFrame(rows)], ignore_index=True)
prev.to_csv(TAB / "T2_outcome_prevalence.csv", index=False)

# mean age
import numpy as np
a = d[d["age"].notna()]
m = weighted_prop(a["age"], a[FULL_WT])
reps = [weighted_prop(a["age"], a[w]) for w in REP_WTS]
pd.DataFrame([dict(statistic="Weighted mean age", value=m, se=float(np.sqrt(jk_cov(m, reps)[0, 0])), n=len(a))]) \
    .to_csv(TAB / "T1b_mean_age.csv", index=False)

# figure: outcome distribution
fig, ax = plt.subplots(figsize=(7, 3.6))
p4 = prev.iloc[1:]
colors = ["#2b7a78", "#7fb7b2", "#e5a46b", "#c0504d"]
ax.bar(p4["estimate"], p4["pct"], color=colors,
       yerr=[p4["pct"] - p4["ci_low"], p4["ci_high"] - p4["pct"]], capsize=4)
for i, v in enumerate(p4["pct"]):
    ax.text(i, v + 2.5, f"{v:.1f}%", ha="center", fontsize=9)
ax.set_ylabel("Weighted % (95% CI)")
ax.set_title("How easy was it to understand your online medical record?\n"
             f"U.S. adult online-record users, HINTS 6 (n = {len(d):,})", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(0, max(p4["ci_high"]) + 10)
fig.tight_layout()
fig.savefig(FIG / "F1_outcome_distribution.png", dpi=200)

print(prev[["estimate", "n_events", "pct", "ci_low", "ci_high"]].round(1).to_string(index=False))
