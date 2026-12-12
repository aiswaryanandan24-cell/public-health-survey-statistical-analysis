"""
03_bivariate.py
Weighted % reporting difficulty by each characteristic, with 95% CIs and a
design-adjusted Wald F test (from a survey logistic model with that variable only).
Also unadjusted (crude) odds ratios.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from survey_utils import prop_ci, survey_logit, wald_test

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "outputs/tables", ROOT / "outputs/figures"
d = pd.read_pickle(ROOT / "data/processed/analytic_sample.pkl")

VARS = {
    "stats4": "Understanding medical statistics", "stats_hard": "Medical statistics (binary)",
    "forms_conf": "Confidence completing medical forms", "educ": "Education",
    "view_notes": "Viewed clinical notes", "multi_portal": "Number of portals",
    "device": "Devices owned", "access_mode": "How records were accessed",
    "access_freq": "Portal access frequency", "agegrp": "Age group", "age65": "Age 65+",
    "sex": "Sex at birth", "race": "Race/ethnicity", "income": "Household income",
}

rows, crude = [], []
for v, lab in VARS.items():
    sub = d[d[v].notna()]
    for lev in sub[v].cat.categories:
        r = prop_ci(sub, "difficult", sub[v] == lev)
        rows.append(dict(characteristic=lab, variable=v, level=lev, **r))
    fit = survey_logit(sub, "difficult", f"C({v})")
    wt = wald_test(fit, f"C({v})")
    rows[-1]["wald_F"], rows[-1]["df1"], rows[-1]["df2"], rows[-1]["p_value"] = wt["F"], wt["df1"], wt["df2"], wt["p"]
    t = fit["table"].iloc[1:].copy()
    t.insert(0, "variable", v)
    crude.append(t)

t3 = pd.DataFrame(rows)
t3.to_csv(TAB / "T3_difficulty_by_characteristic.csv", index=False)
pd.concat(crude).to_csv(TAB / "T3b_crude_odds_ratios.csv", index=False)

# figure: difficulty by key characteristics
show = ["stats4", "forms_conf", "educ", "view_notes", "multi_portal", "device", "access_mode", "agegrp"]
p = t3[t3.variable.isin(show)].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.5, 9))
ypos, labels, y = [], [], 0
for v in show:
    blk = p[p.variable == v]
    labels.append(f"$\\bf{{{VARS[v].replace(' ', '~')}}}$"); ypos.append(y); y += 1
    for _, r in blk.iterrows():
        ax.errorbar(r.pct, y, xerr=[[r.pct - r.ci_low], [r.ci_high - r.pct]], fmt="o", color="#2b5876", capsize=3)
        labels.append(f"   {r.level} (n={r.n:,})"); ypos.append(y); y += 1
    y += 0.4
overall = prop_ci(d, "difficult")["pct"]
ax.axvline(overall, ls="--", color="grey", lw=1)
ax.text(overall + 0.3, -0.8, f"Overall {overall:.1f}%", color="grey", fontsize=8)
ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("Weighted % reporting difficulty understanding online records (95% CI)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "F2_difficulty_by_characteristic.png", dpi=200)

print(t3[["variable", "level", "n", "pct", "ci_low", "ci_high", "p_value"]].round(3).to_string(index=False))
