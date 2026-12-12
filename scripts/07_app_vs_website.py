"""
07_app_vs_website.py
Profile of users by how they accessed records (Website / App / Both):
weighted % of each characteristic within access-mode group, with design-based Wald p.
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
d = d[d.access_mode.notna()].copy()

IND = {  # indicator: (variable, level, label)
    "difficult": None,
    "stats_hard_i": ("stats_hard", "Hard", "Finds medical statistics hard"),
    "forms_low_i": ("forms_low", "Less than very", "Less than very confident with forms"),
    "nocollege_i": ("educ_nocollege", "No college degree", "No college degree"),
    "notes_i": ("view_notes", "Yes", "Viewed clinical notes"),
    "multi_i": ("multi_portal", "More than one", "Uses more than one portal"),
    "smart_i": ("device", "Smartphone only", "Smartphone-only device owner"),
    "age65_i": ("age65", "65+", "Age 65+"),
    "freq6_i": ("access_freq", "6+ times", "Accessed record 6+ times"),
}
rows = []
for col, spec in IND.items():
    if spec is None:
        lab, sub = "Difficulty understanding records (outcome)", d
    else:
        v, lev, lab = spec
        sub = d[d[v].notna()].copy()
        sub[col] = (sub[v] == lev).astype(int)
    r = {"characteristic": lab}
    for g in d.access_mode.cat.categories:
        e = prop_ci(sub, col, sub.access_mode == g)
        r[f"{g} %"] = e["pct"]; r[f"{g} 95% CI"] = f"{e['ci_low']:.1f}-{e['ci_high']:.1f}"; r[f"{g} n"] = e["n"]
    # design-based test of association (logit of indicator on access mode)
    r["p_value"] = wald_test(survey_logit(sub, col, "C(access_mode)"), "C(access_mode)")["p"]
    rows.append(r)
t7 = pd.DataFrame(rows)
t7.to_csv(TAB / "T7_app_vs_website_profile.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4.8))
groups = list(d.access_mode.cat.categories); cols = ["#2b5876", "#e5a46b", "#7fb7b2"]
yy = range(len(t7)); h = 0.26
for j, g in enumerate(groups):
    ax.barh([y + (j - 1) * h for y in yy], t7[f"{g} %"], height=h, color=cols[j], label=g)
ax.set_yticks(list(yy)); ax.set_yticklabels(t7.characteristic, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("Weighted %"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Profile of online-record users by access mode (HINTS 6)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "F5_app_vs_website_profile.png", dpi=200)
print(t7.round(3).to_string(index=False))
