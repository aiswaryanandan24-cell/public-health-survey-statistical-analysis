"""
04_regression.py
Survey-weighted logistic regression (JK1 replicate variance), common complete-case sample.
  Model 1 (H1): medical-statistics difficulty + demographics
  Model 2 (H2): + forms confidence + education
  Model 3 (H4 + exploratory): + note viewing, multiple portals, device, access mode
"""
from pathlib import Path
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from survey_utils import survey_logit, wald_test, fmt_p

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG, MOD = ROOT / "outputs/tables", ROOT / "outputs/figures", ROOT / "outputs/models"
MOD.mkdir(parents=True, exist_ok=True)
d = pd.read_pickle(ROOT / "data/processed/analytic_sample.pkl")
s = d[d.in_full_model == 1].copy()

DEMO = "C(agegrp) + C(sex) + C(race)"
MODELS = {
    "Model 1": f"C(stats_hard) + {DEMO}",
    "Model 2": f"C(stats_hard) + C(forms_conf) + C(educ) + {DEMO}",
    "Model 3": f"C(stats_hard) + C(forms_conf) + C(educ) + C(view_notes) + C(multi_portal) + C(device) + C(access_mode) + {DEMO}",
}
TESTS = ["C(stats_hard)", "C(forms_conf)", "C(educ)", "C(view_notes)", "C(multi_portal)",
         "C(device)", "C(access_mode)", "C(agegrp)", "C(sex)", "C(race)"]

fits, tabs, walds = {}, [], []
for name, rhs in MODELS.items():
    f = survey_logit(s, "difficult", rhs)
    fits[name] = f
    t = f["table"].copy(); t.insert(0, "model", name); tabs.append(t)
    for term in TESTS:
        if term in rhs:
            w = wald_test(f, term)
            walds.append(dict(model=name, variable=term, F=w["F"], df1=w["df1"], df2=w["df2"], p=w["p"]))
    print(f"{name}: n={f['n']}, events={f['n_events']}")

allt = pd.concat(tabs, ignore_index=True)
allt.to_csv(TAB / "T4_logistic_models_long.csv", index=False)
pd.DataFrame(walds).to_csv(TAB / "T4b_wald_tests.csv", index=False)

# wide, publication-style AOR table
def cell(r):
    return f"{r.OR:.2f} ({r.OR_low:.2f}-{r.OR_high:.2f}){'*' if r.p < .05 else ''}"
wide = allt[allt.term != "Intercept"].assign(est=lambda x: x.apply(cell, axis=1)) \
    .pivot(index="term", columns="model", values="est")
order = [t for t in fits["Model 3"]["columns"] if t != "Intercept"]
wide = wide.reindex(order).fillna("—")
wide.index = (wide.index.str.replace(r"C\((\w+)\)\[T\.(.+)\]", r"\1: \2", regex=True))
nrow = pd.DataFrame({m: [f"n={fits[m]['n']}, events={fits[m]['n_events']}"] for m in fits}, index=["Sample"])
wide = pd.concat([wide, nrow])
wide.to_csv(TAB / "T4_adjusted_odds_ratios_wide.csv")

with open(MOD / "logistic_fits.pkl", "wb") as fh:
    pickle.dump({k: {kk: v[kk] for kk in ("params", "cov", "table", "n", "n_events", "columns")}
                 for k, v in fits.items()}, fh)

# forest plot of Model 3
t = fits["Model 3"]["table"]
t = t[t.term != "Intercept"].iloc[::-1]
lab = t.term.str.replace(r"C\((\w+)\)\[T\.(.+)\]", r"\1: \2", regex=True)
fig, ax = plt.subplots(figsize=(7.5, 7))
col = np.where(t.p < .05, "#c0504d", "#2b5876")
for i, (o, lo, hi, c) in enumerate(zip(t.OR, t.OR_low, t.OR_high, col)):
    ax.plot([lo, hi], [i, i], color=c, lw=1.4)
ax.scatter(t.OR, range(len(t)), c=col, zorder=3, s=22)
ax.axvline(1, color="grey", ls="--", lw=1)
ax.set_xscale("log"); ax.set_yticks(range(len(t))); ax.set_yticklabels(lab, fontsize=8)
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"])
ax.set_xlabel("Adjusted odds ratio (95% CI), log scale")
ax.set_title(f"Model 3: correlates of difficulty understanding online records\n"
             f"(survey-weighted, JK1 replicate SEs; n = {fits['Model 3']['n']:,}; red = p < .05)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "F3_forest_plot_model3.png", dpi=200)

print(wide.to_string())
print(pd.DataFrame(walds).assign(p=lambda x: x.p.map(fmt_p)).to_string(index=False))
