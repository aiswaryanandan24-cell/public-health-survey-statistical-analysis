"""
05_interactions.py
H3: Does clinical-note viewing modify associations between personal resources and difficulty?
Exploratory: same question for multiple-portal use, age 65+, and smartphone-only use.

For each resource (binary: hard medical statistics, less-than-very confident with forms,
no college degree) x modifier, fit the Model 3 covariate set plus one product term.
Reports the ratio of ORs (interaction), its design-adjusted Wald p, and the resource OR
within each level of the modifier.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from survey_utils import survey_logit, linear_combo, wald_test

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "outputs/tables", ROOT / "outputs/figures"
d = pd.read_pickle(ROOT / "data/processed/analytic_sample.pkl")
s = d[(d.in_full_model == 1) & d.forms_low.notna() & d.educ_nocollege.notna()].copy()
s["smartphone_only"] = pd.Categorical(
    s["device"].map({"Multiple devices": "Multiple devices", "Smartphone only": "Smartphone only"}),
    categories=["Multiple devices", "Smartphone only"])

RES = {"stats_hard": ("Hard", "Hard medical statistics"),
       "forms_low": ("Less than very", "Less-than-very confident with forms"),
       "educ_nocollege": ("No college degree", "No college degree")}
MODS = {"view_notes": ("Yes", "Viewed clinical notes", "H3"),
        "multi_portal": ("More than one", "Multiple portals", "Exploratory"),
        "age65": ("65+", "Age 65+", "Exploratory"),
        "smartphone_only": ("Smartphone only", "Smartphone only (vs multiple devices)", "Exploratory")}
BASE_OTHERS = ["C(stats_hard)", "C(forms_low)", "C(educ_nocollege)", "C(view_notes)", "C(multi_portal)",
               "C(device)", "C(access_mode)", "C(agegrp)", "C(sex)", "C(race)"]

rows = []
for m, (mlev, mlab, hyp) in MODS.items():
    sub = s[s[m].notna()]
    for r, (rlev, rlab) in RES.items():
        others = [t for t in BASE_OTHERS if t not in (f"C({r})", f"C({m})")]
        # age65 & smartphone_only overlap with agegrp/device -> drop the overlapping covariate
        if m == "age65": others = [t for t in others if t != "C(agegrp)"]
        if m == "smartphone_only": others = [t for t in others if t != "C(device)"]
        rhs = f"C({r}) * C({m}) + " + " + ".join(others)
        f = survey_logit(sub, "difficult", rhs)
        a = f"C({r})[T.{rlev}]"; b = f"C({m})[T.{mlev}]"; ab = f"{a}:{b}"
        inter = linear_combo(f, {ab: 1})
        lo = linear_combo(f, {a: 1})
        hi = linear_combo(f, {a: 1, ab: 1})
        rows.append(dict(hypothesis=hyp, modifier=mlab, resource=rlab, n=f["n"],
                         OR_resource_when_modifier_no=lo["OR"], lo_no=lo["OR_low"], hi_no=lo["OR_high"],
                         OR_resource_when_modifier_yes=hi["OR"], lo_yes=hi["OR_low"], hi_yes=hi["OR_high"],
                         ratio_of_ORs=inter["OR"], ratio_low=inter["OR_low"], ratio_high=inter["OR_high"],
                         p_interaction=inter["p"]))

t5 = pd.DataFrame(rows)
t5.to_csv(TAB / "T5_interactions.csv", index=False)

# also: weighted % difficulty in resource x note-viewing cells (descriptive)
from survey_utils import prop_ci
cells = []
for r, (rlev, rlab) in RES.items():
    for nv in ["No", "Yes"]:
        for rv in s[r].cat.categories:
            mask = (s.view_notes == nv) & (s[r] == rv)
            cells.append(dict(resource=rlab, level=rv, viewed_notes=nv, **prop_ci(s, "difficult", mask)))
cells = pd.DataFrame(cells)
cells.to_csv(TAB / "T5b_difficulty_by_resource_and_notes.csv", index=False)

# figure: H3 stratified ORs
h3 = t5[t5.hypothesis == "H3"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7, 3.4))
for i, r in h3.iterrows():
    for off, key, c, lab in [(-0.12, "no", "#7fa7c9", "Did not view notes"), (0.12, "yes", "#c0504d", "Viewed notes")]:
        o = r[f"OR_resource_when_modifier_{key}"]
        ax.plot([r[f"lo_{key}"], r[f"hi_{key}"]], [i + off] * 2, color=c, lw=1.6)
        ax.scatter(o, i + off, color=c, zorder=3, label=lab if i == 0 else None)
    ax.text(14, i, f"p(int) = {r.p_interaction:.2f}", va="center", fontsize=8)
ax.axvline(1, color="grey", ls="--", lw=1); ax.set_xscale("log")
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"])
ax.set_xlim(0.2, 30)
ax.set_yticks(range(len(h3))); ax.set_yticklabels(h3.resource, fontsize=9); ax.invert_yaxis()
ax.set_xlabel("Adjusted OR for difficulty (95% CI), by clinical-note viewing")
ax.set_title("H3: Do lower personal resources matter more for clinical-note viewers?", fontsize=10)
ax.legend(fontsize=8, loc="upper left", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "F4_H3_note_viewing_interaction.png", dpi=200)

pd.set_option("display.width", 250)
print(t5.round(3).to_string(index=False))
print(cells[["resource", "level", "viewed_notes", "n", "pct"]].round(1).to_string(index=False))
