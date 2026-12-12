"""
09_crosscheck_R_version.py
Re-runs the R/survey-package analysis (HINTS6_Analysis.html, Model 2 + H3 forms x notes)
with this project's JK1 code, using the R version's exact coding, to confirm both
implementations agree. Output: outputs/tables/T8_crosscheck_vs_R.csv
Expected R values (from the HTML): stats_hard 5.18 (3.40-7.89); forms_low 1.25 (0.61-2.56);
notes 0.55 (0.35-0.84); multi 0.85 (0.59-1.23); age65 1.71 (1.13-2.59);
phone_only 1.30 (0.81-2.08); forms_low:notes 0.37 (0.12-1.17), n = 3,279.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from survey_utils import survey_logit

ROOT = Path(__file__).resolve().parents[1]
RAW = next(p for p in [ROOT / "data/raw/hints6_public.csv", ROOT.parent / "hints6_public.csv"] if p.exists())
raw = pd.read_csv(RAW, low_memory=False)
d = raw[raw.AccessOnlineRecord2.isin(["1 to 2 times", "3 to 5 times", "6 to 9 times", "10 or more times"])].copy()
yn = lambda s, one, zero: np.where(s.isin(one), 1, np.where(s.isin(zero), 0, np.nan))
d["y"] = yn(d.UnderstandOnlineMedRec2, ["Somewhat difficult", "Very difficult"], ["Very easy", "Somewhat easy"])
d["stats_hard"] = yn(d.UndMedicalStats, ["Hard", "Very hard"], ["Easy", "Very easy"])
d["forms_low"] = yn(d.ConfidentMedForms, ["A little", "Not at all"], ["Very", "Somewhat"])
d["educ"] = d.EducA.map({"College Graduate or More": "0_College", "Some College": "Some",
                         "High School Graduate": "HS", "Less than High School": "ltHS"})
d["notes"] = d.RecordsOnline_ViewNotes.map({"Yes": 1, "No": 0})
d["multi"] = d.MultipleOnlinePortals.map({"More than one": 1, "One": 0})
age = pd.to_numeric(d.Age, errors="coerce")
d["age65"] = np.where(age.isna(), np.nan, (age >= 65).astype(float))
d["phone_only"] = d.HAVEDEVICE_CAT.map({"Smartphone only": 1, "Multiple devices selected": 0,
                                        "Basic cell phone only": 0, "Tablet computer only": 0})
d["sex"] = d.BirthGender.where(d.BirthGender.isin(["Female", "Male"]))
d["race"] = d.RaceEthn5.where(d.RaceEthn5.isin(["Non-Hispanic White", "Hispanic",
          "Non-Hispanic Black or African American", "Non-Hispanic Asian", "Non-Hispanic Other"]))
inc = {"$0 to $9,999": "1", "$10,000 to $14,999": "1", "$15,000 to $19,999": "1", "$20,000 to $34,999": "2",
       "$35,000 to $49,999": "2", "$50,000 to $74,999": "3", "$75,000 to $99,999": "3",
       "$100,000 to $199,999": "0", "$200,000 or more": "0"}
d["income"] = d.IncomeRanges_IMP.map(inc)
mv = ["y", "stats_hard", "forms_low", "educ", "notes", "multi", "age65", "phone_only", "sex", "race", "income"]
cc = d.dropna(subset=mv).copy()
rhs = "stats_hard + forms_low + C(educ) + notes + multi + age65 + phone_only + C(sex) + C(race) + C(income)"
rows = []
t = survey_logit(cc, "y", rhs)["table"]
rows.append(t[t.term.isin(["stats_hard", "forms_low", "notes", "multi", "age65", "phone_only"])])
t = survey_logit(cc, "y", rhs + " + forms_low:notes")["table"]
rows.append(t[t.term == "forms_low:notes"])
cc["forms_lt_very"] = cc.ConfidentMedForms.isin(["Somewhat", "A little", "Not at all"]).astype(int)
t = survey_logit(cc, "y", rhs.replace("forms_low", "forms_lt_very"))["table"]
rows.append(t[t.term == "forms_lt_very"])
out = pd.concat(rows)[["term", "OR", "OR_low", "OR_high", "p"]]
out.insert(0, "n", len(cc))
out.to_csv(ROOT / "outputs/tables/T8_crosscheck_vs_R.csv", index=False)
print(out.round(3).to_string(index=False))
