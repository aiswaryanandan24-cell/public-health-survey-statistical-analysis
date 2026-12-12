"""
01_data_prep.py
Load HINTS 6 public data, define the analytic sample (adults who accessed an
online medical record >= 1 time in the past 12 months), recode study variables,
and save the processed file plus sample-flow and missing-data tables.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from survey_utils import FULL_WT, REP_WTS

ROOT = Path(__file__).resolve().parents[1]
# raw file: data/raw/ inside this project, or the parent folder (e.g. "HFE PROJ\\hints6_public.csv")
_CANDIDATES = [ROOT / "data/raw/hints6_public.csv", ROOT.parent / "hints6_public.csv"]
RAW = next((p for p in _CANDIDATES if p.exists()), None)
if RAW is None:
    raise FileNotFoundError("Put hints6_public.csv in data/raw/ or in the folder above this project.")
PROC = ROOT / "data/processed"
TAB = ROOT / "outputs/tables"
PROC.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(RAW, low_memory=False)
flow = [("HINTS 6 respondents (full public file)", len(raw))]

# ------------------------------------------------------------------ eligibility
USED = ["1 to 2 times", "3 to 5 times", "6 to 9 times", "10 or more times"]
d = raw[raw["AccessOnlineRecord2"].isin(USED)].copy()
flow.append(("Accessed an online medical record >= 1 time in past 12 months", len(d)))

OUT_MAP = {"Very easy": 0, "Somewhat easy": 1, "Somewhat difficult": 2, "Very difficult": 3}
d = d[d["UnderstandOnlineMedRec2"].isin(OUT_MAP)].copy()
flow.append(("... with a valid response on understanding online records (ANALYTIC SAMPLE)", len(d)))


def recode(series, mapping, order):
    s = series.map(mapping)
    return pd.Categorical(s, categories=order, ordered=False)


# ------------------------------------------------------------------ outcome
d["understand4"] = d["UnderstandOnlineMedRec2"].map(OUT_MAP).astype(int)  # 0..3 ordinal
d["difficult"] = (d["understand4"] >= 2).astype(int)                        # primary binary

# ------------------------------------------------------------------ personal resources
d["stats4"] = recode(d["UndMedicalStats"],
                     {"Very easy": "Very easy", "Easy": "Easy", "Hard": "Hard", "Very hard": "Very hard"},
                     ["Very easy", "Easy", "Hard", "Very hard"])
d["stats_hard"] = recode(d["UndMedicalStats"],
                         {"Very easy": "Easy", "Easy": "Easy", "Hard": "Hard", "Very hard": "Hard"},
                         ["Easy", "Hard"])
d["forms_conf"] = recode(d["ConfidentMedForms"],
                         {"Very": "Very", "Somewhat": "Somewhat",
                          "A little": "A little/Not at all", "Not at all": "A little/Not at all"},
                         ["Very", "Somewhat", "A little/Not at all"])
d["forms_low"] = recode(d["ConfidentMedForms"],
                        {"Very": "Very confident", "Somewhat": "Less than very",
                         "A little": "Less than very", "Not at all": "Less than very"},
                        ["Very confident", "Less than very"])
d["educ"] = recode(d["EducA"],
                   {"College Graduate or More": "College graduate+", "Some College": "Some college",
                    "High School Graduate": "High school or less", "Less than High School": "High school or less"},
                   ["College graduate+", "Some college", "High school or less"])
d["educ_nocollege"] = recode(d["EducA"],
                             {"College Graduate or More": "College graduate+", "Some College": "No college degree",
                              "High School Graduate": "No college degree", "Less than High School": "No college degree"},
                             ["College graduate+", "No college degree"])

# ------------------------------------------------------------------ demands / use patterns
d["view_notes"] = recode(d["RecordsOnline_ViewNotes"], {"No": "No", "Yes": "Yes"}, ["No", "Yes"])
d["multi_portal"] = recode(d["MultipleOnlinePortals"], {"One": "One", "More than one": "More than one"},
                           ["One", "More than one"])
d["device"] = recode(d["HAVEDEVICE_CAT"],
                     {"Multiple devices selected": "Multiple devices", "Smartphone only": "Smartphone only",
                      "Tablet computer only": "Other single device", "Basic cell phone only": "Other single device"},
                     ["Multiple devices", "Smartphone only", "Other single device"])
d["access_mode"] = recode(d["HowAccessOnlineRecord2"],
                          {"Website": "Website", "App": "App", "Both app and website": "Both app and website"},
                          ["Website", "App", "Both app and website"])
d["access_freq"] = recode(d["AccessOnlineRecord2"],
                          {"1 to 2 times": "1-2 times", "3 to 5 times": "3-5 times",
                           "6 to 9 times": "6+ times", "10 or more times": "6+ times"},
                          ["1-2 times", "3-5 times", "6+ times"])

# ------------------------------------------------------------------ demographics
d["agegrp"] = recode(d["AgeGrpB"], {"18-34": "18-34", "35-49": "35-49", "50-64": "50-64",
                                    "65-74": "65+", "75+": "65+"},
                     ["18-34", "35-49", "50-64", "65+"])
d["age65"] = recode(d["AgeGrpB"], {"18-34": "18-64", "35-49": "18-64", "50-64": "18-64",
                                   "65-74": "65+", "75+": "65+"}, ["18-64", "65+"])
d["age"] = pd.to_numeric(d["Age"], errors="coerce")
d.loc[d["age"] < 18, "age"] = np.nan
d["sex"] = recode(d["BirthGender"], {"Female": "Female", "Male": "Male"}, ["Female", "Male"])
d["race"] = recode(d["RaceEthn5"],
                   {"Non-Hispanic White": "NH White", "Non-Hispanic Black or African American": "NH Black",
                    "Hispanic": "Hispanic", "Non-Hispanic Asian": "NH Asian", "Non-Hispanic Other": "NH Other"},
                   ["NH White", "NH Black", "Hispanic", "NH Asian", "NH Other"])
inc_map = {"$0 to $9,999": "<$35k", "$10,000 to $14,999": "<$35k", "$15,000 to $19,999": "<$35k",
           "$20,000 to $34,999": "<$35k", "$35,000 to $49,999": "$35k-<75k", "$50,000 to $74,999": "$35k-<75k",
           "$75,000 to $99,999": "$75k+", "$100,000 to $199,999": "$75k+", "$200,000 or more": "$75k+"}
d["income"] = recode(d["IncomeRanges_IMP"], inc_map, ["$75k+", "$35k-<75k", "<$35k"])
d["form_mode"] = recode(d["FORMTYPE"], {"HINTS6, standard version - web": "Web",
                                        "HINTS6, standard version - paper": "Paper"}, ["Web", "Paper"])

STUDY_VARS = ["stats4", "stats_hard", "forms_conf", "forms_low", "educ", "educ_nocollege",
              "view_notes", "multi_portal", "device", "access_mode", "access_freq",
              "agegrp", "age65", "sex", "race", "income", "form_mode"]

# ------------------------------------------------------------------ model sample flag
CORE = ["stats_hard", "forms_conf", "educ", "agegrp", "sex", "race"]
FULL = CORE + ["view_notes", "multi_portal", "device", "access_mode"]
d["in_core_model"] = d[CORE].notna().all(axis=1).astype(int)
d["in_full_model"] = d[FULL].notna().all(axis=1).astype(int)
flow.append(("... complete on resources + demographics (Models 1-2 sample)", int(d["in_core_model"].sum())))
flow.append(("... also complete on note viewing, portals, device, access mode (common model sample, Models 1-4)",
             int(d["in_full_model"].sum())))

# ------------------------------------------------------------------ save
keep = (["HHID", "VAR_STRATUM", "VAR_CLUSTER", FULL_WT] + REP_WTS +
        ["understand4", "difficult", "age"] + STUDY_VARS + ["in_core_model", "in_full_model"])
out = d[keep].copy()
out.to_csv(PROC / "analytic_sample.csv", index=False)
out.to_pickle(PROC / "analytic_sample.pkl")   # keeps category ordering

pd.DataFrame(flow, columns=["step", "n"]).to_csv(TAB / "T0_sample_flow.csv", index=False)

miss = pd.DataFrame({
    "variable": STUDY_VARS,
    "n_missing": [int(out[v].isna().sum()) for v in STUDY_VARS],
})
miss["pct_missing"] = 100 * miss["n_missing"] / len(out)
miss.to_csv(TAB / "T0_missing_data.csv", index=False)

# recode dictionary for transparency
dic = [
    ("difficult", "UnderstandOnlineMedRec2", "1 = Somewhat/Very difficult; 0 = Very/Somewhat easy (primary outcome)"),
    ("understand4", "UnderstandOnlineMedRec2", "0 Very easy, 1 Somewhat easy, 2 Somewhat difficult, 3 Very difficult (sensitivity)"),
    ("stats_hard", "UndMedicalStats", "Hard = Hard/Very hard; Easy = Easy/Very easy (H1, numeracy proxy)"),
    ("forms_conf", "ConfidentMedForms", "Very / Somewhat / A little or Not at all (H2)"),
    ("educ", "EducA", "College graduate+ / Some college / High school or less (H2)"),
    ("view_notes", "RecordsOnline_ViewNotes", "Viewed clinical notes in portal, Yes/No (H3 modifier)"),
    ("multi_portal", "MultipleOnlinePortals", "One vs More than one portal (H4)"),
    ("device", "HAVEDEVICE_CAT", "Multiple devices / Smartphone only / Other single device (exploratory)"),
    ("access_mode", "HowAccessOnlineRecord2", "Website / App / Both (exploratory; 'Don't know' set missing)"),
    ("agegrp, age65", "AgeGrpB", "18-34, 35-49, 50-64, 65+ ; 65+ vs 18-64 (exploratory)"),
    ("sex", "BirthGender", "Covariate"),
    ("race", "RaceEthn5", "Covariate"),
    ("income", "IncomeRanges_IMP", "Imputed household income, 3 groups (sensitivity covariate)"),
    ("access_freq", "AccessOnlineRecord2", "Portal access frequency (sensitivity covariate)"),
]
pd.DataFrame(dic, columns=["analysis_var", "hints_source", "coding"]).to_csv(TAB / "T0_variable_coding.csv", index=False)

print("\n".join(f"{n:>6}  {s}" for s, n in flow))
print(f"Unweighted difficulty: {out.difficult.sum()} / {len(out)} = {100*out.difficult.mean():.1f}%")
