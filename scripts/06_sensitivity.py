"""
06_sensitivity.py
S1  Ordinal outcome (4 original categories): survey-weighted proportional-odds model, JK1 SEs.
S2  Model 3 + household income + portal access frequency + survey mode (web/paper).
S3  Model 3 with the 4-level medical-statistics item (dose-response check for H1).
S4  Model 3 unweighted (model-based SEs) to show influence of weighting.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import patsy
from scipy import optimize, stats
import statsmodels.api as sm
from survey_utils import survey_logit, jk_cov, FULL_WT, REP_WTS, T_CRIT, DF

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs/tables"
d = pd.read_pickle(ROOT / "data/processed/analytic_sample.pkl")
s = d[d.in_full_model == 1].copy()

M3 = ("C(stats_hard) + C(forms_conf) + C(educ) + C(view_notes) + C(multi_portal) + C(device) "
      "+ C(access_mode) + C(agegrp) + C(sex) + C(race)")
out = []

# ---------------------------------------------------------------- S1 ordinal
X = patsy.dmatrix(M3, s, return_type="dataframe").drop(columns="Intercept")
Xv, y = X.to_numpy(float), s["understand4"].to_numpy(int)
K = 4


def nll(theta, w):
    b, c0, dc = theta[:Xv.shape[1]], theta[Xv.shape[1]], np.exp(theta[Xv.shape[1] + 1:])
    cuts = np.concatenate([[c0], c0 + np.cumsum(dc)])           # increasing thresholds
    eta = Xv @ b
    cdf = 1 / (1 + np.exp(-(cuts[None, :] - eta[:, None])))     # P(Y <= k)
    cdf = np.hstack([np.zeros((len(y), 1)), cdf, np.ones((len(y), 1))])
    p = cdf[np.arange(len(y)), y + 1] - cdf[np.arange(len(y)), y]
    return -np.sum(w * np.log(np.clip(p, 1e-12, None)))


def fit_ord(w, start):
    w = np.asarray(w, float); w = w / w[w > 0].mean()
    return optimize.minimize(nll, start, args=(w,), method="BFGS", options={"gtol": 1e-6, "maxiter": 2000}).x


start = np.concatenate([np.zeros(Xv.shape[1]), [0.0], [np.log(2.0), np.log(1.5)]])
full = fit_ord(s[FULL_WT], start)
reps = np.vstack([fit_ord(s[w], full) for w in REP_WTS])
V = jk_cov(full, reps)
k = Xv.shape[1]
b, se = full[:k], np.sqrt(np.diag(V))[:k]
s1 = pd.DataFrame({"analysis": "S1 ordinal (proportional odds, higher = more difficult)", "term": X.columns,
                   "OR": np.exp(b), "OR_low": np.exp(b - T_CRIT * se), "OR_high": np.exp(b + T_CRIT * se),
                   "p": 2 * stats.t.sf(np.abs(b / se), DF)})
out.append(s1)

# ---------------------------------------------------------------- S2 extra covariates
s2d = s[s.income.notna()]
f2 = survey_logit(s2d, "difficult", M3 + " + C(income) + C(access_freq) + C(form_mode)")
out.append(f2["table"].assign(analysis="S2 + income, access frequency, survey mode")[lambda x: x.term != "Intercept"])

# ---------------------------------------------------------------- S3 4-level statistics item
f3 = survey_logit(s, "difficult", M3.replace("C(stats_hard)", "C(stats4)"))
out.append(f3["table"].assign(analysis="S3 4-level medical statistics item (ref = Very easy)")[lambda x: x.term != "Intercept"])

# ---------------------------------------------------------------- S4 unweighted
yy, XX = patsy.dmatrices("difficult ~ " + M3, s, return_type="dataframe")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    m = sm.Logit(yy, XX).fit(disp=0)
ci = m.conf_int()
s4 = pd.DataFrame({"analysis": "S4 unweighted logistic (model-based SEs)", "term": XX.columns,
                   "OR": np.exp(m.params.values), "OR_low": np.exp(ci[0].values),
                   "OR_high": np.exp(ci[1].values), "p": m.pvalues.values})
out.append(s4[s4.term != "Intercept"])

res = pd.concat([o[["analysis", "term", "OR", "OR_low", "OR_high", "p"]] for o in out], ignore_index=True)
res["term"] = res["term"].str.replace(r"C\((\w+)\)\[T\.(.+)\]", r"\1: \2", regex=True)
res.to_csv(TAB / "T6_sensitivity_analyses.csv", index=False)

key = res[res.term.str.match(r"(stats|forms_conf|educ|view_notes|multi_portal|device|access_mode)")]
pd.set_option("display.width", 200)
print(key.round(3).to_string(index=False))
