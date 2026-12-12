"""
survey_utils.py
Design-based estimation helpers for HINTS 6.

HINTS 6 uses a full-sample weight (PERSON_FINWT0) and 50 jackknife (JK1)
replicate weights (PERSON_FINWT1-50). The JK1 variance of an estimate theta is
    V(theta) = (R-1)/R * sum_r (theta_r - theta)^2,  R = 50
Confidence intervals and Wald tests use R-1 = 49 design degrees of freedom.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

R = 50
JK_FACTOR = (R - 1) / R
DF = R - 1
FULL_WT = "PERSON_FINWT0"
REP_WTS = [f"PERSON_FINWT{i}" for i in range(1, R + 1)]
T_CRIT = stats.t.ppf(0.975, DF)


def jk_cov(full, reps):
    """full: (k,) estimate; reps: (R, k) replicate estimates -> (k,k) covariance."""
    full = np.atleast_1d(np.asarray(full, float))
    reps = np.asarray(reps, float).reshape(R, -1)
    dev = reps - full
    return JK_FACTOR * dev.T @ dev


# ---------------------------------------------------------------- proportions
def weighted_prop(y, w):
    w = np.asarray(w, float)
    return np.sum(w * np.asarray(y, float)) / np.sum(w)


def prop_ci(df, y, mask=None):
    """Weighted proportion of binary y (0/1) with JK1 SE and logit-transformed 95% CI."""
    d = df if mask is None else df[mask]
    yy = d[y].to_numpy(float)
    p = weighted_prop(yy, d[FULL_WT])
    reps = np.array([weighted_prop(yy, d[w]) for w in REP_WTS])
    se = float(np.sqrt(jk_cov(p, reps)[0, 0]))
    # logit CI (stays inside 0-1); fall back to Wald for p at 0/1
    if 0 < p < 1:
        lp = np.log(p / (1 - p))
        lse = se / (p * (1 - p))
        lo, hi = [1 / (1 + np.exp(-(lp + s * T_CRIT * lse))) for s in (-1, 1)]
    else:
        lo, hi = max(0, p - T_CRIT * se), min(1, p + T_CRIT * se)
    return dict(n=len(d), n_events=int(yy.sum()), pct=100 * p, se=100 * se,
                ci_low=100 * lo, ci_high=100 * hi)


def weighted_dist(df, var):
    """Unweighted n and weighted % (with JK1 SE) for each level of a categorical var."""
    d = df[df[var].notna()]
    rows = []
    for lev in d[var].cat.categories if hasattr(d[var], "cat") else sorted(d[var].unique()):
        ind = (d[var] == lev).astype(float)
        p = weighted_prop(ind, d[FULL_WT])
        reps = np.array([weighted_prop(ind, d[w]) for w in REP_WTS])
        se = np.sqrt(jk_cov(p, reps)[0, 0])
        rows.append(dict(variable=var, level=str(lev), n=int(ind.sum()),
                         weighted_pct=100 * p, se=100 * se))
    return pd.DataFrame(rows)


# ---------------------------------------------------------- logistic models
def _fit_logit(y, X, w):
    w = np.asarray(w, float)
    keep = w > 0
    w = w / w[keep].mean()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sm.GLM(y[keep], X[keep], family=sm.families.Binomial(),
                   freq_weights=w[keep]).fit()
    return m.params


def survey_logit(df, outcome, formula_rhs):
    """
    Survey-weighted logistic regression with JK1 replicate-weight variance.
    formula_rhs: patsy right-hand side, e.g. "C(stats_hard) + C(agegrp)".
    Returns dict with params, cov, a coefficient table (OR, 95% CI, p) and the design matrix.
    """
    import patsy
    y, X = patsy.dmatrices(f"{outcome} ~ {formula_rhs}", df, return_type="dataframe")
    idx = y.index
    d = df.loc[idx]
    yv, Xv = y.iloc[:, 0].to_numpy(float), X.to_numpy(float)
    b = _fit_logit(yv, Xv, d[FULL_WT])
    reps = np.vstack([_fit_logit(yv, Xv, d[w]) for w in REP_WTS])
    V = jk_cov(b, reps)
    se = np.sqrt(np.diag(V))
    tval = b / se
    p = 2 * stats.t.sf(np.abs(tval), DF)
    tab = pd.DataFrame({
        "term": X.columns, "beta": b, "se": se,
        "OR": np.exp(b), "OR_low": np.exp(b - T_CRIT * se), "OR_high": np.exp(b + T_CRIT * se),
        "t": tval, "p": p,
    })
    return dict(params=pd.Series(b, index=X.columns), cov=pd.DataFrame(V, X.columns, X.columns),
                reps=reps, table=tab, n=len(d), n_events=int(yv.sum()),
                columns=list(X.columns))


def wald_test(fit, terms):
    """Design-adjusted Wald F test that all listed coefficients = 0."""
    terms = [t for t in fit["columns"] if any(t.startswith(s) for s in terms)] \
        if isinstance(terms, (list, tuple)) else [t for t in fit["columns"] if t.startswith(terms)]
    b = fit["params"][terms].to_numpy()
    V = fit["cov"].loc[terms, terms].to_numpy()
    k = len(terms)
    chi2 = float(b @ np.linalg.pinv(V) @ b)
    F = chi2 * (DF - k + 1) / (DF * k)
    p = stats.f.sf(F, k, DF - k + 1)
    return dict(terms=terms, k=k, chi2=chi2, F=F, df1=k, df2=DF - k + 1, p=p)


def linear_combo(fit, weights):
    """OR and CI for a linear combination of coefficients, weights: {term: coef}."""
    names = list(weights)
    a = np.array([weights[n] for n in names])
    b = fit["params"][names].to_numpy()
    V = fit["cov"].loc[names, names].to_numpy()
    est, se = float(a @ b), float(np.sqrt(a @ V @ a))
    p = 2 * stats.t.sf(abs(est / se), DF)
    return dict(OR=np.exp(est), OR_low=np.exp(est - T_CRIT * se),
                OR_high=np.exp(est + T_CRIT * se), p=p)


def fmt_p(p):
    return "<.001" if p < 0.001 else f"{p:.3f}"
