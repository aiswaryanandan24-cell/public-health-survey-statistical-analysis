# Public Survey-Weighted Analysis of Patient Portal Comprehension: Numeracy, Health Literacy, and Access Mode (HINTS 6)

**Clinical survey data analysis in Python** · Complex survey design (jackknife replicate weights) · Survey-weighted logistic and ordinal regression · Effect modification · Sensitivity analysis

A reproducible analysis of a nationally representative U.S. survey (NCI HINTS 6, 2022; n = 3,629 adult patient-portal users).
It estimates how many adults find their online medical records hard to understand, and which patient factors are linked to that difficulty.

**Key findings**
- 10.4% (95% CI 8.8–12.3) of adult online-record users report difficulty understanding their records.
- Difficulty understanding medical statistics is the strongest correlate (adjusted OR 4.69, 95% CI 3.00–7.33).
- Lower confidence completing medical forms (aOR 1.81) and age 65+ (aOR 2.70) are independently associated with difficulty.
- Viewing clinical notes is linked to *less* difficulty (aOR 0.60). App-only users trend lower than website-only users.

**Methods:** HINTS final and 50 JK1 replicate weights · design-adjusted Wald F tests · nested survey logistic models · interaction tests · proportional-odds sensitivity model · replicate-weight code checked against the R `survey` package.

*Course project: INFO-B626 (Human Factors), Group 6. Damaris Adeniji, Mihika Bhosekar, Aiswarya Perumbilly.*

## Data
The raw HINTS 6 public-use file is **not** included (it is 159 MB, larger than GitHub allows).
1. Download the HINTS 6 public-use dataset (CSV) from the National Cancer Institute:
   https://hints.cancer.gov/data/download-data.aspx#H6
2. Save it as `hints6_public.csv` in `data/raw/` (or in the folder one level above this project).

Respondent-level data (raw or processed) are not redistributed. Running `python run_all.py` rebuilds
`data/processed/` from the raw file. Every summary table and figure is already in `outputs/`, so results can be
inspected without re-running anything.

## How to run
```bash
pip install -r requirements.txt
python run_all.py          # runs scripts 01-09 in order (about 40 seconds)
```
Each script can also be run on its own from inside `scripts/` (run 01 first).

## Report
`ProjectGroup6Report_Python.docx` is the written project report built from these results.

## Folder layout
```
../hints6_public.csv               raw HINTS 6 file (read from the parent folder)
data/raw/                           put hints6_public.csv here, or leave it in the parent folder (HFE PROJ)
data/processed/                     recoded analytic sample (created by 01_data_prep.py; not in the repo)
scripts/
  survey_utils.py                   JK1 replicate-weight estimation helpers
  01_data_prep.py                   eligibility, recoding, sample flow, missing data
  02_descriptives.py                Table 1, outcome prevalence, Fig 1
  03_bivariate.py                   % difficulty by characteristic + Wald tests, Fig 2
  04_regression.py                  survey logistic Models 1-3 (H1, H2, H4), Fig 3
  05_interactions.py                H3 + exploratory effect modification, Fig 4
  06_sensitivity.py                 ordinal model, extra covariates, 4-level item, unweighted
  07_app_vs_website.py              profile of app / website / both users, Fig 5
  08_build_report.py                Excel workbook + RESULTS.md
  09_crosscheck_R_version.py        reproduces the R/survey version (T8) to verify both agree
outputs/tables/                     every table as CSV
outputs/figures/                    F1-F5 PNG figures
outputs/HINTS6_portal_results_tables.xlsx   all tables, one sheet each
RESULTS.md                          written results with hypothesis verdicts
```

## Survey design
Weights: `PERSON_FINWT0`; variance: 50 JK1 replicate weights (`PERSON_FINWT1-50`), factor 49/50,
49 df for CIs and design-adjusted Wald F tests. Subgroup estimates are computed on the full replicate
set restricted to the subgroup (correct domain estimation for replicate designs).

## License
Code is released under the MIT License (see `LICENSE`). HINTS 6 data are provided by the National Cancer Institute and are subject to NCI's terms of use; they are not redistributed here.
