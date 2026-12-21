# Path B under the main-experiment protocol (Supplementary Table S7b)

Re-run of the cost-sensitive experiment of Table 6 (17 datasets) with the protocol of
`ABTC_V2_Final.py`: features standardised once per dataset, 10-fold stratified CV
(random_state = 42), 20 % stratified validation split (random_state = 42 + fold),
`CalibratedClassifierCV(LogisticRegression(liblinear, max_iter=1000), cv=3, method='isotonic')`.

Documented exception: every non-numeric predictor column is removed before scaling. In these
17 files this affects only `incident_date` in `Preprocessed_Fraud_Insurance.csv`
(`dropped_text_columns.json`). The re-run is therefore not an exact reproduction of Table 6.

Rules (C_FP = 1, C_FN = r, tau* = 1/(1+r)):
- B1: ABTC Path B as in the paper (alpha tuned on the validation cost over linspace(0.1, 3.0, 27))
- B2: classical Bayes rule, alpha = 0, on the calibrated probabilities
- B4: classical Bayes rule on a separately fitted, uncalibrated logistic regression
  (same model-fitting subset)

B1 and B2 use identical calibrated predictions within each fold.

Statistics (`analyze_pathb.py`): paired Wilcoxon signed-rank tests over the 17 datasets on the
total cost over the ten folds (integers, so equal differences are exact ties), two-sided,
`zero_method='zsplit'`, normal approximation, no continuity correction; Holm adjustment over the
three comparisons.

Run:

    pip install -r requirements.txt
    python run_pathb_main_protocol.py <data_folder> <output_folder>
    python analyze_pathb.py <output_folder>

Outputs: `pathB_main_protocol_folds.csv` (per fold), `pathB_main_protocol_summary.csv`
(mean and std over folds, std with ddof = 0, with the Table 6 value), `pathB_main_protocol_tests.csv`.
