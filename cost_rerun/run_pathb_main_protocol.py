"""
Path B under the MAIN-EXPERIMENT protocol of ABTC_V2_Final.py (Table 6), extended with the
classical Bayes rule. For each of the 17 cost datasets:
  - features standardised once on the whole dataset (as in ABTC_V2_Final.py main())
  - 10-fold StratifiedKFold(shuffle=True, random_state=42); inner 20% stratified validation split
    with random_state = 42 + fold
  - CalibratedClassifierCV(LogisticRegression(liblinear, max_iter=1000), cv=3, method='isotonic')
Rules (C_FP = 1, C_FN = r, tau* = 1/(1+r)):
  B1  ABTC Path B as in the paper: tau* fixed, alpha tuned on the validation cost over
      linspace(0.1, 3.0, 27), first strict improvement kept (identical to ABTCClassifier)
  B2  classical Bayes rule on the calibrated probabilities: alpha = 0, nothing tuned
  B4  classical Bayes rule on an uncalibrated logistic regression fitted on the same
      model-fitting part (the base model of the threshold baselines in ABTC_V2_Final.py)
Total misclassification cost C_FP*FP + C_FN*FN per test fold; mean and std (ddof = 0, as np.nanstd
in ABTC_V2_Final.py) over the ten folds.
Documented exception to ABTC_V2_Final.py: every non-numeric predictor column is dropped, because
StandardScaler cannot take it (in these 17 files this affects only 'incident_date' in
Preprocessed_Fraud_Insurance.csv; see dropped_text_columns.json).
B1 and B2 use identical calibrated predictions within each fold; B4 uses a separately fitted
uncalibrated logistic regression on the same model-fitting subset.
Statistics and the summary table are produced by analyze_pathb.py.
"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from joblib import Parallel, delayed
import warnings; warnings.filterwarnings('ignore')

DATA = sys.argv[1]; OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
RS, K = 42, 10
ALPHAS = np.linspace(0.1, 3.0, 27).tolist()

DS = [  # (Table 6 name, file, target, r)
 ('PIMA Indian', 'pima_diabetes.csv', 'Outcome', 5),
 ('Hepatitis C', 'HCV_data_imb.csv', 'Target', 10),
 ('Cirrhosis Patient', 'cirrhosis_preprocessed_binary.csv', 'Status', 25),
 ('Airbnb Fraud Detection', 'preprocessed_airbnb_fraud.csv', 'fraud', 5),
 ('Credit Card Fraud', 'CreditCard_50000_492.csv', 'Class', 10),
 ('Insurance Fraud', 'Preprocessed_Fraud_Insurance.csv', 'fraud_reported', 15),
 ('Android Malware', 'AndroidMalware_Imbalanced.csv', 'Result', 5),
 ('Malicious URL Detection', 'Phishing_Imb_Pre.csv', 'label', 5),
 ('Network Traffic Samples', 'rt_iot_binary_preprocessed_5037.csv', 'target', 3),
 ('Rice Cammeo and Osmancik', 'rice_binary_more_imbalanced.csv', 'Class', 3),
 ('Cannabis Addiction', 'cannabis_preprocessed.csv', 'Cannabis_Used', 5),
 ('Drug Overdose', 'DrugOverdose_Preprocessed.csv', 'high_risk', 10),
 ('Cancer Risk', 'SmokingCancer_Preprocessed.csv', 'has_cancer', 25),
 ('Air Pressure System Failure', 'aps_failure_reduced_30k.csv', 'class', 2),
 ('Anomaly Pulser System (HTRU2)', 'HTRU_2_preprocessed.csv', 'Class', 3),
 ('Machine Failure (CNC)', 'ai4i2020_preprocessed.csv', 'Machine failure', 5),
 ('Airline Reviews', 'prep_airlines_reviews.csv', 'Target', 3),
]

def adjust(p, a, pi):  # identical to ABTCClassifier._adjust_posterior
    num = p / (pi ** a + 1e-12)
    den = num + ((1 - p) / ((1 - pi) ** a + 1e-12))
    return num / (den + 1e-12)

def cost(y, yhat, r):
    fp = int(np.sum((y == 0) & (yhat == 1))); fn = int(np.sum((y == 1) & (yhat == 0)))
    return 1.0 * fp + r * fn

def run(name, f, tgt, r):
    df = pd.read_csv(os.path.join(DATA, f), low_memory=False)
    X = df.drop(columns=[tgt])
    txt = X.select_dtypes(exclude='number').columns.tolist()
    X = X.drop(columns=txt).values.astype(float)
    y = df[tgt].values.astype(int)
    Xs = StandardScaler().fit_transform(X)
    tau = (1.0 / r) / (1.0 + 1.0 / r)          # = C_FP/(C_FP+C_FN), computed as in ABTC_V2_Final.py
    rows = []
    for fold, (tr, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=RS).split(Xs, y)):
        Xi, Xv, yi, yv = train_test_split(Xs[tr], y[tr], test_size=0.2, stratify=y[tr], random_state=RS + fold)
        pi = np.mean(yi)
        cal = CalibratedClassifierCV(LogisticRegression(solver='liblinear', max_iter=1000), cv=3,
                                     method='isotonic').fit(Xi, yi)
        pv, pt = cal.predict_proba(Xv)[:, 1], cal.predict_proba(Xs[te])[:, 1]
        best, ba = -np.inf, None
        for a in ALPHAS:
            s = -cost(yv, (adjust(pv, a, pi) >= tau).astype(int), r)
            if s > best: best, ba = s, a
        lr = LogisticRegression(solver='liblinear', max_iter=1000).fit(Xi, yi)
        ut = lr.predict_proba(Xs[te])[:, 1]
        yt = y[te]
        rows.append(dict(dataset=name, file=f, r=r, fold=fold, alpha_B1=ba,
                         B1=cost(yt, (adjust(pt, ba, pi) >= tau).astype(int), r),
                         B2=cost(yt, (pt >= tau).astype(int), r),
                         B4=cost(yt, (ut >= tau).astype(int), r)))
    return dict(name=name, rows=rows, dropped=txt)

res = Parallel(n_jobs=2)(delayed(run)(*d) for d in DS)
allrows = [r for x in res for r in x['rows']]
pd.DataFrame(allrows).to_csv(os.path.join(OUT, 'pathB_main_protocol_folds.csv'), index=False)
json.dump({x['name']: x['dropped'] for x in res}, open(os.path.join(OUT, 'dropped_text_columns.json'), 'w'), indent=1)
print('done')
