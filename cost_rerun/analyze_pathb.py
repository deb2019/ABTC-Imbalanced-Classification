"""
Summary and statistics for Supplementary Table S7b from pathB_main_protocol_folds.csv.
 - per dataset: mean and standard deviation (ddof = 0) of the test-fold cost for B1, B2, B4,
   and the Table 6 value of Path B for comparison
 - paired tests over the 17 datasets on the TOTAL cost over the ten folds (integers, so that equal
   differences stay exactly equal and ties are handled correctly; the mean is total/10, so the
   ranking of the differences is the same as for the means)
 - Wilcoxon signed-rank test: two-sided, zero_method='zsplit', normal approximation
   (method='approx'), no continuity correction; Holm adjustment over the three comparisons
Usage: python analyze_pathb.py <folder with pathB_main_protocol_folds.csv>
"""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

D = sys.argv[1]
d = pd.read_csv(os.path.join(D, 'pathB_main_protocol_folds.csv'))
T6 = {'PIMA Indian': 31.70, 'Hepatitis C': 104.70, 'Cirrhosis Patient': 14.80, 'Airbnb Fraud Detection': 120.40,
      'Credit Card Fraud': 85.50, 'Insurance Fraud': 66.50, 'Android Malware': 55.10, 'Malicious URL Detection': 122.70,
      'Network Traffic Samples': 3.60, 'Rice Cammeo and Osmancik': 18.60, 'Cannabis Addiction': 57.40,
      'Drug Overdose': 0.90, 'Cancer Risk': 207.60, 'Air Pressure System Failure': 43.00,
      'Anomaly Pulser System (HTRU2)': 78.30, 'Machine Failure (CNC)': 4.50, 'Airline Reviews': 45.60}
assert len(d) == 170 and not d.duplicated(['dataset', 'fold']).any()
g = d.groupby('dataset', sort=False)
s = pd.DataFrame({k: g[k].mean() for k in ['B1', 'B2', 'B4']})
for k in ['B1', 'B2', 'B4']:
    s[k + 'sd'] = g[k].std(ddof=0)
s['T6'] = pd.Series(T6)
s['B1_minus_T6'] = s.B1 - s.T6
s.round(4).to_csv(os.path.join(D, 'pathB_main_protocol_summary.csv'))

tot = g[['B1', 'B2', 'B4']].sum().round().astype(int)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); a = np.empty(n); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (n - r) * p[i])); a[i] = run
    return a

rows = []
for a, b in [('B2', 'B1'), ('B4', 'B1'), ('B2', 'B4')]:
    x = tot[a] - tot[b]
    p = wilcoxon(x, zero_method='zsplit', alternative='two-sided', method='approx', correction=False).pvalue
    rows.append(dict(comparison=f'{a} vs {b}', mean_cost_first=s[a].mean(), mean_cost_second=s[b].mean(),
                     first_lower=int((x < 0).sum()), equal=int((x == 0).sum()), first_higher=int((x > 0).sum()),
                     p_wilcoxon=p))
st = pd.DataFrame(rows); st['p_holm'] = holm(st.p_wilcoxon)
st.to_csv(os.path.join(D, 'pathB_main_protocol_tests.csv'), index=False)
print(s.round(2).to_string()); print(st.round(6).to_string(index=False))
print('median |B1 - T6| =', round(float(s.B1_minus_T6.abs().median()), 2),
      '| agree to 0.1:', int((s.B1_minus_T6.abs().round(2) < 0.05).sum()),
      '| max:', round(float(s.B1_minus_T6.abs().max()), 2))
