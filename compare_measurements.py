"""Compare our measurements with the GE 12SL program's (PTB-XL+) on the sample."""
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from ecg.reader import read_wfdb
from ecg.measure import measure
s = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/sample.csv", index_col="ecg_id")
ref = pd.read_csv("data/12sl_features.csv", index_col="ecg_id",
                  usecols=["ecg_id","HR__Global","PR_Int_Global","QRS_Dur_Global","QT_Int_Global","R_AxisFrontal_Global","P_Found_Global"])
rows = []
for eid, r in s.iterrows():
    m = measure(read_wfdb("data/" + r.filename_hr))
    rows.append(dict(ecg_id=eid, hr=m.hr, pr=m.pr, qrs=m.qrs, qt=m.qt, axis=m.axis, p=m.p_present, ok=m.quality_ok))
d = pd.DataFrame(rows).set_index("ecg_id").join(ref)
d.to_csv("data/measure_compare.csv")
def ang(a): return (a + 180) % 360 - 180
for ours, theirs in [("hr","HR__Global"),("pr","PR_Int_Global"),("qrs","QRS_Dur_Global"),("qt","QT_Int_Global"),("axis","R_AxisFrontal_Global")]:
    x = d[[ours, theirs]].dropna()
    diff = x[ours] - x[theirs]
    if ours == "axis": diff = ang(diff)
    print(f"{ours:5s} n={len(x):3d}  mean diff={diff.mean():6.1f}  median |diff|={diff.abs().median():5.1f}  within tol={np.mean(diff.abs() <= {'hr':3,'pr':20,'qrs':12,'qt':20,'axis':15}[ours]):.0%}")
