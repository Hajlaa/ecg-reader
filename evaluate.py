"""Compare the prototype's statements with the PTB-XL cardiologist labels on the test sample."""
import ast, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from ecg.reader import read_wfdb
from ecg.measure import measure
from ecg.rules import interpret

CLASSES = ["NORM", "AFIB", "SBRAD", "STACH", "1AVB", "CLBBB", "CRBBB", "LAFB", "LVH", "LNGQT"]
import sys
SAMPLE = sys.argv[1] if len(sys.argv) > 1 else "data/sample.csv"
TAG = sys.argv[2] if len(sys.argv) > 2 else "tuning"
s = pd.read_csv(SAMPLE, index_col="ecg_id")
rows = []
for eid, r in s.iterrows():
    sex = "F" if r.sex == 1 else "M"
    m = measure(read_wfdb("data/" + r.filename_hr))
    it = interpret(m, sex=sex, age=r.age)
    truth = set(ast.literal_eval(r.scp_codes))
    pred = it.codes() | ({"NORM"} if it.normal else set())
    pred_strict = it.codes(include_borderline=False) | ({"NORM"} if it.normal else set())
    rows.append(dict(ecg_id=eid, truth=sorted(truth), pred=sorted(pred), strict=sorted(pred_strict),
                     review=len(it.review_reasons) > 0, rhythm=it.rhythm))
d = pd.DataFrame(rows).set_index("ecg_id")
d.to_json(f"data/eval_rows_{TAG}.json", orient="index", indent=1)

res = []
for c in CLASSES:
    t = d.truth.apply(lambda x: c in x); p = d.pred.apply(lambda x: c in x); ps = d.strict.apply(lambda x: c in x)
    tp, fn, fp, tn = (t & p).sum(), (t & ~p).sum(), (~t & p).sum(), (~t & ~p).sum()
    res.append(dict(code=c, n_true=int(t.sum()), sensitivity=tp / max(1, tp + fn), specificity=tn / max(1, tn + fp),
                    ppv=tp / max(1, tp + fp), sens_strict=(t & ps).sum() / max(1, t.sum()),
                    spec_strict=(~t & ~ps).sum() / max(1, (~t).sum())))
res = pd.DataFrame(res).set_index("code")
res.to_csv(f"data/eval_summary_{TAG}.csv")
print(res.round(2).to_string())
print("records flagged for review:", f"{d.review.mean():.0%}")
