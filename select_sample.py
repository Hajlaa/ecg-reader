"""Pick a stratified test sample from PTB-XL fold 10 (the official test fold)."""
import ast, pandas as pd, random
db = pd.read_csv("data/ptbxl_database.csv", index_col="ecg_id")
db["codes"] = db.scp_codes.apply(ast.literal_eval)
import sys
FOLD = int(sys.argv[1]) if len(sys.argv) > 1 else 10
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/sample.csv"
test = db[db.strat_fold == FOLD]
targets = {"NORM": 70, "AFIB": 30, "SBRAD": 30, "STACH": 30, "1AVB": 30,
           "CLBBB": 30, "CRBBB": 30, "LVH": 30, "LNGQT": 30, "LAFB": 20}
random.seed(7)
chosen = set()
for code, n in targets.items():
    ids = [i for i, c in test.codes.items() if code in c and (code != "NORM" or c[code] >= 80)]
    print(code, "available:", len(ids))
    chosen.update(random.sample(ids, min(n, len(ids))))
s = test.loc[sorted(chosen)]
s[["filename_hr", "age", "sex", "scp_codes"]].to_csv(OUT)
print("total", len(s))
