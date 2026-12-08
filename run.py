"""Read one digital ECG file and write an HTML report.

    python run.py path/to/ecg.xml  [--age 54] [--sex F] [-o report.html]
"""
import argparse, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
from ecg.reader import read_ecg
from ecg.measure import measure
from ecg.rules import interpret
from ecg.report import render

def main():
    ap = argparse.ArgumentParser(description="Prototype ECG reader (research use only)")
    ap.add_argument("file"); ap.add_argument("--age", type=float); ap.add_argument("--sex", choices=["M", "F"])
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    ecg = read_ecg(a.file)
    ecg.age = a.age if a.age is not None else ecg.age
    ecg.sex = a.sex or ecg.sex
    m = measure(ecg)
    it = interpret(m, sex=ecg.sex, age=ecg.age)
    out = Path(a.out or Path(a.file).with_suffix("").name + "_report.html")
    out.write_text(render(ecg, m, it), encoding="utf-8")
    print(f"{it.rhythm} | " + ", ".join(f"{f.title} ({f.status})" for f in it.findings) + f"\n-> {out}")

if __name__ == "__main__":
    main()
