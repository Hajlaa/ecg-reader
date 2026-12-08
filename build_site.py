"""Copy the Python package and sample ECGs into docs/ so GitHub Pages can serve the web tool."""
import shutil
from pathlib import Path
root = Path(__file__).parent
dst = root / "docs" / "py" / "ecg"
dst.mkdir(parents=True, exist_ok=True)
for f in (root / "ecg").glob("*.py"):
    shutil.copy(f, dst / f.name)
samples = {"normal": "records500/00000/00732_hr", "af_lbbb": "records500/00000/00598_hr", "st_elevation": "records500/00000/00516_hr"}
sd = root / "docs" / "samples"
sd.mkdir(exist_ok=True)
for name, rec in samples.items():
    src = root / "data" / rec
    if src.with_suffix(".hea").exists():
        hea = src.with_suffix(".hea").read_text().splitlines()
        hea[0] = name + " " + " ".join(hea[0].split()[1:])
        hea = [hea[0]] + [name + ".dat " + " ".join(l.split()[1:]) if i < 13 else l for i, l in enumerate(hea[1:], 1)]
        (sd / f"{name}.hea").write_text("\n".join(hea) + "\n")
        shutil.copy(src.with_suffix(".dat"), sd / f"{name}.dat")
print("copied", sorted(p.name for p in dst.iterdir()), sorted(p.name for p in sd.iterdir()))
