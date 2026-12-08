"""Read digital 12-lead ECG files into one common form.

Every reader returns an ECG object: signal in millivolts, shape (12, n_samples),
in the standard lead order, plus the sampling rate.

Supported:
  * WFDB (.hea/.dat)            -- tested on PTB-XL
  * HL7 aECG XML                 -- written to the HL7 spec, NOT yet tested on a real device file
  * GE MUSE XML                  -- written to the MUSE export layout, NOT yet tested on a real device file
"""
from __future__ import annotations

import base64
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

_ALIASES = {
    "I": "I", "II": "II", "III": "III",
    "AVR": "aVR", "AVL": "aVL", "AVF": "aVF",
    **{f"V{i}": f"V{i}" for i in range(1, 7)},
}


def _norm_lead(name: str) -> str | None:
    n = name.strip().upper().replace("MDC_ECG_LEAD_", "").replace("LEAD_", "").replace(" ", "")
    if n.startswith("-"):
        return None
    return _ALIASES.get(n)


@dataclass
class ECG:
    signal: np.ndarray          # (12, n) millivolts
    fs: float                   # samples per second
    source: str = ""
    age: float | None = None
    sex: str | None = None      # "M" / "F" / None
    notes: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.signal.shape[1] / self.fs


def _assemble(leads: dict[str, np.ndarray], fs: float, source: str) -> ECG:
    """Put leads in standard order; derive missing limb leads when I and II exist."""
    notes = []
    if "I" in leads and "II" in leads:
        I, II = leads["I"], leads["II"]
        derived = {"III": II - I, "aVR": -(I + II) / 2, "aVL": I - II / 2, "aVF": II - I / 2}
        for k, v in derived.items():
            if k not in leads:
                leads[k] = v
                notes.append(f"Lead {k} was derived from I and II")
    missing = [l for l in LEADS if l not in leads]
    if missing:
        raise ValueError(f"File is missing leads: {', '.join(missing)}")
    n = min(len(leads[l]) for l in LEADS)
    sig = np.vstack([np.asarray(leads[l][:n], dtype=float) for l in LEADS])
    return ECG(sig, float(fs), source, notes=notes)


def read_wfdb(path: str | Path) -> ECG:
    import wfdb
    path = str(path)
    if path.endswith((".hea", ".dat")):
        path = path[:-4]
    rec = wfdb.rdrecord(path)
    leads = {}
    for i, name in enumerate(rec.sig_name):
        key = _norm_lead(name)
        if key is None:
            continue
        unit = (rec.units[i] or "mV").lower()
        scale = {"mv": 1.0, "uv": 1e-3, "µv": 1e-3, "v": 1e3}.get(unit, 1.0)
        leads[key] = np.nan_to_num(rec.p_signal[:, i]) * scale
    return _assemble(leads, rec.fs, Path(path).name)


def read_hl7_aecg(path: str | Path) -> ECG:
    ns = {"h": "urn:hl7-org:v3"}
    root = ET.parse(path).getroot()
    leads, fs = {}, None
    for seq_set in root.iter("{urn:hl7-org:v3}sequenceSet"):
        for comp in seq_set.findall("h:component/h:sequence", ns):
            code = comp.find("h:code", ns).get("code", "")
            val = comp.find("h:value", ns)
            if code == "TIME_ABSOLUTE" or code == "TIME_RELATIVE":
                inc = val.find("h:increment", ns)
                if inc is not None:
                    step = float(inc.get("value"))
                    unit = inc.get("unit", "s")
                    fs = 1.0 / (step / 1000 if unit == "ms" else step)
                continue
            key = _norm_lead(code)
            if key is None or key in leads:
                continue
            origin = val.find("h:origin", ns)
            scale = val.find("h:scale", ns)
            digits = np.array(val.find("h:digits", ns).text.split(), dtype=float)
            o = float(origin.get("value")) if origin is not None else 0.0
            s = float(scale.get("value")) if scale is not None else 1.0
            unit = (scale.get("unit") if scale is not None else "uV") or "uV"
            to_mv = {"uv": 1e-3, "mv": 1.0, "v": 1e3}.get(unit.lower(), 1e-3)
            leads[key] = (o + s * digits) * to_mv
        if leads:
            break  # first sequenceSet is the rhythm data
    if fs is None:
        raise ValueError("Could not find the sampling rate in the aECG file")
    return _assemble(leads, fs, Path(path).name)


def read_ge_muse(path: str | Path) -> ECG:
    root = ET.parse(path).getroot()
    wave = None
    for w in root.iter("Waveform"):
        if (w.findtext("WaveformType") or "").strip().lower() == "rhythm":
            wave = w
    if wave is None:
        raise ValueError("No rhythm waveform found in MUSE file")
    fs = float(wave.findtext("SampleBase"))
    leads = {}
    for ld in wave.iter("LeadData"):
        key = _norm_lead(ld.findtext("LeadID", ""))
        if key is None:
            continue
        raw = np.frombuffer(base64.b64decode(ld.findtext("WaveFormData")), dtype="<i2").astype(float)
        uv_per_bit = float(ld.findtext("LeadAmplitudeUnitsPerBit") or 4.88)
        leads[key] = raw * uv_per_bit / 1000.0
    ecg = _assemble(leads, fs, Path(path).name)
    sex = (root.findtext(".//PatientDemographics/Gender") or "").upper()
    ecg.sex = "M" if sex.startswith("M") else "F" if sex.startswith("F") else None
    try:
        ecg.age = float(root.findtext(".//PatientDemographics/PatientAge"))
    except (TypeError, ValueError):
        pass
    return ecg


def read_ecg(path: str | Path) -> ECG:
    p = Path(path)
    if p.suffix.lower() in (".hea", ".dat", ""):
        return read_wfdb(p)
    if p.suffix.lower() == ".xml":
        head = p.read_text(errors="ignore")[:4000]
        if "urn:hl7-org:v3" in head or "AnnotatedECG" in head:
            return read_hl7_aecg(p)
        if "RestingECG" in head or "<Waveform>" in head:
            return read_ge_muse(p)
        raise ValueError("Unrecognised XML ECG format")
    raise ValueError(f"Unsupported file type: {p.suffix}")
