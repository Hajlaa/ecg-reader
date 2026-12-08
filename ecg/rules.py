"""Diagnostic criteria, each tied to its published source.

Every finding carries:
  code       short id used for evaluation
  title      diagnostic statement (English medical term)
  status     "positive" | "borderline"   (borderline = near the cut-off -> physician review)
  evidence   the measured values that triggered it
  ref        the guideline the criterion comes from
  urgent     True for findings that need immediate attention

The thresholds are written exactly as the cited documents state them; where the
prototype approximates a morphology criterion, the evidence text says so.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .measure import Measurements

REFS = {
    "kligfield2007": "Kligfield P, et al. Recommendations for the standardization and interpretation of the electrocardiogram, Part I. Circulation. 2007;115:1306-1324.",
    "mason2007": "Mason JW, et al. Recommendations for the standardization and interpretation of the electrocardiogram, Part II: Electrocardiography diagnostic statement list. Circulation. 2007;115:1325-1332.",
    "surawicz2009": "Surawicz B, et al. AHA/ACCF/HRS Recommendations, Part III: Intraventricular conduction disturbances. Circulation. 2009;119:e235-e240.",
    "rautaharju2009": "Rautaharju PM, et al. AHA/ACCF/HRS Recommendations, Part IV: The ST segment, T and U waves, and the QT interval. Circulation. 2009;119:e241-e250.",
    "hancock2009": "Hancock EW, et al. AHA/ACCF/HRS Recommendations, Part V: ECG changes associated with cardiac chamber hypertrophy. Circulation. 2009;119:e251-e261.",
    "thygesen2018": "Thygesen K, et al. Fourth Universal Definition of Myocardial Infarction (2018). Circulation. 2018;138:e618-e651.",
    "joglar2023": "Joglar JA, et al. 2023 ACC/AHA/ACCP/HRS Guideline for the Diagnosis and Management of Atrial Fibrillation. Circulation. 2024;149:e1-e156.",
    "zeppenfeld2022": "Zeppenfeld K, et al. 2022 ESC Guidelines for the management of patients with ventricular arrhythmias and the prevention of sudden cardiac death. Eur Heart J. 2022;43:3997-4126.",
    "kusumoto2018": "Kusumoto FM, et al. 2018 ACC/AHA/HRS Guideline on the Evaluation and Management of Bradycardia and Cardiac Conduction Delay. Circulation. 2019;140:e382-e482.",
}


@dataclass
class Finding:
    code: str
    title: str
    status: str
    evidence: str
    ref: str
    urgent: bool = False


@dataclass
class Interpretation:
    rhythm: str = "Undetermined"
    findings: list[Finding] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    normal: bool = False

    def codes(self, include_borderline=True) -> set[str]:
        return {f.code for f in self.findings if include_borderline or f.status == "positive"}


def _near(value, cutoff, margin):
    return abs(value - cutoff) <= margin


def interpret(m: Measurements, sex: str | None = None, age: float | None = None) -> Interpretation:
    out = Interpretation()
    F = out.findings

    if not m.quality_ok or m.hr is None:
        out.review_reasons.append("Signal quality too low for a reliable automatic reading")
        if m.hr is None:
            return out
    for lead, probs in m.quality.items():
        out.review_reasons.append(f"Lead {lead}: {', '.join(probs)}")
    if m.n_excluded_beats:
        out.review_reasons.append(f"{m.n_excluded_beats} beat(s) differ from the dominant beat (possible ectopy or artefact) and were left out of the measurements")

    # ------------------------------------------------------------------ rhythm
    irregular = (m.rr_cv or 0) > 0.10 or (m.rr_nrmssd or 0) > 0.12
    p_ok = bool(m.p_present) and (m.p_beat_ratio is None or m.p_beat_ratio >= 0.6)
    if irregular and not p_ok:
        out.rhythm = "Atrial fibrillation"
        border = (m.rr_cv or 0) < 0.13 and (m.p_amp_ii or 0) > 0.03
        F.append(Finding("AFIB", "Atrial fibrillation", "borderline" if border else "positive",
                         f"Irregularly irregular RR (CV {m.rr_cv:.2f}), no consistent P wave in lead II",
                         "joglar2023"))
    elif p_ok:
        out.rhythm = "Sinus rhythm"
        if m.hr < 60:
            out.rhythm = "Sinus bradycardia"
            F.append(Finding("SBRAD", "Sinus bradycardia", "borderline" if _near(m.hr, 60, 3) else "positive",
                             f"Heart rate {m.hr:.0f}/min (< 60/min) with P waves before each QRS", "mason2007"))
        elif m.hr > 100:
            out.rhythm = "Sinus tachycardia"
            F.append(Finding("STACH", "Sinus tachycardia", "borderline" if _near(m.hr, 100, 3) else "positive",
                             f"Heart rate {m.hr:.0f}/min (> 100/min) with P waves before each QRS", "mason2007"))
        if irregular:
            out.review_reasons.append("RR intervals vary although P waves are present (sinus arrhythmia, ectopy or other) — please confirm rhythm")
    else:
        out.rhythm = "Undetermined (no clear P wave)"
        out.review_reasons.append("No clear P wave and regular rhythm — junctional, flutter or other rhythm possible")
        if m.hr > 100:
            F.append(Finding("TACHY", "Regular tachycardia without clear P waves", "positive",
                             f"Heart rate {m.hr:.0f}/min", "mason2007", urgent=m.hr > 150))

    # ---------------------------------------------------------- AV conduction
    if p_ok and m.pr is not None and out.rhythm.startswith("Sinus"):
        if m.pr > 200:
            F.append(Finding("1AVB", "First-degree AV block", "borderline" if _near(m.pr, 200, 15) else "positive",
                             f"PR {m.pr:.0f} ms (> 200 ms)", "kusumoto2018"))
        elif m.pr < 120:
            F.append(Finding("SHORTPR", "Short PR interval", "borderline" if _near(m.pr, 120, 10) else "positive",
                             f"PR {m.pr:.0f} ms (< 120 ms) — consider pre-excitation", "mason2007"))

    # --------------------------------------------- intraventricular conduction
    a = m.amp
    wide = m.qrs is not None and m.qrs >= 120
    if wide:
        r_prime = max(a["V1"]["late_r"], a["V2"]["late_r"]) > 0.15 and max(a["V1"]["late_peak"], a["V2"]["late_peak"]) > 0.08
        rbbb = r_prime and (a["I"]["terminal"] < 0 or a["V6"]["terminal"] < 0)
        lbbb = (not rbbb and a["V1"]["net"] < 0 and a["I"]["net"] > 0
                and (a["V5"]["net"] > 0 or a["V6"]["net"] > 0))
        border = _near(m.qrs, 120, 8)
        if rbbb:
            F.append(Finding("CRBBB", "Complete right bundle branch block", "borderline" if border else "positive",
                             f"QRS {m.qrs:.0f} ms (≥ 120 ms); late R' in V1/V2 ({max(a['V1']['late_r'], a['V2']['late_r']):.2f} mV); terminal S in I/V6 (morphology approximated)",
                             "surawicz2009"))
        elif lbbb:
            F.append(Finding("CLBBB", "Complete left bundle branch block", "borderline" if border else "positive",
                             f"QRS {m.qrs:.0f} ms (≥ 120 ms); predominantly negative V1 without R'; broad positive QRS in I and V5/V6 (morphology approximated; notching/R-peak time not yet checked)",
                             "surawicz2009"))
        else:
            F.append(Finding("IVCD", "Nonspecific intraventricular conduction delay", "borderline" if border else "positive",
                             f"QRS {m.qrs:.0f} ms without typical RBBB/LBBB pattern", "surawicz2009"))

    # ------------------------------------------------------------------ axis
    ax = m.axis
    if ax is not None:
        lafb = (-90 <= ax <= -45 and a["aVL"]["net"] > 0 and a["II"]["net"] < 0 and a["III"]["net"] < 0
                and a["aVF"]["net"] < 0 and (not wide or "CRBBB" in out.codes()))
        if lafb:
            F.append(Finding("LAFB", "Left anterior fascicular block", "borderline" if _near(ax, -45, 5) else "positive",
                             f"Frontal QRS axis {ax:.0f}° (−45° to −90°); positive QRS in aVL; rS in II, III, aVF; QRS < 120 ms",
                             "surawicz2009"))
        elif -90 <= ax < -30:
            F.append(Finding("LAD", "Left axis deviation", "borderline" if _near(ax, -30, 5) else "positive",
                             f"Frontal QRS axis {ax:.0f}° (< −30°)", "surawicz2009"))
        elif 90 < ax <= 180:
            F.append(Finding("RAD", "Right axis deviation", "borderline" if _near(ax, 90, 5) else "positive",
                             f"Frontal QRS axis {ax:.0f}° (> +90°)", "surawicz2009"))
        elif ax < -90:
            F.append(Finding("NWAXIS", "Extreme (northwest) axis", "positive", f"Frontal QRS axis {ax:.0f}°", "surawicz2009"))

    # ------------------------------------------------------------------ LVH
    sok = a["V1"]["S"] + max(a["V5"]["R"], a["V6"]["R"])
    cornell = a["aVL"]["R"] + a["V3"]["S"]
    cornell_cut = 2.0 if sex == "F" else 2.8
    lvh_crit = []
    if sok >= 3.5:
        lvh_crit.append(f"Sokolow-Lyon SV1+RV5/6 = {sok:.2f} mV (≥ 3.5 mV)")
    if cornell > cornell_cut:
        lvh_crit.append(f"Cornell RaVL+SV3 = {cornell:.2f} mV (> {cornell_cut} mV{' for women' if sex == 'F' else ' for men' if sex == 'M' else ', sex unknown: male cut-off used'})")
    if lvh_crit and not wide:
        border = (sok < 3.5 * 1.08) and (cornell < cornell_cut * 1.08)
        F.append(Finding("LVH", "Left ventricular hypertrophy (voltage criteria)", "borderline" if border else "positive",
                         "; ".join(lvh_crit) + (" — voltage criteria are less specific under age 40" if age is not None and age < 40 else ""),
                         "hancock2009"))

    # ------------------------------------------------------------------ QT
    if m.qtc_framingham is not None:
        cut = 460 if sex == "F" else 450
        if wide:
            out.review_reasons.append("QT/QTc is less reliable when QRS ≥ 120 ms")
        qtc = m.qtc_framingham
        if qtc >= cut:
            F.append(Finding("LNGQT", "Prolonged QT interval", "borderline" if (_near(qtc, cut, 20) or wide) else "positive",
                             f"QTc (Framingham, linear) {qtc:.0f} ms (≥ {cut} ms{' women' if sex == 'F' else ' men' if sex == 'M' else ', sex unknown: male cut-off'}); Bazett {m.qtc_bazett:.0f} ms; Fridericia {m.qtc_fridericia:.0f} ms. Automatic QT has ±20–30 ms uncertainty",
                             "rautaharju2009", urgent=qtc >= 500 and not wide))
        elif qtc <= 360:
            F.append(Finding("SHORTQT", "Short QT interval", "borderline" if _near(qtc, 360, 20) else "positive",
                             f"QTc (Framingham) {qtc:.0f} ms (≤ 360 ms)", "zeppenfeld2022"))

    # ------------------------------------------------------------------ ST elevation (STEMI voltage criteria)
    if "CLBBB" not in out.codes() and not wide:
        groups = [("II", "III"), ("III", "aVF"), ("II", "aVF"), ("I", "aVL"), ("V5", "V6"), ("I", "V6"),
                  ("V1", "V2"), ("V2", "V3"), ("V3", "V4"), ("V4", "V5")]

        def st_cut(lead):
            if lead in ("V2", "V3"):
                if sex == "F":
                    return 0.15
                return 0.25 if (age is not None and age < 40) else 0.2
            return 0.1

        hit = [(l1, l2) for l1, l2 in groups
               if a[l1]["st_j"] >= st_cut(l1) and a[l2]["st_j"] >= st_cut(l2)]
        if hit:
            leads = sorted({l for pair in hit for l in pair}, key=lambda l: ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"].index(l))
            vals = ", ".join(f"{l} {a[l]['st_j']*10:.1f} mm" for l in leads)
            F.append(Finding("STE", "ST elevation meeting STEMI voltage criteria", "positive",
                             f"J-point elevation in contiguous leads: {vals}. Mimics (early repolarisation, pericarditis, LVH, aneurysm) not excluded",
                             "thygesen2018", urgent=True))
    else:
        out.review_reasons.append("ST-segment criteria for ischaemia are not applied in LBBB / wide QRS — assess manually (e.g. Sgarbossa)")

    abnormal = [f for f in F if f.code not in ("SBRAD", "STACH")]
    out.normal = out.rhythm.startswith("Sinus") and not abnormal and m.quality_ok
    return out
