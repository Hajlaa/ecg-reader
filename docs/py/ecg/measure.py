"""Signal cleaning, quality checks and interval/amplitude measurements.

Approach (classic, explainable):
  1. Band-pass filter each lead.
  2. Detect R peaks, build a median beat per lead from the dominant beats.
  3. Find global QRS onset/offset from the spatial velocity of all 12 leads.
  4. Find T-wave end with the tangent method and P wave in lead II.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from .reader import ECG, LEADS

LI = {name: i for i, name in enumerate(LEADS)}
QRS_THR = 0.06
T_LEADS = ("II", "V2", "V3", "V5", "I", "V6")
T_PICK = "max"
T_MODE = "tangent"
T_FRAC = 0.10


def _bandpass(x: np.ndarray, fs: float, lo=0.5, hi=40.0) -> np.ndarray:
    b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x, axis=-1)


def _smooth(x, n):
    n = max(1, int(n))
    return np.convolve(x, np.ones(n) / n, mode="same")


@dataclass
class Measurements:
    hr: float | None = None
    rr_ms: list[float] = field(default_factory=list)
    rr_cv: float | None = None            # coefficient of variation of RR
    rr_nrmssd: float | None = None        # RMSSD / mean RR
    p_present: bool | None = None
    p_amp_ii: float | None = None         # mV
    p_beat_ratio: float | None = None     # share of beats with a visible P wave
    pr: float | None = None               # ms
    qrs: float | None = None              # ms
    qt: float | None = None               # ms
    qtc_bazett: float | None = None
    qtc_fridericia: float | None = None
    qtc_framingham: float | None = None
    axis: float | None = None             # degrees
    amp: dict = field(default_factory=dict)      # per lead: R, S (mV), net, terminal, st_j
    r_peak_time: dict = field(default_factory=dict)  # ms, per lead
    n_beats: int = 0
    n_excluded_beats: int = 0
    quality: dict = field(default_factory=dict)   # per lead problems
    quality_ok: bool = True
    median_beats: np.ndarray | None = None
    fiducials: dict = field(default_factory=dict)  # sample indices in median beat


def lead_quality(raw: np.ndarray, fs: float) -> dict:
    problems = {}
    for i, name in enumerate(LEADS):
        x = raw[i]
        issues = []
        if np.ptp(x) < 0.05:
            issues.append("flat / disconnected")
        else:
            lo, hi = x.min(), x.max()
            clip = (np.mean(np.isclose(x, lo, atol=1e-6)) + np.mean(np.isclose(x, hi, atol=1e-6)))
            if clip > 0.02:
                issues.append("clipped (saturated)")
            b, a = butter(2, 40 / (fs / 2), btype="high")
            hf = np.std(filtfilt(b, a, x))
            if hf > 0.06:
                issues.append("high-frequency noise / muscle artefact")
            b, a = butter(2, 0.5 / (fs / 2), btype="low")
            if np.ptp(filtfilt(b, a, x)) > 1.5:
                issues.append("strong baseline wander")
        if issues:
            problems[name] = issues
    return problems


def _detect_qrs(x: np.ndarray, fs: float) -> np.ndarray:
    """Pan-Tompkins style detector: 5-15 Hz band, squared slope, 150 ms integration, adaptive threshold."""
    b, a = butter(2, [5 / (fs / 2), 15 / (fs / 2)], btype="band")
    y = filtfilt(b, a, x)
    e = np.gradient(y) ** 2
    e = np.convolve(e, np.ones(int(0.15 * fs)) / int(0.15 * fs), mode="same")
    ref = np.percentile(e, 98)
    if ref <= 0:
        return np.array([], int)
    cand, _ = find_peaks(e, height=0.25 * ref, distance=int(0.25 * fs))
    if len(cand) < 2:
        return cand
    # drop candidates much smaller than their neighbours (T waves, noise)
    h = e[cand]
    keep = h >= 0.35 * np.median(h)
    cand = cand[keep]
    # place each beat on the largest absolute deflection of the band-passed signal nearby
    w = int(0.08 * fs)
    return np.array([max(0, c - w) + int(np.argmax(np.abs(y[max(0, c - w):c + w]))) for c in cand], int)


def _rpeaks(sig: np.ndarray, fs: float) -> np.ndarray:
    # Use the lead with the clearest QRS among II, V5, I, V2, V4
    best, best_peaks = -1, np.array([], int)
    for lead in ("II", "V5", "I", "V2", "V4"):
        x = sig[LI[lead]]
        peaks = _detect_qrs(x, fs)
        if len(peaks) < 3:
            continue
        rr = np.diff(peaks) / fs
        plausible = np.mean((rr > 0.25) & (rr < 2.2))
        score = plausible * np.median(np.abs(x[peaks]))
        if score > best:
            best, best_peaks = score, peaks
    if len(best_peaks) == 0:
        return best_peaks
    # refine every peak to the max spatial energy within +-40 ms
    energy = np.sum(np.abs(np.gradient(sig, axis=1)), axis=0)
    w = int(0.04 * fs)
    out = []
    for p in best_peaks:
        a, b = max(0, p - w), min(sig.shape[1], p + w)
        out.append(a + int(np.argmax(energy[a:b])))
    return np.unique(np.asarray(out))


def _tangent_t_end(x, fs, start, stop, base):
    if stop - start < int(0.08 * fs):
        return None, 0.0
    seg = x[start:stop] - base
    tp = start + int(np.argmax(np.abs(seg)))
    amp = x[tp] - base
    if abs(amp) < 0.05:
        return None, amp
    d = _smooth(np.gradient(x) * fs, 0.01 * fs)
    after = d[tp:min(stop, tp + int(0.15 * fs))]
    if len(after) < 3:
        return None, amp
    k = tp + (int(np.argmin(after)) if amp > 0 else int(np.argmax(after)))
    slope = d[k]
    if abs(slope) < 1e-3:
        return None, amp
    t_end = k + (base - x[k]) / slope * fs
    if T_MODE == "threshold":
        xs = _smooth(x, 0.02 * fs)
        j = k
        while j < min(len(x) - 1, stop + int(0.05 * fs)) and abs(xs[j] - base) > T_FRAC * abs(amp):
            j += 1
        t_end = float(j)
    elif T_MODE == "blend":
        xs = _smooth(x, 0.02 * fs)
        j = k
        while j < min(len(x) - 1, stop + int(0.05 * fs)) and abs(xs[j] - base) > T_FRAC * abs(amp):
            j += 1
        t_end = 0.5 * (t_end + j)
    if not (tp < t_end < stop + 0.05 * fs):
        return None, amp
    return float(t_end), amp


def measure(ecg: ECG) -> Measurements:
    fs = ecg.fs
    m = Measurements()
    m.quality = lead_quality(ecg.signal, fs)
    bad_leads = [l for l, p in m.quality.items() if "flat / disconnected" in p or "clipped (saturated)" in p]
    m.quality_ok = len(m.quality) <= 2 and not bad_leads

    sig = _bandpass(ecg.signal, fs)
    peaks = _rpeaks(sig, fs)
    if len(peaks) < 3:
        m.quality_ok = False
        return m

    rr = np.diff(peaks) / fs
    m.rr_ms = list(np.round(rr * 1000, 0))
    m.hr = float(60.0 / np.mean(rr))
    m.rr_cv = float(np.std(rr) / np.mean(rr))
    m.rr_nrmssd = float(np.sqrt(np.mean(np.diff(rr) ** 2)) / np.mean(rr)) if len(rr) > 2 else 0.0

    pre, post = int(0.40 * fs), int(0.60 * fs)
    beats_idx = [p for p in peaks if p - pre >= 0 and p + post <= sig.shape[1]]
    if len(beats_idx) < 2:
        m.quality_ok = False
        return m
    beats = np.stack([sig[:, p - pre:p + post] for p in beats_idx])  # (nb, 12, L)

    # keep dominant beats (drop ectopics / artefacts) by correlation with the median template
    tmpl = np.median(beats, axis=0)
    qrs_win = slice(pre - int(0.08 * fs), pre + int(0.10 * fs))
    corr = np.array([np.corrcoef(b[:, qrs_win].ravel(), tmpl[:, qrs_win].ravel())[0, 1] for b in beats])
    keep = corr > 0.85
    if keep.sum() < 2:
        keep = corr >= np.median(corr)
    m.n_beats = int(keep.sum())
    m.n_excluded_beats = int((~keep).sum())
    med = np.median(beats[keep], axis=0)
    m.median_beats = med
    r = pre

    # ---- global QRS onset / offset from spatial velocity
    v = np.sqrt(np.sum(np.gradient(med, axis=1) ** 2, axis=0)) * fs
    v = _smooth(v, 0.008 * fs)
    a, b = r - int(0.10 * fs), r + int(0.10 * fs)
    vpk = a + int(np.argmax(v[a:b]))
    floor = np.percentile(v, 10)
    thr = floor + QRS_THR * (v[vpk] - floor)
    on = vpk
    lim_on = r - int(0.15 * fs)
    while on > lim_on and v[on] > thr:
        on -= 1
    lim_off = r + int(0.20 * fs)
    off_candidates = np.where(v[vpk:lim_off] > thr)[0]
    # the QRS ends at the first sustained (>=20 ms) drop below threshold after the last QRS activity
    off = vpk
    gap_needed = int(0.012 * fs)
    run = 0
    for i in range(vpk, lim_off):
        if v[i] <= thr:
            run += 1
            if run >= gap_needed:
                off = i - run + 1
                break
        else:
            run = 0
    else:
        a2 = vpk + int(0.04 * fs)
        off = a2 + int(np.argmin(v[a2:lim_off]))
    m.qrs = (off - on) / fs * 1000

    # ---- per-lead amplitudes (baseline = PR segment just before QRS onset)
    rr_med = float(np.median(rr))
    for i, name in enumerate(LEADS):
        x = med[i]
        base = float(np.median(x[max(0, on - int(0.02 * fs)):on + 1]))
        q = x[on:off + 1] - base
        rpos = int(np.argmax(q))
        term = x[max(on, off - int(0.04 * fs)):off + 1] - base
        j60 = min(len(x) - 1, off + int(0.06 * fs))
        half = q[len(q) // 2:]
        m.amp[name] = {
            "late_r": float(half.max()),                 # largest positive deflection in 2nd half of QRS
            "late_peak": float(half.max() - q[-1]),      # >0 when that deflection is a real peak (R'), not ST drift
            "R": float(max(q.max(), 0)),
            "S": float(max(-q.min(), 0)),
            "net": float(np.sum(q) / fs * 1000),       # mV*ms
            "terminal": float(np.mean(term)),
            "st_j": float(x[off] - base),
            "st_j60": float(x[j60] - base),
            "base": base,
        }
        m.r_peak_time[name] = rpos / fs * 1000

    # ---- frontal axis from net QRS area in I and aVF
    m.axis = float(np.degrees(np.arctan2(m.amp["aVF"]["net"], m.amp["I"]["net"])))

    # ---- T end (tangent method) in several leads; use the latest robust value
    t_stop = min(med.shape[1] - 1, r + int(min(0.60, 0.70 * rr_med) * fs))
    t_ends = {}
    for name in T_LEADS:
        te, amp = _tangent_t_end(med[LI[name]], fs, off + int(0.06 * fs), t_stop, m.amp[name]["base"])
        if te is not None:
            t_ends[name] = te
    if t_ends:
        vals = np.array(sorted(t_ends.values()))
        if len(vals) >= 3 and vals[-1] - vals[-2] > 0.03 * fs:
            vals = vals[:-1]   # one lead far beyond the rest: likely noise
        t_end = float(vals[-1] if T_PICK == "max" else np.percentile(vals, T_PICK))
        m.qt = (t_end - on) / fs * 1000
        rr_s = rr_med
        m.qtc_bazett = m.qt / np.sqrt(rr_s)
        m.qtc_fridericia = m.qt / np.cbrt(rr_s)
        m.qtc_framingham = m.qt + 154 * (1 - rr_s)
        m.fiducials["t_end"] = int(round(t_end))

    # ---- P wave in lead II (median beat) + per-beat consistency
    x = med[LI["II"]]
    base = m.amp["II"]["base"]
    p_from = on - int(0.26 * fs)
    if "t_end" in m.fiducials:
        p_from = max(p_from, m.fiducials["t_end"] - int(rr_med * fs) + int(0.02 * fs))
    p_from = max(0, p_from)
    p_to = on - int(0.04 * fs)
    m.p_present = False
    if p_to - p_from > int(0.05 * fs):
        xs = _smooth(x, 0.02 * fs)
        seg = xs[p_from:p_to] - base
        pk = int(np.argmax(seg))
        p_amp = float(seg[pk])
        m.p_amp_ii = p_amp
        noise = np.std(np.diff(x[p_from:p_to])) * 3
        if p_amp >= 0.05 and p_amp > noise and 0 < pk:
            m.p_present = True
            pk_abs = p_from + pk
            d = np.gradient(xs) * fs
            a3 = max(0, pk_abs - int(0.10 * fs))
            k = a3 + int(np.argmax(d[a3:pk_abs])) if pk_abs - a3 > 2 else pk_abs
            level = float(np.min(xs[max(0, pk_abs - int(0.16 * fs)):k + 1]))
            j = k - (xs[k] - level) / max(d[k], 1e-6) * fs
            j = int(np.clip(j, pk_abs - int(0.15 * fs), pk_abs - int(0.01 * fs)))
            m.pr = (on - j) / fs * 1000
            m.fiducials["p_on"] = j
            # per-beat check: does each kept beat show a P bump at the same spot?
            lead_beats = beats[keep][:, LI["II"], :]
            hits = 0
            for bt in lead_beats:
                bb = bt[on - int(0.02 * fs):on + 1].mean()
                w = bt[max(0, pk_abs - int(0.02 * fs)):pk_abs + int(0.02 * fs)] - bb
                hits += int(w.max() >= 0.5 * p_amp)
            m.p_beat_ratio = hits / len(lead_beats)
    m.fiducials.update({"r": r, "qrs_on": on, "qrs_off": off})
    return m
