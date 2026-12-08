"""Render one ECG reading as a self-contained HTML report (Arabic layout, English medical terms)."""
from __future__ import annotations

import base64
import datetime as dt
import html
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .reader import ECG, LEADS
from .measure import Measurements, _bandpass
from .rules import Interpretation, REFS

LAYOUT = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]


def plot_ecg(ecg: ECG) -> str:
    """Standard 3x4 layout (2.5 s per column) + 10 s lead II rhythm strip, 25 mm/s, 10 mm/mV."""
    fs = ecg.fs
    sig = _bandpass(ecg.signal, fs, 0.5, 100.0 if fs > 250 else 40.0)
    dur = min(10.0, ecg.duration)
    seg = 2.5
    row_h = 3.0  # mV per row
    n_rows = 4
    width_mm, height_mm = dur * 25, n_rows * row_h * 10
    fig = plt.figure(figsize=(width_mm / 25.4 * 0.62, height_mm / 25.4 * 0.62), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, dur)
    ax.set_ylim(-n_rows * row_h, 0)
    for x in np.arange(0, dur + 1e-9, 0.04):
        ax.axvline(x, color="#f6d5d5" if round(x / 0.04) % 5 else "#eaa0a0", lw=0.3 if round(x / 0.04) % 5 else 0.6, zorder=0)
    for y in np.arange(-n_rows * row_h, 0 + 1e-9, 0.1):
        ax.axhline(y, color="#f6d5d5" if round(y / 0.1) % 5 else "#eaa0a0", lw=0.3 if round(y / 0.1) % 5 else 0.6, zorder=0)
    for r, row in enumerate(LAYOUT):
        y0 = -(r + 0.5) * row_h
        for c, lead in enumerate(row):
            a, b = int(c * seg * fs), int(min((c + 1) * seg, dur) * fs)
            x = sig[LEADS.index(lead), a:b]
            t = np.arange(a, b) / fs
            ax.plot(t, y0 + x, color="#111", lw=0.7)
            ax.text(c * seg + 0.05, y0 + 0.9, lead, fontsize=7, fontweight="bold")
            if c:
                ax.plot([c * seg, c * seg], [y0 - 0.4, y0 + 0.4], color="#111", lw=0.8)
    y0 = -3.5 * row_h
    n = int(dur * fs)
    ax.plot(np.arange(n) / fs, y0 + sig[LEADS.index("II"), :n], color="#111", lw=0.7)
    ax.text(0.05, y0 + 0.9, "II (rhythm)", fontsize=7, fontweight="bold")
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _fmt(v, unit="", nd=0):
    return "—" if v is None else f"{v:.{nd}f}{unit}"


STATUS_AR = {"positive": "يستوفي المعيار", "borderline": "حدّي — يحتاج مراجعة"}


def render(ecg: ECG, m: Measurements, it: Interpretation, patient: str = "") -> str:
    e = html.escape
    ref_order = []
    for f in it.findings:
        if f.ref not in ref_order:
            ref_order.append(f.ref)
    ref_no = {k: i + 1 for i, k in enumerate(ref_order)}

    urgent = [f for f in it.findings if f.urgent]
    alert = ""
    if urgent:
        alert = '<div class="alert"><strong>تنبيه عاجل:</strong> ' + "، ".join(e(f.title) for f in urgent) + \
                " — يُعرض على الطبيب فورًا.</div>"

    if it.normal:
        verdict = "Normal ECG — within the criteria this prototype checks"
        vclass = "ok"
    elif not m.quality_ok:
        verdict = "Not interpretable automatically — poor signal quality"
        vclass = "warn"
    else:
        verdict = "Abnormal ECG" if it.findings else "No criteria met, but rhythm/quality needs review"
        vclass = "bad" if it.findings else "warn"

    sex = {"M": "ذكر", "F": "أنثى"}.get(ecg.sex or "", "غير محدد")
    rows = [
        ("Heart rate", _fmt(m.hr, " /min"), "60–100"),
        ("PR interval", _fmt(m.pr, " ms"), "120–200"),
        ("QRS duration", _fmt(m.qrs, " ms"), "< 110"),
        ("QT", _fmt(m.qt, " ms"), "—"),
        ("QTc Framingham (primary)", _fmt(m.qtc_framingham, " ms"), "< 450 ♂ / < 460 ♀"),
        ("QTc Bazett", _fmt(m.qtc_bazett, " ms"), "< 450 ♂ / < 460 ♀"),
        ("QTc Fridericia", _fmt(m.qtc_fridericia, " ms"), "< 450 ♂ / < 460 ♀"),
        ("QRS axis", _fmt(m.axis, "°"), "−30° to +90°"),
        ("Beats used / excluded", f"{m.n_beats} / {m.n_excluded_beats}", ""),
    ]
    meas = "".join(f"<tr><td>{a}</td><td class='num'>{b}</td><td class='num muted'>{c}</td></tr>" for a, b, c in rows)

    finds = ""
    for f in it.findings:
        finds += f"""<div class="finding {'urgent' if f.urgent else ''}">
          <div class="ftop"><span class="ftitle" dir="ltr">{e(f.title)}</span>
          <span class="badge {f.status}">{STATUS_AR[f.status]}</span></div>
          <div class="evidence" dir="ltr">{e(f.evidence)} <sup>[{ref_no[f.ref]}]</sup></div></div>"""
    if not finds:
        finds = "<p class='muted'>لم يتحقق أي من المعايير المرضية المطبّقة.</p>"

    review = "".join(f"<li dir='ltr'>{e(r)}</li>" for r in it.review_reasons) or "<li>لا توجد ملاحظات.</li>"
    refs = "".join(f"<li dir='ltr'>{e(REFS[k])}</li>" for k in ref_order)
    img = plot_ecg(ecg)
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>تقرير تخطيط القلب — {e(ecg.source)}</title>
<style>
:root {{ --ink:#1b1f24; --muted:#5f6b76; --line:#e3e7eb; --bg:#f7f8fa; --ok:#1f7a4d; --warn:#9a6400; --bad:#b42318; --card:#fff; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family: "Segoe UI", Tahoma, "Noto Sans Arabic", sans-serif; color:var(--ink); background:var(--bg); line-height:1.6; font-size:15px; }}
main {{ max-width:1100px; margin:0 auto; padding:24px 20px 48px; }}
header {{ display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; border-bottom:2px solid var(--ink); padding-bottom:12px; }}
h1 {{ font-size:22px; margin:0; }} h2 {{ font-size:17px; margin:28px 0 10px; }}
.meta {{ color:var(--muted); font-size:13px; }}
.proto {{ background:#fff4e5; border:1px solid #f0c27b; color:#7a4a00; padding:10px 14px; border-radius:8px; margin-top:16px; font-size:14px; }}
.alert {{ background:#fdecea; border:2px solid var(--bad); color:var(--bad); padding:12px 16px; border-radius:8px; margin-top:16px; font-size:16px; }}
.verdict {{ unicode-bidi:plaintext; font-size:19px; font-weight:700; padding:14px 16px; border-radius:8px; background:var(--card); border-inline-start:6px solid; margin-top:16px; }}
.verdict.ok {{ border-color:var(--ok); }} .verdict.warn {{ border-color:var(--warn); }} .verdict.bad {{ border-color:var(--bad); }}
.verdict small {{ display:block; font-weight:400; font-size:14px; color:var(--muted); }}
.grid {{ display:grid; grid-template-columns: 1fr 1.3fr; gap:20px; }}
@media (max-width: 820px) {{ .grid {{ grid-template-columns:1fr; }} }}
table {{ width:100%; border-collapse:collapse; background:var(--card); border-radius:8px; overflow:hidden; }}
td {{ padding:7px 10px; border-bottom:1px solid var(--line); }} td.num {{ direction:ltr; text-align:left; font-variant-numeric:tabular-nums; }}
.muted {{ color:var(--muted); }}
.finding {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin-bottom:8px; }}
.finding.urgent {{ border-color:var(--bad); }}
.ftop {{ display:flex; justify-content:space-between; gap:8px; align-items:center; flex-wrap:wrap; }}
.ftitle {{ font-weight:700; }} .evidence {{ font-size:13.5px; color:var(--muted); text-align:left; margin-top:4px; }}
.badge {{ font-size:12px; padding:2px 8px; border-radius:999px; white-space:nowrap; }}
.badge.positive {{ background:#e8f3ee; color:var(--ok); }} .badge.borderline {{ background:#fff4e5; color:var(--warn); }}
.ecg {{ direction:ltr; background:#fff; border:1px solid var(--line); border-radius:8px; padding:8px; overflow-x:auto; }}
.ecg img {{ width:100%; min-width:760px; display:block; }}
ol.refs li, ul.review li {{ font-size:13px; margin-bottom:4px; }} ol.refs li {{ text-align:left; }}
.sign {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px; margin-top:12px; }}
.sign div {{ border-top:1px solid var(--ink); padding-top:4px; font-size:13px; color:var(--muted); min-height:40px; }}
@media print {{ body {{ background:#fff; }} .ecg img {{ min-width:0; }} }}
</style></head><body><main>
<header><div><h1>تقرير قراءة تخطيط القلب الآلية</h1>
<div class="meta">الملف: <span dir="ltr">{e(ecg.source)}</span> · {e(patient)} العمر: {_fmt(ecg.age)} · الجنس: {sex} · المدة: {ecg.duration:.1f} ث · {ecg.fs:.0f} Hz</div></div>
<div class="meta">أُنشئ: <span dir="ltr">{now}</span></div></header>
<div class="proto"><strong>نموذج أولي للبحث فقط — ليس للاستخدام السريري.</strong> هذه القراءة اقتراح آلي يجب أن يراجعه طبيب ويعتمده. لا يقيّم هذا النموذج بعدُ: الاحتشاء القديم (Q waves)، تغيّرات ST-T غير النوعية، الإحصار من الدرجة الثانية/الثالثة، الرفرفة الأذينية، الإثارة المسبقة، أو أجهزة تنظيم ضربات القلب.</div>
{alert}
<div class="verdict {vclass}"><span dir="ltr">{e(verdict)}</span><small>الإيقاع: <span dir="ltr">{e(it.rhythm)}</span></small></div>
<div class="grid">
<section><h2>القياسات</h2><table>{meas}</table></section>
<section><h2>النتائج والمعايير</h2>{finds}</section>
</div>
<h2>نقاط تحتاج مراجعة الطبيب</h2><ul class="review">{review}</ul>
<h2>التخطيط <span dir="ltr">(25 mm/s · 10 mm/mV)</span></h2>
<div class="ecg"><img alt="12-lead ECG" src="data:image/png;base64,{img}"></div>
<h2>المراجع</h2><ol class="refs">{refs or '<li>—</li>'}</ol>
<h2>اعتماد الطبيب</h2>
<div class="sign"><div>اسم الطبيب</div><div>التوقيع</div><div>التاريخ</div></div>
</main></body></html>"""
