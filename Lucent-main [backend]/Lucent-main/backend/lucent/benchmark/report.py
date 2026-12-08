"""Render benchmark results to HTML and a PDF summary."""
import io
import json
import os
from datetime import datetime, timezone

METRIC_KEYS = ["precision", "recall", "f1", "auroc", "accuracy"]


def _fmt(v):
    return "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def _pct(v):
    return "—" if v is None else f"{v * 100:.1f}%"


def write_json(results: dict, path: str):
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def write_html(results: dict, path: str):
    ds = results["dataset"]
    cfg = results["config"]
    conditions = cfg["conditions"]
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def metric_table(condition):
        rows = ""
        for system in ("lucent", "baseline"):
            m = results["results"][condition][system]
            name = "Lucent (fusion)" if system == "lucent" else "Baseline (single model)"
            hl = "lucent" if system == "lucent" else ""
            rows += f"""<tr class="{hl}"><td>{name}</td>
                <td>{_fmt(m['precision'])}</td><td>{_fmt(m['recall'])}</td>
                <td><b>{_fmt(m['f1'])}</b></td><td><b>{_fmt(m['auroc'])}</b></td>
                <td>{_fmt(m['accuracy'])}</td><td>{m['n']}</td></tr>"""
        return f"""<h3>{condition.capitalize()}</h3>
            <table><thead><tr><th>System</th><th>Precision</th><th>Recall</th>
            <th>F1</th><th>AUROC</th><th>Accuracy</th><th>N</th></tr></thead>
            <tbody>{rows}</tbody></table>"""

    tables = "".join(metric_table(c) for c in conditions)

    ABLATION_NAMES = {"visual_only": "Visual only", "visual_fft": "Visual + FFT",
                       "visual_fft_provenance": "Visual + FFT + Provenance"}

    def ablation_table(title, ablation, note):
        rows = ""
        for key, label in ABLATION_NAMES.items():
            a = ablation[key]
            rows += f"""<tr><td>{label}</td><td>{_fmt(a['precision'])}</td>
                <td>{_fmt(a['recall'])}</td><td><b>{_fmt(a['f1'])}</b></td>
                <td><b>{_fmt(a['auroc'])}</b></td></tr>"""
        return f"""<h2>{title}</h2>
            <table><thead><tr><th>System</th><th>Precision</th><th>Recall</th>
            <th>F1</th><th>AUROC</th></tr></thead><tbody>{rows}</tbody></table>
            <p class="note">{note}</p>"""

    ablation_html = ""
    meth = results.get("methodology")
    if meth and meth.get("calibration_on_validation_set", {}).get("ablation"):
        ablation_html += ablation_table(
            "Ablation study (validation set)",
            meth["calibration_on_validation_set"]["ablation"],
            "Each row is its own logistic-regression fit (standardized features) on the SAME "
            "validation samples, so rows are directly comparable. Adding FFT/Provenance to Visual "
            "does not improve -- and marginally reduces -- AUROC on this benchmark (see Limitations)."
        )
    if meth and meth.get("ablation_on_held_out_test_set_frozen_from_validation"):
        ablation_html += ablation_table(
            "Ablation study (held-out test set, models FROZEN from validation)",
            meth["ablation_on_held_out_test_set_frozen_from_validation"],
            "Same three configurations as above, but the scaler/coefficients/threshold were fit "
            "ONLY on validation data and applied unchanged here -- a pure generalization check, "
            "no fitting or threshold selection against test data."
        )

    limitations_html = ""
    if meth:
        meth_ds = meth["dataset"]
        limitations_html = f"""<h2>Methodology &amp; limitations</h2>
            <p class="note"><b>Dataset:</b> {meth_ds['source']}</p>
            <p class="note"><b>Data bug found &amp; fixed:</b> {meth_ds['bug_found_and_fixed']}</p>
            <p class="note"><b>Second bug found &amp; fixed (provenance leakage):</b> {meth_ds['second_bug_found_and_fixed']}</p>
            <p class="note"><b>Old vs. new checkpoint:</b> {meth_ds['old_vs_new_checkpoint']}</p>
            <p class="note"><b>Frame vs. video level:</b> {meth_ds['frame_vs_video_level']}</p>
            <p class="note"><b>Class imbalance:</b> {meth_ds['class_imbalance_note']}</p>"""

    rob = ""
    if results.get("robustness"):
        rob = "<h2>Robustness — Δ vs clean (F1 / AUROC)</h2>"
        for system, conds in results["robustness"].items():
            name = "Lucent (fusion)" if system == "lucent" else "Baseline (single model)"
            body = "".join(
                f"<tr><td>{c}</td><td>{_fmt(v['f1_delta'])}</td><td>{_fmt(v['auroc_delta'])}</td></tr>"
                for c, v in conds.items()
            )
            rob += f"""<h3>{name}</h3><table><thead><tr><th>Condition</th>
                <th>ΔF1</th><th>ΔAUROC</th></tr></thead><tbody>{body}</tbody></table>"""

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Lucent.AI Benchmark Report</title>
<style>
  body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;background:#0b1220;color:#e2e8f0;margin:0;padding:40px;}}
  h1{{color:#22d3ee;margin:0;}} h2{{color:#38bdf8;border-bottom:1px solid #1e293b;padding-bottom:6px;margin-top:34px;}}
  h3{{color:#94a3b8;margin:18px 0 8px;}}
  .sub{{color:#7c8aa5;margin:4px 0 24px;}}
  table{{border-collapse:collapse;width:100%;margin-bottom:14px;font-size:14px;}}
  th,td{{border:1px solid #1e293b;padding:8px 10px;text-align:center;}}
  th{{background:#0f1729;color:#cbd5e1;}} td:first-child,th:first-child{{text-align:left;}}
  tr.lucent td{{background:#22d3ee12;}}
  .meta{{display:flex;gap:24px;flex-wrap:wrap;background:#0f1729;border:1px solid #1e293b;border-radius:10px;padding:16px 20px;}}
  .meta div span{{display:block;color:#7c8aa5;font-size:12px;text-transform:uppercase;letter-spacing:.08em;}}
  .note{{color:#7c8aa5;font-size:12px;margin-top:30px;}}
  code{{color:#34d399;}}
</style></head><body>
<h1>LUCENT.AI — Benchmark Report</h1>
<p class="sub">Lucent multi-signal fusion vs single-model baseline · {ts}</p>
{f'<p class="note" style="color:#34d399;font-weight:bold;">{results["dataset_status"]}</p>' if results.get("dataset_status") else ""}
<div class="meta">
  <div><span>Samples</span>{ds['n_samples']} (real {ds['n_real']} / fake {ds['n_fake']})</div>
  <div><span>Visual model</span><code>{cfg['visual_model_id']}</code></div>
  <div><span>Baseline model</span><code>{cfg['baseline_model_id']}</code></div>
  <div><span>Fusion relative contribution</span>V {cfg['fusion_relative_contribution']['visual']} · F {cfg['fusion_relative_contribution']['fft']} · P {cfg['fusion_relative_contribution']['provenance']}</div>
  <div><span>Lucent threshold P(fake)</span>{cfg['lucent_classify_threshold']}</div>
  <div><span>Baseline threshold P(fake)</span>{cfg['baseline_classify_threshold']}</div>
  <div><span>Runtime</span>{results['duration_seconds']}s</div>
</div>
<h2>Metrics by condition</h2>
{tables}
{rob}
{ablation_html}
{limitations_html}
<p class="note">AUROC is threshold-independent; F1/precision/recall use the decision threshold above.
A dash (—) means the metric was undefined (e.g. only one class present, or AUROC needs both classes).
Prediction errors: {json.dumps(results.get('prediction_errors', {}))}.
This benchmark reports observed metrics only — no claim of superiority is made a priori.</p>
</body></html>"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


# --------------------------------------------------------------------------- #
# PDF summary (clean condition + robustness)
# --------------------------------------------------------------------------- #
def write_pdf(results: dict, path: str):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    ds = results["dataset"]
    cfg = results["config"]
    conditions = cfg["conditions"]

    c = canvas.Canvas(path, pagesize=A4)
    W, H = A4
    left = 18 * mm
    y = H - 20 * mm

    c.setFillColor(colors.HexColor("#0b1220"))
    c.rect(0, H - 26 * mm, W, 26 * mm, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#38bdf8"))
    c.setFont("Helvetica-Bold", 18)
    c.drawString(left, H - 16 * mm, "LUCENT.AI — Benchmark Report")
    c.setFillColor(colors.white)
    c.setFont("Helvetica", 9)
    c.drawString(left, H - 22 * mm, "Multi-signal fusion vs single-model baseline")
    y = H - 34 * mm

    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica", 9)
    c.drawString(left, y, f"Samples: {ds['n_samples']} (real {ds['n_real']} / fake {ds['n_fake']})   "
                          f"Threshold P(fake): {cfg['classify_threshold']}   Runtime: {results['duration_seconds']}s")
    y -= 5 * mm
    c.drawString(left, y, f"Visual model: {cfg['visual_model_id']}")
    y -= 5 * mm
    c.drawString(left, y, f"Baseline model: {cfg['baseline_model_id']}")
    y -= 10 * mm

    def table(condition, y):
        c.setFillColor(colors.HexColor("#0ea5e9"))
        c.setFont("Helvetica-Bold", 11)
        c.drawString(left, y, condition.capitalize())
        y -= 6 * mm
        headers = ["System", "Prec", "Recall", "F1", "AUROC", "Acc", "N"]
        xs = [left, left + 55 * mm, left + 73 * mm, left + 92 * mm, left + 110 * mm, left + 130 * mm, left + 148 * mm]
        c.setFont("Helvetica-Bold", 8)
        c.setFillColor(colors.HexColor("#475569"))
        for h, x in zip(headers, xs):
            c.drawString(x, y, h)
        y -= 4.5 * mm
        c.setFont("Helvetica", 9)
        for system in ("lucent", "baseline"):
            m = results["results"][condition][system]
            name = "Lucent (fusion)" if system == "lucent" else "Baseline (single)"
            c.setFillColor(colors.HexColor("#0f766e") if system == "lucent" else colors.HexColor("#334155"))
            vals = [name, _fmt(m["precision"]), _fmt(m["recall"]), _fmt(m["f1"]), _fmt(m["auroc"]), _fmt(m["accuracy"]), str(m["n"])]
            for v, x in zip(vals, xs):
                c.drawString(x, y, v)
            y -= 5 * mm
        return y - 4 * mm

    for cond in conditions:
        if y < 40 * mm:
            c.showPage()
            y = H - 20 * mm
        y = table(cond, y)

    c.setFont("Helvetica-Oblique", 7.5)
    c.setFillColor(colors.HexColor("#64748b"))
    c.drawString(left, 12 * mm, "Observed metrics only; no a priori claim of superiority. AUROC is threshold-independent.")

    meth = results.get("methodology")
    if meth:
        c.showPage()
        y = H - 20 * mm
        c.setFillColor(colors.HexColor("#0ea5e9"))
        c.setFont("Helvetica-Bold", 13)
        c.drawString(left, y, "Methodology & Limitations")
        y -= 8 * mm

        def wrap_paragraph(label, text, y):
            c.setFont("Helvetica-Bold", 9)
            c.setFillColor(colors.HexColor("#0f172a"))
            c.drawString(left, y, label)
            y -= 4.5 * mm
            c.setFont("Helvetica", 8)
            c.setFillColor(colors.HexColor("#334155"))
            import textwrap
            for line in textwrap.wrap(text, width=105):
                if y < 20 * mm:
                    c.showPage()
                    y = H - 20 * mm
                c.drawString(left, y, line)
                y -= 4 * mm
            return y - 4 * mm

        meth_ds = meth["dataset"]
        y = wrap_paragraph("Dataset:", meth_ds["source"], y)
        y = wrap_paragraph("Data bug found & fixed:", meth_ds["bug_found_and_fixed"], y)
        y = wrap_paragraph("Second bug found & fixed (provenance leakage):", meth_ds["second_bug_found_and_fixed"], y)
        y = wrap_paragraph("Old vs. new checkpoint:", meth_ds["old_vs_new_checkpoint"], y)
        y = wrap_paragraph("Frame vs. video level:", meth_ds["frame_vs_video_level"], y)
        y = wrap_paragraph("Class imbalance:", meth_ds["class_imbalance_note"], y)

        def ablation_pdf_table(title, ablation, y):
            if y < 50 * mm:
                c.showPage()
                y = H - 20 * mm
            c.setFillColor(colors.HexColor("#0ea5e9"))
            c.setFont("Helvetica-Bold", 11)
            c.drawString(left, y, title)
            y -= 6 * mm
            names = {"visual_only": "Visual only", "visual_fft": "Visual + FFT",
                     "visual_fft_provenance": "Visual + FFT + Provenance"}
            headers = ["System", "Prec", "Recall", "F1", "AUROC"]
            xs = [left, left + 55 * mm, left + 73 * mm, left + 92 * mm, left + 110 * mm]
            c.setFont("Helvetica-Bold", 8)
            c.setFillColor(colors.HexColor("#475569"))
            for h, x in zip(headers, xs):
                c.drawString(x, y, h)
            y -= 4.5 * mm
            c.setFont("Helvetica", 9)
            c.setFillColor(colors.HexColor("#334155"))
            for key, label in names.items():
                a = ablation[key]
                vals = [label, _fmt(a["precision"]), _fmt(a["recall"]), _fmt(a["f1"]), _fmt(a["auroc"])]
                for v, x in zip(vals, xs):
                    c.drawString(x, y, v)
                y -= 5 * mm
            return y - 6 * mm

        ablation = meth.get("calibration_on_validation_set", {}).get("ablation")
        if ablation:
            y = ablation_pdf_table("Ablation study (validation set)", ablation, y)

        test_ablation = meth.get("ablation_on_held_out_test_set_frozen_from_validation")
        if test_ablation:
            y = ablation_pdf_table("Ablation study (held-out test, frozen from validation)", test_ablation, y)

    c.showPage()
    c.save()


def write_all(results: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "benchmark_results.json")
    html_path = os.path.join(out_dir, "benchmark_report.html")
    pdf_path = os.path.join(out_dir, "benchmark_report.pdf")
    write_json(results, json_path)
    write_html(results, html_path)
    write_pdf(results, pdf_path)
    return {"json": json_path, "html": html_path, "pdf": pdf_path}
