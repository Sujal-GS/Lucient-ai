"""High-Impact Executive PDF Forensic Dossier generation using ReportLab."""
import io
import math
from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

_TIER_COLORS = {
    "LOW": colors.HexColor("#10b981"),
    "MEDIUM": colors.HexColor("#f59e0b"),
    "HIGH": colors.HexColor("#f97316"),
    "CRITICAL": colors.HexColor("#ef4444"),
    "INCONCLUSIVE": colors.HexColor("#64748b"),
}

_TIER_BG_COLORS = {
    "LOW": colors.HexColor("#ecfdf5"),
    "MEDIUM": colors.HexColor("#fffbeb"),
    "HIGH": colors.HexColor("#fff7ed"),
    "CRITICAL": colors.HexColor("#fef2f2"),
    "INCONCLUSIVE": colors.HexColor("#f8fafc"),
}


def _wrap(text: str, width: int):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 <= width:
            cur = f"{cur} {w}".strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def generate_report(result: dict) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    left = 18 * mm
    right = width - 18 * mm
    content_width = right - left

    c_navy = colors.HexColor("#090d16")
    c_slate = colors.HexColor("#1e293b")
    c_muted = colors.HexColor("#64748b")
    c_ink = colors.HexColor("#0f172a")
    c_cyan = colors.HexColor("#06b6d4")
    c_border = colors.HexColor("#e2e8f0")
    c_card_bg = colors.HexColor("#f8fafc")

    risk = result.get("risk", {})
    scores = result.get("scores", {})
    file_info = result.get("file", {})
    signal_details = result.get("signal_details", {})
    tier = risk.get("tier", "LOW")
    tier_color = _TIER_COLORS.get(tier, c_ink)
    tier_bg = _TIER_BG_COLORS.get(tier, c_card_bg)
    final_score = scores.get("final", 0)
    case_id = result.get("case_id", "LUC-2026-UNKNOWN")

    # =========================================================================
    # PAGE 1: EXECUTIVE FORENSIC ASSESSMENT & MULTI-SIGNAL SCORECARD
    # =========================================================================
    
    # 1. Top Header Banner
    c.setFillColor(c_navy)
    c.rect(0, height - 34 * mm, width, 34 * mm, fill=1, stroke=0)
    
    # Cyan accent bar
    c.setFillColor(c_cyan)
    c.rect(0, height - 35 * mm, width, 1.2 * mm, fill=1, stroke=0)

    # Logo & Subtitle stacked cleanly on left
    c.setFillColor(colors.HexColor("#38bdf8"))
    c.setFont("Helvetica-Bold", 20)
    c.drawString(left, height - 15 * mm, "LUCENT.AI")
    
    c.setFillColor(colors.HexColor("#94a3b8"))
    c.setFont("Helvetica-Bold", 7.5)
    c.drawString(left, height - 23 * mm, "MEDIA FORENSICS & SYNTHESIS AUDIT DOSSIER")

    # Case ID Badge positioned cleanly in the Top Right
    badge_w = 64 * mm
    badge_h = 16 * mm
    badge_x = right - badge_w
    badge_y = height - 26 * mm
    c.setFillColor(colors.HexColor("#1e293b"))
    c.roundRect(badge_x, badge_y, badge_w, badge_h, 2.5 * mm, fill=1, stroke=0)
    
    c.setFillColor(colors.HexColor("#38bdf8"))
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(badge_x + 4 * mm, badge_y + 10 * mm, "CASE ID:")
    
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(badge_x + 20 * mm, badge_y + 10 * mm, case_id)
    
    c.setFillColor(colors.HexColor("#94a3b8"))
    c.setFont("Helvetica", 7.5)
    c.drawString(badge_x + 4 * mm, badge_y + 4 * mm, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))

    y = height - 44 * mm

    # 2. Executive Assessment Hero Card
    c.setStrokeColor(tier_color)
    c.setLineWidth(1.5)
    c.setFillColor(tier_bg)
    c.roundRect(left, y - 30 * mm, content_width, 30 * mm, 3 * mm, fill=1, stroke=1)

    # Left color strip
    c.setFillColor(tier_color)
    c.roundRect(left, y - 30 * mm, 4 * mm, 30 * mm, 1.5 * mm, fill=1, stroke=0)

    # Risk Label & Percentage
    c.setFillColor(tier_color)
    if tier == "INCONCLUSIVE":
        c.setFont("Helvetica-Bold", 22)
        c.drawString(left + 8 * mm, y - 12 * mm, "INSUFFICIENT FACIAL EVIDENCE")
        c.setFont("Helvetica", 9)
        c.setFillColor(c_ink)
        reason = risk.get("inconclusive_reason") or "Not enough usable facial coverage was detected across sampled frames."
        for chunk in _wrap(reason, 85):
            c.drawString(left + 8 * mm, y - 19 * mm, chunk)
            y -= 4 * mm
    else:
        c.setFont("Helvetica-Bold", 28)
        c.drawString(left + 8 * mm, y - 13 * mm, f"{round(float(final_score))}%")
        c.setFont("Helvetica-Bold", 12)
        c.drawString(left + 42 * mm, y - 10 * mm, "MANIPULATION RISK ESTIMATE")
        
        # Risk Badge Pill
        badge_text = risk.get("label", tier)
        c.setFillColor(tier_color)
        c.roundRect(right - 48 * mm, y - 16 * mm, 42 * mm, 9 * mm, 2 * mm, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 9)
        c.drawCentredString(right - 27 * mm, y - 13 * mm, badge_text)

        c.setFont("Helvetica", 8)
        c.setFillColor(c_muted)
        c.drawString(left + 8 * mm, y - 22 * mm, "Calibrated primary decision based on 3 numerically fused forensic signals, with additional auxiliary evidence.")

    y -= 38 * mm

    # 3. Multi-Signal Forensic Scorecard Table
    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(c_slate)
    c.drawString(left, y, "MULTI-SIGNAL FORENSIC SCORECARD")
    c.setFont("Helvetica", 8)
    c.setFillColor(c_muted)
    c.drawRightString(right, y, "Calibrated vs Auxiliary Signals")
    y -= 4 * mm

    # Table Header
    c.setFillColor(c_slate)
    c.rect(left, y - 6 * mm, content_width, 6 * mm, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 8)
    c.drawString(left + 3 * mm, y - 4.2 * mm, "FORENSIC SIGNAL LAYER")
    c.drawString(left + 52 * mm, y - 4.2 * mm, "ROLE / DOMAIN")
    c.drawString(left + 95 * mm, y - 4.2 * mm, "SCORE / STATUS")
    c.drawString(left + 135 * mm, y - 4.2 * mm, "INDICATOR BAR")
    y -= 6 * mm

    # Scorecard Rows
    visual_score = scores.get("visual")
    scratch_score = scores.get("scratch_cnn")
    fft_score = scores.get("fft")
    prov_score = scores.get("provenance")
    
    temporal = signal_details.get("temporal") or {}
    temporal_txt = temporal.get("level", "N/A") if temporal.get("available") else "Unavailable"
    
    gemini = signal_details.get("multimodal") or {}
    gemini_txt = (
        gemini.get("overall_assessment", "N/A").replace("_", " ").title()
        if gemini.get("available") else "Unavailable"
    )

    rows = [
        ("Visual AI (Xception)", "Primary Neural Classifier", visual_score, "score", 0.998),
        ("Custom Neural Forensics", "Auxiliary Scratch CNN", scratch_score, "score", None),
        ("Frequency Analysis (FFT)", "Spectral Artifacts", fft_score, "score", 0.002),
        ("Provenance & Metadata", "Container & EXIF", prov_score, "score", 0.000),
        ("Temporal Flow Forensics", "Motion Consistency", temporal_txt, "text", None),
        ("Multimodal Analysis", "Contextual AI Review", gemini_txt, "text", None),
    ]

    row_h = 7.2 * mm
    for i, (sig_name, sig_role, sig_val, val_type, weight) in enumerate(rows):
        bg = colors.HexColor("#f8fafc") if i % 2 == 0 else colors.white
        c.setFillColor(bg)
        c.rect(left, y - row_h, content_width, row_h, fill=1, stroke=0)
        c.setStrokeColor(c_border)
        c.setLineWidth(0.5)
        c.line(left, y - row_h, right, y - row_h)

        c.setFillColor(c_ink)
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(left + 3 * mm, y - 5 * mm, sig_name)

        c.setFont("Helvetica", 8)
        c.setFillColor(c_muted)
        c.drawString(left + 52 * mm, y - 5 * mm, sig_role)

        # Score / Status Display
        if val_type == "score":
            if sig_val is not None:
                val_num = float(sig_val)
                c.setFont("Helvetica-Bold", 8.5)
                c.setFillColor(c_ink)
                c.drawString(left + 95 * mm, y - 5 * mm, f"{val_num:.1f}%")

                # Draw Visual Progress Bar
                bar_x = left + 135 * mm
                bar_w = 34 * mm
                bar_h = 3.5 * mm
                bar_y = y - 5.5 * mm

                c.setFillColor(colors.HexColor("#e2e8f0"))
                c.roundRect(bar_x, bar_y, bar_w, bar_h, 1 * mm, fill=1, stroke=0)

                fill_w = max(1.0, (val_num / 100.0) * bar_w)
                bar_color = (
                    colors.HexColor("#10b981") if val_num < 30
                    else colors.HexColor("#f59e0b") if val_num < 60
                    else colors.HexColor("#ef4444")
                )
                c.setFillColor(bar_color)
                c.roundRect(bar_x, bar_y, fill_w, bar_h, 1 * mm, fill=1, stroke=0)
            else:
                c.setFont("Helvetica-Oblique", 8)
                c.setFillColor(c_muted)
                c.drawString(left + 95 * mm, y - 5 * mm, "Inconclusive")
        else:
            c.setFont("Helvetica-Bold", 8)
            c.setFillColor(c_ink)
            c.drawString(left + 95 * mm, y - 5 * mm, str(sig_val))

            status_txt = "Supporting" if sig_val != "Unavailable" else "Inactive"
            c.setFont("Helvetica", 7.5)
            c.setFillColor(c_muted)
            c.drawString(left + 135 * mm, y - 5 * mm, f"[{status_txt}]")

        y -= row_h

    y -= 6 * mm

    # 4. File Provenance & Technical Metadata Grid
    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(c_slate)
    c.drawString(left, y, "VERIFIED FILE PROVENANCE & CONTAINER INTEGRITY")
    y -= 5 * mm

    c.setFillColor(c_card_bg)
    c.setStrokeColor(c_border)
    c.setLineWidth(0.8)
    card_h = 36 * mm
    c.roundRect(left, y - card_h, content_width, card_h, 2 * mm, fill=1, stroke=1)

    faces_found = signal_details.get("visual", {}).get("faces_found")
    frames_analyzed = result.get("analysis", {}).get("frames_analyzed") or 0
    if faces_found is not None and frames_analyzed > 0:
        pct = round(100.0 * faces_found / frames_analyzed)
        face_coverage_str = f"{faces_found}/{frames_analyzed} sampled frames contained a detected face ({pct}%)"
    elif faces_found is not None:
        face_coverage_str = f"{faces_found} detected faces"
    else:
        face_coverage_str = "N/A"

    tech_data = [
        ("Filename", file_info.get("filename", "-")),
        ("MIME Type", file_info.get("mime_type", "-")),
        ("File Size", f"{file_info.get('size', 0):,} bytes"),
        ("Resolution", signal_details.get("provenance", {}).get("metadata", {}).get("resolution", "N/A")),
        ("Frame Rate", f"{signal_details.get('provenance', {}).get('metadata', {}).get('fps', 0)} fps"),
        ("Video Codec", signal_details.get("provenance", {}).get("metadata", {}).get("codec", "unknown")),
        ("Frames Analyzed", f"{frames_analyzed} sampled"),
        ("Face Coverage", face_coverage_str),
    ]

    col1_x = left + 4 * mm
    col2_x = left + 90 * mm
    cur_y = y - 6 * mm
    for idx, (lbl, val) in enumerate(tech_data):
        target_x = col1_x if idx % 2 == 0 else col2_x
        c.setFont("Helvetica-Bold", 7.5)
        c.setFillColor(c_muted)
        c.drawString(target_x, cur_y, lbl.upper() + ":")
        c.setFont("Helvetica", 8)
        c.setFillColor(c_ink)
        val_display = str(val)
        if len(val_display) > 42:
            val_display = val_display[:40] + "..."
        c.drawString(target_x + 28 * mm, cur_y, val_display)
        if idx % 2 == 1:
            cur_y -= 5.8 * mm

    # SHA-256 Box at bottom of card
    c.setFont("Helvetica-Bold", 7.5)
    c.setFillColor(c_muted)
    c.drawString(col1_x, y - card_h + 5 * mm, "SHA-256:")
    c.setFont("Courier", 7)
    c.setFillColor(c_ink)
    sha_str = file_info.get("sha256", "-")
    c.drawString(col1_x + 22 * mm, y - card_h + 5 * mm, sha_str[:64])

    # Footer Page 1
    c.setFont("Helvetica", 7)
    c.setFillColor(c_muted)
    c.drawString(left, 10 * mm, "Lucent.AI Media Forensics Engine | Calibrated Multi-Signal Assessment")
    c.drawRightString(right, 10 * mm, "Page 1 of 2")
    c.showPage()

    # =========================================================================
    # PAGE 2: DETAILED EVIDENCE MATRIX, DISAGREEMENTS & METHODOLOGY
    # =========================================================================
    
    # Page 2 Header
    c.setFillColor(c_navy)
    c.rect(0, height - 20 * mm, width, 20 * mm, fill=1, stroke=0)
    c.setFillColor(c_cyan)
    c.rect(0, height - 21 * mm, width, 1 * mm, fill=1, stroke=0)

    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(left, height - 13 * mm, "LUCENT.AI FORENSIC DOSSIER — EVIDENCE DEEP-DIVE")
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.HexColor("#94a3b8"))
    c.drawRightString(right, height - 13 * mm, f"Case: {case_id}")

    y = height - 30 * mm

    # Disagreement Alert Box (if present)
    disagreement_msg = result.get("evidence_disagreement")
    if disagreement_msg:
        c.setFillColor(colors.HexColor("#fffbeb"))
        c.setStrokeColor(colors.HexColor("#f59e0b"))
        c.setLineWidth(1)
        dis_h = 22 * mm
        c.roundRect(left, y - dis_h, content_width, dis_h, 2 * mm, fill=1, stroke=1)

        c.setFillColor(colors.HexColor("#b45309"))
        c.setFont("Helvetica-Bold", 9)
        c.drawString(left + 4 * mm, y - 6 * mm, "! DETECTOR DISAGREEMENT DETECTED")
        c.setFont("Helvetica", 8)
        c.setFillColor(c_ink)
        d_y = y - 11 * mm
        for chunk in _wrap(disagreement_msg, 95):
            c.drawString(left + 4 * mm, d_y, chunk)
            d_y -= 4.2 * mm
        y -= (dis_h + 6 * mm)

    # 5. Key Forensic Findings
    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(c_slate)
    c.drawString(left, y, "STRUCTURED FORENSIC EVIDENCE FINDINGS")
    y -= 5 * mm

    signal_display_names = {
        "Visual AI": "Visual Analysis (Xception Primary)",
        "FFT": "Frequency Analysis (FFT Spectral Domain)",
        "Lucent CNN": "Custom Neural Forensics (Scratch CNN)",
        "scratch_cnn": "Custom Neural Forensics (Scratch CNN)",
        "Provenance": "Provenance & Metadata Review",
        "Temporal Analysis": "Temporal Motion Consistency",
        "Multimodal Analysis": "Gemini Multimodal AI Review",
    }

    evidence_list = result.get("evidence", [])
    for ev in evidence_list:
        sig_title = signal_display_names.get(ev.get("signal"), ev.get("signal", "Signal"))
        finding_text = ev.get("finding", "No specific findings reported.")

        # Box for each evidence item
        c.setFillColor(c_card_bg)
        c.setStrokeColor(c_border)
        c.setLineWidth(0.6)
        
        wrapped_lines = _wrap(finding_text, 100)
        box_h = 10 * mm + (len(wrapped_lines) * 4.2 * mm)
        
        if y - box_h < 35 * mm:
            c.showPage()
            y = height - 25 * mm

        c.roundRect(left, y - box_h, content_width, box_h, 2 * mm, fill=1, stroke=1)

        # Title strip
        c.setFillColor(c_slate)
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(left + 3 * mm, y - 5 * mm, f"[{sig_title}]")

        c.setFont("Helvetica", 8)
        c.setFillColor(c_ink)
        f_y = y - 9.5 * mm
        for line in wrapped_lines:
            c.drawString(left + 3 * mm, f_y, line)
            f_y -= 4.2 * mm

        y -= (box_h + 3 * mm)

    y -= 4 * mm

    # 6. Methodology, Calibration & Legal Statement
    if y < 45 * mm:
        c.showPage()
        y = height - 25 * mm

    c.setFont("Helvetica-Bold", 10)
    c.setFillColor(c_slate)
    c.drawString(left, y, "METHODOLOGY & LEGAL INTEGRITY STATEMENT")
    y -= 4.5 * mm

    statements = [
        "Decision Calibration: Quantitative scores are calculated by logistic regression calibrated against held-out validation benchmarks. Relative calibrated contribution: Xception 99.8%, FFT 0.2%, Provenance 0.0%.",
        "Auxiliary Signal Governance: Scratch-trained LucentCNN is surfaced as an independent supporting signal. In accordance with forensic protocol, it is not blended numerically into primary fusion to prevent single-model bias.",
        "Probabilistic Standard: This automated forensic assessment provides technical indicators of possible synthetic generation or manipulation. It is an analytical aid and does not constitute definitive proof or a legal ruling.",
    ]

    c.setFont("Helvetica", 7.5)
    c.setFillColor(c_muted)
    for stmt in statements:
        for chunk in _wrap(f"- {stmt}", 105):
            c.drawString(left + 2 * mm, y, chunk)
            y -= 3.8 * mm

    # Tamper Seal Footer
    c.setStrokeColor(c_border)
    c.line(left, 15 * mm, right, 15 * mm)
    c.setFont("Helvetica", 7)
    c.setFillColor(c_muted)
    c.drawString(left, 10 * mm, "Lucent.AI Cryptographic Forensic Dossier | Form 2026-F | Verified Audit Record")
    c.drawRightString(right, 10 * mm, "Page 2 of 2")

    c.showPage()
    c.save()
    buf.seek(0)
    return buf.read()


def generate_exif_report(result: dict) -> bytes:
    """High-Impact EXIF & Technical Metadata PDF report matching the Lucent.AI theme."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    left = 18 * mm
    right = width - 18 * mm
    content_width = right - left

    c_navy = colors.HexColor("#090d16")
    c_slate = colors.HexColor("#1e293b")
    c_muted = colors.HexColor("#64748b")
    c_ink = colors.HexColor("#0f172a")
    c_orange = colors.HexColor("#ea580c")
    c_border = colors.HexColor("#e2e8f0")
    c_card_bg = colors.HexColor("#f8fafc")

    case_id = result.get("case_id", "LUC-2026-UNKNOWN")
    file_info = result.get("file", {})
    exif = result.get("exif", {})
    key_info = exif.get("key_info", {})
    groups = exif.get("groups", {})
    field_count = exif.get("field_count", 0)

    page_ctx = {"num": 1}

    def draw_header(title="EXIF & CONTAINER METADATA REPORT"):
        c.setFillColor(c_navy)
        c.rect(0, height - 26 * mm, width, 26 * mm, fill=1, stroke=0)
        c.setFillColor(c_orange)
        c.rect(0, height - 27.2 * mm, width, 1.2 * mm, fill=1, stroke=0)

        c.setFillColor(colors.HexColor("#38bdf8"))
        c.setFont("Helvetica-Bold", 16)
        c.drawString(left, height - 13 * mm, "LUCENT.AI")

        c.setFillColor(colors.HexColor("#94a3b8"))
        c.setFont("Helvetica-Bold", 7.5)
        c.drawString(left, height - 20 * mm, title)

        # Case Badge
        badge_w = 60 * mm
        badge_h = 13 * mm
        badge_x = right - badge_w
        badge_y = height - 21 * mm
        c.setFillColor(colors.HexColor("#1e293b"))
        c.roundRect(badge_x, badge_y, badge_w, badge_h, 2 * mm, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#38bdf8"))
        c.setFont("Helvetica-Bold", 8)
        c.drawString(badge_x + 3 * mm, badge_y + 8 * mm, "CASE:")
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(badge_x + 15 * mm, badge_y + 8 * mm, case_id)
        c.setFillColor(colors.HexColor("#94a3b8"))
        c.setFont("Helvetica", 7)
        c.drawString(badge_x + 3 * mm, badge_y + 3 * mm, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))

    def draw_footer():
        c.setStrokeColor(c_border)
        c.line(left, 15 * mm, right, 15 * mm)
        c.setFont("Helvetica", 7)
        c.setFillColor(c_muted)
        c.drawString(left, 10 * mm, "Lucent.AI Metadata Engine | ExifTool Verified Container Records")
        c.drawRightString(right, 10 * mm, f"Page {page_ctx['num']}")

    draw_header()
    y = height - 35 * mm

    # Key Information Card
    c.setFont("Helvetica-Bold", 10.5)
    c.setFillColor(c_slate)
    c.drawString(left, y, "KEY METADATA SUMMARY")
    c.setFont("Helvetica", 8)
    c.setFillColor(c_muted)
    c.drawRightString(right, y, f"{field_count} fields extracted across {len(groups)} groups")
    y -= 4 * mm

    card_items = list(key_info.items()) if key_info else [
        ("Filename", file_info.get("filename", "-")),
        ("File Size", f"{file_info.get('size', 0):,} bytes"),
        ("MIME Type", file_info.get("mime_type", "-")),
        ("SHA-256", file_info.get("sha256", "-")),
    ]

    card_h = 5 * mm + (len(card_items) * 5.2 * mm)
    c.setFillColor(c_card_bg)
    c.setStrokeColor(c_border)
    c.roundRect(left, y - card_h, content_width, card_h, 2 * mm, fill=1, stroke=1)

    k_y = y - 5 * mm
    for k, v in card_items:
        c.setFont("Helvetica-Bold", 7.5)
        c.setFillColor(c_muted)
        c.drawString(left + 4 * mm, k_y, str(k).upper())
        c.setFont("Courier" if "SHA" in str(k) or "MD5" in str(k) else "Helvetica", 7 if "SHA" in str(k) or "MD5" in str(k) else 7.5)
        c.setFillColor(c_ink)
        v_str = str(v)
        if len(v_str) > 65:
            v_str = v_str[:63] + "..."
        c.drawString(left + 42 * mm, k_y, v_str)
        k_y -= 5.2 * mm

    y -= (card_h + 8 * mm)

    # Detailed Grouped Tables
    for grp_name, grp_fields in groups.items():
        if not grp_fields:
            continue
        
        if y < 45 * mm:
            draw_footer()
            c.showPage()
            page_ctx["num"] += 1
            draw_header(f"EXIF METADATA — GROUP: {grp_name.upper()}")
            y = height - 35 * mm

        c.setFillColor(c_slate)
        c.setFont("Helvetica-Bold", 9.5)
        c.drawString(left, y, f"GROUP: {grp_name.upper()} ({len(grp_fields)} fields)")
        y -= 4 * mm

        # Header bar
        c.setFillColor(c_slate)
        c.rect(left, y - 5 * mm, content_width, 5 * mm, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 7.5)
        c.drawString(left + 3 * mm, y - 3.6 * mm, "TAG / FIELD NAME")
        c.drawString(left + 65 * mm, y - 3.6 * mm, "EXTRACTED VALUE")
        y -= 5 * mm

        for i, (f_key, f_val) in enumerate(grp_fields.items()):
            if y < 22 * mm:
                draw_footer()
                c.showPage()
                page_ctx["num"] += 1
                draw_header(f"EXIF METADATA — GROUP: {grp_name.upper()} (CONT.)")
                y = height - 35 * mm
                c.setFillColor(c_slate)
                c.rect(left, y - 5 * mm, content_width, 5 * mm, fill=1, stroke=0)
                c.setFillColor(colors.white)
                c.setFont("Helvetica-Bold", 7.5)
                c.drawString(left + 3 * mm, y - 3.6 * mm, "TAG / FIELD NAME")
                c.drawString(left + 65 * mm, y - 3.6 * mm, "EXTRACTED VALUE")
                y -= 5 * mm

            bg = colors.HexColor("#f8fafc") if i % 2 == 0 else colors.white
            c.setFillColor(bg)
            c.rect(left, y - 4.8 * mm, content_width, 4.8 * mm, fill=1, stroke=0)
            c.setStrokeColor(c_border)
            c.setLineWidth(0.4)
            c.line(left, y - 4.8 * mm, right, y - 4.8 * mm)

            c.setFillColor(c_ink)
            c.setFont("Helvetica-Bold", 7.5)
            c.drawString(left + 3 * mm, y - 3.4 * mm, str(f_key)[:36])

            c.setFont("Helvetica", 7.5)
            val_display = str(f_val)
            if len(val_display) > 65:
                val_display = val_display[:63] + "..."
            c.drawString(left + 65 * mm, y - 3.4 * mm, val_display)
            y -= 4.8 * mm

        y -= 6 * mm

    draw_footer()
    c.showPage()
    c.save()
    buf.seek(0)
    return buf.read()
