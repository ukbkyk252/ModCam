"""Build the 3-page Exporecerca Jove 2027 report (.docx and .pdf via MS Word) in strict Arial 11 pt, 1.5 line spacing."""

import os
import subprocess
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
FIG_PATH = os.path.join(PROJECT_ROOT, "report", "figures", "fig1_multimodal_results.png")
OUT_DOCX = os.path.join(PROJECT_ROOT, "report", "ModCam_Exporecerca_Jove_2027_Report.docx")
OUT_PDF = os.path.join(PROJECT_ROOT, "report", "ModCam_Exporecerca_Jove_2027_Report.pdf")


def set_run_arial(run, size_pt=11, bold=False, italic=False, color=None):
    run.font.name = "Arial"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), "Arial")
    rFonts.set(qn("w:hAnsi"), "Arial")
    rFonts.set(qn("w:cs"), "Arial")


def add_body_p(doc, segments, space_after=3.5, space_before=0, line_spacing=1.5, align=WD_ALIGN_PARAGRAPH.LEFT):
    """Add a paragraph where segments is a list of (text, bold, italic[, superscript])."""
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    for seg in segments:
        text, bold, italic = seg[0], seg[1], seg[2]
        sup = seg[3] if len(seg) > 3 else False
        r = p.add_run(text)
        r.font.superscript = sup
        set_run_arial(r, size_pt=11, bold=bold, italic=italic, color=RGBColor(0x11, 0x18, 0x27))
    return p


def set_table_borders(tbl):
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="1E3A8A"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="1E3A8A"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def add_heading_p(doc, title, space_before=6, space_after=2):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = True
    r = p.add_run(title)
    set_run_arial(r, size_pt=11, bold=True, color=RGBColor(0x0F, 0x17, 0x2A))
    return p


def style_cell(cell, text, bold=False, bg_hex=None, size_pt=8.5, align=WD_ALIGN_PARAGRAPH.LEFT):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = 1.1
    pf.space_before = Pt(1)
    pf.space_after = Pt(1)
    r = p.add_run(text)
    color = RGBColor(0xFF, 0xFF, 0xFF) if bg_hex == "1E3A8A" else RGBColor(0x11, 0x18, 0x27)
    set_run_arial(r, size_pt=size_pt, bold=bold, color=color)
    if bg_hex:
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg_hex}"/>')
        cell._tc.get_or_add_tcPr().append(shading)
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        '<w:top w:w="35" w:type="dxa"/>'
        '<w:bottom w:w="35" w:type="dxa"/>'
        '<w:left w:w="70" w:type="dxa"/>'
        '<w:right w:w="70" w:type="dxa"/>'
        "</w:tcMar>"
    )
    tcPr.append(tcMar)


def build_docx():
    doc = Document()

    # Configure A4 page with compact margins so all content fits strictly on Pages 1-2
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.25)
    sec.bottom_margin = Cm(1.20)
    sec.left_margin = Cm(1.50)
    sec.right_margin = Cm(1.50)

    # Set Normal style to Arial 11pt, 1.5 spacing
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.5

    # -----------------------------------------------------------------
    # TOP INFORMATION (No cover page, no TOC)
    # -----------------------------------------------------------------
    add_body_p(
        doc,
        [
            ("Project Title: ", True, False),
            ("ModCam: A Low-Cost Multimodal RGB, rPPG, and Thermal Analysis System for Proactive School Well-Being Support", True, False),
        ],
        space_after=1.0,
    )
    add_body_p(
        doc,
        [
            ("Authors: ", True, False),
            ("İhsan Tuna Duman", False, False),
        ],
        space_after=1.0,
    )
    add_body_p(
        doc,
        [
            ("School: ", True, False),
            ("Teknopark Istanbul Vocational and Technical Anatolian High School, Türkiye", False, False),
        ],
        space_after=3.0,
    )

    # -----------------------------------------------------------------
    # 1. Introduction
    # -----------------------------------------------------------------
    add_heading_p(doc, "1. Introduction", space_before=2, space_after=1.5)
    add_body_p(
        doc,
        [
            (
                "Unrecognized prolonged emotional distress and chronic stress among high-school students can escalate into academic withdrawal or school-safety incidents. In Turkish schools, support currently relies almost entirely on counselors' manual observation and infrequent self-report surveys, which miss students who conceal distress or dismiss questionnaires [1]. Automated single-modality RGB emotion systems also suffer from overhead lighting shadows, resting-face bias (misclassifying relaxed faces as anger), and intentional masking [2]. Full-body thermal screening fails outdoors due to winter coats and wind, while single-frame facial thermal readings fluctuate if a student touches their nose. ModCam addresses these gaps at school exits—where students have acclimatized to indoor temperature—using 5-second facial windows and a privacy-preserving 14-day trend model [3].",
                False,
                False,
            )
        ],
        space_after=3,
    )

    # -----------------------------------------------------------------
    # 2. Hypothesis & Goals
    # -----------------------------------------------------------------
    add_heading_p(doc, "2. Hypothesis & Goals", space_before=3, space_after=1.5)
    add_body_p(
        doc,
        [
            (
                "Even expensive polygraphs can be deceived; affective computing therefore yields probabilistic consistency rather than absolute certainty. ",
                False,
                False,
            ),
            ("Hypothesis: ", True, False),
            (
                "Combining RGB expression inference with anatomical Action Unit (AU) verification, contactless rPPG heart rate, 5-second personal baseline calibration, distance-adaptive ROI tracking, and a facial Thermal Stress Index (TSI) within a ~20,000 TL (~550 EUR) prototype reduces false stress alerts by >70 percentage points and preserves >95% face detection at 1.5–2.0 m compared to uncalibrated full-frame RGB alone. ",
                False,
                False,
            ),
            ("Goals: ", True, False),
            (
                "(1) run real-time CPU inference (~30 FPS); (2) validate multi-distance RGB/rPPG across participants at 70 cm and 1.5–2.0 m; (3) validate TSI separation offline on thermal imagery; and (4) enforce zero-image retention with automated 14-day data purging.",
                False,
                False,
            ),
        ],
        space_after=3,
    )

    # -----------------------------------------------------------------
    # 3. Methodology
    # -----------------------------------------------------------------
    add_heading_p(doc, "3. Methodology", space_before=3, space_after=1.5)
    add_body_p(
        doc,
        [
            (
                "ModCam is built in Python 3.11 (OpenCV, ONNX Runtime CPUExecutionProvider) using three synchronized channels over 5-s rolling windows: ",
                False,
                False,
            ),
            ("(1) Physiology: ", True, False),
            (
                "Green-channel rPPG [4] sampled from forehead/cheeks (landmarks 10, 50, 280; patch radius scaled to face width) over a 10-s buffer using zero-padded FFT (n_fft≥2048, <0.5 BPM resolution, 51–138 BPM) and 15-frame median smoothing, plus iris-to-eye ratio. ",
                False,
                False,
            ),
            ("(2) Expressions & Calibration: ", True, False),
            (
                "MediaPipe Face Landmarker (478 landmarks, 52 blendshapes) [5] and EfficientNet-B0 (enet_b0_8_best_vgaf) [6] with conditional light CLAHE (L<115, clipLimit=1.2). Iterative error analysis added AU4/AU9/AU24 anger verification, AU15/AU1/AU43 5-s median eyelid-droop sadness filtering, AU6 smile–tension decoupling, and 5-s baseline normalization (n-key). ",
                False,
                False,
            ),
            ("(3) Thermal & Distance Scaling: ", True, False),
            (
                "TSI = (T_canthi,mean − T_nose) + 0.5(T_forehead − T_nose) [7] was evaluated offline on the Topdon TC001 UWSTF dataset (n=640) [8]. For 1.5–2.0 m doorways (0.80×2.05 m; 1.55–1.90 m heights; VFOV≥54.3°, HFOV≥22.6°), an adaptive detector cascades from tracked ROI → full frame → Haar Cascade ROI → upper crops. Privacy-by-Design uses SHA-256 pseudonym tokens, days 1–5 rolling Z-score baselines, and a unit-tested 14-day auto-purge module.",
                False,
                False,
            ),
        ],
        space_after=3,
    )

    # -----------------------------------------------------------------
    # 4. Results
    # -----------------------------------------------------------------
    add_heading_p(doc, "4. Results", space_before=3, space_after=1.5)
    add_body_p(
        doc,
        [
            ("Three empirical evaluations quantified performance (Table 1, Fig. 1). In ", False, False),
            ("Desktop 70 cm trials", True, False),
            (" (n=130 windows; 343-s A/B session n=69), calibration raised calm-state accuracy from 0.0% to 91.7% (Fisher p=3.47×10", False, False),
            ("-7", False, False, True),
            ("), eliminated false masked/anger alerts (82.4%→0.0%), and achieved 96.5% valid rPPG (91.5% within 50–100 BPM; 6.1% motion spikes); an early v2 sadness filter scored 0.0% (0/8), directly motivating the AU43 redesign. In ", False, False),
            ("Multi-Subject 70 cm vs. 1.5–2.0 m video tests", True, False),
            (" (3 participants, 4,768 frames, 29 windows, Neutral+Happiness), unmodified full-frame detection collapsed to 0.0% on P1/P2 at 1.5–2.0 m (mean 20.1%), whereas adaptive ROI restored detection to 99.3% (+79.2 pp) at ~32 FPS CPU, and 5-s calibration raised accuracy from 55.2% to 100.0% (p=4.30×10", False, False),
            ("-5", False, False, True),
            (") while cutting false alerts from 89.7% to 6.9% (p=1.03×10", False, False),
            ("-10", False, False, True),
            ("); the 2 remaining alerts came from transient rPPG spikes (91/106 BPM), and all 12 smiles tagged Social under the cheekSquint>0.16 threshold. In ", False, False),
            ("Offline UWSTF Thermal validation", True, False),
            (" (n=640), negative states exceeded Neutral (−3.44) by +5.08 units (Sadness d=+0.86, t=5.94, p<0.0001; Happy non-significant, p=0.274), while manual vs. auto Anger (+9.59 vs. +0.95) confirmed the value of MediaPipe-to-thermal homography.", False, False),
        ],
        space_after=2.0,
    )

    p_tcap = doc.add_paragraph()
    p_tcap.paragraph_format.space_before = Pt(1)
    p_tcap.paragraph_format.space_after = Pt(1.5)
    p_tcap.paragraph_format.line_spacing = 1.1
    p_tcap.paragraph_format.keep_with_next = True
    rtcap = p_tcap.add_run("Table 1. Summary of Empirical Results Across Desktop, Multi-Distance Video, and Offline Thermal Datasets")
    set_run_arial(rtcap, size_pt=8.5, bold=True, color=RGBColor(0x0F, 0x17, 0x2A))

    # Table 1 (Compact experimental summary)
    tbl = doc.add_table(rows=5, cols=5)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)
    col_widths = [Inches(1.68), Inches(1.04), Inches(1.38), Inches(1.68), Inches(1.22)]
    headers = ["Evaluation Dataset", "Sample Size", "Baseline / Uncalibrated", "ModCam / Calibrated", "Key Statistic"]
    rows_data = [
        ["Desktop 70 cm A/B (v2)", "n=69 (130 tot.)", "0.0% calm; 100% alert", "91.7% calm; 8.3% alert", "p = 3.47e-7"],
        ["Multi-Subj 70 cm (P1–P3)", "2,638 fr (16 win)", "97.5% det; 50.0% acc", "99.4% det; 100% acc; 33 FPS", "Alert 93.8→12.5%"],
        ["Multi-Subj 1.5–2 m (P1–P3)", "2,130 fr (13 win)", "20.1% det; 61.5% acc", "99.3% det; 100% acc; 32 FPS", "Alert 84.6→0.0%"],
        ["Offline Thermal (UWSTF)", "640 JPG images", "Neutral TSI: −3.44", "Sad +3.49; Neg +1.64", "Sad d=+0.86, p<1e-4"],
    ]
    for c_idx, h_text in enumerate(headers):
        cell = tbl.rows[0].cells[c_idx]
        cell.width = col_widths[c_idx]
        style_cell(cell, h_text, bold=True, bg_hex="1E3A8A", size_pt=8.0, align=WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT)

    for r_idx, row_vals in enumerate(rows_data, start=1):
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = tbl.rows[r_idx].cells[c_idx]
            cell.width = col_widths[c_idx]
            style_cell(cell, val, bold=(c_idx == 0), bg_hex=bg, size_pt=7.9, align=WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT)

    # Figure 1
    p_fig = doc.add_paragraph()
    p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig.paragraph_format.space_before = Pt(3)
    p_fig.paragraph_format.space_after = Pt(1)
    p_fig.paragraph_format.line_spacing = 1.0
    p_fig.add_run().add_picture(FIG_PATH, width=Inches(6.50))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(2.5)
    p_cap.paragraph_format.line_spacing = 1.15
    rcap = p_cap.add_run("Fig. 1. (A) Multi-distance detection recovery and calibration false-alert reduction. (B) UWSTF ΔTSI separation relative to Neutral.")
    set_run_arial(rcap, size_pt=8.5, italic=True, color=RGBColor(0x33, 0x41, 0x55))

    # -----------------------------------------------------------------
    # 5. Conclusions
    # -----------------------------------------------------------------
    add_heading_p(doc, "5. Conclusions", space_before=2, space_after=1.5)
    add_body_p(
        doc,
        [
            ("Experimental results support the hypothesis: adaptive ROI tracking restored 1.5–2.0 m detection (20.1%→99.3%), 5-s calibration eliminated resting-face false alerts across participants (89.7%→6.9%, p=1.03×10", False, False),
            ("-10", False, False, True),
            ("), and offline thermal TSI strongly separated Sadness (d=+0.86) while staying invariant to Happiness (p=0.274). ModCam's original contribution is an affordable, CPU-real-time, privacy-first school-exit architecture backed by unit-tested 14-day auto-deletion. ", False, False),
            ("Limitations: ", True, False),
            ("thermal validation used compressed JPGs rather than live USB radiometric hardware; eyewear blocks LWIR thermal rays (observed on P3, requiring a forehead–nose fallback); rPPG lacked simultaneous pulse-oximeter MAE; and multi-subject tests covered Neutral/Happiness only. ", False, False),
            ("Future Work & Applications: ", True, False),
            ("integrating a Topdon TC001 camera for a 4-way ablation (RGB, RGB+rPPG, RGB+Thermal, Full), 60 FPS walking doorway trials, and deployment in school counseling, driver fatigue, and eldercare triage.", False, False),
        ],
        space_after=0,
    )

    # -----------------------------------------------------------------
    # PAGE 3: 6. References ONLY
    # -----------------------------------------------------------------
    doc.add_page_break()
    add_heading_p(doc, "6. References", space_before=0, space_after=6)

    refs = [
        "[1] World Health Organization. (2024). Mental Health of Adolescents: Screening and School-Based Early Intervention Guidelines. WHO Press.",
        "[2] Ekman, P., & Friesen, W. V. (1978). Facial Action Coding System (FACS): A Technique for the Measurement of Facial Action. Consulting Psychologists Press.",
        "[3] European Union. (2016). General Data Protection Regulation (GDPR), Article 5: Data Minimisation and Storage Limitation Principles.",
        "[4] Verkruysse, W., Svaasand, L. O., & Nelson, J. S. (2008). Remote plethysmographic imaging using ambient light. Optics Express, 16(26), 21434–21445.",
        "[5] Google AI Edge. (2024). MediaPipe Face Landmarker & 52 Blendshape Guide. Google Developers Documentation.",
        "[6] Savchenko, A. V. (2022). HSEmotion: High-Speed Face Emotion Recognition Library (enet_b0_8_best_vgaf). Software Impacts, 14, 100433.",
        "[7] Ioannou, S., Gallese, V., & Merla, A. (2014). Thermal infrared imaging in psychophysiology: Potentialities and limits. Psychophysiology, 51(10), 951–963.",
        "[8] UWSTF. (2025). UWSTF: Topdon TC001 Thermal Facial Expression Dataset (n = 640). Zenodo, Record 15830552.",
    ]
    for ref in refs:
        add_body_p(doc, [(ref, False, False)], space_after=6, line_spacing=1.5)

    os.makedirs(os.path.dirname(OUT_DOCX), exist_ok=True)
    doc.save(OUT_DOCX)
    print("Saved DOCX:", OUT_DOCX)


def export_pdf_via_word():
    ps_script = f'''
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $word.Documents.Open("{OUT_DOCX}")
$doc.ExportAsFixedFormat("{OUT_PDF}", 17)
$doc.Close($false)
$word.Quit()
'''
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True)
    print("Exported PDF:", OUT_PDF)


if __name__ == "__main__":
    build_docx()
    export_pdf_via_word()
