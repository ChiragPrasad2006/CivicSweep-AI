"""Build the 8-slide CivicSweep-AI PowerPoint deck using python-pptx."""
from __future__ import annotations

import subprocess
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = ROOT / "outputs" / "demo_pack"
CLIPS = DEMO_PACK / "clips"
STAGE2 = DEMO_PACK / "stage2"
SEVERITY = DEMO_PACK / "severity"
SHOTS = DEMO_PACK / "screenshots"
CHARTS = ROOT / "outputs" / "pitch_charts"
TMP = DEMO_PACK / "tmp_segments"
PPTX_OUT = DEMO_PACK / "CivicSweep_AI_Presentation.pptx"

C_BG = RGBColor(0x0B, 0x11, 0x20)       # #0B1120
C_CARD = RGBColor(0x11, 0x18, 0x27)     # #111827
C_BORDER = RGBColor(0x33, 0x41, 0x55)   # #334155
C_TEXT = RGBColor(0xF8, 0xFA, 0xFC)     # #F8FAFC
C_MUTED = RGBColor(0x94, 0xA3, 0xB8)    # #94A3B8
C_CYAN = RGBColor(0x06, 0xB6, 0xD4)     # #06B6D4
C_EMERALD = RGBColor(0x10, 0xB9, 0x81)  # #10B981
C_RED = RGBColor(0xEF, 0x44, 0x44)      # #EF4444

FONT_NAME = "Segoe UI"


def set_bg(slide, color: RGBColor = C_BG) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_header(slide, title: str, subtitle: str = "") -> None:
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.38), Inches(12.1), Inches(0.95))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_NAME
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = C_TEXT
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.name = FONT_NAME
        p2.font.size = Pt(14)
        p2.font.color.rgb = C_CYAN


def add_card(slide, left: float, top: float, width: float, height: float, border: RGBColor = C_BORDER):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shape.adjustments[0] = 0.03
    shape.fill.solid()
    shape.fill.fore_color.rgb = C_CARD
    shape.line.color.rgb = border
    shape.line.width = Pt(1.5)
    return shape


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_bullets(slide, left: float, top: float, width: float, height: float, title: str, bullets: list[str], accent: RGBColor = C_CYAN) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT_NAME
    p0.font.size = Pt(18)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(10)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.name = FONT_NAME
        p.font.size = Pt(14)
        p.font.color.rgb = C_TEXT
        p.space_after = Pt(8)


def extract_poster(video_path: Path, out_png: Path, sec: float = 2.5) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{sec:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(out_png),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return out_png


def main() -> int:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- Slide 1: Title & Hero ---
    s1 = prs.slides.add_slide(blank)
    set_bg(s1)
    tb = s1.shapes.add_textbox(Inches(0.65), Inches(1.4), Inches(5.6), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True

    p_tag = tf.paragraphs[0]
    p_tag.text = "BENGALURU MUNICIPAL COMMAND"
    p_tag.font.name = FONT_NAME
    p_tag.font.size = Pt(14)
    p_tag.font.bold = True
    p_tag.font.color.rgb = C_CYAN
    p_tag.space_after = Pt(12)

    p_title = tf.add_paragraph()
    p_title.text = "CivicSweep AI"
    p_title.font.name = FONT_NAME
    p_title.font.size = Pt(46)
    p_title.font.bold = True
    p_title.font.color.rgb = C_TEXT
    p_title.space_after = Pt(14)

    p_sub = tf.add_paragraph()
    p_sub.text = "Closed-Loop Municipal Waste Intelligence & Dynamic Fleet Dispatch"
    p_sub.font.name = FONT_NAME
    p_sub.font.size = Pt(20)
    p_sub.font.color.rgb = C_MUTED
    p_sub.space_after = Pt(24)

    p_meta = tf.add_paragraph()
    p_meta.text = "Saturday Hackathon Pitch  •  Edge AI + OR-Tools CVRP"
    p_meta.font.name = FONT_NAME
    p_meta.font.size = Pt(14)
    p_meta.font.bold = True
    p_meta.font.color.rgb = C_EMERALD

    add_card(s1, 6.45, 1.0, 6.3, 5.4, border=C_CYAN)
    add_picture_fit(s1, SHOTS / "01_command_map_hero.png", 6.55, 1.1, 6.1, 5.2)
    add_notes(
        s1,
        "Good morning judges. CivicSweep AI is a closed-loop municipal waste intelligence and dynamic fleet dispatch platform built for Bengaluru. "
        "Instead of waiting for citizen complaints or running blind fixed-loop trucks, we detect active dumping in real time, protect bystander privacy, "
        "score severity on the ground plane, and dynamically reroute collection trucks.",
    )

    # --- Slide 2: The Problem ---
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(s2, "The Problem: Blind Sweeping & Privacy-Risky Enforcement", "Why current municipal waste workflows fail at scale")
    add_card(s2, 0.6, 1.6, 5.85, 5.1, border=C_RED)
    add_bullets(
        s2, 0.9, 1.9, 5.25, 4.5,
        "Reactive Fixed-Loop Sweeping",
        [
            "Trucks follow static routes regardless of live dumping",
            "Critical roadside dumps wait hours for next scheduled pass",
            "Fuel wasted visiting clean or low-priority zones",
            "Zero closed-loop verification after cleanup",
        ],
        accent=C_RED,
    )
    add_card(s2, 6.85, 1.6, 5.85, 5.1, border=C_CYAN)
    add_bullets(
        s2, 7.15, 1.9, 5.25, 4.5,
        "Unverified & Privacy-Risky CCTV",
        [
            "Naive object detectors flag parked bags and commuters",
            "Raw CCTV frames expose innocent bystander faces and plates",
            "Automated fines without human review risk false positives",
            "No spatial severity score to prioritize truck dispatch",
        ],
        accent=C_CYAN,
    )
    add_notes(
        s2,
        "Municipalities face two broken halves: fixed-loop trucks waste fuel on empty stops while critical dumps sit uncollected, "
        "and naive CCTV AI floods operators with false positives while exposing innocent citizens' faces and license plates.",
    )

    # --- Slide 3: Closed-Loop Architecture ---
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(s3, "Closed-Loop Architecture (Approach A)", "Real-time edge-ready pipeline on a single 8GB RTX 5060 Ti")

    stages = [
        ("Stage 1: Action-Gated", "YOLO26s-Pose + Waste\n+ ByteTrack\nIgnores normal commuters", C_CYAN),
        ("Stage 2: Privacy & ANPR", "Offender-Only ANPR\n+ DPDP Non-Offender Blur\n140.6 ms masking", C_EMERALD),
        ("Severity Engine", "Homography Ground-Plane\nA/D/E/O Scoring\nEstimated kg load", C_CYAN),
        ("OR-Tools CVRP", "Dynamic Fleet Rerouting\n+ Live WebSocket UI\nHuman-in-the-loop", C_EMERALD),
    ]
    x = 0.6
    for i, (st_title, st_body, col) in enumerate(stages):
        add_card(s3, x, 2.0, 2.8, 3.6, border=col)
        tb = s3.shapes.add_textbox(Inches(x + 0.18), Inches(2.25), Inches(2.44), Inches(3.1))
        tf = tb.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.text = st_title
        p0.font.name = FONT_NAME
        p0.font.size = Pt(17)
        p0.font.bold = True
        p0.font.color.rgb = col
        p0.space_after = Pt(14)

        p1 = tf.add_paragraph()
        p1.text = st_body
        p1.font.name = FONT_NAME
        p1.font.size = Pt(14)
        p1.font.color.rgb = C_TEXT

        if i < len(stages) - 1:
            arr = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.88), Inches(3.55), Inches(0.24), Inches(0.4))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_MUTED
            arr.line.fill.background()
        x += 3.18

    add_card(s3, 0.6, 5.95, 12.1, 0.9, border=C_BORDER)
    tb_b = s3.shapes.add_textbox(Inches(0.85), Inches(6.15), Inches(11.6), Inches(0.5))
    pb = tb_b.text_frame.paragraphs[0]
    pb.text = "End-to-End Closed Loop:  CCTV Trigger  ->  DPDP-Safe Evidence  ->  Severity & kg Estimate  ->  OR-Tools Dispatch  ->  Cleanup Verification"
    pb.font.name = FONT_NAME
    pb.font.size = Pt(15)
    pb.font.bold = True
    pb.font.color.rgb = C_TEXT
    pb.alignment = PP_ALIGN.CENTER
    add_notes(
        s3,
        "Our Approach A architecture runs four tight stages in real time on an 8GB RTX 5060 Ti: action-gated pose plus waste detection, "
        "offender-only ANPR with DPDP blurring, homography ground-plane severity scoring, and Google OR-Tools CVRP fleet dispatch.",
    )

    # --- Slide 4: Stage 1 & 2 ---
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(s4, "Stage 1 & 2: Action-Gated Detection + DPDP Privacy", "Triggers only on active dumping; blurs bystanders in 140.6 ms")

    poster4 = extract_poster(CLIPS / "video2_stage1_slowmo_05x.mp4", TMP / "poster_stage1.png", sec=2.0)
    add_card(s4, 0.6, 1.5, 6.2, 5.4, border=C_CYAN)
    s4.shapes.add_movie(
        str(CLIPS / "video2_stage1_slowmo_05x.mp4"),
        Inches(0.75),
        Inches(1.65),
        Inches(5.9),
        Inches(4.5),
        poster_frame_image=str(poster4),
    )
    tb4 = s4.shapes.add_textbox(Inches(0.75), Inches(6.25), Inches(5.9), Inches(0.5))
    p4 = tb4.text_frame.paragraphs[0]
    p4.text = "Stage 1 (0.5x Slow-Mo): Pose Skeleton + Waste Separation"
    p4.font.name = FONT_NAME
    p4.font.size = Pt(14)
    p4.font.bold = True
    p4.font.color.rgb = C_CYAN

    add_card(s4, 7.05, 1.5, 5.65, 2.55, border=C_EMERALD)
    add_picture_fit(s4, STAGE2 / "3frame_strip_masked.jpg", 7.15, 1.6, 5.45, 2.05)
    tb4b = s4.shapes.add_textbox(Inches(7.2), Inches(3.68), Inches(5.35), Inches(0.32))
    p4b = tb4b.text_frame.paragraphs[0]
    p4b.text = "DPDP Non-Offender Blur (140.6 ms)"
    p4b.font.name = FONT_NAME
    p4b.font.size = Pt(14)
    p4b.font.bold = True
    p4b.font.color.rgb = C_EMERALD

    add_card(s4, 7.05, 4.25, 5.65, 2.65, border=C_BORDER)
    add_picture_fit(s4, STAGE2 / "anpr_plate_showcase.jpg", 7.15, 4.35, 5.45, 2.1)
    tb4c = s4.shapes.add_textbox(Inches(7.2), Inches(6.5), Inches(5.35), Inches(0.32))
    p4c = tb4c.text_frame.paragraphs[0]
    p4c.text = "Offender-Only ANPR + Human-in-the-Loop Verification"
    p4c.font.name = FONT_NAME
    p4c.font.size = Pt(14)
    p4c.font.bold = True
    p4c.font.color.rgb = C_TEXT

    add_notes(
        s4,
        "On the left, Stage 1 pairs YOLO26s-Pose with waste separation so normal commuters are ignored. "
        "On the right, Stage 2 blurs non-offender faces and plates in 140.6 milliseconds under DPDP principles, isolating only the offender plate for human review.",
    )

    # --- Slide 5: Multi-Factor Severity Progression ---
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(s5, "Multi-Factor Severity Engine (Homography Ground-Plane)", "Same camera location progressing from Low (12.2) -> Medium (46.0) -> Critical (78.7)")

    add_card(s5, 0.6, 1.5, 12.1, 4.35, border=C_CYAN)
    add_picture_fit(s5, SEVERITY / "severity_comparison_triptych.png", 0.75, 1.62, 11.8, 4.1)

    add_card(s5, 0.6, 6.05, 12.1, 0.9, border=C_EMERALD)
    tb5 = s5.shapes.add_textbox(Inches(0.85), Inches(6.22), Inches(11.6), Inches(0.55))
    p5 = tb5.text_frame.paragraphs[0]
    p5.text = "P = 0.35A (Area) + 0.25D (Duration) + 0.20E (Exposure) + 0.20O (Obstruction)   ->   Estimated kg Load -> OR-Tools CVRP"
    p5.font.name = FONT_NAME
    p5.font.size = Pt(15)
    p5.font.bold = True
    p5.font.color.rgb = C_EMERALD
    p5.alignment = PP_ALIGN.CENTER

    add_notes(
        s5,
        "Using homography ground-plane projection, we measure true waste area and road obstruction at the exact same location—scoring Low 12.2, Medium 46.0, "
        "and Critical 78.7—and convert that into an estimated kilogram load for OR-Tools truck capacity planning.",
    )

    # --- Slide 6: Live Operations & Full Demo ---
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(s6, "Live Operations & Full End-to-End Demo", "Real-time WebSocket dispatch, human-in-the-loop enforcement, and fleet analytics")

    add_card(s6, 0.6, 1.5, 7.3, 5.4, border=C_CYAN)
    s6.shapes.add_movie(
        str(DEMO_PACK / "CivicSweep_AI_Final_Demo.mp4"),
        Inches(0.75),
        Inches(1.65),
        Inches(7.0),
        Inches(4.5),
        poster_frame_image=str(SHOTS / "02_live_reroute.png"),
    )
    tb6 = s6.shapes.add_textbox(Inches(0.75), Inches(6.25), Inches(7.0), Inches(0.5))
    p6 = tb6.text_frame.paragraphs[0]
    p6.text = "Full 1080p Demo: Vision Pipeline + Live Municipal Dashboard"
    p6.font.name = FONT_NAME
    p6.font.size = Pt(14)
    p6.font.bold = True
    p6.font.color.rgb = C_CYAN

    add_card(s6, 8.1, 1.5, 4.6, 2.55, border=C_BORDER)
    add_picture_fit(s6, SHOTS / "03_incident_inspector.png", 8.2, 1.6, 2.15, 2.35)
    add_picture_fit(s6, SHOTS / "04_cctv_zones.png", 10.45, 1.6, 2.15, 2.35)

    add_card(s6, 8.1, 4.25, 4.6, 2.65, border=C_EMERALD)
    add_bullets(
        s6, 8.3, 4.4, 4.2, 2.4,
        "5-Beat Live Walkthrough",
        [
            "1. Baseline fleet & command map",
            "2. Critical Silk Board WS reroute",
            "3. Inspector: Approve & Mark cleared",
            "4. 8 Bengaluru CCTV camera zones",
            "5. Fixed vs. Dynamic OR-Tools",
        ],
        accent=C_EMERALD,
    )
    add_notes(
        s6,
        "Here is our full end-to-end demo video. You'll see the baseline Bengaluru fleet, a live critical dump at Silk Board triggering an instant WebSocket reroute, "
        "the Incident Inspector for human-in-the-loop approval, our 8 CCTV zones, and live routing analytics.",
    )

    # --- Slide 7: Verified Benchmarks & Latency ---
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    add_header(s7, "Verified Benchmarks & System Latency", "Measured OR-Tools CVRP gains and RTX 5060 Ti inference performance")

    kpis = [
        ("-39.05%", "Distance & Fuel", C_EMERALD),
        ("-62.63%", "Critical Clear Time", C_CYAN),
        ("100%", "60-Min SLA", C_EMERALD),
        ("20.75 ms", "Waste Inference", C_CYAN),
    ]
    kx = 0.6
    for val, lbl, col in kpis:
        add_card(s7, kx, 1.45, 2.85, 1.05, border=col)
        tbk = s7.shapes.add_textbox(Inches(kx + 0.15), Inches(1.52), Inches(2.55), Inches(0.9))
        tfk = tbk.text_frame
        p_v = tfk.paragraphs[0]
        p_v.text = val
        p_v.font.name = FONT_NAME
        p_v.font.size = Pt(24)
        p_v.font.bold = True
        p_v.font.color.rgb = col
        p_v.alignment = PP_ALIGN.CENTER
        p_l = tfk.add_paragraph()
        p_l.text = lbl
        p_l.font.name = FONT_NAME
        p_l.font.size = Pt(14)
        p_l.font.color.rgb = C_TEXT
        p_l.alignment = PP_ALIGN.CENTER
        kx += 3.08

    add_card(s7, 0.6, 2.75, 5.95, 4.2, border=C_BORDER)
    add_picture_fit(s7, CHARTS / "routing_comparison.png", 0.72, 2.87, 5.7, 3.95)

    add_card(s7, 6.75, 2.75, 5.95, 4.2, border=C_BORDER)
    add_picture_fit(s7, CHARTS / "system_latency_architecture.png", 6.87, 2.87, 5.7, 3.95)

    add_notes(
        s7,
        "Our benchmarks show 39.05% less distance and fuel, 62.63% faster critical clearing, 100% compliance with the 60-minute SLA, "
        "and 20.75 millisecond waste inference—comfortably real-time on edge hardware.",
    )

    # --- Slide 8: Governance & Future Roadmap ---
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    add_header(s8, "Governance & Next-Phase Roadmap", "Built-in DPDP compliance today; scalable municipal intelligence tomorrow")

    add_card(s8, 0.6, 1.6, 5.85, 5.1, border=C_EMERALD)
    add_bullets(
        s8, 0.9, 1.9, 5.25, 4.5,
        "Built-in DPDP & Governance",
        [
            "Automatic non-offender face and plate blurring",
            "Evidence-assisted human verification before fines",
            "Offline OSRM & local DB resilience",
            "Full audit trail on every approve/reject action",
        ],
        accent=C_EMERALD,
    )

    add_card(s8, 6.85, 1.6, 5.85, 5.1, border=C_CYAN)
    add_bullets(
        s8, 7.15, 1.9, 5.25, 4.5,
        "Next-Phase Roadmap",
        [
            "Approach B VLM verifier for occluded car-window throws",
            "XGBoost hotspot forecasting for proactive staging",
            "Direct BBMP & RTO e-challan API integration",
            "Multi-ward fleet scaling across Bengaluru",
        ],
        accent=C_CYAN,
    )
    add_notes(
        s8,
        "Privacy and governance are built in from day one with DPDP blurring, human-in-the-loop verification, and offline OSRM resilience. "
        "Next, we will add an Approach B VLM verifier for occluded car-window throws, XGBoost hotspot forecasting, and direct BBMP and RTO integration. Thank you.",
    )

    PPTX_OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPTX_OUT))
    print(f"Saved {PPTX_OUT} ({PPTX_OUT.stat().st_size} bytes, {len(prs.slides)} slides)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
