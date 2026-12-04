"""Assemble the final 1080p CivicSweep-AI demo video using Pillow + FFmpeg."""
from __future__ import annotations

import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = ROOT / "outputs" / "demo_pack"
CLIPS = DEMO_PACK / "clips"
STAGE2 = DEMO_PACK / "stage2"
SEVERITY = DEMO_PACK / "severity"
CHARTS = ROOT / "outputs" / "pitch_charts"
TMP = DEMO_PACK / "tmp_segments"
FINAL_OUT = DEMO_PACK / "CivicSweep_AI_Final_Demo.mp4"

W, H = 1920, 1080
BG = (11, 17, 32)         # #0B1120
CARD = (17, 24, 39)       # #111827
TEXT = (248, 250, 252)    # #F8FAFC
MUTED = (148, 163, 184)   # #94A3B8
CYAN = (6, 182, 212)      # #06B6D4
EMERALD = (16, 185, 129)  # #10B981
RED = (239, 68, 68)       # #EF4444


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def run_ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", *args], check=True)


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def make_still_segment(img_path: Path, duration: float, out_mp4: Path) -> None:
    run_ffmpeg([
        "-loop", "1",
        "-i", str(img_path),
        "-t", f"{duration:.2f}",
        "-vf", f"scale={W}:{H},fps=30,format=yuv420p",
        "-c:v", "libx264",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        str(out_mp4),
    ])


def make_video_with_overlay(
    src_mp4: Path,
    overlay_png: Path,
    out_mp4: Path,
    speed_pts: float = 1.0,
    max_duration: float | None = None,
) -> None:
    vf = (
        f"[0:v]setpts={speed_pts:.4f}*PTS,"
        f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=#0B1120,"
        f"fps=30[base];"
        f"[base][1:v]overlay=0:0,format=yuv420p[v]"
    )
    args = ["-i", str(src_mp4), "-i", str(overlay_png), "-filter_complex", vf, "-map", "[v]"]
    if max_duration is not None:
        args.extend(["-t", f"{max_duration:.2f}"])
    args.extend(["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out_mp4)])
    run_ffmpeg(args)


def build_intro_card(out_png: Path) -> None:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 10], fill=CYAN)
    d.rectangle([120, 340, 132, 720], fill=EMERALD)

    f_tag = load_font(28, bold=True)
    f_title = load_font(84, bold=True)
    f_sub = load_font(38, bold=False)
    f_meta = load_font(28, bold=False)

    d.text((170, 345), "BENGALURU MUNICIPAL COMMAND", font=f_tag, fill=CYAN)
    d.text((170, 400), "CivicSweep AI", font=f_title, fill=TEXT)
    d.text((170, 515), "Closed-Loop Municipal Waste Intelligence & Dynamic Fleet Dispatch", font=f_sub, fill=MUTED)
    d.text((170, 620), "Action-Gated Pose Detection  •  DPDP Privacy Masking  •  OR-Tools CVRP", font=f_meta, fill=EMERALD)
    img.save(out_png)


def build_lower_third_overlay(title: str, subtitle: str, out_png: Path) -> None:
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([60, H - 155, W - 60, H - 40], radius=14, fill=(11, 17, 32, 225), outline=CYAN, width=2)
    d.rectangle([80, H - 135, 90, H - 60], fill=EMERALD)
    d.text((112, H - 138), title, font=load_font(30, bold=True), fill=TEXT)
    d.text((112, H - 94), subtitle, font=load_font(24, bold=False), fill=MUTED)
    img.save(out_png)


def build_chapter_pill_overlay(label: str, out_png: Path) -> None:
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([W - 520, 24, W - 28, 82], radius=24, fill=(11, 17, 32, 220), outline=CYAN, width=2)
    d.ellipse([W - 498, 43, W - 480, 61], fill=EMERALD)
    d.text((W - 466, 36), label, font=load_font(24, bold=True), fill=TEXT)
    img.save(out_png)


def paste_fit(canvas: Image.Image, src_path: Path, box: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    im = Image.open(src_path).convert("RGB")
    im.thumbnail((bw, bh), Image.Resampling.LANCZOS)
    px = x1 + (bw - im.width) // 2
    py = y1 + (bh - im.height) // 2
    canvas.paste(im, (px, py))


def build_stage2_card(out_png: Path) -> None:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((70, 48), "STAGE 2: DPDP PRIVACY MASKING & OFFENDER-ONLY ANPR", font=load_font(42, bold=True), fill=TEXT)
    d.text((70, 104), "Non-offender faces & plates blurred in 140.6 ms  •  Offender vehicle plate isolated for human-in-the-loop review", font=load_font(26), fill=CYAN)

    d.rounded_rectangle([60, 170, 1220, 960], radius=16, fill=CARD, outline=(51, 65, 85), width=2)
    paste_fit(img, STAGE2 / "3frame_strip_masked.jpg", (80, 190, 1200, 880))
    d.text((85, 900), "3-Frame Action Strip (DPDP Non-Offender Blur)", font=load_font(24, bold=True), fill=EMERALD)

    d.rounded_rectangle([1250, 170, 1860, 960], radius=16, fill=CARD, outline=(51, 65, 85), width=2)
    paste_fit(img, STAGE2 / "anpr_plate_showcase.jpg", (1270, 190, 1840, 620))
    plates_preds = ROOT / "models" / "trained" / "plates_test_preds.jpg"
    if plates_preds.exists():
        paste_fit(img, plates_preds, (1270, 640, 1840, 880))
    d.text((1275, 900), "Offender ANPR + HD Plate OCR Capability", font=load_font(24, bold=True), fill=CYAN)
    img.save(out_png)


def build_impact_card(out_png: Path) -> None:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((70, 48), "VERIFIED BENCHMARK IMPACT (GOOGLE OR-TOOLS CVRP)", font=load_font(42, bold=True), fill=TEXT)
    d.text((70, 104), "39.05% less distance & fuel  •  62.63% faster critical clearing  •  100% 60-min SLA", font=load_font(28, bold=True), fill=EMERALD)
    d.rounded_rectangle([80, 170, 1840, 990], radius=16, fill=CARD, outline=(51, 65, 85), width=2)
    paste_fit(img, CHARTS / "routing_comparison.png", (100, 190, 1820, 970))
    img.save(out_png)


def build_closing_card(out_png: Path) -> None:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, H - 10, W, H], fill=EMERALD)
    d.text((W // 2 - 430, 420), "CivicSweep AI", font=load_font(96, bold=True), fill=TEXT)
    d.text((W // 2 - 360, 540), "Ready for Bengaluru", font=load_font(48, bold=True), fill=CYAN)
    img.save(out_png)


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    DEMO_PACK.mkdir(parents=True, exist_ok=True)

    # 1. Intro (3.0s)
    intro_png = TMP / "01_intro.png"
    seg1 = TMP / "seg01_intro.mp4"
    build_intro_card(intro_png)
    make_still_segment(intro_png, 3.0, seg1)

    # 2. Stage 1 slow-mo
    ov2 = TMP / "ov02.png"
    seg2 = TMP / "seg02_stage1.mp4"
    build_lower_third_overlay(
        "STAGE 1: YOLO26s-Pose Skeleton + Waste Separation Trigger (0.5x Slow-Mo)",
        "Ignores normal commuters  •  Triggers only on active dumping motion",
        ov2,
    )
    make_video_with_overlay(CLIPS / "video2_stage1_slowmo_05x.mp4", ov2, seg2)

    # 3. Stage 2 DPDP & ANPR (6.0s)
    s2_png = TMP / "03_stage2.png"
    seg3 = TMP / "seg03_stage2.mp4"
    build_stage2_card(s2_png)
    make_still_segment(s2_png, 6.0, seg3)

    # 4. Severity Engine (6.0s)
    ov4 = TMP / "ov04.png"
    seg4 = TMP / "seg04_severity.mp4"
    build_lower_third_overlay(
        "SEVERITY ENGINE: Same Location (Low 12.2 -> Medium 46.0 -> Critical 78.7)",
        "Homography ground-plane coverage  •  P = 0.35A + 0.25D + 0.20E + 0.20O",
        ov4,
    )
    make_video_with_overlay(SEVERITY / "severity_progression_clip.mp4", ov4, seg4, max_duration=6.0)

    # 5. Live Frontend Walkthrough
    walkthrough = CLIPS / "frontend_walkthrough_1080p.mp4"
    dur = ffprobe_duration(walkthrough)
    speed_pts = 1.0 / 1.15 if dur > 45.0 else 1.0
    ov5 = TMP / "ov05.png"
    seg5 = TMP / "seg05_frontend.mp4"
    build_chapter_pill_overlay("LIVE MUNICIPAL DASHBOARD", ov5)
    make_video_with_overlay(walkthrough, ov5, seg5, speed_pts=speed_pts)

    # 6. Verified Impact (6.0s) + Closing (2.5s)
    imp_png = TMP / "06_impact.png"
    seg6 = TMP / "seg06_impact.mp4"
    build_impact_card(imp_png)
    make_still_segment(imp_png, 6.0, seg6)

    cls_png = TMP / "07_closing.png"
    seg7 = TMP / "seg07_closing.mp4"
    build_closing_card(cls_png)
    make_still_segment(cls_png, 2.5, seg7)

    concat_txt = TMP / "concat_list.txt"
    segments = [seg1, seg2, seg3, seg4, seg5, seg6, seg7]
    concat_txt.write_text(
        "\n".join(f"file '{s.as_posix()}'" for s in segments),
        encoding="utf-8",
    )

    run_ffmpeg([
        "-f", "concat",
        "-safe", "0",
        "-i", str(concat_txt),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-r", "30",
        "-crf", "18",
        "-movflags", "+faststart",
        str(FINAL_OUT),
    ])
    print(f"Assembled {FINAL_OUT} ({FINAL_OUT.stat().st_size} bytes, {ffprobe_duration(FINAL_OUT):.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
