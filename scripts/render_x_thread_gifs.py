#!/usr/bin/env python3
"""Render 8 beat-matched 1440x1080 animated GIFs, MP4s, and tweets.txt.

Matches the 8-part visual walkthrough (Intro + 1/7 through 7/7) using Atlas /
Monkey Alignment palette tokens (#141718, #222629, #82C232, #63bfe0, #eab94e,
#ef7f75) and measured JSON data from ``docs/data/platos-phonograph.json`` and
``docs/data/platos-flashlight.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_PHONO = ROOT / "docs" / "data" / "platos-phonograph.json"
DATA_FLASH = ROOT / "docs" / "data" / "platos-flashlight.json"

W, H = 1440, 1080
FPS = 16
N_FRAMES = 64  # 4.0s seamless loop.

BG = (20, 23, 24)
CARD = (34, 38, 41)
CARD2 = (27, 31, 34)
BORDER = (58, 66, 71)
LIME = (130, 194, 50)
CYAN = (99, 191, 224)
GOLD = (234, 185, 78)
CORAL = (239, 127, 117)
BLUE = (115, 178, 237)
EMERALD = (89, 207, 160)
VIOLET = (212, 142, 196)
INK = (243, 245, 244)
MUTED = (155, 165, 171)

FAM_RGB = {
    "Indo-European": LIME,
    "Niger-Congo": GOLD,
    "Afro-Asiatic": CYAN,
    "Sino-Tibetan": CORAL,
    "Austronesian": EMERALD,
    "Turkic": (235, 147, 106),
    "Dravidian": VIOLET,
    "Uralic": BLUE,
}


def load_font(
    size: int,
    mono: bool = False,
    bold: bool = False,
) -> ImageFont.FreeTypeFont:
    """Load a DejaVu TrueType font with fallback to Pillow's default font.

    Args:
        size: Font point size.
        mono: If True, select a monospace family.
        bold: If True, prefer the bold font weight.

    Returns:
        Loaded Pillow font object.
    """
    candidates = []
    font_dir = "/usr/share/fonts/truetype/dejavu"
    if mono:
        if bold:
            candidates.append(f"{font_dir}/DejaVuSansMono-Bold.ttf")
        candidates.append(f"{font_dir}/DejaVuSansMono.ttf")
    else:
        if bold:
            candidates.append(f"{font_dir}/DejaVuSans-Bold.ttf")
        candidates.append(f"{font_dir}/DejaVuSans.ttf")
    for path in candidates:
        if pathlib.Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F_KICKER = load_font(19, mono=True, bold=True)
F_TITLE = load_font(34, mono=False, bold=True)
F_SUB = load_font(22, mono=False, bold=False)
F_H2 = load_font(21, mono=True, bold=True)
F_BODY = load_font(20, mono=False, bold=False)
F_MONO = load_font(18, mono=True, bold=False)
F_MONO_B = load_font(18, mono=True, bold=True)
F_MONO_SM = load_font(15, mono=True, bold=False)
F_BIG = load_font(38, mono=True, bold=True)


def draw_fit_text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: str,
    max_w: int,
    fill: Tuple[int, int, int],
    base_size: int = 34,
    mono: bool = False,
    bold: bool = True,
) -> None:
    """Draw single-line text scaled down until its width fits ``max_w``.

    Args:
        draw: Target Pillow ``ImageDraw`` context.
        xy: Top-left ``(x, y)`` anchor position in pixels.
        text: Text string to draw.
        max_w: Maximum allowed bounding-box width in pixels.
        fill: RGB color tuple.
        base_size: Initial font point size to try.
        mono: Whether to use monospace font.
        bold: Whether to use bold font weight.
    """
    sz = base_size
    while sz >= 13:
        font = load_font(sz, mono=mono, bold=bold)
        bbox = draw.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) <= max_w:
            draw.text(xy, text, fill=fill, font=font)
            return
        sz -= 2
    draw.text(xy, text, fill=fill, font=load_font(13, mono=mono, bold=bold))


def ease(x: float) -> float:
    """Apply clamped cubic smoothstep easing on ``[0.0, 1.0]``.

    Args:
        x: Normalized animation progress value.

    Returns:
        Smoothly eased scalar in ``[0.0, 1.0]``.
    """
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def draw_chrome(
    draw: ImageDraw.ImageDraw,
    beat_tag: str,
    title: str,
    subtitle: str,
    footer: str,
) -> None:
    """Draw the shared header bar, title block, dividers, and footer.

    Args:
        draw: Target Pillow ``ImageDraw`` context.
        beat_tag: Kicker label shown in the top bar.
        title: Primary slide title.
        subtitle: Secondary subtitle below the title.
        footer: Evidence citation footer along the bottom edge.
    """
    draw.rectangle([0, 0, W, 6], fill=LIME)
    kicker = f"ATLAS RESEARCH / MONKEY ALIGNMENT   |   {beat_tag}"
    draw_fit_text(
        draw, (54, 26), kicker, W - 108, LIME,
        base_size=19, mono=True, bold=True,
    )
    draw_fit_text(
        draw, (54, 60), title, W - 108, INK,
        base_size=36, mono=False, bold=True,
    )
    draw_fit_text(
        draw, (54, 114), subtitle, W - 108, MUTED,
        base_size=22, mono=False, bold=False,
    )
    draw.line([(54, 154), (W - 54, 154)], fill=BORDER, width=2)
    draw.line([(54, H - 62), (W - 54, H - 62)], fill=BORDER, width=2)
    draw_fit_text(
        draw, (54, H - 44), footer, W - 108, MUTED,
        base_size=16, mono=True, bold=False,
    )


def draw_sphere(
    draw: ImageDraw.ImageDraw,
    langs: List[Dict[str, Any]],
    cx: float,
    cy: float,
    radius: float,
    rot_y: float,
    rot_x: float = 0.28,
    highlight_fam: str | None = None,
    label_codes: set[str] | None = None,
) -> None:
    """Render a 3D perspective projection of the 102-language unit sphere.

    Args:
        draw: Target Pillow ``ImageDraw`` context.
        langs: List of projected language dictionaries containing ``x``,
            ``y``, ``z``, ``code``, and ``family``.
        cx: Sphere center x-coordinate in pixels.
        cy: Sphere center y-coordinate in pixels.
        radius: Perspective radius scale factor in pixels.
        rot_y: Yaw rotation angle around the Y axis in radians.
        rot_x: Pitch tilt around the X axis in radians.
        highlight_fam: Optional macro-family name to highlight in full color.
        label_codes: Optional set of language codes to annotate on screen.
    """
    def proj(x: float, y: float, z: float) -> Tuple[float, float, float]:
        """Project a 3D unit-sphere point to 2D pixel coordinates and depth."""
        cy_a, sy_a = math.cos(rot_y), math.sin(rot_y)
        cx_a, sx_a = math.cos(rot_x), math.sin(rot_x)
        x1 = x * cy_a - z * sy_a
        z1 = x * sy_a + z * cy_a
        y2 = y * cx_a - z1 * sx_a
        z2 = y * sx_a + z1 * cx_a
        sc = radius * (2.5 / (3.3 - z2))
        return cx + x1 * sc, cy - y2 * sc, z2

    # Wireframe latitude and longitude graticule.
    for lat in (-60, -30, 0, 30, 60):
        rad = math.radians(lat)
        pts = [
            proj(
                math.cos(rad) * math.cos(math.radians(a)),
                math.sin(rad),
                math.cos(rad) * math.sin(math.radians(a)),
            )
            for a in range(0, 361, 15)
        ]
        for i in range(len(pts) - 1):
            draw.line(
                [(pts[i][0], pts[i][1]), (pts[i + 1][0], pts[i + 1][1])],
                fill=(44, 50, 54),
                width=1,
            )
    for lon in range(0, 180, 30):
        lr = math.radians(lon)
        pts = [
            proj(
                math.cos(math.radians(a)) * math.cos(lr),
                math.sin(math.radians(a)),
                math.cos(math.radians(a)) * math.sin(lr),
            )
            for a in range(0, 361, 15)
        ]
        for i in range(len(pts) - 1):
            draw.line(
                [(pts[i][0], pts[i][1]), (pts[i + 1][0], pts[i + 1][1])],
                fill=(44, 50, 54),
                width=1,
            )

    pts_l = []
    for lang in langs:
        px, py, pz = proj(lang["x"], lang["y"], lang["z"])
        pts_l.append((pz, px, py, lang))
    pts_l.sort(key=lambda item: item[0])

    for _, px, py, lang in pts_l:
        col = FAM_RGB.get(lang["family"], MUTED)
        is_hl = (highlight_fam is None) or (lang["family"] == highlight_fam)
        is_lbl = bool(label_codes and (lang["code"] in label_codes))
        r = 9 if is_lbl else (6.5 if is_hl else 3.5)
        if not is_hl:
            col = (72, 79, 84)
        draw.ellipse(
            [px - r, py - r, px + r, py + r],
            fill=col,
            outline=INK if is_lbl else None,
            width=2 if is_lbl else 1,
        )
        if is_lbl:
            draw.text(
                (px + 12, py - 10), lang["code"], fill=INK, font=F_MONO_SM
            )


def render_beat_0(
    t: float,
    phono: Dict[str, Any],
    flash: Dict[str, Any],
) -> Image.Image:
    """Render Beat 0/7 intro slide with rotating sphere and 4 metric cards.

    Args:
        t: Normalized loop phase in ``[0.0, 1.0)``.
        phono: Parsed ``platos-phonograph.json`` data.
        flash: Parsed ``platos-flashlight.json`` data.

    Returns:
        Rendered ``1440x1080`` RGB Pillow image.
    """
    _ = flash
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    draw_chrome(
        d,
        "INTRO (0/7)  PLATO'S FLASHLIGHT + PLATO'S PHONOGRAPH",
        "Frozen Speech Geometry to 102 Languages & Ancient Song",
        (
            "Rigid O(d) voiced-prosody alignment, spherical language "
            "families, and exact failure boundaries"
        ),
        (
            "Verification: Q_ambient max |Q^T Q - I|=5.52e-14 | FLEURS 102 "
            "langs (CC-BY-4.0) | Code: Apache-2.0 | YuE2 audio: CC-BY-NC-4.0"
        ),
    )
    d.rounded_rectangle(
        [54, 184, 730, 982], radius=12, fill=CARD2, outline=BORDER, width=2
    )
    d.text(
        (78, 204),
        "102 LIVING LANGUAGES (REAL FLEURS BIOMARKER SPHERE)",
        fill=LIME,
        font=F_MONO_B,
    )
    draw_sphere(
        d,
        phono["atlas_102"]["languages"],
        392,
        575,
        250,
        rot_y=t * 2.0 * math.pi,
        label_codes={
            "en_us", "nl_nl", "it_it", "is_is",
            "el_gr", "hi_in", "cmn_hans_cn",
        },
    )
    d.text(
        (78, 938),
        (
            "Within-family: 14.817 deg   |   Cross-family: 15.073 deg   |   "
            "816 clips"
        ),
        fill=MUTED,
        font=F_MONO_SM,
    )

    cards = [
        (
            "3-FAMILY SPEECH MOSAIC (NONSENSE CARRIERS)",
            "+0.7248 GPA",
            "Whisper-L8 + WavLM + Qwen-12Hz (0.00 text var, p=0.0042)",
            LIME,
        ),
        (
            "SPARSE SWITCH PULLBACK (0 B DONOR KEPT)",
            "17 / 17",
            "+0.9159 median (8,200 B/neuron vs linear +0.0843 Whisper)",
            CYAN,
        ),
        (
            "VERIFIED-LEDGER MUSIC SELECTION (BEST-OF-3)",
            "+16.24 pts",
            "58.90 -> 75.14 on 9 gated ballads (small-N SFT null -1.615)",
            GOLD,
        ),
        (
            "PRE-REGISTERED FALSIFICATION WALL",
            "EXACT SEAMS",
            "F0=0 shfsh p=0.1722 | 1-hop Text->TTS BOTH_NULL | M1-M6 FAIL",
            CORAL,
        ),
    ]
    for i, (hdr, big, desc, col) in enumerate(cards):
        y0 = 184 + i * 204
        d.rounded_rectangle(
            [760, y0, W - 54, y0 + 186],
            radius=12, fill=CARD, outline=BORDER, width=2,
        )
        d.rectangle([760, y0, 770, y0 + 186], fill=col)
        d.text((792, y0 + 18), hdr, fill=col, font=F_MONO_SM)
        d.text((792, y0 + 52), big, fill=INK, font=F_BIG)
        d.text((792, y0 + 114), desc, fill=MUTED, font=F_MONO_SM)
    return im


def render_beat_1(
    t: float,
    phono: Dict[str, Any],
    flash: Dict[str, Any],
) -> Image.Image:
    """Render Beat 1/7 showing voiced vs voiceless Stage 0 speech alignment.

    Args:
        t: Normalized loop phase in ``[0.0, 1.0)``.
        phono: Parsed ``platos-phonograph.json`` data.
        flash: Parsed ``platos-flashlight.json`` data.

    Returns:
        Rendered ``1440x1080`` RGB Pillow image.
    """
    _ = (phono, flash)
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    voiceless = t >= 0.55
    draw_chrome(
        d,
        "BEAT 1/7  PLATO'S FLASHLIGHT (STAGE 0 SPEECH MOSAIC)",
        "Remove Real Words: Three Speech Models Align on Pitch",
        (
            "Nonsense carriers eenah/zohzoh zero out text semantics "
            "(0.00e+00), then break at voiceless shfsh"
        ),
        (
            "Evidence: 04_speech_prosody_mosaic_stage0/results_summary.json "
            "| 100% contour LOO | max orth err 5.52e-14"
        ),
    )
    d.rounded_rectangle(
        [54, 184, 920, 982], radius=12, fill=CARD2, outline=BORDER, width=2
    )
    hdr_col = CORAL if voiceless else LIME
    if voiceless:
        hdr_txt = (
            "VOICELESS SEAM (shfsh, F0 = 0 Hz): RIGID ALIGNMENT COLLAPSES"
        )
    else:
        hdr_txt = (
            "VOICED CARRIERS (eenah / zohzoh): 3 FAMILIES LOCK VIA RIGID O(d)"
        )
    d.text((80, 206), hdr_txt, fill=hdr_col, font=F_MONO_B)

    phase = t * 4.0 * math.pi
    cols = [LIME, CYAN, GOLD]
    names = [
        "Whisper-small.en (L8)",
        "WavLM-base-plus-sv",
        "Qwen3-TTS-Tok-12Hz (L8)",
    ]
    for k in range(3):
        pts = []
        for x in range(0, 790, 8):
            ang = x / 790.0 * math.pi * 4.5 + phase
            if not voiceless:
                yv = (
                    math.sin(ang) * 140
                    + math.sin(ang * 2.0 + 0.4) * 45
                    + (k - 1) * 10
                )
            else:
                yv = (
                    math.sin(ang * (1.8 + k * 0.9) + k * 2.3) * 110
                    + math.cos(ang * (3.2 - k * 0.5)) * 55
                )
            pts.append((86 + x, 560 - yv))
        d.line(pts, fill=cols[k], width=5)
        d.rectangle([80 + k * 270, 912, 98 + k * 270, 930], fill=cols[k])
        d.text((106 + k * 270, 911), names[k], fill=INK, font=F_MONO_SM)

    d.rounded_rectangle(
        [948, 184, W - 54, 982],
        radius=12, fill=CARD, outline=hdr_col, width=3,
    )
    d.text((974, 212), "VERIFIED STAGE-0 RECEIPTS", fill=hdr_col, font=F_H2)
    rows = [
        ("Qwen3.5-4B text var", "0.00e+00", LIME),
        ("Unseen carrier r", "+0.3312 (p=0.0042)", LIME),
        ("Unseen seed r", "+0.8431 (p=0.0030)", LIME),
        ("Double-OOD r", "+0.3392 (p=0.0042)", LIME),
        ("Simultaneous-GPA", "+0.6423 / +0.7248", CYAN),
        ("Contour LOO acc", "100.0%", CYAN),
        ("Max |Q^T Q - I|", "5.52e-14", GOLD),
        ("Voiceless shfsh r", "+0.2105 (p=0.1722)", CORAL),
    ]
    for idx, (k, v, c) in enumerate(rows):
        yy = 276 + idx * 84
        d.text((974, yy), k, fill=MUTED, font=F_MONO_SM)
        d.text((974, yy + 24), v, fill=c, font=F_H2)
    return im


def render_beat_2(
    t: float,
    phono: Dict[str, Any],
    flash: Dict[str, Any],
) -> Image.Image:
    """Render Beat 2/7 pre-registered falsification wall bar chart.

    Args:
        t: Normalized loop phase in ``[0.0, 1.0)``.
        phono: Parsed ``platos-phonograph.json`` data.
        flash: Parsed ``platos-flashlight.json`` data.

    Returns:
        Rendered ``1440x1080`` RGB Pillow image.
    """
    _ = phono
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    draw_chrome(
        d,
        "BEAT 2/7  PRE-REGISTERED FALSIFICATION WALL",
        "We Tried to Break the Manifold. Here Are the Exact Walls.",
        (
            "Same-modality voiced speech aligns rigidly; cross-modal 1-hop "
            "text->TTS and global text banks fail"
        ),
        (
            "Evidence: Exp 04, 05, 06 (platos-key-swiglu-pullback) | "
            "Holm-Bonferroni corrected | 26,796 languages tested"
        ),
    )
    prog = ease(min(1.0, t * 2.2))
    items = flash["falsifications"]
    for i, it in enumerate(items):
        y = 196 + i * 126
        is_pass = it["status"] == "PASS"
        col = LIME if is_pass else CORAL
        d.rounded_rectangle(
            [54, y, W - 54, y + 108],
            radius=10, fill=CARD, outline=BORDER, width=2,
        )
        d.text((78, y + 14), it["test"], fill=INK, font=F_H2)
        d.text((78, y + 48), it["detail"], fill=MUTED, font=F_MONO_SM)
        bx, bw = 78, 860
        d.rectangle([bx, y + 78, bx + bw, y + 96], fill=CARD2)
        if it.get("metric", "r") == "r":
            bar_w = max(12, int(it["score"] * bw * prog))
            d.rectangle([bx, y + 78, bx + bar_w, y + 96], fill=col)
            lbl = f"r = {it['score']:.4f}  [{it['status']}]"
            d.text((960, y + 70), lbl, fill=col, font=F_MONO_B)
        else:
            d.rectangle(
                [bx, y + 78, bx + bw, y + 96],
                fill=(64, 34, 34), outline=CORAL, width=2,
            )
            gate_txt = (
                "SEPARATE HOLM GATE (NOT ON r AXIS): "
                f"p_holm = {it['score']:.4f} (gate < 0.05)"
            )
            d.text((bx + 14, y + 77), gate_txt, fill=CORAL, font=F_MONO_SM)
            lbl = f"p_holm={it['score']:.4f} [{it['status']}]"
            d.text((960, y + 70), lbl, fill=col, font=F_MONO_B)
    return im


def render_beat_3(
    t: float,
    phono: Dict[str, Any],
    flash: Dict[str, Any],
) -> Image.Image:
    """Render Beat 3/7 read-vs-write switch pullback and LPC collar chart.

    Args:
        t: Normalized loop phase in ``[0.0, 1.0)``.
        phono: Parsed ``platos-phonograph.json`` data.
        flash: Parsed ``platos-flashlight.json`` data.

    Returns:
        Rendered ``1440x1080`` RGB Pillow image.
    """
    _ = phono
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    draw_chrome(
        d,
        "BEAT 3/7  READ VS WRITE ASYMMETRY (0 B DONOR KEPT)",
        "8.2 KB SwiGLU Unlocks 17/17 Switches; 1980s LPC Pins Whisper",
        (
            "Frozen 0.6B -> 1.7B speech transfer: read side passes 17/17; "
            "write side isolates talker voiced prior"
        ),
        (
            "Evidence: Exp 01 v5 (896 unseen 12.5 Hz frames) + Exp 03 "
            "(Edit400 + Order-28 LPC + Tok12Hz)"
        ),
    )
    prog = ease(min(1.0, t * 2.0))
    d.rounded_rectangle(
        [54, 184, 830, 982], radius=12, fill=CARD2, outline=BORDER, width=2
    )
    d.text(
        (76, 202),
        "READ SIDE: 17/17 SPARSE SWITCHES (GRAY LINEAR -> LIME SWIGLU)",
        fill=LIME,
        font=F_MONO_SM,
    )
    switches = flash["sparse_switches_17"]
    for i, s in enumerate(switches):
        y = 240 + i * 42
        d.text(
            (76, y + 6),
            f"{s['id']:8s} {s['trait'][:13]:13s}",
            fill=MUTED,
            font=F_MONO_SM,
        )
        bx, bw = 315, 360
        d.rectangle([bx, y + 8, bx + bw, y + 26], fill=CARD)
        lin_w = max(3, int(s["r_linear"] * bw))
        sw_val = s["r_linear"] + (s["r_swiglu"] - s["r_linear"]) * prog
        sw_w = max(lin_w, int(sw_val * bw))
        d.rectangle([bx, y + 8, bx + lin_w, y + 26], fill=(108, 118, 124))
        d.rectangle([bx + lin_w, y + 8, bx + sw_w, y + 26], fill=LIME)
        d.text((688, y + 6), f"{s['r_swiglu']:.2f}", fill=INK, font=F_MONO_SM)

    d.rounded_rectangle(
        [858, 184, W - 54, 982], radius=12, fill=CARD, outline=BORDER, width=2
    )
    d.text((882, 204), "WRITE SIDE & 1980s LPC COLLAR", fill=CYAN, font=F_H2)
    wcols = [MUTED, CORAL, GOLD, LIME]
    for i, r in enumerate(flash["write_asymmetry"]):
        y = 258 + i * 176
        c = wcols[i]
        d.rounded_rectangle(
            [882, y, W - 78, y + 156],
            radius=10, fill=CARD2, outline=c, width=2,
        )
        d.text((902, y + 14), r["arm"], fill=c, font=F_MONO_B)
        mf = (
            "n/a"
            if r.get("max_family_wer") is None
            else f"{r['max_family_wer']:.4f}"
        )
        wer_txt = (
            f"{r['bytes']:,} B | overall={r['overall_wer']:.4f} | maxFam={mf}"
        )
        d.text((902, y + 48), wer_txt, fill=INK, font=F_MONO_SM)
        dur_txt = (
            f"Dur delta: +{r['dur_delta_s']:.2f}s   |   "
            f"RMS: {r['rms_ratio']:.3f}x"
        )
        d.text((902, y + 78), dur_txt, fill=MUTED, font=F_MONO_SM)
        wv = (
            "n/a"
            if r["whisper_voiced_pct"] is None
            else f"{r['whisper_voiced_pct']:.1f}% voiced"
        )
        d.text(
            (902, y + 110),
            f"Whisper: {wv}   |   {r['status']}",
            fill=c,
            font=F_MONO_SM,
        )
    return im


def render_beat_4(
    t: float,
    phono: Dict[str, Any],
    flash: Dict[str, Any],
) -> Image.Image:
    """Render Beat 4/7 showing the 102-language sphere and 3 audit studies.

    Args:
        t: Normalized loop phase in ``[0.0, 1.0)``.
        phono: Parsed ``platos-phonograph.json`` data.
        flash: Parsed ``platos-flashlight.json`` data.

    Returns:
        Rendered ``1440x1080`` RGB Pillow image.
    """
    _ = flash
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    draw_chrome(
        d,
        "BEAT 4/7  102 LANGUAGES + HUMAN FALSIFICATION LOOP",
        "From 3/10 Native Dutch Audit to 27 Ancient & Dialect Tracks",
        (
            "Barycenter blending gets timbre right but misses cadence; "
            "Apache-2.0 dual-stream LoRA restores rhythm"
        ),
        (
            "Evidence: Track 06v1 (3/10) -> 06v2 LoRA | Track 26 Livignasco "
            "(0s audio, 8/8 Romance LOO +4.949 deg) | Track 27 Etruscan"
        ),
    )
    d.rounded_rectangle(
        [54, 184, 730, 982], radius=12, fill=CARD2, outline=BORDER, width=2
    )
    d.text(
        (78, 204),
        "INDO-EUROPEAN & TYPOLOGICAL ANCHOR CLOUDS",
        fill=LIME,
        font=F_MONO_B,
    )
    draw_sphere(
        d,
        phono["atlas_102"]["languages"],
        392,
        575,
        245,
        rot_y=0.6 + t * 2.0 * math.pi,
        highlight_fam="Indo-European",
        label_codes={
            "nl_nl", "de_de", "it_it", "oc_fr",
            "fr_fr", "is_is", "el_gr", "hy_am",
        },
    )
    d.text(
        (78, 938),
        (
            "Highlighted: Indo-European anchors + typological stops "
            "(is_is, hy_am, el_gr)"
        ),
        fill=MUTED,
        font=F_MONO_SM,
    )

    cases = [
        (
            "1. HUMAN FALSIFICATION (TRACK 06 MIDDLE DUTCH)",
            "3/10 -> LoRA FIX",
            [
                "Bare barycenter: native Dutch/Flemish scored 3/10",
                "\"Talks like German, not Dutch. Dutch sings more.\"",
                "Fix: Apache-2.0 open-voice-bank dual-stream LoRA",
                "Result: regional cadence restored, 0 clipped samples",
            ],
            CORAL,
        ),
        (
            "2. ZERO-AUDIO LIVING DIALECT (TRACK 26 LIVIGNASCO)",
            "8/8 LOO +4.949 deg",
            [
                "0 seconds native Livignasco audio in training",
                "Triangulated Gallo-Italic (it+oc+fr+ca) vs Alpine (it+oc+de)",
                "Grounded in DELT Livigno/Trepalle proverbs (stua, nef, fok)",
                "Direct Stock Italian TTS trap control for native scoring",
            ],
            LIME,
        ),
        (
            "3. EXTINCT NON-IE ISOLATE (TRACK 27 ETRUSCAN)",
            "ZERO GENETIC CLAIM",
            [
                "Tyrsenian family has ZERO living descendants",
                "Genetic interpolation explicitly forbidden",
                "H_A Archaic (is+fi+hy) vs H_B Late Areal (el+hu+it)",
                "4 vowels /a,e,i,u/ (no /o/), voiceless aspirates, stress",
            ],
            CYAN,
        ),
    ]
    for i, (hdr, badge, lines, col) in enumerate(cases):
        y0 = 184 + i * 272
        d.rounded_rectangle(
            [760, y0, W - 54, y0 + 254],
            radius=12, fill=CARD, outline=col, width=2,
        )
        d.text((784, y0 + 16), hdr, fill=col, font=F_MONO_SM)
        d.text((784, y0 + 44), badge, fill=INK, font=F_H2)
        for j, ln in enumerate(lines):
            d.text(
                (784, y0 + 88 + j * 36),
                "- " + ln,
                fill=MUTED if j % 2 else INK,
                font=F_MONO_SM,
            )
    return im


def render_beat_5(
    t: float,
    phono: Dict[str, Any],
    flash: Dict[str, Any],
) -> Image.Image:
    """Render Beat 5/7 blind syllabary and Etruscan/Lemnian script results.

    Args:
        t: Normalized loop phase in ``[0.0, 1.0)``.
        phono: Parsed ``platos-phonograph.json`` data.
        flash: Parsed ``platos-flashlight.json`` data.

    Returns:
        Rendered ``1440x1080`` RGB Pillow image.
    """
    _ = flash
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    draw_chrome(
        d,
        "BEAT 5/7  BLIND SUBLEXICAL SCRIPT GEOMETRY (CPU, 3.2s)",
        "Zero Phonetics Given: Linear B, Linear A & Etruscan/Lemnian",
        (
            "Strip every sound value to opaque IDs: distributional geometry "
            "finds grids, syncope, and sister links"
        ),
        (
            "Evidence: Track 03 (track03_blind_script_probe.json) + "
            "Track 27 (track27_etruscan_text_manifold.json), 1,000-seed nulls"
        ),
    )
    prog = ease(min(1.0, t * 2.0))
    sc = phono["blind_scripts"]

    d.rounded_rectangle(
        [54, 184, 706, 982], radius=12, fill=CARD2, outline=BORDER, width=2
    )
    d.text(
        (78, 206),
        "TRACK 03: AEGEAN SYLLABARIES (OPAQUE IDs)",
        fill=LIME,
        font=F_H2,
    )
    aegean = [
        (
            "Linear B Kober triplets",
            sc["linear_b"]["kober_same_c_rate"],
            LIME,
            "71.43% (p=0.001)",
        ),
        (
            "Linear B null mean",
            sc["linear_b"]["kober_null_mean"],
            MUTED,
            "7.42% null",
        ),
        (
            "Linear A pos. conc.",
            sc["linear_a"]["pos_conc"],
            CYAN,
            "0.6276 (p=0.002)",
        ),
        (
            "Linear A alt. stems /10",
            sc["linear_a"]["alt_stems"] / 10.0,
            GOLD,
            "5 stems (p=0.004)",
        ),
    ]
    for i, (lbl, val, col, note) in enumerate(aegean):
        y = 274 + i * 130
        d.text((78, y), lbl, fill=INK, font=F_MONO_B)
        d.rectangle([78, y + 34, 676, y + 66], fill=CARD)
        bar_w = max(10, int(val * 598 * prog))
        d.rectangle([78, y + 34, 78 + bar_w, y + 66], fill=col)
        d.text((78, y + 74), note, fill=col, font=F_MONO_SM)
    d.rounded_rectangle(
        [78, 816, 676, 956], radius=8, fill=CARD, outline=GOLD, width=2
    )
    d.text(
        (96, 834),
        "HARD HONESTY BOUNDARY (LINEAR A):",
        fill=GOLD,
        font=F_MONO_B,
    )
    d.text(
        (96, 868),
        "NOT_KNOWABLE_FROM_DISTRIBUTIONAL_MANIFOLD_ALONE",
        fill=INK,
        font=F_MONO_SM,
    )
    d.text(
        (96, 902),
        "Spectral L2: Linear A <-> B = 0.00885 vs Cypriot 0.0237",
        fill=MUTED,
        font=F_MONO_SM,
    )

    d.rounded_rectangle(
        [734, 184, W - 54, 982], radius=12, fill=CARD, outline=BORDER, width=2
    )
    d.text(
        (758, 206),
        "TRACK 27: LEMNIAN STELE NEIGHBORS (2..3-GRAMS)",
        fill=CYAN,
        font=F_H2,
    )
    ns = sc["etruscan"]["lemnian_char23_neighbors"]
    for i, n in enumerate(ns):
        y = 266 + i * 94
        is_etr = n["corpus"].startswith("etruscan")
        col = LIME if is_etr else MUTED
        d.text((758, y), f"#{i + 1} {n['corpus']}", fill=col, font=F_MONO_B)
        d.rectangle([758, y + 32, W - 84, y + 60], fill=CARD2)
        bar_w = max(10, int((n["cosine"] / 0.5) * (W - 84 - 758) * prog))
        d.rectangle([758, y + 32, 758 + bar_w, y + 60], fill=col)
        d.text(
            (1170, y + 4),
            f"cos={n['cosine']:.4f}",
            fill=INK,
            font=F_MONO_SM,
        )

    d.rounded_rectangle(
        [758, 754, W - 84, 956], radius=8, fill=CARD2, outline=LIME, width=2
    )
    d.text(
        (776, 772),
        "ETRUSCAN BLIND RECEIPTS (ZERO TAGS):",
        fill=LIME,
        font=F_MONO_B,
    )
    etr = sc["etruscan"]
    d.text(
        (776, 806),
        (
            f"1A Morphology: Z = {etr['blind_morph_z']}  "
            f"(p = {etr['blind_morph_p']})"
        ),
        fill=INK,
        font=F_MONO_SM,
    )
    d.text(
        (776, 838),
        f"1B 5th-c. Syncope: vowel -{etr['syncope_vowel_drop']:.4f} (p=0.001)",
        fill=INK,
        font=F_MONO_SM,
    )
    d.text(
        (776, 870),
        "   Etruscan 'o' rate = 0.0000 vs Latin 0.0871, Greek 0.0998",
        fill=MUTED,
        font=F_MONO_SM,
    )
    d.text(
        (776, 902),
        (
            f"1C Confound caught: suffix p={etr['lemnian_suffix_p_confound']} "
            "(Lemnian 'o'=0.0855)"
        ),
        fill=CORAL,
        font=F_MONO_SM,
    )
    return im


def render_beat_6(
    t: float,
    phono: Dict[str, Any],
    flash: Dict[str, Any],
) -> Image.Image:
    """Render Beat 6/7 Verified-Ledger music gate vs small-N SFT comparison.

    Args:
        t: Normalized loop phase in ``[0.0, 1.0)``.
        phono: Parsed ``platos-phonograph.json`` data.
        flash: Parsed ``platos-flashlight.json`` data.

    Returns:
        Rendered ``1440x1080`` RGB Pillow image.
    """
    _ = flash
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    draw_chrome(
        d,
        "BEAT 6/7  VERIFIED-LEDGER MUSIC GATE VS SMALL-N SFT NULL",
        "Deterministic Gating Lifts Songs +16.24 pts; Small-N SFT Is Null",
        (
            "24-key Krumhansl chroma + BPM + ABC + zero-clipping beats naive "
            "small-N SFT LoRA honestly"
        ),
        (
            "Evidence: ab_eval_report.json (CC BY-NC 4.0 attributing "
            "m-a-p/YuE2-3B) | 8/8 valid ABC | 0 clipped samples"
        ),
    )
    prog = ease(min(1.0, t * 2.0))
    m = phono["verified_ledger_music"]

    d.rounded_rectangle(
        [54, 184, W - 54, 540], radius=12, fill=CARD2, outline=BORDER, width=2
    )
    d.text(
        (78, 202),
        "COMPOSITE VERIFIED-LEDGER SCORE (0 TO 100)",
        fill=LIME,
        font=F_H2,
    )
    summary = [
        (
            "Pass@1 Stock Harvest (12 ancient ballads)",
            m["harvest_mean_pass1"],
            MUTED,
        ),
        (
            "Inference Best-of-3 Selection (all 12)",
            m["harvest_bestof3_all12"],
            EMERALD,
        ),
        (
            "Inference Best-of-3 Selection (9 gated winners)",
            m["harvest_bestof3_gated9"],
            LIME,
        ),
        (
            "Held-Out Stock Baseline (8 unseen songs)",
            m["sft_lora_stock_mean"],
            BLUE,
        ),
        (
            "Held-Out Small-N SFT LoRA 1.0 (HONEST NULL)",
            m["sft_lora_scale10_mean"],
            CORAL,
        ),
        (
            "Held-Out Damped SFT LoRA 0.35 (HONEST NULL)",
            m["sft_lora_scale035_mean"],
            GOLD,
        ),
    ]
    for i, (lbl, val, col) in enumerate(summary):
        y = 248 + i * 46
        d.text((78, y + 6), lbl, fill=INK, font=F_MONO_SM)
        bx, bw = 610, 620
        d.rectangle([bx, y + 4, bx + bw, y + 30], fill=CARD)
        bar_w = int((val / 100.0) * bw * prog)
        d.rectangle([bx, y + 4, bx + bar_w, y + 30], fill=col)
        d.text((1248, y + 5), f"{val:.2f}", fill=col, font=F_MONO_B)

    d.rounded_rectangle(
        [54, 566, W - 54, 982], radius=12, fill=CARD, outline=BORDER, width=2
    )
    d.text(
        (78, 586),
        (
            "8 HELD-OUT A/B PAIRS (5W / 0T / 3L, MEDIAN +2.98, "
            "MEAN -1.615, BEST-OF-2 67.49)"
        ),
        fill=CYAN,
        font=F_MONO_B,
    )
    for i, p in enumerate(m["pairs"]):
        col_i = i % 2
        row_i = i // 2
        x0 = 78 + col_i * 660
        y0 = 632 + row_i * 84
        c = LIME if p["delta"] >= 0 else CORAL
        d.rounded_rectangle(
            [x0, y0, x0 + 630, y0 + 70],
            radius=8, fill=CARD2, outline=c, width=2,
        )
        pid = p["id"].replace("__seed", " s")[:34]
        d.text((x0 + 14, y0 + 10), pid, fill=INK, font=F_MONO_SM)
        d.text(
            (x0 + 14, y0 + 38),
            f"Stock {p['stock']:.2f} -> LoRA {p['lora']:.2f}",
            fill=MUTED,
            font=F_MONO_SM,
        )
        d.text(
            (x0 + 478, y0 + 22), f"{p['delta']:+.2f} pts", fill=c, font=F_H2
        )
    return im


def render_beat_7(
    t: float,
    phono: Dict[str, Any],
    flash: Dict[str, Any],
) -> Image.Image:
    """Render Beat 7/7 closing architecture and license-boundary summary.

    Args:
        t: Normalized loop phase in ``[0.0, 1.0)``.
        phono: Parsed ``platos-phonograph.json`` data.
        flash: Parsed ``platos-flashlight.json`` data.

    Returns:
        Rendered ``1440x1080`` RGB Pillow image.
    """
    _ = (phono, flash)
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    draw_chrome(
        d,
        "CLOSING (7/7)  OPEN LAB, CODE & LICENSE BOUNDARIES",
        "Plato's Flashlight & Plato's Phonograph: Open & Reproducible",
        (
            "Real geometric islands across speech, 102 languages, and "
            "ancient scripts with every null published"
        ),
        (
            "Code: github.com/Atlas3DSS/platos-phonograph (Apache-2.0) | "
            "Interactive Lab: monkeyalignment.com"
        ),
    )
    stages = [
        ("STAGE 1", "Speech O(d) Mosaic", "+0.7248 GPA / F0=0 break", LIME),
        ("STAGE 2", "102-Lang Sphere", "FLEURS PCA + LOO", CYAN),
        ("STAGE 3", "Dual-Stream LoRA", "3/10 Dutch -> fixed", EMERALD),
        ("STAGE 4", "Blind Scripts", "LinB / LinA / Etruscan", GOLD),
        ("STAGE 5", "Ledger Song & H3", "+16.24 / 1.675G decode", VIOLET),
    ]
    active_idx = int(t * len(stages)) % len(stages)
    for i, (snum, stitle, smet, col) in enumerate(stages):
        x0 = 54 + i * 270
        act = i == active_idx
        d.rounded_rectangle(
            [x0, 200, x0 + 252, 410],
            radius=12,
            fill=CARD if act else CARD2,
            outline=col if act else BORDER,
            width=4 if act else 2,
        )
        d.text((x0 + 16, 220), snum, fill=col, font=F_MONO_B)
        draw_fit_text(
            d, (x0 + 16, 260), stitle, 222, INK,
            base_size=21, mono=True, bold=True,
        )
        draw_fit_text(
            d, (x0 + 16, 312), smet, 222, MUTED,
            base_size=15, mono=True, bold=False,
        )
        if i < len(stages) - 1:
            d.line([(x0 + 252, 305), (x0 + 270, 305)], fill=LIME, width=4)

    d.rounded_rectangle(
        [54, 448, 706, 982], radius=12, fill=CARD, outline=LIME, width=3
    )
    d.text(
        (80, 474),
        "CODE & INTERACTIVE LABS (APACHE-2.0)",
        fill=LIME,
        font=F_H2,
    )
    left_lines = [
        "1. Atlas3DSS/platos-phonograph",
        "   Full 5-stage guide, pure-NumPy math, 8/8 tests",
        "2. Atlas3DSS/platos-key-swiglu-pullback",
        "   Speech mosaic, 17/17 switches, LPC collar, nulls",
        "3. Atlas3DSS/open-voice-bank",
        "   Free local voice preservation & pronunciation tool",
        "4. Atlas3DSS/ancient-script-and-voice-manifold-open-log",
        "   27 tracks: Old English, Dutch, Livignasco, Etruscan",
        "5. Monkey Alignment Interactive Lab Pages",
        "   Zero-CDN browser sphere, switch & script explorers",
    ]
    for i, ln in enumerate(left_lines):
        d.text(
            (80, 526 + i * 42),
            ln,
            fill=INK if i % 2 == 0 else MUTED,
            font=F_MONO_SM,
        )

    d.rounded_rectangle(
        [734, 448, W - 54, 982], radius=12, fill=CARD, outline=GOLD, width=3
    )
    d.text(
        (760, 474),
        "SUNG REELS & CINEMA (CC BY-NC 4.0 ISOLATED)",
        fill=GOLD,
        font=F_H2,
    )
    right_lines = [
        "Strictly isolated attributing m-a-p/YuE2-3B & YuE2-Vae:",
        "",
        "- Beowulf 4:05 Full 1080p H3 Cinema (22 Ref2VA shots)",
        "- Track 24 Full Ancient Fable Album (7 songs, 23:18)",
        "- Track 25 Ancient Indian Vedic & Sangam Hymns (17:08)",
        "- Track 26 Alpine Livignasco Folk Song (0s native audio)",
        "- Track 27 Etruscan Liber Linteus Ritual Chant",
        "- YuE2-3B Verified-Ledger A/B Pilot (8 held-out pairs)",
        "",
        "ALL AUDIO: SYNTHETIC & PLAUSIBLE ONLY (NOT HISTORICAL)",
    ]
    for i, ln in enumerate(right_lines):
        col = (
            CORAL
            if "ALL AUDIO" in ln
            else (INK if ln.startswith("-") else MUTED)
        )
        d.text((760, 526 + i * 42), ln, fill=col, font=F_MONO_SM)
    return im


TWEETS = [
    (
        "beat_0_intro",
        "Introducing Plato's Flashlight and Plato's Phonograph.\n\n"
        "Inspired by Plato's Key and @whyarethis's Platonic Manifold: "
        "independently trained speech models share rigid rotations for "
        "voiced prosody, even on nonsense words. Across 102 languages, "
        "living families settle on a sphere. Then we map where it breaks."
        "\n\nhttps://atlas3dss.github.io/platos-phonograph/",
    ),
    (
        "beat_1_nonsense_sphere",
        "(1/7) How does speech build a map without words?\n\n"
        "Remove real language completely (nonsense syllables eenah and "
        "zohzoh, exact 0.00 text variance). Three separate speech model "
        "families (Whisper, WavLM, Qwen 12Hz) lock together under one "
        "rigid rotation (p=0.0042, +0.7248 shared plane).\n\n"
        "Remove pitch on voiceless shfsh and the alignment drops cleanly "
        "(p=0.1722).",
    ),
    (
        "beat_2_falsification_wall",
        "(2/7) Is the manifold universal everywhere? We tried to break it."
        "\n\nUnder pre-registered kill gates:\n"
        "Speech talker 0.6B to 1.7B -> +0.9238 PASS\n"
        "3-family voiced prosody -> +0.7248 PASS\n"
        "Voiceless shfsh (F0=0) -> +0.2105 (p=0.1722) BREAK\n"
        "1-hop Text LLM to TTS -> +0.1407 BOTH_NULL\n"
        "Global text banks (26,796 langs) -> FAIL",
    ),
    (
        "beat_3_switches_write",
        "(3/7) Can one map read and steer frozen voice switches?\n\n"
        "We deleted the 0.6B donor completely (0 bytes kept).\n\n"
        "Read side: 8.2 KB per neuron SwiGLU pullback unlocks 17/17 "
        "sparse switches (+0.9200 Whispering vs +0.0843 linear).\n\n"
        "Write side: 61.4 KB heads fix naive 3.45 MB audio blowup "
        "(+7.80s down to +0.20s) while honestly failing Whispering "
        "(87.5% voiced), isolated to the talker LM via a 1980s LPC collar.",
    ),
    (
        "beat_4_102_langs_human_loop",
        "(4/7) Now turn the flashlight into a phonograph across 102 "
        "living languages.\n\n"
        "Living sister spheres beat out-of-family controls (8/8 Romance "
        "+4.949 deg). Bare anchor blending scored 3/10 from a native "
        "Dutch and Flemish ear (\"sounds German, Dutch sings more\").\n\n"
        "Adding an Apache-2.0 dual-stream LoRA restores regional cadence "
        "across 27 tracks, from zero-audio Alpine Livignasco to "
        "typological Etruscan.",
    ),
    (
        "beat_5_blind_scripts",
        "(5/7) What about ancient scripts with zero audio?\n\n"
        "Strip every sound value on CPU (3.2 seconds). Blind "
        "distributional geometry recovers Linear B Kober triplets "
        "(71.43%, p=0.001), detects stem alternation in undeciphered "
        "Linear A (p=0.004, strictly bounded NOT_KNOWABLE), measures "
        "5th-century BCE Etruscan vowel syncope (p=0.001), and links the "
        "Lemnos Stele to Archaic Etruscan (p=0.001) over Latin and Greek.",
    ),
    (
        "beat_6_verified_ledger_music",
        "(6/7) Can a deterministic music ledger guide sung ancient epics?"
        "\n\nScoring YuE2-3B takes on 24-key chroma, BPM, ABC validity, "
        "and zero clipping lifted 12 ancient ballads from 58.90 to 70.18 "
        "(+16.24 on gated winners).\n\n"
        "Honest null: training a small-N (n=9) SFT-only LoRA showed "
        "-1.615 single-shot mean (5W/0T/3L). Deterministic selection "
        "beats small-N SFT today.",
    ),
    (
        "beat_7_closing_open_lab",
        "(7/7) Our finding: frozen speech encoders, sparse prosody "
        "switches, living language families, and ancient scripts share "
        "real, testable geometric islands, and every failure boundary "
        "teaches as much as the hits.\n\n"
        "Full explanation, pure-NumPy Apache-2.0 code, interactive "
        "102-language sphere, and isolated CC BY-NC song reels:\n"
        "https://atlas3dss.github.io/platos-phonograph/",
    ),
]


def encode_frames(
    frames: List[Image.Image],
    mp4_path: pathlib.Path,
    gif_path: pathlib.Path,
) -> None:
    """Encode a list of RGB Pillow frames to H.264 MP4 and palette GIF.

    Args:
        frames: Ordered sequence of rendered animation frames.
        mp4_path: Destination filesystem path for the 1440x1080 MP4.
        gif_path: Destination filesystem path for the 960x720 GIF preview.

    Raises:
        subprocess.CalledProcessError: If any ``ffmpeg`` invocation fails.
    """
    ffm = shutil.which("ffmpeg") or "ffmpeg"
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        for i, im in enumerate(frames):
            im.save(tdir / f"f_{i:04d}.png")
        subprocess.run(
            [
                ffm, "-y", "-hide_banner", "-loglevel", "error",
                "-framerate", str(FPS), "-i", str(tdir / "f_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                "-movflags", "+faststart", str(mp4_path),
            ],
            check=True,
        )
        pal = tdir / "palette.png"
        subprocess.run(
            [
                ffm, "-y", "-hide_banner", "-loglevel", "error",
                "-framerate", str(FPS), "-i", str(tdir / "f_%04d.png"),
                "-vf", (
                    "scale=960:720:flags=lanczos,"
                    "palettegen=max_colors=128:stats_mode=diff"
                ),
                str(pal),
            ],
            check=True,
        )
        subprocess.run(
            [
                ffm, "-y", "-hide_banner", "-loglevel", "error",
                "-framerate", str(FPS), "-i", str(tdir / "f_%04d.png"),
                "-i", str(pal),
                "-lavfi", (
                    "scale=960:720:flags=lanczos[x];"
                    "[x][1:v]paletteuse=dither=bayer:bayer_scale=3"
                ),
                str(gif_path),
            ],
            check=True,
        )


def main() -> int:
    """Render all 8 walkthrough beats, QA contact sheet, and manifest.

    Returns:
        Process exit code (``0`` on success).
    """
    ap = argparse.ArgumentParser(
        description="Render 8 animated MP4/GIF beats from verified lab JSONs."
    )
    ap.add_argument(
        "--out-dir",
        default=str(ROOT.parent / "platos_phonograph_x_chain"),
        help="Destination directory for MP4, GIF, QA stills, and manifest.",
    )
    args = ap.parse_args()
    phono = json.loads(DATA_PHONO.read_text(encoding="utf-8"))
    flash = json.loads(DATA_FLASH.read_text(encoding="utf-8"))

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = out_dir / "qa_stills"
    qa_dir.mkdir(exist_ok=True)

    renderers = [
        render_beat_0,
        render_beat_1,
        render_beat_2,
        render_beat_3,
        render_beat_4,
        render_beat_5,
        render_beat_6,
        render_beat_7,
    ]

    tweet_blocks = []
    manifest = []
    for idx, ((stem, text), fn) in enumerate(zip(TWEETS, renderers)):
        frames = [fn(i / N_FRAMES, phono, flash) for i in range(N_FRAMES)]
        still = qa_dir / f"{stem}_still.png"
        frames[int(N_FRAMES * 0.65)].save(still)
        mp4_p = out_dir / f"{stem}.mp4"
        gif_p = out_dir / f"{stem}.gif"
        encode_frames(frames, mp4_p, gif_p)
        mp4_kb = round(mp4_p.stat().st_size / 1024.0, 1)
        gif_kb = round(gif_p.stat().st_size / 1024.0, 1)
        print(
            f"[X_BEAT_{idx}] {stem}: mp4={mp4_kb} KB gif={gif_kb} KB",
            flush=True,
        )
        tweet_blocks.append(f"[{stem}.mp4 | {stem}.gif]\n{text}\n")
        manifest.append({
            "index": idx,
            "stem": stem,
            "mp4_kb": mp4_kb,
            "gif_kb": gif_kb,
            "chars": len(text),
        })

    sheet = Image.new("RGB", (W * 2, H * 4), BG)
    for idx, (stem, _) in enumerate(TWEETS):
        st = Image.open(qa_dir / f"{stem}_still.png")
        sheet.paste(st, ((idx % 2) * W, (idx // 2) * H))
    sheet.resize((1440, 2160), Image.Resampling.LANCZOS).save(
        out_dir / "x_thread_qa_8x.png"
    )

    (out_dir / "tweets.txt").write_text(
        "\n".join(tweet_blocks), encoding="utf-8"
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[ALL_8_BEATS_DONE] out={out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
