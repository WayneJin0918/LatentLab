"""Render 6 clean, minimalist figures for Post #02: Explore RL in Latent Space.

Follows the uncluttered editorial style of Blog #01 and Wenhao Chai's research posts:
  - Pure `#FFFFFF` canvas, 920px @ 2x DPR (1840px PNG) via Playwright + SVG
  - Local `Hanken Grotesk` + `JetBrains Mono` typography (`assets/fonts/`)
  - Plain standard ML terminology (no internal run IDs, suite codes, or cluttered badges)
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import List, Tuple

from PIL import Image
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
OUT_DIR = ASSETS_DIR / "rl_blog"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LET_OUT = Path("/pfs/echo_folder/weiyang/let/outputs")

FALLBACK_STEER = {
    "curves": {
        "coco": [
            {"N": 1, "sc_clip": 26.049, "oracle_clip": 26.049},
            {"N": 2, "sc_clip": 26.276, "oracle_clip": 27.119},
            {"N": 4, "sc_clip": 26.813, "oracle_clip": 28.178},
            {"N": 8, "sc_clip": 26.926, "oracle_clip": 29.131},
            {"N": 16, "sc_clip": 27.051, "oracle_clip": 29.601},
        ],
        "comp": [
            {"N": 1, "sc_clip": 26.047, "oracle_clip": 26.047, "sc_win_pct": 56.25},
            {"N": 2, "sc_clip": 26.842, "oracle_clip": 27.458, "sc_win_pct": 52.08},
            {"N": 4, "sc_clip": 27.485, "oracle_clip": 28.789, "sc_win_pct": 58.33},
            {"N": 8, "sc_clip": 27.736, "oracle_clip": 30.213, "sc_win_pct": 60.42},
            {"N": 16, "sc_clip": 28.439, "oracle_clip": 31.145, "sc_win_pct": 64.58},
        ],
    }
}


def _img_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _base_css(width: int = 920) -> str:
    hg = (FONTS_DIR / "HankenGrotesk.ttf").resolve().as_uri()
    jbm = (FONTS_DIR / "JetBrainsMono.ttf").resolve().as_uri()
    return f"""
    @font-face {{
      font-family: 'Hanken Grotesk';
      src: url('{hg}') format('truetype');
      font-weight: 100 900;
    }}
    @font-face {{
      font-family: 'JetBrains Mono';
      src: url('{jbm}') format('truetype');
      font-weight: 400 800;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: #FFFFFF;
      color: #202124;
      font-family: 'Hanken Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
      -webkit-font-smoothing: antialiased;
    }}
    .viz-card {{
      width: {width}px;
      background: #FFFFFF;
      padding: 24px 28px 20px 28px;
    }}
    .vh {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 10px;
    }}
    .vh h3 {{
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: #202124;
      line-height: 1.25;
    }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 16px;
      margin-bottom: 16px;
      font-size: 12.2px;
      color: #3C4043;
    }}
    .li {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-weight: 500;
    }}
    .sw {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; }}
    .ln {{ width: 15px; height: 0; border-top: 2.2px solid #202124; display: inline-block; }}
    .ln.dash {{ border-top-style: dashed; }}
    .ln.dot {{ border-top-style: dotted; }}
    svg {{ display: block; width: 100%; height: auto; overflow: visible; }}
    .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; }}
    .halo {{ paint-order: stroke; stroke: #FFFFFF; stroke-width: 3.5px; stroke-linejoin: round; }}
    .src-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-top: 1px solid #E8EAED;
      margin-top: 14px;
      padding-top: 9px;
      font-size: 11.8px;
      color: #5F6368;
    }}
    .src-row b {{ color: #202124; font-weight: 700; }}
    .cap {{
      margin-top: 6px;
      font-size: 12.4px;
      line-height: 1.5;
      color: #5F6368;
    }}
    """


def _rbar_v(x: float, base: float, top: float, w: float, r: float = 5.0) -> str:
    bh = max(0.0, base - top)
    if bh < 2.0:
        return f"M{x:.2f},{base:.2f} H{x + w:.2f} V{base - 2.0:.2f} H{x:.2f} Z"
    rr = min(r, bh / 2.0, w / 2.0)
    ty = base - bh
    return (
        f"M{x:.2f},{base:.2f} V{ty + rr:.2f} "
        f"a{rr:.2f},{rr:.2f} 0 0 1 {rr:.2f},-{rr:.2f} "
        f"H{x + w - rr:.2f} a{rr:.2f},{rr:.2f} 0 0 1 {rr:.2f},{rr:.2f} V{base:.2f} Z"
    )


def _rbar_h(x0: float, y: float, w: float, h: float, r: float = 4.5) -> str:
    ww = max(2.0, w)
    rr = min(r, ww / 2.0, h / 2.0)
    return (
        f"M{x0:.2f},{y:.2f} H{x0 + ww - rr:.2f} "
        f"a{rr:.2f},{rr:.2f} 0 0 1 {rr:.2f},{rr:.2f} "
        f"V{y + h - rr:.2f} a{rr:.2f},{rr:.2f} 0 0 1 -{rr:.2f},{rr:.2f} H{x0:.2f} Z"
    )


def _card(title: str, legend: str, body: str, src: str, cap: str, extra_css: str = "") -> str:
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{_base_css()}{extra_css}</style></head>
<body>
  <div class="viz-card" id="card">
    <div class="vh"><h3>{title}</h3></div>
    {legend}
    {body}
    <div class="src-row"><b>LatentLab</b><span>{src}</span></div>
    <p class="cap">{cap}</p>
  </div>
</body></html>"""


# ---------------------------------------------------------------------------
# Figure 1: Where Latent RL Helps vs. Token CoT (+ 7B Latency vs. Accuracy)
# ---------------------------------------------------------------------------
def build_fig1_html() -> str:
    W, H = 864, 294
    p: List[str] = []

    # Left: 4-task comparison (relative to Token CoT = 100%)
    p.append('<text x="0" y="15" font-size="13.5" font-weight="700" fill="#202124">Task comparison (relative to Token CoT = 100%)</text>')
    lx0, lx1, top, base = 36, 480, 46, 240

    def y1(v: float) -> float:
        return base - (base - top) * (v / 140.0)

    for tk in (50, 100, 125):
        yy = y1(tk)
        ref = tk == 100
        p.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx1}" y2="{yy:.1f}" stroke="{"#9AA0A6" if ref else "#ECEFF1"}" stroke-dasharray="{"5 5" if ref else ""}"/>')
        p.append(f'<text x="{lx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10.2" fill="#80868B" class="mono">{tk}%</text>')

    tasks = [
        ("Math", "Val acc", [64.3, 38.7, 27.0], ["64.3%", "38.7%", "27.0%"]),
        ("2D Vision", "OOD acc", [19.0, 21.3, 24.0], ["19.0%", "21.3%", "24.0%"]),
        ("COCO", "Test CIDEr", [99.7, 98.7, 101.3], ["99.7", "98.7", "101.3"]),
        ("7B QA", "OOD acc", [18.1, 18.4, 21.3], ["18.1%", "18.4%", "21.3%"]),
    ]
    cols = ["#BDC1C6", "#C96442", "#1A73E8"]
    gw = (lx1 - lx0) / 4.0
    bw, gap = 25.0, 6.0
    for gi, (nm, sub, raw, lbls) in enumerate(tasks):
        gcx = lx0 + gw * (gi + 0.5)
        sx = gcx - (3 * bw + 2 * gap) / 2.0
        for bi in range(3):
            rel = raw[bi] / raw[0] * 100.0
            bx, ty = sx + bi * (bw + gap), y1(rel)
            p.append(f'<path d="{_rbar_v(bx, base, ty, bw, 4.5)}" fill="{cols[bi]}"/>')
            y_off = -16.0 if (gi == 2 and bi == 1) else -6.0
            tcol = "#5F6368" if bi == 0 else cols[bi]
            p.append(f'<text x="{bx + bw / 2:.1f}" y="{ty + y_off:.1f}" text-anchor="middle" font-size="9.6" font-weight="700" fill="{tcol}" class="mono halo">{lbls[bi]}</text>')
        p.append(f'<text x="{gcx:.1f}" y="{base + 18}" text-anchor="middle" font-size="11.6" font-weight="700" fill="#202124">{nm}</text>')
        p.append(f'<text x="{gcx:.1f}" y="{base + 33}" text-anchor="middle" font-size="10.2" fill="#80868B">{sub}</text>')
    p.append(f'<line x1="{lx0}" y1="{base + 0.5:.1f}" x2="{lx1}" y2="{base + 0.5:.1f}" stroke="#DADCE0"/>')

    # Right: 7B Latency vs OOD accuracy
    rx0, rx1 = 556, 856
    p.append('<text x="520" y="15" font-size="13.5" font-weight="700" fill="#202124">7B General QA: latency vs. OOD accuracy</text>')

    def x2(ms: float) -> float:
        return rx0 + (rx1 - rx0) * (ms / 460.0)

    def y2(acc: float) -> float:
        return base - (base - top) * ((acc - 16.5) / 6.5)

    for tk in (17, 19, 21, 23):
        yy = y2(tk)
        p.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="#ECEFF1"/>')
        p.append(f'<text x="{rx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10.2" fill="#80868B" class="mono">{tk}%</text>')
    for ms in (0, 100, 200, 300, 400):
        xx = x2(ms)
        p.append(f'<text x="{xx:.1f}" y="{base + 18}" text-anchor="middle" font-size="10.2" fill="#80868B" class="mono">{ms}</text>')
    p.append(f'<text x="{(rx0 + rx1) / 2:.1f}" y="{base + 35}" text-anchor="middle" font-size="10.6" fill="#5F6368">Latency per prompt (ms, lower is better)</text>')
    p.append(f'<line x1="{rx0}" y1="{base + 0.5:.1f}" x2="{rx1}" y2="{base + 0.5:.1f}" stroke="#DADCE0"/>')

    p.append(f'<line x1="{x2(34.9):.1f}" y1="{y2(18.4):.1f}" x2="{x2(136.7):.1f}" y2="{y2(21.3):.1f}" stroke="#1A73E8" stroke-width="1.8" stroke-dasharray="5 4" opacity="0.7"/>')

    pts = [
        (34.9, 18.4, "#C96442", 6.8, "Direct (K=0)", "18.4% · 35 ms", 10, 18, "start"),
        (136.7, 21.3, "#1A73E8", 8.5, "Latent RL (K=4)", "21.3% · 137 ms (3.05× faster)", 14, -4, "start"),
        (417.0, 18.1, "#5F6368", 6.8, "Token CoT (24 tok)", "18.1% · 417 ms", -10, 18, "end"),
    ]
    for ms, acc, col, r, nm, sub, dx, dy, anc in pts:
        px, py = x2(ms), y2(acc)
        if col == "#1A73E8":
            p.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="13.5" fill="#1A73E8" opacity="0.14"/>')
        p.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}" stroke="#FFFFFF" stroke-width="2.2"/>')
        p.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anc}" font-size="11.2" font-weight="700" fill="{col}">{nm}</text>')
        p.append(f'<text x="{px + dx:.1f}" y="{py + dy + 14:.1f}" text-anchor="{anc}" font-size="9.8" fill="#5F6368" class="mono">{sub}</text>')

    svg = f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">{"".join(p)}</svg>'
    legend = """
    <div class="legend">
      <span class="li"><span class="sw" style="background:#BDC1C6"></span>Token CoT</span>
      <span class="li"><span class="sw" style="background:#C96442"></span>Direct RL (no thinking steps)</span>
      <span class="li"><span class="sw" style="background:#1A73E8"></span>On-manifold Latent RL (vMF simplex)</span>
    </div>"""
    return _card(
        title="Where Latent RL Helps vs. Token CoT",
        legend=legend,
        body=svg,
        src="1.4B &amp; 7B unified embedding models · Math, 2D Vision, COCO, General QA",
        cap="Figure 1. Token CoT still wins on exact symbolic math, while on-manifold latent thinking leads on 2D visual OOD, COCO captioning, and 7B general QA—reaching higher OOD accuracy at 3.05× lower latency than 24-token CoT.",
    )


# ---------------------------------------------------------------------------
# Figure 2: Latent Action Geometry & Component Ablations
# ---------------------------------------------------------------------------
def build_fig2_html() -> str:
    W, H = 864, 310
    p: List[str] = []

    # Left: Policy geometry (2D visual reasoning)
    p.append('<text x="0" y="15" font-size="13.5" font-weight="700" fill="#202124">Latent action space (2D visual reasoning)</text>')
    lx0, lx1, top_l, rh = 152, 404, 46, 40.0

    def xl(v: float) -> float:
        return lx0 + (lx1 - lx0) * (v / 50.0)

    for tk in (0, 20, 40):
        xx = xl(tk)
        p.append(f'<line x1="{xx:.1f}" y1="{top_l - 4}" x2="{xx:.1f}" y2="{top_l + 6 * rh - 8:.1f}" stroke="#ECEFF1"/>')
        p.append(f'<text x="{xx:.1f}" y="{top_l + 6 * rh + 10:.1f}" text-anchor="middle" font-size="10.2" fill="#80868B" class="mono">{tk}%</text>')

    geo = [
        ("vMF simplex (on-manifold)", 44.2, 24.0, True),
        ("Tangent Gaussian (mean KL)", 40.4, 19.7, False),
        ("Euclidean MSE", 39.6, 23.0, False),
        ("Isotropic noise (fixed σ)", 35.8, 17.3, False),
        ("Token CoT (24 tok)", 32.1, 19.0, False),
        ("Tangent (uncalibrated KL)", 22.3, 16.7, False),
    ]
    for i, (nm, val, ood, hi) in enumerate(geo):
        ry = top_l + i * rh
        p.append(f'<text x="{lx0 - 10}" y="{ry + 17:.1f}" text-anchor="end" font-size="11" font-weight="{"700" if hi else "500"}" fill="{"#1A73E8" if hi else "#202124"}">{nm}</text>')
        wv, wo = xl(val) - lx0, xl(ood) - lx0
        p.append(f'<path d="{_rbar_h(lx0, ry + 3, wv, 12.5, 3.5)}" fill="{"#1A73E8" if hi else "#93B8F5"}"/>')
        p.append(f'<path d="{_rbar_h(lx0, ry + 18, wo, 10.5, 3.5)}" fill="{"#1F9D55" if ood > 21.3 else "#A8DAB5"}"/>')
        p.append(f'<text x="{lx0 + wv + 6:.1f}" y="{ry + 12.5:.1f}" font-size="9.8" font-weight="700" fill="{"#1A73E8" if hi else "#3C4043"}" class="mono">{val:.1f}%</text>')
        p.append(f'<text x="{lx0 + wo + 6:.1f}" y="{ry + 26.5:.1f}" font-size="9.4" fill="{"#1F9D55" if ood > 21.3 else "#5F6368"}" class="mono">{ood:.1f}%</text>')

    # Right: Ablation (Val Pass@1 bars + Pass@8 line)
    p.append('<text x="480" y="15" font-size="13.5" font-weight="700" fill="#202124">Component ablation (vMF simplex)</text>')
    rx0, rx1, rtop, rbase = 510, 860, 52, 258

    def yr(v: float) -> float:
        return rbase - (rbase - rtop) * (v / 85.0)

    for tk in (0, 20, 40, 60, 80):
        yy = yr(tk)
        p.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="#ECEFF1"/>')
        p.append(f'<text x="{rx0 - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10.2" fill="#80868B" class="mono">{tk}%</text>')

    arms = [
        ("Full", 44.2, 70.6, "#1A73E8"),
        ("−Filter", 42.5, 64.2, "#669DF6"),
        ("−Distill", 41.9, 64.0, "#8AB4F8"),
        ("Ans only", 38.3, 61.9, "#C96442"),
        ("No KL", 28.1, 29.4, "#D93025"),
        ("Lat only", 23.3, 74.2, "#80868B"),
    ]
    slot, bw2 = (rx1 - rx0) / 6.0, 34.0
    pts = []
    for i, (lb, p1, p8, col) in enumerate(arms):
        cx = rx0 + slot * (i + 0.5)
        p.append(f'<path d="{_rbar_v(cx - bw2 / 2, rbase, yr(p1), bw2, 4.5)}" fill="{col}"/>')
        p.append(f'<text x="{cx:.1f}" y="{rbase - 10:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF" class="mono">{p1:.1f}</text>')
        p.append(f'<text x="{cx:.1f}" y="{rbase + 18}" text-anchor="middle" font-size="10.6" font-weight="{"700" if i in (0, 4) else "500"}" fill="{"#D93025" if i == 4 else "#202124"}">{lb}</text>')
        pts.append((cx, yr(p8), p8, i))
    p.append(f'<line x1="{rx0}" y1="{rbase + 0.5:.1f}" x2="{rx1}" y2="{rbase + 0.5:.1f}" stroke="#DADCE0"/>')

    d_str = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f},{y:.1f}" for k, (x, y, _, _) in enumerate(pts))
    p.append(f'<path d="{d_str}" fill="none" stroke="#202124" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round"/>')
    for x, y, p8, idx in pts:
        dcol = "#D93025" if idx == 4 else "#202124"
        p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{dcol}" stroke="#FFFFFF" stroke-width="1.8"/>')
        lbl_y = y - 16 if idx == 4 else y - 9
        p.append(f'<text x="{x:.1f}" y="{lbl_y:.1f}" text-anchor="middle" font-size="9.8" font-weight="700" fill="{dcol}" class="mono halo">{p8:.1f}%</text>')

    svg = f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">{"".join(p)}</svg>'
    legend = """
    <div class="legend">
      <span class="li"><span class="sw" style="background:#1A73E8"></span>Val Pass@1</span>
      <span class="li"><span class="sw" style="background:#1F9D55"></span>OOD Pass@1</span>
      <span class="li"><span class="sw" style="background:#D93025"></span>No KL (entropy collapse)</span>
      <span class="li"><span class="ln" style="border-top-color:#202124"></span>Val Pass@8</span>
    </div>"""
    return _card(
        title="How Action Geometry, KL Anchoring, and Joint Updates Matter",
        legend=legend,
        body=svg,
        src="2D visual reasoning (480 val / 300 OOD)",
        cap="Figure 2. Left: Sampling inside the pretrained vMF simplex outperforms off-manifold noise and token CoT. Right: Removing KL collapses Pass@8 from 70.6% to 29.4%, while updating only latent steps keeps Pass@8 high (74.2%) but stalls Pass@1 at 23.3%.",
    )


# ---------------------------------------------------------------------------
# Figure 3: Causal Check (Placebo Test) + Visual Attention Strips
# ---------------------------------------------------------------------------
def build_fig3_html() -> str:
    panels = [
        ("COCO Captioning", "Used causally (−3.8)", [101.3, 97.5, 98.1, 97.6], 92.0, 103.5, "#1F9D55"),
        ("2D Counting", "Used causally (−35%)", [78.3, 43.3, 43.3, 43.3], 25.0, 88.0, "#1A73E8"),
        ("3D CLEVR", "Attention sink (Rand=Full)", [31.0, 29.7, 30.3, 31.0], 25.0, 35.0, "#C96442"),
        ("Isotropic Noise", "Ignored (flat)", [36.0, 36.3, 36.5, 36.9], 30.0, 41.0, "#D93025"),
    ]
    cards = []
    for title, sub, vals, ymin, ymax, col in panels:
        cw, ch, top, base = 196, 118, 18, 94
        ps = []
        for frac in (0.5, 1.0):
            yy = base - (base - top) * frac
            ps.append(f'<line x1="6" y1="{yy:.1f}" x2="{cw - 6}" y2="{yy:.1f}" stroke="#F1F3F4"/>')
        bcols = [col, "#5F6368", "#9AA0A6", "#BDC1C6"]
        labs = ["Full", "K=0", "Zero", "Rand"]
        slot, bw = (cw - 14) / 4.0, 26.0
        for bi, (lb, v) in enumerate(zip(labs, vals)):
            cx = 7 + slot * (bi + 0.5)
            ty = base - (base - top) * max(0.05, (v - ymin) / (ymax - ymin))
            ps.append(f'<path d="{_rbar_v(cx - bw / 2, base, ty, bw, 4)}" fill="{bcols[bi]}"/>')
            ps.append(f'<text x="{cx:.1f}" y="{ty - 5:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{col if bi == 0 else "#3C4043"}" class="mono">{v:.1f}</text>')
            ps.append(f'<text x="{cx:.1f}" y="{base + 14}" text-anchor="middle" font-size="9.6" fill="{"#202124" if bi == 0 else "#5F6368"}">{lb}</text>')
        ps.append(f'<line x1="6" y1="{base + 0.5:.1f}" x2="{cw - 6}" y2="{base + 0.5:.1f}" stroke="#DADCE0"/>')
        cards.append(f"""
        <div class="ac">
          <div class="ac-t">{title}</div>
          <div class="ac-s" style="color:{col};">{sub}</div>
          <svg viewBox="0 0 {cw} {ch}" xmlns="http://www.w3.org/2000/svg">{"".join(ps)}</svg>
        </div>""")

    strips = [
        (_img_uri(OUT_DIR / "strip_coco_k4.png"), "#1F9D55", "COCO Photo (Causal)", "Focus shifts from surfers → surfboards → waves &amp; beach", ["Input", "z₁", "z₂", "z₃", "z₄"]),
        (_img_uri(OUT_DIR / "strip_maze_k8.png"), "#1A73E8", "2D Maze (Causal)", "Attention stays locked on start, walls, corridor, and goal", ["Input", "z₁", "z₂", "z₃", "z₄", "z₅", "z₆", "z₇", "z₈"]),
        (_img_uri(OUT_DIR / "strip_clevr_k8.png"), "#C96442", "3D CLEVR (Ignored / Sink)", "After z₂, attention drifts onto the empty gray border", ["Input", "z₁", "z₂", "z₃", "z₄", "z₅", "z₆", "z₇", "z₈"]),
    ]
    st_html = []
    for uri, col, head, desc, cols in strips:
        c_spans = "".join(f"<span>{c}</span>" for c in cols)
        st_html.append(f"""
        <div class="sb">
          <div class="sh"><span class="sd" style="background:{col};"></span><b>{head}</b> <span>— {desc}</span></div>
          <div class="sc mono" style="grid-template-columns:repeat({len(cols)},1fr);">{c_spans}</div>
          <img src="{uri}" alt="{head}" />
        </div>""")

    extra_css = """
    .ag { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }
    .ac { border: 1px solid #ECEFF1; border-radius: 10px; padding: 10px 10px 6px; }
    .ac-t { font-size: 12px; font-weight: 700; color: #202124; }
    .ac-s { font-size: 10.5px; font-weight: 600; margin: 2px 0 6px; }
    .swrap { display: flex; flex-direction: column; gap: 10px; }
    .sb { background: #FAFBFD; border: 1px solid #ECEFF1; border-radius: 10px; padding: 9px 11px; }
    .sh { display: flex; align-items: center; gap: 6px; font-size: 11.4px; color: #5F6368; margin-bottom: 5px; }
    .sh b { color: #202124; }
    .sd { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
    .sc { display: grid; text-align: center; font-size: 9.8px; color: #5F6368; margin-bottom: 3px; }
    .sb img { width: 100%; height: auto; display: block; border-radius: 6px; }
    """
    return _card(
        title="Checking Whether Latent Steps Are Actually Used",
        legend="",
        body=f'<div class="ag">{"".join(cards)}</div><div class="swrap">{"".join(st_html)}</div>',
        src="Ablating latents at inference (K=0 / Zero / Random) &amp; visual attention maps",
        cap="Figure 3. Replacing latent vectors with zeros or random vectors cleanly separates genuinely causal latent steps (COCO, 2D counting) from models that treat latents as attention sinks (3D CLEVR) or ignore them completely (isotropic noise).",
        extra_css=extra_css,
    )


# ---------------------------------------------------------------------------
# Figure 4: Serial Depth (K) vs. Parallel Sampling (N)
# ---------------------------------------------------------------------------
def build_fig4_html() -> str:
    steer_p = LET_OUT / "latent_rl_g3_t2i_v2/G3v2_steer_scaling_n1_16.json"
    steer_data = json.loads(steer_p.read_text()) if steer_p.exists() else FALLBACK_STEER
    coco_c, comp_c = steer_data["curves"]["coco"], steer_data["curves"]["comp"]

    W, H = 864, 304
    p: List[str] = []

    # Left: Serial Depth K
    p.append('<text x="0" y="15" font-size="13.5" font-weight="700" fill="#202124">Serial depth K (COCO Test CIDEr)</text>')
    lx0, lx1, top, base = 46, 408, 46, 240
    Ks = [0, 2, 4, 8, 12]
    cf = [98.7, 97.0, 101.3, 99.5, 98.2]
    cz = [98.7, 96.6, 98.1, 96.5, 96.1]

    def x1(k: int) -> float:
        return lx0 + (lx1 - lx0) * (k / 12.0)

    def y1(v: float) -> float:
        return base - (base - top) * ((v - 94.0) / 9.0)

    for tk in (94, 96, 98, 100, 102):
        yy = y1(tk)
        p.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx1}" y2="{yy:.1f}" stroke="#ECEFF1"/>')
        p.append(f'<text x="{lx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10.2" fill="#80868B" class="mono">{tk}</text>')

    at = " ".join(f"{x1(Ks[i]):.1f},{y1(cf[i]):.1f}" for i in range(1, 5))
    ab = " ".join(f"{x1(Ks[i]):.1f},{y1(cz[i]):.1f}" for i in range(4, 0, -1))
    p.append(f'<polygon points="{at} {ab}" fill="#1A73E8" opacity="0.10"/>')
    p.append(f'<path d="{" ".join(("M" if i == 1 else "L") + f"{x1(Ks[i]):.1f},{y1(cz[i]):.1f}" for i in range(1, 5))}" fill="none" stroke="#80868B" stroke-width="1.8" stroke-dasharray="5 4"/>')
    p.append(f'<path d="{" ".join(("M" if i == 0 else "L") + f"{x1(Ks[i]):.1f},{y1(cf[i]):.1f}" for i in range(5))}" fill="none" stroke="#1A73E8" stroke-width="2.6" stroke-linecap="round"/>')

    for i, k in enumerate(Ks):
        px, pyf, pyz = x1(k), y1(cf[i]), y1(cz[i])
        if k == 4:
            p.append(f'<circle cx="{px:.1f}" cy="{pyf:.1f}" r="11" fill="#1A73E8" opacity="0.14"/>')
        p.append(f'<circle cx="{px:.1f}" cy="{pyf:.1f}" r="{5.5 if k == 4 else 4.4}" fill="#1A73E8" stroke="#FFFFFF" stroke-width="1.8"/>')
        p.append(f'<text x="{px:.1f}" y="{pyf - (14 if k == 2 else 10):.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#1A73E8" class="mono halo">{cf[i]:.1f}</text>')
        if i > 0:
            p.append(f'<rect x="{px - 3.2:.1f}" y="{pyz - 3.2:.1f}" width="6.4" height="6.4" rx="1.5" fill="#80868B" stroke="#FFFFFF" stroke-width="1.4"/>')
        p.append(f'<text x="{px:.1f}" y="{base + 18}" text-anchor="middle" font-size="10.6" font-weight="{"700" if k == 4 else "500"}" fill="{"#1A73E8" if k == 4 else "#202124"}" class="mono">K={k}</text>')
    p.append(f'<text x="{(lx0 + lx1) / 2:.1f}" y="{base + 38}" text-anchor="middle" font-size="10.8" fill="#5F6368">Number of serial latent steps (peaks at K=4)</text>')
    p.append(f'<line x1="{lx0}" y1="{base + 0.5:.1f}" x2="{lx1}" y2="{base + 0.5:.1f}" stroke="#DADCE0"/>')

    # Right: Parallel Sampling N
    p.append('<text x="466" y="15" font-size="13.5" font-weight="700" fill="#202124">Parallel sampling N (Text-to-Image CLIPScore)</text>')
    rx0, rx1 = 504, 856
    Ns = [r["N"] for r in coco_c]
    comp_or = [r["oracle_clip"] for r in comp_c]
    comp_sc = [r["sc_clip"] for r in comp_c]
    coco_sc = [r["sc_clip"] for r in coco_c]

    def x2(n: int) -> float:
        return rx0 + (rx1 - rx0) * (math.log2(n) / 4.0)

    def y2(v: float) -> float:
        return base - (base - top) * ((v - 25.0) / 7.0)

    for tk in (25, 27, 29, 31):
        yy = y2(tk)
        p.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="#ECEFF1"/>')
        p.append(f'<text x="{rx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10.2" fill="#80868B" class="mono">{tk}</text>')

    def line(ys: List[float], col: str, w: float, dash: str = "") -> None:
        d = " ".join(f"{'M' if i == 0 else 'L'}{x2(Ns[i]):.1f},{y2(ys[i]):.1f}" for i in range(5))
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        p.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round"{ds}/>')

    line(comp_or, "#9AA0A6", 1.7, "3 4")
    line(comp_sc, "#1F9D55", 2.6)
    line(coco_sc, "#1A73E8", 2.4)

    for i, n in enumerate(Ns):
        px = x2(n)
        p.append(f'<circle cx="{px:.1f}" cy="{y2(comp_sc[i]):.1f}" r="4.5" fill="#1F9D55" stroke="#FFFFFF" stroke-width="1.7"/>')
        p.append(f'<rect x="{px - 3.5:.1f}" y="{y2(coco_sc[i]) - 3.5:.1f}" width="7" height="7" rx="1.5" fill="#1A73E8" stroke="#FFFFFF" stroke-width="1.5"/>')
        if n in (1, 4, 16):
            anc = "start" if n == 1 else ("end" if n == 16 else "middle")
            p.append(f'<text x="{px:.1f}" y="{y2(comp_sc[i]) - 10:.1f}" text-anchor="{anc}" font-size="9.8" font-weight="700" fill="#1F9D55" class="mono halo">{comp_sc[i]:.2f}</text>')
            if n > 1:
                p.append(f'<text x="{px:.1f}" y="{y2(coco_sc[i]) + 15:.1f}" text-anchor="{anc}" font-size="9.6" font-weight="700" fill="#1A73E8" class="mono halo">{coco_sc[i]:.2f}</text>')
        if n == 16:
            p.append(f'<text x="{px:.1f}" y="{y2(comp_or[i]) - 9:.1f}" text-anchor="end" font-size="9.6" fill="#5F6368" class="mono">Oracle {comp_or[i]:.2f}</text>')
        p.append(f'<text x="{px:.1f}" y="{base + 18}" text-anchor="middle" font-size="10.6" font-weight="{"700" if n == 16 else "500"}" fill="{"#1F9D55" if n == 16 else "#202124"}" class="mono">N={n}</text>')
    p.append(f'<text x="{(rx0 + rx1) / 2:.1f}" y="{base + 38}" text-anchor="middle" font-size="10.8" fill="#5F6368">Parallel candidates selected by self-consistency (no external RM)</text>')
    p.append(f'<line x1="{rx0}" y1="{base + 0.5:.1f}" x2="{rx1}" y2="{base + 0.5:.1f}" stroke="#DADCE0"/>')

    svg = f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">{"".join(p)}</svg>'
    legend = """
    <div class="legend">
      <span class="li"><span class="sw" style="background:#1A73E8"></span>Full latent / COCO CLIP</span>
      <span class="li"><span class="sw" style="background:#1F9D55"></span>Compositional CLIP (self-scored)</span>
      <span class="li"><span class="ln dash" style="border-top-color:#80868B"></span>Zero-latent baseline</span>
      <span class="li"><span class="ln dot" style="border-top-color:#9AA0A6"></span>Oracle CLIP upper bound</span>
    </div>"""
    return _card(
        title="Scaling Latent Compute: Serial Depth vs. Parallel Search",
        legend=legend,
        body=svg,
        src="COCO Test (n=400) &amp; Text-to-Image generation",
        cap="Figure 4. Adding more serial latent steps peaks around K=4 and then drifts, whereas sampling more parallel latent candidates (N=1→16) and scoring them with the model's own image-to-text likelihood scales smoothly without an external reward model.",
    )


# ---------------------------------------------------------------------------
# Figure 5: Text-to-Image Visual Pairs + Method Comparison
# ---------------------------------------------------------------------------
def build_fig5_html() -> str:
    pairs = [
        ("t2i_pair_bird_clock.png", "“A white bird to the left of a black clock”"),
        ("t2i_pair_clock_horse.png", "“A black clock and a white horse”"),
        ("t2i_pair_vase_bike.png", "“A black vase in front of a bicycle”"),
        ("t2i_pair_car_cup.png", "“An orange car to the left of a red cup”"),
    ]
    cards = []
    for fname, prompt in pairs:
        cards.append(f"""
        <div class="tc">
          <div class="tw"><img src="{_img_uri(OUT_DIR / fname)}" alt="{prompt}" /><span class="tl">Base</span><span class="tr">Search (N=8)</span><div class="tm"></div></div>
          <div class="tp">{prompt}</div>
        </div>""")

    rw, rh = 376, 290
    p = ['<text x="0" y="15" font-size="13.5" font-weight="700" fill="#202124">Compositional win-rate (%)</text>']
    bx0, bx1, top_b, rh_b = 132, 336, 44, 38.0

    def xb(v: float) -> float:
        return bx0 + (bx1 - bx0) * ((v - 40.0) / 40.0)

    for tk in (40, 50, 60, 70, 80):
        xx = xb(tk)
        p.append(f'<line x1="{xx:.1f}" y1="{top_b - 4}" x2="{xx:.1f}" y2="{top_b + 6 * rh_b - 8:.1f}" stroke="#ECEFF1"/>')
        p.append(f'<text x="{xx:.1f}" y="{top_b + 6 * rh_b + 10:.1f}" text-anchor="middle" font-size="10" fill="#80868B" class="mono">{tk}%</text>')

    rows = [
        ("Self-scored search (N=8)", 72.9, "#1F9D55", True),
        ("Joint backbone + flow RL", 68.8, "#1A73E8", True),
        ("Flow RL (self-scored)", 60.4, "#669DF6", False),
        ("Backbone RL only", 58.3, "#93B8F5", False),
        ("Flow RL (CLIP)", 56.2, "#C96442", False),
        ("Base model", 56.2, "#BDC1C6", False),
    ]
    for i, (nm, win, col, hi) in enumerate(rows):
        ry = top_b + i * rh_b
        p.append(f'<text x="{bx0 - 8}" y="{ry + 16:.1f}" text-anchor="end" font-size="11" font-weight="{"700" if hi else "500"}" fill="{"#202124" if hi else "#5F6368"}">{nm}</text>')
        w = xb(win) - bx0
        p.append(f'<path d="{_rbar_h(bx0, ry + 4, w, 17, 4)}" fill="{col}"/>')
        p.append(f'<text x="{bx0 + w + 6:.1f}" y="{ry + 16:.1f}" font-size="10.2" font-weight="700" fill="{"#5F6368" if col == "#BDC1C6" else col}" class="mono">{win:.1f}%</text>')

    extra_css = """
    .f5 { display: grid; grid-template-columns: 1.2fr 1fr; gap: 20px; align-items: start; }
    .pt { font-size: 13.5px; font-weight: 700; color: #202124; margin-bottom: 10px; }
    .tg { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .tc { border: 1px solid #ECEFF1; border-radius: 9px; padding: 6px; background: #FAFBFD; }
    .tw { position: relative; border-radius: 6px; overflow: hidden; }
    .tw img { width: 100%; height: auto; display: block; }
    .tm { position: absolute; top: 0; bottom: 0; left: 50%; width: 1.5px; background: rgba(255,255,255,0.85); }
    .tl, .tr { position: absolute; top: 5px; font-size: 8.8px; font-weight: 700; padding: 1.5px 6px; border-radius: 999px; font-family: 'JetBrains Mono', monospace; }
    .tl { left: 5px; background: rgba(32,33,36,0.75); color: #FFF; }
    .tr { right: 5px; background: rgba(31,157,85,0.92); color: #FFF; }
    .tp { font-size: 10.4px; font-weight: 600; color: #3C4043; margin-top: 5px; line-height: 1.3; }
    """
    body = f'<div class="f5"><div><div class="pt">Base vs. self-scored latent search (N=8)</div><div class="tg">{"".join(cards)}</div></div><div><svg viewBox="0 0 {rw} {rh}" xmlns="http://www.w3.org/2000/svg">{"".join(p)}</svg></div></div>'
    return _card(
        title="Text-to-Image: Joint Training vs. Self-Scored Test-Time Search",
        legend="",
        body=body,
        src="1.4B unified text-to-image model · 48 compositional prompts",
        cap="Figure 5. Left: Test-time search in latent space (using the model's own image-to-text likelihood, no external reward model) recovers dropped objects and spatial order. Right: Updating backbone and flow head jointly outperforms updating either alone.",
        extra_css=extra_css,
    )


# ---------------------------------------------------------------------------
# Figure 6: World-Model RL Calibration & 3D Robotics
# ---------------------------------------------------------------------------
def build_fig6_html() -> str:
    v18 = json.loads((REPO_ROOT / "benchmarks/v18_common_mode_dyna_ablation.json").read_text())
    agg = v18["summary"]
    keys = ["sft_init", "shared_trunk_pessimism", "independent_multi_trunk", "multi_trunk_online_dyna"]
    dyna = [
        ("SFT init", agg[keys[0]]["trap_exploit_pct_mean"], agg[keys[0]]["trap_exploit_pct_std"], "#BDC1C6"),
        ("Shared-trunk\npessimism", agg[keys[1]]["trap_exploit_pct_mean"], agg[keys[1]]["trap_exploit_pct_std"], "#D93025"),
        ("Independent\nensembles", agg[keys[2]]["trap_exploit_pct_mean"], agg[keys[2]]["trap_exploit_pct_std"], "#C96442"),
        ("Ensembles +\nonline calib.", agg[keys[3]]["trap_exploit_pct_mean"], agg[keys[3]]["trap_exploit_pct_std"], "#1F9D55"),
    ]

    W, H = 864, 304
    p: List[str] = []

    # Left: World-model trap exploitation
    p.append('<text x="0" y="15" font-size="13.5" font-weight="700" fill="#202124">World-model reward hacking rate (%, lower is better)</text>')
    lx0, lx1, top, base = 42, 384, 48, 240

    def y1(v: float) -> float:
        return base - (base - top) * (v / 105.0)

    for tk in (0, 25, 50, 75, 100):
        yy = y1(tk)
        p.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx1}" y2="{yy:.1f}" stroke="#ECEFF1"/>')
        p.append(f'<text x="{lx0 - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10.2" fill="#80868B" class="mono">{tk}%</text>')

    slot, bw = (lx1 - lx0) / 4.0, 44.0
    for i, (lb, tr, sd, col) in enumerate(dyna):
        cx = lx0 + slot * (i + 0.5)
        if tr > 0.5:
            p.append(f'<path d="{_rbar_v(cx - bw / 2, base, y1(tr), bw, 5)}" fill="{col}"/>')
            hi, lo = y1(min(104.0, tr + sd)), y1(max(0.0, tr - sd))
            p.append(f'<line x1="{cx:.1f}" y1="{hi:.1f}" x2="{cx:.1f}" y2="{lo:.1f}" stroke="#202124" stroke-width="1.4"/>')
            p.append(f'<text x="{cx:.1f}" y="{hi - 7:.1f}" text-anchor="middle" font-size="10.2" font-weight="700" fill="{col}" class="mono">{tr:.1f}%</text>')
        else:
            p.append(f'<rect x="{cx - bw / 2:.1f}" y="{base - 3.5:.1f}" width="{bw:.1f}" height="3.5" rx="1.7" fill="{col}"/>')
            p.append(f'<text x="{cx:.1f}" y="{base - 11:.1f}" text-anchor="middle" font-size="10.4" font-weight="700" fill="{"#1F9D55" if i == 3 else "#5F6368"}" class="mono">0.0%</text>')
        for li, line_txt in enumerate(lb.split("\n")):
            p.append(f'<text x="{cx:.1f}" y="{base + 18 + li * 14}" text-anchor="middle" font-size="10.6" font-weight="{"700" if i == 3 else "500"}" fill="{"#1F9D55" if i == 3 else "#202124"}">{line_txt}</text>')
    p.append(f'<line x1="{lx0}" y1="{base + 0.5:.1f}" x2="{lx1}" y2="{base + 0.5:.1f}" stroke="#DADCE0"/>')

    # Right: 3D Robotics
    p.append('<text x="430" y="15" font-size="13.5" font-weight="700" fill="#202124">3D manipulation success rate (10 tasks, 3 seeds)</text>')
    rx0, rx1, top_r, rh = 582, 824, 46, 33.5

    def xr(v: float) -> float:
        return rx0 + (rx1 - rx0) * (v / 50.0)

    for tk in (0, 20, 40):
        xx = xr(tk)
        p.append(f'<line x1="{xx:.1f}" y1="{top_r - 4}" x2="{xx:.1f}" y2="{top_r + 7 * rh - 6:.1f}" stroke="#ECEFF1"/>')
        p.append(f'<text x="{xx:.1f}" y="{top_r + 7 * rh + 10:.1f}" text-anchor="middle" font-size="10" fill="#80868B" class="mono">{tk}%</text>')

    robo = [
        ("LeWAM + noise steering", 45.2, 37.9, True),
        ("Flow-Diffusion (8-step)", 43.9, 33.3, False),
        ("LeWAM (direct flow)", 42.8, 32.1, False),
        ("DINO-WM (frozen)", 40.3, 33.3, False),
        ("LeWM (SIGReg)", 34.8, 32.5, False),
        ("GRU-JEPA", 25.4, 24.6, False),
        ("TD-MPC2", 14.3, 10.4, False),
    ]
    for i, (nm, sr, ood, hi) in enumerate(robo):
        ry = top_r + i * rh
        p.append(f'<text x="{rx0 - 10}" y="{ry + 16:.1f}" text-anchor="end" font-size="11" font-weight="{"700" if hi else "500"}" fill="{"#1A73E8" if hi else "#202124"}">{nm}</text>')
        ws, wo = xr(sr) - rx0, xr(ood) - rx0
        p.append(f'<path d="{_rbar_h(rx0, ry + 2, ws, 11, 3)}" fill="{"#1A73E8" if hi else "#93B8F5"}"/>')
        p.append(f'<path d="{_rbar_h(rx0, ry + 15, wo, 9.5, 3)}" fill="{"#1F9D55" if hi else "#A8DAB5"}"/>')
        p.append(f'<text x="{rx0 + ws + 6:.1f}" y="{ry + 11:.1f}" font-size="9.6" font-weight="700" fill="{"#1A73E8" if hi else "#3C4043"}" class="mono">{sr:.1f}%</text>')
        p.append(f'<text x="{rx0 + wo + 6:.1f}" y="{ry + 23.5:.1f}" font-size="9.2" fill="{"#1F9D55" if hi else "#5F6368"}" class="mono">{ood:.1f}%</text>')

    svg = f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">{"".join(p)}</svg>'
    legend = """
    <div class="legend">
      <span class="li"><span class="sw" style="background:#D93025"></span>Shared-trunk bias</span>
      <span class="li"><span class="sw" style="background:#1A73E8"></span>3D robotics overall SR</span>
      <span class="li"><span class="sw" style="background:#1F9D55"></span>Online calibration / Robotics OOD</span>
    </div>"""
    return _card(
        title="Learned World Models &amp; 3D Robotics: Grounding Latent Search",
        legend=legend,
        body=svg,
        src="3-seed world-model trap ablation &amp; 10-task MuJoCo robotics benchmark",
        cap="Figure 6. Left: Ensembles sharing one encoder still fall into OOD reward traps (82.6%); independent encoders plus brief online calibration eliminate traps (0.0%). Right: Test-time steering in latent noise space also lifts 3D robotic manipulation (+5.8% OOD).",
    )


def main() -> None:
    specs: List[Tuple[str, str]] = [
        ("fig_rl_01_latent_vs_standard.png", build_fig1_html()),
        ("fig_rl_02_geometry_and_attribution.png", build_fig2_html()),
        ("fig_rl_03_four_hidden_regimes_audit.png", build_fig3_html()),
        ("fig_rl_04_serial_vs_parallel_scaling.png", build_fig4_html()),
        ("fig_rl_05_t2i_latent_steer_showcase.png", build_fig5_html()),
        ("fig_rl_06_world_model_dyna_and_robo.png", build_fig6_html()),
    ]
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1000, "height": 1500}, device_scale_factor=2)
        for fname, html in specs:
            page.set_content(html, wait_until="networkidle")
            page.evaluate("document.fonts.ready")
            page.locator("#card").screenshot(path=str(OUT_DIR / fname))
        browser.close()

    print(f"Rendered 6 simplified figures -> {OUT_DIR}")
    for fname, _ in specs:
        p = OUT_DIR / fname
        im = Image.open(p)
        print(f"  {p.name:44s} {im.size[0]}x{im.size[1]} ({p.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
