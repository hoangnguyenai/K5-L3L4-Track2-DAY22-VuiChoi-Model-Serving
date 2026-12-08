"""Small SVG charts with no dependencies, so every step can save a figure you can paste into REPORT.md.

The charts carry their own light background, so they read the same on GitHub's light and dark themes.
"""
from __future__ import annotations

import math
from html import escape
from pathlib import Path

PALETTE = ["#2563eb", "#d97706", "#0f766e", "#c026d3", "#64748b", "#dc2626"]
INK, INK2, LINE, BG = "#1f2328", "#57606a", "#d8dee4", "#ffffff"
FONT = "font-family='ui-sans-serif,-apple-system,Segoe UI,Helvetica,Arial,sans-serif'"


def _nice(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    step = 10 ** math.floor(math.log10((hi - lo) / n))
    for m in (1, 2, 2.5, 5, 10):
        if (hi - lo) / (step * m) <= n:
            step *= m
            break
    t = math.floor(lo / step) * step
    out = []
    while t <= hi + step * 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def _fmt(v: float) -> str:
    return f"{v:,.0f}".replace(",", ".") if abs(v) >= 100 else (f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}".rstrip("0").rstrip("."))


def lines(path: str | Path, series: list[dict], title: str, xlabel: str, ylabel: str, hline: tuple[float, str] | None = None,
          marks: list[tuple[float, float, str]] | None = None, logx: bool = False, ymax: float | None = None,
          w: int = 760, h: int = 400) -> Path:
    """series: [{name, pts: [(x, y), ...], dash?}]  hline: (y, label)  marks: [(x, y, label)]"""
    L, R, T, B = 70, 170, 46, 52
    xs = [x for s in series for x, _ in s["pts"]] or [0, 1]
    ys = [y for s in series for _, y in s["pts"] if y is not None] or [0, 1]
    if hline:
        ys.append(hline[0])
    x0, x1 = min(xs), max(xs)
    if logx:
        x0, x1 = math.log10(x0), math.log10(x1)
    y1 = ymax if ymax is not None else max(ys) * 1.08
    yt = _nice(0, y1)
    y1 = max(yt[-1], y1)
    X = lambda x: L + ((math.log10(x) if logx else x) - x0) / ((x1 - x0) or 1) * (w - L - R)  # noqa: E731
    Y = lambda y: h - B - min(y, y1) / y1 * (h - T - B)  # noqa: E731
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {FONT} font-size='13'>",
         f"<rect width='{w}' height='{h}' rx='12' fill='{BG}' stroke='{LINE}'/>",
         f"<text x='{L}' y='28' font-size='15' font-weight='700' fill='{INK}'>{escape(title)}</text>"]
    for t in yt:
        o.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' stroke='{LINE}'/>"
                 f"<text x='{L - 8}' y='{Y(t) + 4:.1f}' text-anchor='end' fill='{INK2}'>{_fmt(t)}</text>")
    xt = sorted(set(xs)) if len(set(xs)) <= 12 else _nice(min(xs), max(xs), 8)
    for t in xt:
        o.append(f"<text x='{X(t):.1f}' y='{h - B + 18}' text-anchor='middle' fill='{INK2}'>{_fmt(t)}</text>")
    o.append(f"<text x='{(L + w - R) / 2}' y='{h - 12}' text-anchor='middle' fill='{INK2}'>{escape(xlabel)}</text>")
    o.append(f"<text transform='translate(18 {(T + h - B) / 2}) rotate(-90)' text-anchor='middle' fill='{INK2}'>{escape(ylabel)}</text>")
    if hline:
        o.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(hline[0]):.1f}' y2='{Y(hline[0]):.1f}' stroke='#dc2626' stroke-dasharray='6 5' stroke-width='1.6'/>"
                 f"<text x='{w - R - 4}' y='{Y(hline[0]) - 6:.1f}' text-anchor='end' fill='#dc2626' font-weight='600'>{escape(hline[1])}</text>")
    for i, s in enumerate(series):
        c = s.get("color") or PALETTE[i % len(PALETTE)]
        pts = []
        commands = []
        move = True
        for x, y in s["pts"]:
            if y is None:
                move = True
                continue
            x, y = X(x), Y(y)
            pts.append((x, y))
            commands.append(f"{'M' if move else 'L'}{x:.1f},{y:.1f}")
            move = False
        if not pts:
            continue
        d = " ".join(commands)
        dash = " stroke-dasharray='5 4'" if s.get("dash") else ""
        o.append(f"<path d='{d}' fill='none' stroke='{c}' stroke-width='2.4'{dash} stroke-linejoin='round'/>")
        o += [f"<circle cx='{px:.1f}' cy='{py:.1f}' r='3.4' fill='{c}'/>" for px, py in pts]
        ly = T + 14 + i * 22
        o.append(f"<line x1='{w - R + 16}' x2='{w - R + 38}' y1='{ly - 4}' y2='{ly - 4}' stroke='{c}' stroke-width='3'{dash}/>"
                 f"<text x='{w - R + 44}' y='{ly}' fill='{INK}'>{escape(s['name'])}</text>")
    for x, y, lab in marks or []:
        o.append(f"<circle cx='{X(x):.1f}' cy='{Y(y):.1f}' r='7' fill='none' stroke='{INK}' stroke-width='2'/>"
                 f"<text x='{X(x):.1f}' y='{Y(y) - 12:.1f}' text-anchor='middle' fill='{INK}' font-weight='600' font-size='12'>{escape(lab)}</text>")
    o.append("</svg>")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(o), encoding="utf-8")
    return p


def bars(path: str | Path, groups: list[str], series: list[dict], title: str, ylabel: str, w: int = 760, h: int = 360,
         fmt=_fmt) -> Path:
    """Grouped bars. series: [{name, vals: [v per group]}]"""
    L, R, T, B = 70, 170, 46, 46
    vmax = max((v for s in series for v in s["vals"] if v is not None), default=1) * 1.12
    yt = _nice(0, vmax)
    vmax = max(vmax, yt[-1])
    Y = lambda v: h - B - v / vmax * (h - T - B)  # noqa: E731
    gw = (w - L - R) / max(1, len(groups))
    bw = gw * 0.72 / max(1, len(series))
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {FONT} font-size='13'>",
         f"<rect width='{w}' height='{h}' rx='12' fill='{BG}' stroke='{LINE}'/>",
         f"<text x='{L}' y='28' font-size='15' font-weight='700' fill='{INK}'>{escape(title)}</text>"]
    for t in yt:
        o.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' stroke='{LINE}'/>"
                 f"<text x='{L - 8}' y='{Y(t) + 4:.1f}' text-anchor='end' fill='{INK2}'>{_fmt(t)}</text>")
    o.append(f"<text transform='translate(18 {(T + h - B) / 2}) rotate(-90)' text-anchor='middle' fill='{INK2}'>{escape(ylabel)}</text>")
    for gi, g in enumerate(groups):
        gx = L + gi * gw + gw * 0.14
        o.append(f"<text x='{L + gi * gw + gw / 2:.1f}' y='{h - B + 20}' text-anchor='middle' fill='{INK}'>{escape(g)}</text>")
        for si, s in enumerate(series):
            v = s["vals"][gi]
            if v is None:
                continue
            c = s.get("color") or PALETTE[si % len(PALETTE)]
            x = gx + si * bw
            o.append(f"<rect x='{x:.1f}' y='{Y(v):.1f}' width='{bw - 3:.1f}' height='{h - B - Y(v):.1f}' rx='3' fill='{c}'/>"
                     f"<text x='{x + (bw - 3) / 2:.1f}' y='{Y(v) - 5:.1f}' text-anchor='middle' fill='{INK}' font-size='12'>{fmt(v)}</text>")
    for si, s in enumerate(series):
        ly = T + 14 + si * 22
        c = s.get("color") or PALETTE[si % len(PALETTE)]
        o.append(f"<rect x='{w - R + 16}' y='{ly - 11}' width='14' height='14' rx='3' fill='{c}'/>"
                 f"<text x='{w - R + 38}' y='{ly}' fill='{INK}'>{escape(s['name'])}</text>")
    o.append("</svg>")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(o), encoding="utf-8")
    return p
