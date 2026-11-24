"""Static SVG charts for ``presentation/`` -- standard library only.

Palette: the validated reference categorical order (blue, orange, aqua; at most three
series per chart so every pair stays colour-blind distinguishable), neutral gray for
baselines, a light surface so the files drop straight onto slides. Bars are at most 24px
thick with a 4px rounded data end; lines are 2px with ringed markers; every mark carries
a ``<title>`` so hovering in a browser shows its value; values are direct-labelled.
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e0"
NEUTRAL = "#a3a29b"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
FONT = "font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif"


def _svg(width: int, height: int, body: List[str], title: str, subtitle: str) -> str:
    head = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
        'role="img" aria-label="%s" style="%s">' % (width, height, width, height, escape(title), FONT),
        '<rect width="100%%" height="100%%" fill="%s"/>' % SURFACE,
        '<text x="24" y="34" font-size="18" font-weight="600" fill="%s">%s</text>' % (INK, escape(title)),
        '<text x="24" y="56" font-size="13" fill="%s">%s</text>' % (INK_2, escape(subtitle)),
    ]
    return "\n".join(head + body + ["</svg>"]) + "\n"


def _hbar_path(x0: float, y: float, x1: float, h: float, r: float = 4.0) -> str:
    """Bar from the baseline at ``x0``: square there, 4px rounded at the data end."""
    w = x1 - x0
    if w <= 0:
        return ""
    r = min(r, w, h / 2)
    return ("M%.1f,%.1f H%.1f Q%.1f,%.1f %.1f,%.1f V%.1f Q%.1f,%.1f %.1f,%.1f H%.1f Z" % (
        x0, y, x1 - r, x1, y, x1, y + r, y + h - r, x1, y + h, x1 - r, y + h, x0))


def _ticks(hi: float, n: int = 5) -> List[float]:
    """Round tick values from zero to just past ``hi``."""
    if hi <= 0:
        return [0.0]
    raw = hi / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [i * step for i in range(math.ceil(hi / step - 1e-9) + 1)]


def bar_chart(
    path: Path, title: str, subtitle: str, labels: Sequence[str],
    series: Dict[str, Sequence[float]], fmt: str = "{:,.0f}",
    highlight: Optional[int] = None, unit: str = "", tick_fmt: Optional[str] = None,
) -> None:
    """Horizontal bars; one group per label, one bar per series (at most three)."""
    names = list(series)[:3]
    n_bars = len(names)
    bar_h, gap = 20, 4
    group_h = n_bars * bar_h + (n_bars - 1) * gap + 18
    left, right, top = 300, 120, 88 + (24 if n_bars > 1 else 0)
    width = 960
    height = top + group_h * len(labels) + 40
    hi = max(max(v) for v in series.values()) or 1.0
    ticks = _ticks(hi)
    scale = (width - left - right) / max(ticks[-1], hi)
    body: List[str] = []
    if n_bars > 1:
        x = left
        for k, name in enumerate(names):
            body.append('<rect x="%d" y="70" width="12" height="12" rx="2" fill="%s"/>' % (x, SERIES[k]))
            body.append('<text x="%d" y="81" font-size="13" fill="%s">%s</text>' % (x + 18, INK_2, escape(name)))
            x += 30 + 8 * len(name)
    for t in ticks:
        x = left + t * scale
        body.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1"/>' % (
            x, top - 6, x, height - 34, GRID))
        body.append('<text x="%.1f" y="%d" font-size="12" fill="%s" text-anchor="middle">%s</text>' % (
            x, height - 16, INK_2, escape((tick_fmt or fmt).format(t))))
    for g, label in enumerate(labels):
        y0 = top + g * group_h
        weight = "600" if g == highlight else "400"
        body.append('<text x="%d" y="%.1f" font-size="13" font-weight="%s" fill="%s" text-anchor="end">%s</text>' % (
            left - 12, y0 + (n_bars * bar_h + (n_bars - 1) * gap) / 2 + 4, weight, INK, escape(label)))
        for k, name in enumerate(names):
            v = series[name][g]
            y = y0 + k * (bar_h + gap)
            if n_bars == 1:
                color = SERIES[0] if g == highlight else NEUTRAL
            else:
                color = SERIES[k]
            d = _hbar_path(left, y, left + v * scale, bar_h)
            if d:
                body.append('<path d="%s" fill="%s"><title>%s - %s: %s%s</title></path>' % (
                    d, color, escape(label), escape(name), escape(fmt.format(v)), escape(unit)))
            body.append('<text x="%.1f" y="%.1f" font-size="12" fill="%s">%s%s</text>' % (
                left + v * scale + 6, y + bar_h / 2 + 4, INK, escape(fmt.format(v)), escape(unit)))
    body.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="1"/>' % (
        left, top - 6, left, height - 34, INK_2))
    path.write_text(_svg(width, height, body, title, subtitle), encoding="utf-8")


def line_chart(
    path: Path, title: str, subtitle: str, x_label: str, y_label: str,
    series: Dict[str, Sequence[Tuple[float, float]]], x_fmt: str = "{:,.0f}",
    y_fmt: str = "{:.3f}", reference: Optional[Dict[str, Sequence[Tuple[float, float]]]] = None,
) -> None:
    """Up to three line series with ringed markers, plus gray reference points/lines."""
    width, height = 960, 560
    left, right, top, bottom = 90, 210, 96, 70
    allpts = [p for s in list(series.values()) + list((reference or {}).values()) for p in s]
    xs, ys = [p[0] for p in allpts], [p[1] for p in allpts]
    x_hi = max(xs) * 1.05 or 1.0
    span = (max(ys) - min(ys)) or 0.01
    step = _ticks(span, 5)[1]
    y_lo = math.floor(min(ys) / step) * step
    y_hi = math.ceil(max(ys) / step) * step
    y_ticks = [y_lo + i * step for i in range(int(round((y_hi - y_lo) / step)) + 1)]
    X = lambda v: left + v / x_hi * (width - left - right)
    Y = lambda v: top + (y_hi - v) / (y_hi - y_lo) * (height - top - bottom)
    body: List[str] = []
    for t in _ticks(x_hi):
        if t <= x_hi:
            body.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s"/>' % (X(t), top, X(t), height - bottom, GRID))
            body.append('<text x="%.1f" y="%d" font-size="12" fill="%s" text-anchor="middle">%s</text>' % (
                X(t), height - bottom + 18, INK_2, escape(x_fmt.format(t))))
    for v in y_ticks:
        body.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s"/>' % (left, Y(v), width - right, Y(v), GRID))
        body.append('<text x="%d" y="%.1f" font-size="12" fill="%s" text-anchor="end">%s</text>' % (
            left - 8, Y(v) + 4, INK_2, escape(y_fmt.format(v))))
    body.append('<text x="%.1f" y="%d" font-size="13" fill="%s" text-anchor="middle">%s</text>' % (
        (left + width - right) / 2, height - 22, INK_2, escape(x_label)))
    body.append('<text x="22" y="%.1f" font-size="13" fill="%s" text-anchor="middle" transform="rotate(-90 22 %.1f)">%s</text>' % (
        (top + height - bottom) / 2, INK_2, (top + height - bottom) / 2, escape(y_label)))
    names = list(series)[:3]
    if len(names) + len(reference or {}) > 1:  # legend: identity never rests on colour alone
        x = left
        for k, name in enumerate(names + list(reference or {})):
            color = SERIES[k] if k < len(names) else NEUTRAL
            body.append('<rect x="%d" y="70" width="12" height="12" rx="2" fill="%s"/>' % (x, color))
            body.append('<text x="%d" y="81" font-size="13" fill="%s">%s</text>' % (
                x + 18, INK_2, escape(name)))
            x += 34 + 7 * len(name)
    labels: List[Tuple[float, float, str, str, str]] = []  # (y, x, text, colour, weight)
    for name, pts in (reference or {}).items():
        pts = sorted(pts)
        if len(pts) > 1:
            body.append('<polyline fill="none" stroke="%s" stroke-width="2" stroke-dasharray="5 4" points="%s"/>' % (
                NEUTRAL, " ".join("%.1f,%.1f" % (X(x), Y(y)) for x, y in pts)))
        for px, py in pts:
            body.append('<circle cx="%.1f" cy="%.1f" r="5" fill="%s" stroke="%s" stroke-width="2"><title>%s: %s, %s</title></circle>' % (
                X(px), Y(py), NEUTRAL, SURFACE, escape(name), escape(x_fmt.format(px)), escape(y_fmt.format(py))))
        lx, ly = pts[-1]
        labels.append((Y(ly) + 4, X(lx) + 10, name, INK_2, "400"))
    for k, (name, pts) in enumerate(list(series.items())[:3]):
        pts = sorted(pts)
        color = SERIES[k]
        body.append('<polyline fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>' % (
            color, " ".join("%.1f,%.1f" % (X(x), Y(y)) for x, y in pts)))
        for x, y in pts:
            body.append('<circle cx="%.1f" cy="%.1f" r="5" fill="%s" stroke="%s" stroke-width="2"><title>%s: %s, %s</title></circle>' % (
                X(x), Y(y), color, SURFACE, escape(name), escape(x_fmt.format(x)), escape(y_fmt.format(y))))
        lx, ly = pts[-1]
        labels.append((Y(ly) + 4, X(lx) + 10, name, INK, "600"))
    # Direct end labels, pushed apart vertically so converging lines stay readable.
    labels.sort()
    for i in range(1, len(labels)):
        if labels[i][0] - labels[i - 1][0] < 16:
            labels[i] = (labels[i - 1][0] + 16,) + labels[i][1:]
    for y, x, text, colour, weight in labels:
        body.append('<text x="%.1f" y="%.1f" font-size="13" font-weight="%s" fill="%s">%s</text>' % (
            x, y, weight, colour, escape(text)))
    path.write_text(_svg(width, height, body, title, subtitle), encoding="utf-8")
