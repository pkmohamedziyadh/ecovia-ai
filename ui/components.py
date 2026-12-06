"""Reusable UI building blocks. All user-provided text is HTML-escaped."""
from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Iterable

import plotly.graph_objects as go
import streamlit as st

import config
from config import COLORS

STATUS_LABELS = {
    "confident": "Confident",
    "uncertain": "Uncertain",
    "clarify": "Needs clarification",
    "hazard": "Special handling",
    "unsupported": "Not supported yet",
    "invalid": "Invalid input",
}

# Small line icons (Lucide-style paths, MIT licensed shapes re-drawn inline).
ICONS = {
    "items": '<path d="M3 7h18M5 7l1 13h12l1-13M9 7V4h6v3"/>',
    "recycle": '<path d="M21 12a9 9 0 1 1-3-6.7"/><path d="M21 4v5h-5"/>',
    "alert": '<path d="M12 3 2 21h20L12 3z"/><path d="M12 10v5M12 18h.01"/>',
    "gauge": '<path d="M12 14l4-4"/><path d="M3.3 17a9 9 0 1 1 17.4 0"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "chat": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
}


def icon(name: str, size: int = 16) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


def html(markup: str) -> None:
    """Render HTML. Lines are stripped so Markdown never treats them as code blocks."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


@st.cache_data
def logo_svg(mark_only: bool = True) -> str:
    path = config.LOGO_MARK_PATH if mark_only else config.LOGO_PATH
    return path.read_text()


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    html(f'<div class="ev-eyebrow">{escape(eyebrow)}</div><h1 class="ev-title">{escape(title)}</h1>'
         + (f'<p class="ev-subtitle">{escape(subtitle)}</p>' if subtitle else ""))


def stat_tile(label: str, value: str, hint: str = "", icon_name: str = "items") -> str:
    return (f'<div class="ev-stat"><div class="label"><span class="ev-icon">{icon(icon_name)}</span>'
            f'{escape(label)}</div><div class="value">{escape(value)}</div>'
            f'<div class="hint">{escape(hint)}</div></div>')


def stat_row(tiles: list[str]) -> None:
    cols = st.columns(len(tiles))
    for col, tile in zip(cols, tiles):
        with col:
            html(tile)


def category_label(cat: str | None) -> str:
    return config.CATEGORIES.get(cat, {}).get("label", "Unresolved") if cat else "Unresolved"


def category_color(cat: str | None) -> str:
    return config.CATEGORIES.get(cat, {}).get("color", "#9AA79F") if cat else "#9AA79F"


def category_pill(cat: str | None) -> str:
    color = category_color(cat)
    return (f'<span class="ev-pill" style="background:#fff;border-color:{COLORS["border"]};color:{COLORS["ink"]}">'
            f'<span class="ev-dot" style="background:{color}"></span>{escape(category_label(cat))}</span>')


def status_pill(status: str) -> str:
    return f'<span class="ev-pill ev-status-{escape(status)}">{escape(STATUS_LABELS.get(status, status))}</span>'


def chips(words: Iterable[str]) -> str:
    return "".join(f'<span class="ev-chip">{escape(w)}</span>' for w in words)


def bullet_list(items: Iterable[str]) -> str:
    items = list(items)
    return '<ul class="ev-list">' + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>" if items else ""


def callout(kind: str, title: str, body: str) -> str:
    return f'<div class="ev-callout {kind}"><strong>{escape(title)}</strong>{body}</div>'


def confidence_meter(conf: float) -> str:
    color = COLORS["emerald"] if conf >= config.HIGH_CONFIDENCE else (
        COLORS["warning"] if conf >= config.LOW_CONFIDENCE else "#9AA79F")
    pct = max(0.0, min(conf, 1.0)) * 100
    return f'<div class="ev-meter"><span style="width:{pct:.1f}%;background:{color}"></span></div>'


def empty_state(title: str, body: str) -> None:
    html(f'<div class="ev-empty">{logo_svg()}<h4>{escape(title)}</h4><p>{escape(body)}</p></div>')


def timeline(entries: list[dict]) -> str:
    out = ['<div class="ev-timeline">']
    for e in entries:
        det = "".join(f"<li>{escape(str(d))}</li>" for d in e.get("details", []))
        out.append(
            f'<div class="ev-step"><div class="name">{escape(e["step"])}'
            f'<span class="ms">{float(e.get("ms", 0)):.1f} ms</span></div>'
            f'<div class="msg">{escape(e["message"])}</div>'
            + (f'<ul class="det">{det}</ul>' if det else "") + "</div>")
    out.append("</div>")
    return "".join(out)


def fmt_time(iso: str) -> str:
    try:
        dt = datetime.fromisoformat(iso)
        return dt.strftime("%d %b %Y, %H:%M")
    except (TypeError, ValueError):
        return str(iso)


def recent_row(rec: dict) -> str:
    conf = rec.get("confidence")
    conf_txt = f"{conf:.0%}" if conf is not None else "n/a"
    cat = rec.get("corrected_category") or rec.get("final_category")
    return (f'<div class="ev-row"><div style="min-width:0"><div class="desc">{escape(rec["description"])}</div>'
            f'<div class="meta">{escape(fmt_time(rec["created_at"]))} · confidence {conf_txt}</div></div>'
            f'<div style="display:flex;gap:6px;flex-shrink:0">{category_pill(cat)}'
            f'{status_pill(rec["decision_status"])}</div></div>')


# ------------------------------------------------------------------ charts
def style_fig(fig: go.Figure, height: int = 320, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        title=dict(text=title, x=0.02, font=dict(size=15, color=COLORS["forest"])) if title else None,
        margin=dict(l=12, r=12, t=48 if title else 16, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=COLORS["ink"], size=12),
        hoverlabel=dict(bgcolor="#fff", bordercolor=COLORS["border"], font=dict(color=COLORS["ink"])),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0, traceorder="normal"),
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["border"], zeroline=False)
    fig.update_yaxes(gridcolor="#EEF3EC", zeroline=False, linecolor=COLORS["border"])
    return fig


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def footer() -> None:
    html(f'<div class="ev-footer">{escape(config.APP_NAME)} · {escape(config.APP_TAGLINE)} · '
         'Guidance is general: always follow your local waste collection rules.</div>')
