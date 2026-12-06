"""Global styling for ECOVIA AI.

Most styling comes from .streamlit/config.toml (colours, radius, font). The CSS
below only adds the custom components (cards, badges, timeline) plus a few
layout refinements, and targets stable `data-testid` hooks where it touches
Streamlit's own elements.
"""
from __future__ import annotations

import streamlit as st

from config import COLORS as C

CSS = f"""
<style>
:root {{
  --forest: {C['forest']}; --emerald: {C['emerald']}; --lime: {C['lime']};
  --sage: {C['sage']}; --offwhite: {C['offwhite']}; --ink: {C['ink']};
  --muted: {C['muted']}; --border: {C['border']};
  --warning: {C['warning']}; --danger: {C['danger']};
  --shadow: 0 1px 2px rgba(18,61,42,.04), 0 4px 16px rgba(18,61,42,.06);
}}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1200px; }}
h1, h2, h3, h4 {{ color: var(--forest); letter-spacing: -0.01em; }}
[data-testid="stSidebar"] {{ border-right: 1px solid var(--border); }}
[data-testid="stSidebarNav"] a span {{ font-weight: 500; }}
[data-testid="stMetric"] {{ background: #fff; border: 1px solid var(--border); border-radius: 14px;
  padding: 16px 18px; box-shadow: var(--shadow); }}
[data-testid="stExpander"] details {{ background: #fff; border-radius: 12px; }}
[data-testid="stPlotlyChart"] {{ background: #fff; border: 1px solid var(--border);
  border-radius: 14px; padding: 10px 6px 4px; box-shadow: var(--shadow); }}

/* ---------- page header ---------- */
.ev-eyebrow {{ font-size: .75rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase;
  color: var(--emerald); margin-bottom: .25rem; }}
.ev-title {{ font-size: 2rem; font-weight: 700; color: var(--forest); line-height: 1.15; margin: 0; }}
.ev-subtitle {{ color: var(--muted); font-size: 1rem; margin: .4rem 0 1.4rem; max-width: 720px; }}

/* ---------- cards ---------- */
.ev-card {{ background: #fff; border: 1px solid var(--border); border-radius: 16px; padding: 20px 22px;
  box-shadow: var(--shadow); margin-bottom: 14px; }}
.ev-card h4 {{ margin: 0 0 .6rem; font-size: 1rem; }}
.ev-card p {{ margin: .2rem 0; }}
.ev-muted {{ color: var(--muted); font-size: .9rem; }}
.ev-hero {{ background: linear-gradient(135deg, var(--forest) 0%, #1A5239 100%); color: #fff;
  border-radius: 20px; padding: 30px 34px; display: flex; align-items: center; gap: 28px;
  box-shadow: var(--shadow); margin-bottom: 18px; }}
.ev-hero h2 {{ color: #fff; margin: 0 0 .35rem; font-size: 1.6rem; }}
.ev-hero p {{ color: rgba(255,255,255,.82); margin: 0; max-width: 620px; }}
.ev-hero .ev-mark {{ flex: 0 0 auto; background: rgba(255,255,255,.08); border-radius: 18px; padding: 10px; }}

/* ---------- stat tiles ---------- */
.ev-stat {{ background: #fff; border: 1px solid var(--border); border-radius: 16px; padding: 18px 20px;
  box-shadow: var(--shadow); height: 100%; }}
.ev-stat .label {{ color: var(--muted); font-size: .82rem; font-weight: 500; display: flex; gap: 8px; align-items: center; }}
.ev-stat .value {{ color: var(--forest); font-size: 1.85rem; font-weight: 700; margin-top: 6px; line-height: 1.1; }}
.ev-stat .hint {{ color: var(--muted); font-size: .78rem; margin-top: 4px; }}
.ev-icon {{ display: inline-flex; width: 28px; height: 28px; border-radius: 8px; background: var(--sage);
  align-items: center; justify-content: center; color: var(--emerald); }}

/* ---------- badges & pills ---------- */
.ev-pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
  font-size: .78rem; font-weight: 600; border: 1px solid transparent; white-space: nowrap; }}
.ev-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
.ev-status-confident {{ background: #E3F2E7; color: #17663F; }}
.ev-status-uncertain {{ background: #FBF1DE; color: #8A5A12; }}
.ev-status-clarify {{ background: #EEF1F4; color: #3E4C59; }}
.ev-status-hazard {{ background: #FBE6E1; color: #9A3422; }}
.ev-status-unsupported {{ background: #EEF1F4; color: #3E4C59; }}
.ev-status-invalid {{ background: #EEF1F4; color: #3E4C59; }}
.ev-chip {{ display: inline-block; padding: 2px 9px; margin: 2px 4px 2px 0; border-radius: 8px;
  background: var(--sage); color: var(--forest); font-size: .8rem; font-weight: 500; }}

/* ---------- result ---------- */
.ev-result-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; }}
.ev-result-cat {{ font-size: 1.7rem; font-weight: 700; color: var(--forest); margin: .25rem 0 .1rem; }}
.ev-result-headline {{ font-size: 1rem; color: var(--ink); font-weight: 500; }}
.ev-meter {{ height: 8px; background: #EDF2EB; border-radius: 99px; overflow: hidden; margin-top: 8px; }}
.ev-meter > span {{ display: block; height: 100%; border-radius: 99px; }}
.ev-kv {{ display: grid; grid-template-columns: 150px 1fr; row-gap: 8px; column-gap: 12px; font-size: .92rem; }}
.ev-kv .k {{ color: var(--muted); }}
.ev-list {{ margin: .3rem 0 0; padding-left: 1.1rem; }}
.ev-list li {{ margin: .25rem 0; }}
.ev-callout {{ border-radius: 12px; padding: 14px 16px; margin: 10px 0; font-size: .92rem; border: 1px solid; }}
.ev-callout.warn {{ background: #FDF6E9; border-color: #F0DDB5; color: #5C430F; }}
.ev-callout.danger {{ background: #FCEDEA; border-color: #F2C8BF; color: #6E2618; }}
.ev-callout.info {{ background: #F1F6EF; border-color: var(--border); color: var(--forest); }}
.ev-callout strong {{ display: block; margin-bottom: 4px; }}

/* ---------- agent timeline ---------- */
.ev-timeline {{ position: relative; margin: 4px 0 0 6px; padding-left: 22px; border-left: 2px solid var(--border); }}
.ev-step {{ position: relative; padding: 0 0 16px; }}
.ev-step::before {{ content: ""; position: absolute; left: -29px; top: 3px; width: 12px; height: 12px;
  border-radius: 50%; background: #fff; border: 2px solid var(--emerald); }}
.ev-step .name {{ font-size: .7rem; font-weight: 700; letter-spacing: .12em; color: var(--emerald); }}
.ev-step .msg {{ font-weight: 600; color: var(--ink); font-size: .92rem; margin: 1px 0 3px; }}
.ev-step .det {{ color: var(--muted); font-size: .82rem; margin: 0; padding-left: 1rem; }}
.ev-step .ms {{ color: #9AA79F; font-size: .72rem; font-weight: 500; margin-left: 6px; }}

/* ---------- cycle diagram (about) ---------- */
.ev-cycle {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 6px 0 4px; }}
.ev-cycle .node {{ background: #fff; border: 1px solid var(--border); border-radius: 10px; padding: 8px 12px;
  font-size: .78rem; font-weight: 700; letter-spacing: .08em; color: var(--forest); box-shadow: var(--shadow); }}
.ev-cycle .arrow {{ color: var(--lime); font-weight: 700; }}

/* ---------- lists ---------- */
.ev-row {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 11px 0;
  border-bottom: 1px solid #EEF3EC; }}
.ev-row:last-child {{ border-bottom: none; }}
.ev-row .desc {{ font-weight: 500; color: var(--ink); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.ev-row .meta {{ color: var(--muted); font-size: .8rem; }}

/* ---------- empty state ---------- */
.ev-empty {{ text-align: center; padding: 42px 24px; background: #fff; border: 1px dashed #CFDCCB;
  border-radius: 18px; color: var(--muted); }}
.ev-empty h4 {{ color: var(--forest); margin: 12px 0 6px; }}

.ev-footer {{ color: #9AA79F; font-size: .75rem; margin-top: 2.5rem; text-align: center; }}
@media (max-width: 720px) {{
  .ev-hero {{ flex-direction: column; align-items: flex-start; padding: 24px; }}
  .ev-kv {{ grid-template-columns: 1fr; }}
  .ev-title {{ font-size: 1.6rem; }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
