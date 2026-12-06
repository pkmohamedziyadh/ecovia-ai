"""Page 1 - Dashboard."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import config
from ui import components as ui
from ui.state import SAMPLE_ITEMS, get_agent

agent = get_agent()
stats = agent.memory.statistics()

ui.html(
    f'<div class="ev-hero"><div class="ev-mark">{ui.logo_svg()}</div><div>'
    '<h2>Welcome to ECOVIA AI</h2>'
    '<p>Describe any waste item and the agent will identify its category, check it for hazards, '
    'explain its reasoning and recommend how to dispose of it responsibly.</p></div></div>'
)

c1, c2, _ = st.columns([1.1, 1.3, 3])
if c1.button("Analyze an item", type="primary", icon=":material/document_scanner:", width="stretch"):
    st.switch_page("pages/analyzer.py")
if stats["total"] == 0 and c2.button("Run sample items", icon=":material/play_arrow:",
                                     width="stretch",
                                     help=f"Runs the agent on {len(SAMPLE_ITEMS)} sample descriptions "
                                          "and stores the real results in your history."):
    with st.spinner("Running the agent on sample items…"):
        for item in SAMPLE_ITEMS:
            agent.run(item)
    st.rerun()

st.write("")

if stats["total"] == 0:
    ui.empty_state("No items analysed yet",
                   "Your statistics, category distribution and recent classifications will appear here "
                   "after the first analysis.")
    ui.footer()
    st.stop()

total = stats["total"]
rec_share = stats["recyclable_count"] / total
avg_conf = stats["avg_confidence"]
ui.stat_row([
    ui.stat_tile("Items analysed", f"{total}", "All classifications in memory", "items"),
    ui.stat_tile("Recyclable", f"{rec_share:.0%}", f"{stats['recyclable_count']} of {total} items", "recycle"),
    ui.stat_tile("Hazards flagged", f"{stats['hazard_count']}", "Needed special handling", "alert"),
    ui.stat_tile("Avg. confidence", f"{avg_conf:.0%}" if avg_conf is not None else "n/a",
                 "Model probability of top class", "gauge"),
])
st.write("")

left, right = st.columns([1, 1.25], gap="large")
with left:
    cats = [c for c in config.CATEGORIES if stats["per_category"][c] > 0]
    labels = [ui.category_label(c) for c in cats]
    values = [stats["per_category"][c] for c in cats]
    colors = [ui.category_color(c) for c in cats]
    if stats["unresolved"]:
        labels.append("Unresolved")
        values.append(stats["unresolved"])
        colors.append("#B9C4BC")
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.62, sort=False,
                           marker=dict(colors=colors, line=dict(color="#fff", width=2)),
                           textinfo="label+value", textposition="outside",
                           hovertemplate="%{label}: %{value} items (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{total}</b><br><span style='font-size:11px'>items</span>",
                       showarrow=False, font=dict(size=20, color=config.COLORS["forest"]))
    ui.style_fig(fig, 360, "Category distribution").update_layout(
        showlegend=False, margin=dict(l=40, r=40, t=70, b=40))
    st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)

with right:
    recent = agent.memory.history(limit=6)
    ui.html('<div class="ev-card"><h4>Recent classifications</h4>'
            + "".join(ui.recent_row(r) for r in recent) + "</div>")
    if st.button("View full history", icon=":material/history:"):
        st.switch_page("pages/history.py")

st.write("")
st.markdown("#### Disposal outcomes")
d1, d2, d3, d4 = st.columns(4)
d1.metric("Recyclable", stats["recyclable_count"])
d2.metric("Not for standard recycling", stats["not_recyclable_count"])
d3.metric("Depends on local scheme", stats["depends_count"])
d4.metric("Asked for clarification", stats["status_counts"].get("clarify", 0))
st.caption("Counts of the agent's recommendations, not verified disposal outcomes.")
ui.footer()
