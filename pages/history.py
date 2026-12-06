"""Page 3 - Waste history (agent memory)."""
from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

import config
from ui import components as ui
from ui.state import get_agent

agent = get_agent()

ui.page_header("Agent memory", "Classification history",
               "Every analysis is stored locally in SQLite. Search, filter, inspect the agent's reasoning, "
               "or delete records.")

if agent.memory.history(limit=1) == []:
    ui.empty_state("Your history is empty", "Analysed items will be listed here with their category, "
                                            "confidence, recommendation and timestamp.")
    if st.button("Go to the Waste Analyzer", type="primary", icon=":material/document_scanner:"):
        st.switch_page("pages/analyzer.py")
    ui.footer()
    st.stop()

# ------------------------------------------------------------------ filters
f1, f2, f3 = st.columns([2, 2, 1.4])
search = f1.text_input("Search", placeholder="Search descriptions or advice…", label_visibility="collapsed",
                       icon=":material/search:")
cat_options = list(config.CATEGORIES) + ["unresolved"]
cats = f2.multiselect("Category", cat_options, format_func=ui.category_label,
                      placeholder="All categories", label_visibility="collapsed")
statuses = f3.multiselect("Status", list(ui.STATUS_LABELS), format_func=lambda s: ui.STATUS_LABELS[s],
                          placeholder="All statuses", label_visibility="collapsed")

rows = agent.memory.history(search=search.strip() or None, categories=cats or None, statuses=statuses or None)
st.caption(f"{len(rows)} record{'s' if len(rows) != 1 else ''} shown")

if not rows:
    ui.empty_state("No matching records", "Try a different search term or clear the filters.")
    ui.footer()
    st.stop()

df = pd.DataFrame(rows)
table = pd.DataFrame({
    "ID": df["id"],
    "Time": df["created_at"].map(ui.fmt_time),
    "Description": df["description"],
    "Category": df["final_category"].map(ui.category_label),
    "Confidence": df["confidence"],
    "Status": df["decision_status"].map(lambda s: ui.STATUS_LABELS.get(s, s)),
    "Hazard": df["hazard_level"].str.capitalize(),
    "Feedback": df.apply(lambda r: ("Corrected to " + ui.category_label(r["corrected_category"]))
                         if r["feedback"] == "incorrect" and r["corrected_category"]
                         else ("Confirmed" if r["feedback"] == "correct"
                               else ("Flagged" if r["feedback"] == "incorrect" else "")), axis=1),
    "Recommended action": df["disposal_action"],
})

event = st.dataframe(
    table, hide_index=True, width="stretch", height=min(420, 38 + 35 * len(table)),
    on_select="rerun", selection_mode="multi-row", key="history_table",
    column_config={
        "ID": st.column_config.NumberColumn(width="small"),
        "Description": st.column_config.TextColumn(width="medium"),
        "Confidence": st.column_config.NumberColumn(format="percent", width="small"),
        "Recommended action": st.column_config.TextColumn(width="large"),
    },
)
selected_ids = [int(table.iloc[i]["ID"]) for i in event.selection.rows] if event and event.selection else []

a1, a2, a3, _ = st.columns([1.3, 1.2, 1.2, 2])
if a1.button(f"Delete selected ({len(selected_ids)})", icon=":material/delete:",
             disabled=not selected_ids, width="stretch"):
    for rid in selected_ids:
        agent.memory.forget(rid)
    st.toast(f"Deleted {len(selected_ids)} record(s)")
    st.rerun()


@st.dialog("Delete all history?")
def confirm_clear() -> None:
    st.write("This permanently removes every stored classification and all feedback. "
             "It cannot be undone.")
    c1, c2 = st.columns(2)
    if c1.button("Delete everything", type="primary", width="stretch"):
        n = agent.memory.forget_all()
        st.session_state.last_result = None
        st.toast(f"Deleted {n} record(s)")
        st.rerun()
    if c2.button("Cancel", width="stretch"):
        st.rerun()


if a2.button("Clear all", icon=":material/delete_sweep:", width="stretch"):
    confirm_clear()

export = df.drop(columns=["activity_log"]).assign(safety_flags=df["safety_flags"].map(", ".join))
a3.download_button("Export CSV", export.to_csv(index=False).encode(), "ecovia_history.csv", "text/csv",
                   icon=":material/download:", width="stretch")

# ------------------------------------------------------------------ detail view
st.write("")
if len(selected_ids) == 1:
    rec = agent.memory.get(selected_ids[0])
    if rec:
        st.markdown(f"#### Record #{rec['id']}")
        left, right = st.columns([1, 1], gap="large")
        with left:
            conf = rec["confidence"]
            ui.html(
                f'<div class="ev-card"><div class="ev-muted">{escape(ui.fmt_time(rec["created_at"]))}</div>'
                f'<div class="ev-result-cat" style="font-size:1.25rem">{escape(rec["description"])}</div>'
                f'<div style="display:flex;gap:6px;margin:8px 0 12px">{ui.category_pill(rec["final_category"])}'
                f'{ui.status_pill(rec["decision_status"])}</div>'
                f'<div class="ev-kv"><div class="k">Model prediction</div>'
                f'<div>{escape(ui.category_label(rec["predicted_category"]))}'
                + (f" ({conf:.0%})" if conf is not None else "") + '</div>'
                f'<div class="k">Hazard level</div><div>{escape(rec["hazard_level"])}</div>'
                f'<div class="k">Safety flags</div><div>{escape(", ".join(rec["safety_flags"]) or "none")}</div>'
                f'<div class="k">Recommended action</div><div>{escape(rec["disposal_action"] or "")}</div></div>'
                f'<p style="margin-top:12px">{escape(rec["explanation"] or "")}</p></div>')
        with right:
            ui.html('<div class="ev-card"><h4>Agent activity log</h4>' + ui.timeline(rec["activity_log"]) + "</div>")
else:
    st.caption("Select one row to inspect the agent's full reasoning trace; select several to delete them.")

ui.footer()
