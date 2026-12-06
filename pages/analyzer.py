"""Page 2 - Waste Analyzer (core functionality)."""
from __future__ import annotations

from dataclasses import asdict
from html import escape

import plotly.graph_objects as go
import streamlit as st

import config
from agent.agent import AgentResult
from ui import components as ui
from ui.state import get_agent

agent = get_agent()
EXAMPLES = ["Plastic water bottle", "Banana peel", "Glass jar", "Old mobile phone",
            "Greasy pizza box", "Used battery", "Broken mirror"]

st.session_state.setdefault("analyzer_text", "")
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("feedback_done", set())


def analyse(text: str) -> None:
    with st.spinner("The agent is perceiving, classifying and reasoning…"):
        st.session_state.last_result = agent.run(text)


def _use_example(example: str) -> None:
    st.session_state.analyzer_text = example
    st.session_state.pending_run = example


ui.page_header("Waste analyzer", "What are you throwing away?",
               "Describe the item in your own words: what it is, what it is made of and its condition. "
               "Example: “empty glass jam jar with metal lid”.")

with st.form("analyze_form", border=False):
    text = st.text_area("Waste description", key="analyzer_text", height=110, max_chars=500,
                        placeholder="e.g. a used plastic shampoo bottle", label_visibility="collapsed")
    submitted = st.form_submit_button("Analyze", type="primary", icon=":material/auto_awesome:")

def _pick_example() -> None:
    choice = st.session_state.get("example_pick")
    if choice:
        _use_example(choice)
    st.session_state.example_pick = None


st.pills("Try an example", EXAMPLES, key="example_pick", on_change=_pick_example)

if submitted:
    if not text.strip():
        st.warning("Please describe the item first.")
    else:
        analyse(text)
elif st.session_state.pop("pending_run", None):
    analyse(st.session_state.analyzer_text)

result: AgentResult | None = st.session_state.last_result
if result is None:
    st.write("")
    ui.empty_state("Ready when you are",
                   "Type a description above or pick an example. The agent's decision, disposal advice "
                   "and full reasoning trace will appear here.")
    ui.footer()
    st.stop()

# ============================================================ result header
d, rec, ev, clf = result.decision, result.recommendation, result.evaluation, result.classification
conf = clf.confidence if clf else 0.0
st.write("")
head_cat = ui.category_label(d.category) if d.category else rec.display_name
ui.html(
    f'<div class="ev-card"><div class="ev-result-head"><div>'
    f'<div class="ev-muted">Result for “{escape(result.percept.raw_text.strip())}”'
    + (f' · record #{result.record_id}' if result.record_id else "") + '</div>'
    f'<div class="ev-result-cat">{escape(head_cat)}</div>'
    f'<div class="ev-result-headline">{escape(rec.headline)}</div></div>'
    f'<div style="display:flex;gap:6px;flex-wrap:wrap">{ui.category_pill(d.category)}'
    f'{ui.status_pill(d.status)}'
    + (f'<span class="ev-pill ev-status-clarify">{escape(rec.recyclable_label)}</span>'
       if d.category or d.status == "hazard" else "")
    + '</div></div>'
    + (f'<div style="margin-top:16px;max-width:420px"><div class="ev-muted">Model confidence · '
       f'<b>{conf:.0%}</b> ({ev.confidence_band})</div>{ui.confidence_meter(conf)}</div>' if clf else "")
    + "</div>"
)

if d.status == "hazard":
    ui.html(ui.callout("danger", "Special handling required",
                       f"<div>{escape(rec.disposal_method)}</div>"))
elif d.status == "uncertain":
    alt = d.alternative
    ui.html(ui.callout("warn", "The agent is not fully certain",
                       "<div>The advice below is the most likely option. "
                       + (f"It could also be <b>{escape(ui.category_label(alt[0]))}</b> ({alt[1]:.0%}). "
                          if alt and alt[0] != d.category else "")
                       + "Please confirm or correct it below.</div>"))

# ============================================================ clarification
if d.status in ("clarify", "invalid"):
    ui.html(ui.callout("info", "The agent needs a little more information",
                       "<div>Rather than guessing, ECOVIA AI asks:</div>"
                       + ui.bullet_list(d.clarification_questions)))
    def _clarify(original: str) -> None:
        extra = st.session_state.get("clarify_extra", "").strip()
        if extra:
            combined = f"{original} {extra}".strip()
            st.session_state.analyzer_text = combined
            st.session_state.pending_run = combined
            st.session_state.clarify_extra = ""

    with st.form("clarify_form", border=False):
        st.text_input("Add detail", key="clarify_extra",
                      placeholder="e.g. it's made of hard plastic and held shampoo")
        st.form_submit_button("Re-analyze with this detail", icon=":material/refresh:",
                              on_click=_clarify, args=(result.percept.raw_text.strip(),))

# ============================================================ tabs
tab_disposal, tab_why, tab_log = st.tabs(["Disposal guidance", "Why this result", "Agent activity log"])

with tab_disposal:
    a, b = st.columns([1.15, 1], gap="large")
    with a:
        body = (f'<div class="ev-kv"><div class="k">Category</div><div>{escape(rec.display_name)}</div>'
                f'<div class="k">Recyclability</div><div>{escape(rec.recyclable_label)}</div>'
                f'<div class="k">Disposal method</div><div><b>{escape(rec.disposal_method)}</b></div>'
                + (f'<div class="k">Material</div><div>{escape(rec.material_info)}</div>' if rec.material_info else "")
                + "</div>")
        ui.html(f'<div class="ev-card"><h4>Recommended action</h4>{body}</div>')
        if rec.preparation:
            ui.html(f'<div class="ev-card"><h4>How to prepare it</h4>{ui.bullet_list(rec.preparation)}</div>')
    with b:
        if rec.precautions:
            kind = "danger" if d.hazard_level == "critical" else "warn"
            ui.html(ui.callout(kind, "Safety and handling", ui.bullet_list(rec.precautions)))
        if rec.environmental_benefit:
            ui.html(ui.callout("info", "Why it matters", f"<div>{escape(rec.environmental_benefit)}</div>"))
        if rec.local_notice:
            st.caption(rec.local_notice)

with tab_why:
    a, b = st.columns([1.1, 1], gap="large")
    with a:
        ui.html(f'<div class="ev-card"><h4>Explanation</h4><p>{escape(ev.explanation)}</p></div>')
        ui.html(f'<div class="ev-card"><h4>Reasoning steps</h4>{ui.bullet_list(d.reasons)}</div>')
        if clf and clf.evidence:
            ui.html('<div class="ev-card"><h4>Most influential words</h4>'
                    + ui.chips(f"{t}  +{w:.2f}" for t, w in clf.evidence)
                    + '<p class="ev-muted" style="margin-top:8px">Contribution = TF-IDF weight × '
                      'Logistic Regression coefficient for the predicted class.</p></div>')
        if ev.notes:
            ui.html(f'<div class="ev-card"><h4>Self-evaluation notes</h4>{ui.bullet_list(ev.notes)}</div>')
    with b:
        if clf:
            cats = [c for c, _ in clf.ranking][::-1]
            probs = [p for _, p in clf.ranking][::-1]
            fig = go.Figure(go.Bar(
                x=probs, y=[ui.category_label(c) for c in cats], orientation="h",
                marker=dict(color=[ui.category_color(c) for c in cats], cornerradius=4),
                text=[f"{p:.0%}" for p in probs], textposition="outside",
                hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
            fig.add_vline(x=config.HIGH_CONFIDENCE, line_dash="dot", line_color=config.COLORS["muted"],
                          annotation_text="confidence threshold", annotation_font_size=10,
                          annotation_position="top")
            ui.style_fig(fig, 300, "Class probabilities").update_xaxes(range=[0, 1.12], tickformat=".0%")
            st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)
            st.caption("Probabilities come from the Logistic Regression model. The agent's final "
                       "decision also uses safety rules, explicit material words and memory.")

with tab_log:
    st.caption("Every analysis runs the same cycle: PERCEIVE → CLASSIFY → REASON → DECIDE → ACT → "
               "EVALUATE → REMEMBER.")
    ui.html(ui.timeline([asdict(e) for e in result.log]))

# ============================================================ feedback
if result.record_id and d.status != "invalid":
    st.write("")
    st.markdown("##### Was this classification correct?")
    done: set = st.session_state.feedback_done
    if result.record_id in done:
        st.success("Thanks, your feedback was saved. Corrections are remembered for identical "
                   "descriptions and can be used to retrain the model.", icon=":material/check_circle:")
    else:
        f1, f2, _ = st.columns([1, 1, 3])
        if f1.button("Yes, correct", icon=":material/thumb_up:", width="stretch",
                     disabled=d.category is None):
            agent.memory.feedback(result.record_id, True)
            done.add(result.record_id)
            st.rerun()
        show_fix = f2.toggle("No, correct it", key=f"fix_{result.record_id}")
        if show_fix:
            with st.form(f"fb_{result.record_id}", border=True):
                options = list(config.CATEGORIES)
                default = options.index(d.alternative[0]) if d.alternative and d.alternative[0] in options else 0
                correct = st.selectbox("Correct category", options, index=default,
                                       format_func=ui.category_label)
                note = st.text_input("Note (optional)", max_chars=200)
                if st.form_submit_button("Save correction", type="primary"):
                    agent.memory.feedback(result.record_id, False, correct, note or None)
                    done.add(result.record_id)
                    st.rerun()

ui.footer()
