"""Page 5 - About ECOVIA AI."""
from __future__ import annotations

from html import escape

import streamlit as st

import config
from agent.agent import CYCLE
from agent.recommendations import load_disposal_rules
from ui import components as ui
from ui.state import get_agent, load_metrics

agent = get_agent()

ui.page_header("About", "ECOVIA AI",
               "An Intelligent AI Agent for Waste Classification, Segregation and Disposal Management.")

left, right = st.columns([1.4, 1], gap="large")
with left:
    ui.html(
        '<div class="ev-card"><h4>Purpose</h4>'
        '<p>Many people are unsure which bin an item belongs in, and a single wrong item can contaminate a '
        'whole batch of recycling. ECOVIA AI helps by identifying waste from a plain-language description, '
        'classifying it, checking for hazards, and giving practical, explained disposal guidance. It stays '
        'honest when it is unsure.</p></div>')
with right:
    ui.html(f'<div class="ev-card" style="text-align:center">{ui.logo_svg(mark_only=False)}'
            '<p class="ev-muted" style="margin-top:6px">The Eco Orbit: a planet, its orbit and a leaf. '
            'Care for the planet as a continuous cycle.</p></div>')

st.markdown("#### Agent architecture")
ui.html('<div class="ev-cycle">' + '<span class="arrow">→</span>'.join(
    f'<span class="node">{s}</span>' for s in CYCLE) + "</div>")
modules = [
    ("PERCEIVE", "agent/perception.py", "Validates and cleans the text, extracts content words, material cues "
     "(e.g. 'glass') and condition cues (e.g. 'broken', 'greasy')."),
    ("CLASSIFY", "agent/classifier.py", "TF-IDF features (word 1–2-grams + character 3–5-grams) fed to a "
     "multinomial Logistic Regression model that outputs a probability for each category."),
    ("REASON", "agent/reasoning.py + agent/safety.py", "Weighs confidence, margin over the runner-up, vocabulary "
     "coverage, materials the user named, unsupported materials, remembered corrections and rule-based hazards."),
    ("DECIDE", "agent/reasoning.py", "Chooses one status: confident, uncertain, clarify, hazard, unsupported "
     "or invalid. Asks questions instead of guessing when evidence is weak."),
    ("ACT", "agent/recommendations.py", "Builds disposal method, preparation steps, precautions and benefits "
     "from the configurable knowledge base (knowledge/*.json). Safety rules override generic advice."),
    ("EVALUATE", "agent/evaluation.py", "Grades its own confidence, explains the decision with the words that "
     "influenced the model, and requests user feedback when unsure."),
    ("REMEMBER", "agent/memory.py + database/", "Stores every interaction in SQLite. User corrections are "
     "recalled for identical descriptions and can be added to the next training run."),
]
ui.html('<div class="ev-card">' + "".join(
    f'<div class="ev-row" style="align-items:flex-start"><div style="min-width:110px"><span class="ev-chip">{s}</span></div>'
    f'<div style="flex:1"><div style="font-weight:600">{escape(f)}</div><div class="ev-muted">{escape(d)}</div></div></div>'
    for s, f, d in modules) + "</div>")

st.markdown("#### Intelligent-agent concepts")
c1, c2 = st.columns(2, gap="large")
c1.markdown(
    "- **Environment:** a household user describing waste items; partially observable (only text), "
    "stochastic (descriptions vary), episodic (each item is a separate episode).\n"
    "- **Percepts:** the user's free-text description.\n"
    "- **Actions:** classify, recommend disposal, warn about hazards, ask clarifying questions, store memory.")
c2.markdown(
    "- **Goal:** route each item to the safest correct disposal path while never giving unsafe advice.\n"
    "- **Agent type:** a goal-based agent with a learned component (the classifier) and a rule-based "
    "safety layer, plus memory and a feedback loop.\n"
    "- **Feedback:** user ratings and corrections are stored, reused, and can retrain the model.")

st.markdown("#### Waste categories")
rules = load_disposal_rules()["categories"]
cols = st.columns(len(config.CATEGORIES))
for col, (cat, meta) in zip(cols, config.CATEGORIES.items()):
    with col:
        ui.html(f'<div class="ev-card" style="height:100%">{ui.category_pill(cat)}'
                f'<p class="ev-muted" style="margin-top:8px">{escape(rules[cat]["material_info"])}</p></div>')
st.caption("Hazardous items (batteries, chemicals, medical waste, mercury lamps) are detected by explicit "
           "safety rules across all categories. Metal, textiles, ceramics, rubber and furniture are recognised "
           "as outside the current scope.")

st.markdown("#### What the model learned")
st.caption("The words with the largest positive Logistic Regression weights for each category.")
top = agent.classifier.top_terms_per_class(8)
cols = st.columns(len(config.CATEGORIES))
for col, cat in zip(cols, config.CATEGORIES):
    with col:
        ui.html(f'<div class="ev-card">{ui.category_pill(cat)}<div style="margin-top:10px">'
                + ui.chips(t for t, _ in top.get(cat, [])) + "</div></div>")

st.markdown("#### Dataset and limitations")
m = load_metrics()
size = f"{m['dataset']['total_samples']} descriptions in {m['dataset']['item_groups']} item groups" if m else "a curated set of descriptions"
st.markdown(
    f"- The training data is **synthetic**: {size}, written by hand for this project. It is not "
    "real-world user data. Results on real user input are likely to be lower than the reported test scores.\n"
    "- The agent works from **text only**. It does not recognise images.\n"
    "- Disposal guidance is **general**. Recycling rules differ between councils, so always check local rules.\n"
    "- Safety rules use keywords. They are deliberately cautious, but they cannot catch every phrasing.")

st.markdown("#### Technology stack")
ui.html('<div class="ev-card">' + ui.chips([
    "Python", "scikit-learn", "TF-IDF", "Logistic Regression", "Pandas", "NumPy", "Streamlit",
    "Plotly", "SQLite", "Joblib", "pytest"]) + "</div>")

ui.footer()
