"""Page 4 - Analytics."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from ui import components as ui
from ui.state import get_agent, load_metrics

agent = get_agent()
stats = agent.memory.statistics()
df = agent.memory.history_frame()

ui.page_header("Insights", "Analytics",
               "Patterns in what you have analysed, how confident the agent was, and how the "
               "underlying model performs on held-out data.")

tab_usage, tab_model = st.tabs(["Your waste data", "Model evaluation"])

# ====================================================================== usage
with tab_usage:
    if stats["total"] == 0:
        ui.empty_state("No data to analyse yet", "Analyse a few items and the charts will appear here.")
    else:
        total = stats["total"]
        acc = stats["user_confirmed_accuracy"]
        ui.stat_row([
            ui.stat_tile("Total analysed", str(total), "Stored classifications", "items"),
            ui.stat_tile("Recyclable share", f"{stats['recyclable_count'] / total:.0%}",
                         "Of all recommendations", "recycle"),
            ui.stat_tile("Feedback received", str(stats["feedback_count"]),
                         f"{stats['corrected']} correction(s)", "chat"),
            ui.stat_tile("Confirmed accuracy", f"{acc:.0%}" if acc is not None else "n/a",
                         "Among items you rated" if acc is not None else "Rate results to see this", "check"),
        ])
        st.write("")

        df["effective"] = df["corrected_category"].where(df["corrected_category"].notna(), df["final_category"])
        df["Category"] = df["effective"].map(ui.category_label)
        order = [ui.category_label(c) for c in config.CATEGORIES] + ["Unresolved"]
        color_map = {ui.category_label(c): ui.category_color(c) for c in config.CATEGORIES} | {"Unresolved": "#B9C4BC"}

        c1, c2 = st.columns(2, gap="large")
        with c1:
            counts = df["Category"].value_counts().reindex(order, fill_value=0)
            counts = counts[(counts > 0) | counts.index.isin(order[:-1])]
            fig = go.Figure(go.Bar(x=counts.index, y=counts.values,
                                   marker=dict(color=[color_map[c] for c in counts.index], cornerradius=4),
                                   text=counts.values, textposition="outside",
                                   hovertemplate="%{x}: %{y} items<extra></extra>"))
            ui.style_fig(fig, 340, "Items per category").update_yaxes(title=None, rangemode="tozero")
            st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)
        with c2:
            status_order = list(ui.STATUS_LABELS)
            sc = df["decision_status"].value_counts().reindex(status_order, fill_value=0)
            sc = sc[sc > 0]
            fig = go.Figure(go.Bar(y=[ui.STATUS_LABELS[s] for s in sc.index][::-1], x=sc.values[::-1],
                                   orientation="h", marker=dict(color=config.COLORS["emerald"], cornerradius=4),
                                   text=sc.values[::-1], textposition="outside",
                                   hovertemplate="%{y}: %{x}<extra></extra>"))
            ui.style_fig(fig, 340, "Agent decisions").update_xaxes(rangemode="tozero")
            st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)

        # ---- trend
        df["day"] = df["created_at"].dt.tz_convert(None).dt.floor("D")
        trend = df.groupby(["day", "Category"]).size().unstack(fill_value=0)
        days = pd.date_range(trend.index.min(), trend.index.max(), freq="D")
        trend = trend.reindex(days, fill_value=0)
        fig = go.Figure()
        for cat in [c for c in order if c in trend.columns]:
            fig.add_bar(x=trend.index, y=trend[cat], name=cat, marker=dict(color=color_map[cat]),
                        hovertemplate=f"{cat}: %{{y}}<extra>%{{x|%d %b}}</extra>")
        ui.style_fig(fig, 320, "Items analysed per day").update_layout(barmode="stack", bargap=0.5)
        fig.update_xaxes(tickformat="%d %b", dtick="D1" if len(days) <= 14 else None)
        st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)

        c3, c4 = st.columns(2, gap="large")
        with c3:
            rec_map = {1: "Recyclable", 0: "Not standard recycling"}
            rlabels = df["recyclable"].map(rec_map).fillna("Depends / unresolved")
            rcounts = rlabels.value_counts().reindex(
                ["Recyclable", "Not standard recycling", "Depends / unresolved"], fill_value=0)
            fig = go.Figure(go.Bar(x=rcounts.index, y=rcounts.values,
                                   marker=dict(color=[config.COLORS["emerald"], "#C27A5B", "#B9C4BC"],
                                               cornerradius=4),
                                   text=rcounts.values, textposition="outside",
                                   hovertemplate="%{x}: %{y}<extra></extra>"))
            ui.style_fig(fig, 320, "Recyclability of recommendations")
            st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)
        with c4:
            conf = df.loc[df["confidence"].notna(), "confidence"]
            fig = go.Figure(go.Histogram(x=conf, xbins=dict(start=0, end=1.0001, size=0.1),
                                         marker=dict(color=config.COLORS["emerald"], cornerradius=4,
                                                     line=dict(color="#fff", width=2)),
                                         hovertemplate="%{x}: %{y} items<extra></extra>"))
            fig.add_vline(x=config.HIGH_CONFIDENCE, line_dash="dot", line_color=config.COLORS["muted"],
                          annotation_text="high", annotation_font_size=10)
            fig.add_vline(x=config.LOW_CONFIDENCE, line_dash="dot", line_color=config.COLORS["muted"],
                          annotation_text="low", annotation_font_size=10)
            ui.style_fig(fig, 320, "Model confidence distribution").update_xaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)

        # ---- transparent estimate
        st.markdown("#### Estimated weight sorted for recycling or composting")
        st.caption("**This is an estimate, not a measurement.** ECOVIA AI does not weigh items or verify "
                   "what happens to them. The figure multiplies the number of items the agent marked as "
                   "recyclable or compostable by an assumed average weight per item, which you can edit below.")
        defaults = {"plastic": 0.03, "paper": 0.10, "organic": 0.15, "electronic": 0.30, "glass": 0.25}
        with st.expander("Assumptions (average kg per item)"):
            cols = st.columns(len(config.CATEGORIES))
            weights = {c: cols[i].number_input(ui.category_label(c), 0.0, 50.0, defaults.get(c, 0.1), 0.01,
                                               key=f"w_{c}")
                       for i, c in enumerate(config.CATEGORIES)}
            st.caption("Defaults are rough illustrative values for small household items, not sourced data.")
        rec_df = df[df["recyclable"] == 1]
        est = sum(weights.get(c, 0) * n for c, n in rec_df["effective"].value_counts().items())
        e1, e2 = st.columns(2)
        e1.metric("Estimated weight (assumption-based)", f"{est:.2f} kg")
        e2.metric("Items counted in estimate", len(rec_df))

# ====================================================================== model
with tab_model:
    m = load_metrics()
    if not m:
        st.info("No evaluation report found. Run `python -m ml.train_model` to train and evaluate the model.")
    else:
        t, cv, ds = m["test"], m["cross_validation"], m["dataset"]
        st.caption(f"Model: {m['model']} · C = {m['best_C']} · trained {m['trained_at']} · "
                   f"scikit-learn {m['sklearn_version']}")
        ui.stat_row([
            ui.stat_tile("Test accuracy", f"{t['accuracy']:.1%}", f"{ds['test_samples']} held-out samples", "check"),
            ui.stat_tile("Macro precision", f"{t['precision_macro']:.1%}", "Held-out test set", "gauge"),
            ui.stat_tile("Macro recall", f"{t['recall_macro']:.1%}", "Held-out test set", "gauge"),
            ui.stat_tile("Macro F1", f"{t['f1_macro']:.1%}",
                         f"CV: {cv['f1_macro_mean']:.1%} ± {cv['f1_macro_std']:.1%}", "gauge"),
        ])
        st.write("")
        ui.html(ui.callout("info", "How these numbers were produced",
                           f"<div>{ds['total_samples']} hand-written descriptions in {ds['item_groups']} item groups. "
                           f"Different phrasings of the same item are kept on the same side of the split "
                           f"(group overlap: {ds['group_overlap']}), so the test set contains only items the model "
                           f"never saw. {cv['folds']}-fold grouped cross-validation accuracy: "
                           f"{cv['accuracy_mean']:.1%} ± {cv['accuracy_std']:.1%}. The dataset is small and curated "
                           "by the developer, so real-world accuracy is likely to be lower.</div>"))
        c1, c2 = st.columns([1.1, 1], gap="large")
        with c1:
            labels = [ui.category_label(c) for c in t["confusion_matrix"]["labels"]]
            z = t["confusion_matrix"]["matrix"]
            fig = go.Figure(go.Heatmap(z=z, x=labels, y=labels, colorscale=[[0, "#F4F8F2"], [1, config.COLORS["forest"]]],
                                       showscale=False, xgap=2, ygap=2, text=z, texttemplate="%{text}",
                                       hovertemplate="True %{y} → predicted %{x}: %{z}<extra></extra>"))
            ui.style_fig(fig, 380, "Confusion matrix (held-out test set)")
            fig.update_xaxes(title="Predicted", side="bottom")
            fig.update_yaxes(title="True", autorange="reversed", gridcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)
        with c2:
            rows = [{"Category": ui.category_label(c),
                     "Precision": t["per_class"][c]["precision"],
                     "Recall": t["per_class"][c]["recall"],
                     "F1": t["per_class"][c]["f1-score"],
                     "Support": int(t["per_class"][c]["support"])} for c in config.CATEGORIES if c in t["per_class"]]
            st.markdown("##### Per-category scores")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.2f")
                                        for k in ("Precision", "Recall", "F1")})
            if t["misclassified"]:
                st.markdown("##### Misclassified test examples")
                st.dataframe(pd.DataFrame(t["misclassified"]).assign(
                    true=lambda x: x["true"].map(ui.category_label),
                    predicted=lambda x: x["predicted"].map(ui.category_label)),
                    hide_index=True, width="stretch")

ui.footer()
