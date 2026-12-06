"""UI smoke tests with Streamlit's AppTest: every page renders and the analyzer works."""
from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

import config

PAGES = ["pages/dashboard.py", "pages/analyzer.py", "pages/history.py", "pages/analytics.py", "pages/about.py"]


@pytest.fixture
def app(db_path, monkeypatch):
    monkeypatch.setenv("ECOVIA_DB_PATH", str(db_path))
    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    return at


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_empty(app, page):
    app.switch_page(page).run()
    assert not app.exception, app.exception


def test_dashboard_sample_run_then_all_pages(app):
    sample = next(b for b in app.button if b.label == "Run sample items")
    sample.click().run()
    assert not app.exception
    from database import database as db
    assert db.count() == 12
    for page in PAGES:
        app.switch_page(page).run()
        assert not app.exception, (page, app.exception)


def test_analyzer_end_to_end(app):
    app.switch_page("pages/analyzer.py").run()
    app.text_area(key="analyzer_text").set_value("glass jar")
    next(b for b in app.button if b.label == "Analyze").click()
    app.run()  # form values are sent together with the submit click
    assert not app.exception
    res = app.session_state["last_result"]
    assert res.category == "glass" and res.record_id
    assert len(app.tabs) == 3


def _analyze(app, text):
    app.switch_page("pages/analyzer.py").run()
    app.text_area(key="analyzer_text").set_value(text)
    next(b for b in app.button if b.label == "Analyze").click()
    app.run()
    assert not app.exception
    return app.session_state["last_result"]


def test_feedback_correction_through_ui(app):
    res = _analyze(app, "tetra brick thing")
    app.toggle(key=f"fix_{res.record_id}").set_value(True).run()
    app.selectbox[0].set_value("paper")
    next(b for b in app.button if b.label == "Save correction").click()
    app.run()
    assert not app.exception
    from database import database as db
    rec = db.get_classification(res.record_id)
    assert rec["feedback"] == "incorrect" and rec["corrected_category"] == "paper"


def test_clarification_flow(app):
    res = _analyze(app, "xyzzy flurbo")
    assert res.status == "clarify"
    app.text_input(key="clarify_extra").set_value("it is a plastic shampoo bottle")
    next(b for b in app.button if b.label == "Re-analyze with this detail").click()
    app.run()
    assert not app.exception
    new = app.session_state["last_result"]
    assert new.record_id != res.record_id
    assert new.category == "plastic"


def test_history_page_lists_and_filters(app):
    _analyze(app, "banana peel")
    _analyze(app, "glass jar")
    app.switch_page("pages/history.py").run()
    assert not app.exception
    assert "2 records shown" in [c.value for c in app.caption]
    app.text_input[0].set_value("banana").run()
    assert "1 record shown" in [c.value for c in app.caption]
