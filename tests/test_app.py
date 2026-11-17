from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


def test_app_pages_and_individual_assessment():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert "Understand risk" in app.title[0].value
    app.sidebar.radio[0].set_value("Assess customer").run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert "single_result" in app.session_state
    result = app.session_state["single_result"][0]
    assert result.default_probability.between(0, 1).all()
    app.sidebar.radio[0].set_value("Batch scoring").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Model evidence").run()
    assert not app.exception
