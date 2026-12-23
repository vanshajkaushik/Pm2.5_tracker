"""Smoke test: the dashboard script runs end to end without raising (needs the built DB)."""
import pytest

from src.pm25.config import DB_PATH, ROOT


@pytest.mark.skipif(not DB_PATH.exists(), reason="database not built (run `make build`)")
def test_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert len(at.selectbox) >= 3          # city, year, fire filter
    assert len(at.metric) == 4
