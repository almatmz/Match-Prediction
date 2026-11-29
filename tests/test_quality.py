"""A missing source must not silently turn into an alleged full-data experiment."""

import pandas as pd
import pytest

from src.etl.common import SourceUnavailableError
from src.etl.quality import data_quality
from src.etl import understat


def test_missing_source_is_detected_by_quality_gate(matches):
    result = data_quality(matches, pd.DataFrame(), 2023)
    assert not result["passed"]
    assert any("expected 380" in failure for failure in result["failures"])
    assert any("xG+PPDA coverage" in failure for failure in result["failures"])


def test_understat_maintenance_is_not_a_json_success(monkeypatch):
    from src.config.teams import TeamRegistry

    monkeypatch.setattr(understat, "download", lambda *a, **k: (b"<html>We will come back soon</html>", None))
    with pytest.raises(SourceUnavailableError, match="maintenance"):
        understat.fetch(2014, TeamRegistry())
