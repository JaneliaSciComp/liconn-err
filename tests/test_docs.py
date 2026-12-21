"""Docs move with the code: these fail when a user-visible name is undocumented."""

from pathlib import Path

import pytest

from liconn_err.analyzer import AnalyzerConfig
from liconn_err.attribution import LIKELY_SOURCE, SCOPES
from liconn_err.cli import app
from liconn_err.detect import EVENT_KINDS

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_every_metric_column_is_documented():
    text = (DOCS / "metrics.md").read_text()
    generic = {
        f"ncc{k}_{b}" for k in range(1, AnalyzerConfig().max_lag + 1) for b in ["all", *AnalyzerConfig().bands_um]
    }
    missing = [n for n in ["z", *AnalyzerConfig().metric_names()] if n not in generic and f"`{n}`" not in text]
    assert not missing, f"undocumented metrics: {missing} (add rows to docs/metrics.md)"
    for pattern in ("`ncc{k}_all`", "`ncc{k}_low`", "`ncc{k}_mid`", "`ncc{k}_high`"):
        assert pattern in text


@pytest.mark.parametrize("kind", EVENT_KINDS)
def test_every_event_kind_is_documented(kind):
    assert f"`{kind}`" in (DOCS / "detection.md").read_text()


def test_every_scope_and_attributed_kind_is_documented():
    text = (DOCS / "detection.md").read_text()
    assert all(f"`{s}`" in text for s in SCOPES)
    assert all(f"`{k}`" in text for k in LIKELY_SOURCE)


def test_every_cli_command_is_documented():
    text = (DOCS / "reference" / "cli.md").read_text()
    names = [c.name or c.callback.__name__ for c in app.registered_commands]
    missing = [n for n in names if f"liconn-err {n}" not in text]
    assert not missing, f"undocumented commands: {missing} (update docs/reference/cli.md)"
