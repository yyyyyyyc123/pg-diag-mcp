"""M4 charts: deterministic SVG output from the committed M3 results (no network, no database)."""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "results" / "m3-blind"


def _make_charts() -> Any:
    spec = importlib.util.spec_from_file_location("make_charts_under_test", REPO / "scripts" / "make_charts.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not (RUN / "report.json").exists(), reason="needs the committed M3 results")
def test_charts_are_deterministic_and_match_the_committed_files(tmp_path: Path) -> None:
    mc = _make_charts()
    assert mc.main([str(RUN), "--out", str(tmp_path / "a")]) == 0
    assert mc.main([str(RUN), "--out", str(tmp_path / "b")]) == 0
    names = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert names == ["m3-cost-efficiency.svg", "m3-pass-at-1.svg", "m3-scenarios.svg"]
    for name in names:
        svg = (tmp_path / "a" / name).read_text(encoding="utf-8")
        assert svg == (tmp_path / "b" / name).read_text(encoding="utf-8")
        ET.fromstring(svg)  # well-formed XML
        assert "nan" not in svg.lower().replace("nanos", "")
        assert "prefers-color-scheme: dark" in svg
        committed = REPO / "docs" / "assets" / name
        assert committed.read_text(encoding="utf-8") == svg, f"regenerate {committed}"


def test_label_placement_avoids_markers_and_other_labels() -> None:
    mc = _make_charts()
    pts = [(100.0, 100.0, "A"), (104.0, 100.0, "B"), (100.0, 104.0, "C")]
    spots = mc._place_labels(pts, (0, 0, 400, 400))
    assert len(set(spots)) == 3  # three different positions
