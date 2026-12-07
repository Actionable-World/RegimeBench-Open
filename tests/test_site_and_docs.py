"""Integrity tests for the 5-page public site, launch articles, and leaderboard JSON."""

from __future__ import annotations

import json
from pathlib import Path

from regimebench.schemas import METHOD_TYPE_LABELS, METHOD_TYPES

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_site_pages_assets_and_leaderboard_schema() -> None:
    site_dir = REPO_ROOT / "site"
    expected_html = (
        "index.html",
        "methodology.html",
        "use-cases.html",
        "roadmap.html",
        "research.html",
    )
    for page in expected_html:
        path = site_dir / page
        assert path.exists(), f"missing site page: {path}"
        content = path.read_text(encoding="utf-8")
        assert 'href="styles.css"' in content
        assert 'src="nav.js"' in content

    for asset in ("styles.css", "nav.js", "app.js"):
        assert (site_dir / asset).exists()

    nav_js = (site_dir / "nav.js").read_text(encoding="utf-8")
    assert "wenqingyu" in nav_js
    assert "Sean" in nav_js

    lb_json = site_dir / "data" / "leaderboard.json"
    if lb_json.exists():
        payload = json.loads(lb_json.read_text(encoding="utf-8"))
        entries = payload.get("entries", [])
        assert len(entries) >= 5
        for entry in entries:
            mt = entry["metadata"]["method_type"]
            ml = entry["metadata"]["method_label"]
            assert mt in METHOD_TYPES
            assert ml == METHOD_TYPE_LABELS[mt]


def test_launch_articles_and_readme_present_and_attributed() -> None:
    launch_dir = REPO_ROOT / "docs" / "launch"
    expected_docs = (
        "flagship-technical-report.md",
        "x-twitter-thread.md",
        "hn-reddit-announcement.md",
        "hf-dataset-card.md",
    )
    for fname in expected_docs:
        p = launch_dir / fname
        assert p.exists(), f"missing launch doc: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "wenqingyu" in txt
        assert "Sean" in txt

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "wenqingyu" in readme
    assert "Sean" in readme
    assert "RegimeBench-Open" in readme
