"""Integrity tests for the public site, research blog posts, editorial plan, and leaderboard JSON."""

from __future__ import annotations

import json
import re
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

    for asset in ("styles.css", "nav.js", "app.js", "favicon.ico"):
        assert (site_dir / asset).exists()

    expected_brand_files = (
        site_dir / "assets" / "brand" / "regimebench-icon-transparent-light.svg",
        site_dir / "assets" / "brand" / "regimebench-favicon.svg",
        site_dir / "assets" / "brand" / "favicon-32x32.png",
        site_dir / "assets" / "brand" / "apple-touch-icon-180x180.png",
        site_dir / "assets" / "brand" / "regimebench-social-card-1280x640.png",
        REPO_ROOT / "docs" / "brand" / "brand-tokens.json",
        REPO_ROOT / "docs" / "brand" / "BRAND_GUIDELINES.md",
    )
    for bf in expected_brand_files:
        assert bf.exists(), f"missing brand asset: {bf}"

    styles_css = (site_dir / "styles.css").read_text(encoding="utf-8")
    assert "--rb-bg-canvas: #F8FAFC" in styles_css
    assert "--rb-signal-cyan: #0284C7" in styles_css
    assert "--rb-regime-indigo: #4F46E5" in styles_css
    assert "--rb-font-display" in styles_css
    assert '[data-theme="dark"]' not in styles_css

    nav_js = (site_dir / "nav.js").read_text(encoding="utf-8")
    assert "assets/brand/regimebench-icon-transparent-light.svg" in nav_js
    assert "theme-toggle" not in nav_js
    assert "rb_theme_v2" not in nav_js
    assert "Thomas" in nav_js
    assert "Sean" in nav_js

    for html_path in (*[site_dir / p for p in expected_html], *(site_dir / "posts").glob("*.html")):
        html_txt = html_path.read_text(encoding="utf-8")
        assert "Plus+Jakarta+Sans" in html_txt, f"missing Plus Jakarta Sans in {html_path}"
        assert "regimebench-favicon.svg" in html_txt, f"missing brand favicon in {html_path}"

    posts_json = site_dir / "data" / "posts.json"
    assert posts_json.exists(), f"missing posts manifest: {posts_json}"
    posts_payload = json.loads(posts_json.read_text(encoding="utf-8"))
    published_posts = [p for p in posts_payload.get("posts", []) if p.get("status") == "published"]
    assert len(published_posts) == 2
    assert len(posts_payload.get("posts", [])) == 2
    for post in published_posts:
        post_path = site_dir / str(post["href"])
        assert post_path.exists(), f"missing published post page: {post_path}"
        post_html = post_path.read_text(encoding="utf-8")
        assert 'href="../styles.css"' in post_html
        assert 'src="../nav.js"' in post_html
        assert 'data-base="../"' in post_html
        assert "`" not in post_html, f"raw backtick leaked in {post_path}"
        assert "Thomas" in post_html
        assert "Sean" in post_html

    post_ref_re = re.compile(r'href="((?:posts/)?[a-z0-9-]+\.html)"')
    for html_path in (*[site_dir / p for p in expected_html], *(site_dir / "posts").glob("*.html")):
        txt = html_path.read_text(encoding="utf-8")
        for rel_href in post_ref_re.findall(txt):
            target = (html_path.parent / rel_href).resolve()
            assert target.exists(), f"broken HTML link {rel_href!r} in {html_path}"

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

    micro_json = site_dir / "data" / "leaderboard_micro.json"
    assert micro_json.exists(), f"missing micro leaderboard: {micro_json}"
    micro_payload = json.loads(micro_json.read_text(encoding="utf-8"))
    micro_entries = micro_payload.get("entries", [])
    assert len(micro_entries) >= 7
    assert set(micro_payload.get("horizon_profiles", {}).keys()) == {"5m", "30m", "1h", "4h", "24h"}
    for entry in micro_entries:
        assert entry["micro_metrics"]
        mt = entry["metadata"]["method_type"]
        ml = entry["metadata"]["method_label"]
        assert mt in METHOD_TYPES
        assert ml == METHOD_TYPE_LABELS[mt]

    assert (REPO_ROOT / "LEADERBOARD_MICRO.md").exists()


def test_launch_articles_editorial_plan_and_readme_present() -> None:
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
        assert "Thomas" in txt
        assert "Sean" in txt

    plan_doc = REPO_ROOT / "docs" / "editorial" / "editorial-plan-and-post-templates.md"
    assert plan_doc.exists(), f"missing editorial plan doc: {plan_doc}"
    plan_txt = plan_doc.read_text(encoding="utf-8")
    assert "Thomas" in plan_txt
    assert "Sean" in plan_txt

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Thomas" in readme
    assert "Sean" in readme
    assert "RegimeBench-Open" in readme
