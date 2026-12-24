import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_results_page_matches_the_result_tables(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import build_page

    assert (ROOT / "docs" / "index.html").read_text(encoding="utf-8") == build_page.build()
    sys.modules.pop("build_page")
