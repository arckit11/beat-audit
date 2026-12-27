"""The claim checker must catch wrong, missing and hand-typed numbers."""

from pathlib import Path

import pytest

from scripts import check_claims


@pytest.fixture
def pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "reports").mkdir()
    (tmp_path / "docs" / "templates").mkdir(parents=True)
    (tmp_path / "reports" / "r.csv").write_text("method,value\nM1,0.745\nM7,0.995\n")
    monkeypatch.setattr(check_claims, "ROOT", tmp_path)
    monkeypatch.setattr(check_claims, "TEMPLATES", tmp_path / "docs" / "templates")
    monkeypatch.setattr(check_claims, "PLACES", {"README.md": tmp_path / "README.md"})
    text = 'M7 covers {{ pct(cell("r.csv", "value", method="M7")) }}%, target 95%.'
    (tmp_path / "docs" / "templates" / "README.md").write_text(text)
    return tmp_path


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr("sys.argv", ["check_claims", *arguments])
    return check_claims.main()


def test_fresh_page_passes_and_an_edited_number_fails(pages: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run(monkeypatch) == 1  # not built yet
    assert run(monkeypatch, "--write") == 0
    readme = pages / "README.md"
    assert readme.read_text() == "M7 covers 99.5%, target 95%."
    assert run(monkeypatch) == 0
    readme.write_text(readme.read_text().replace("99.5", "99.9"))
    assert run(monkeypatch) == 1


def test_changed_report_fails(pages: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run(monkeypatch, "--write")
    (pages / "reports" / "r.csv").write_text("method,value\nM7,0.9\n")
    assert run(monkeypatch) == 1


@pytest.mark.parametrize("claim", ["covers 97.4% of draws", "is 1.58 points wide", "in 41 percent"])
def test_hand_typed_results_are_found(claim: str) -> None:
    assert check_claims.typed_results(claim)
    assert not check_claims.typed_results("target 95%, above the 10% line, see `x 33%`")


def test_a_lookup_must_match_exactly_one_row(pages: Path) -> None:
    with pytest.raises(LookupError):
        check_claims.cell("r.csv", "value")
